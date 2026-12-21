"""Graph algorithms for turning an edge skeleton into ONE continuous stroke.

The pipeline is deliberately explicit about connectivity:

1. Skeleton pixels are compressed into a graph of junction/endpoint nodes and
   polyline edges. Degree-2 chains become a single edge, loops become self loops.
2. Low value spurs and tiny components are pruned (detail control).
3. Separate components are joined by a minimum spanning tree over component
   distances. Connectors are routed through the image's own strokes when
   possible, so most bridges visually disappear into the drawing.
4. Odd-degree vertices are paired with a minimum-weight matching. The shortest
   path between each pair is *duplicated*; a pen retracing an existing line is
   invisible, whereas an artificial connector would be visible.
5. Hierholzer's algorithm yields an Eulerian circuit: one ordered walk that
   visits every edge. No contour concatenation happens anywhere.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from .feature_detection import FeatureMap


# --------------------------------------------------------------------------- #
# Basic helpers
# --------------------------------------------------------------------------- #

def _neighbours(p: tuple[int, int], width: int, height: int) -> list[tuple[int, int]]:
    y, x = p
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            ny, nx_ = y + dy, x + dx
            if 0 <= ny < height and 0 <= nx_ < width:
                out.append((ny, nx_))
    return out


def _step(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (a, b) if a <= b else (b, a)


def polyline_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    d = np.diff(points, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def resample_polyline(points: np.ndarray, step: float) -> np.ndarray:
    """Uniform arc-length resampling while preserving order and endpoints."""
    if len(points) < 2 or step <= 0:
        return points.copy()
    pts = np.asarray(points, dtype=np.float64)
    delta = np.diff(pts, axis=0)
    seg = np.hypot(delta[:, 0], delta[:, 1])
    keep = np.concatenate([[True], seg > 1e-9])
    pts = pts[keep]
    if len(pts) < 2:
        return pts
    delta = np.diff(pts, axis=0)
    seg = np.hypot(delta[:, 0], delta[:, 1])
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cumulative[-1])
    if total <= step:
        return pts
    samples = np.arange(0.0, total, step)
    if samples[-1] < total:
        samples = np.append(samples, total)
    out = np.empty((len(samples), 2), dtype=np.float64)
    out[:, 0] = np.interp(samples, cumulative, pts[:, 0])
    out[:, 1] = np.interp(samples, cumulative, pts[:, 1])
    return out


def smooth_polyline(points: np.ndarray, amount: int) -> np.ndarray:
    """Light moving-average smoothing; keeps the endpoints pinned."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 5 or amount <= 0:
        return pts
    if amount >= 85:
        window = 11
    elif amount >= 70:
        window = 7
    elif amount >= 35:
        window = 5
    elif amount >= 18:
        window = 3
    else:
        return pts
    pad = window // 2
    padded = np.vstack([np.repeat(pts[:1], pad, axis=0), pts, np.repeat(pts[-1:], pad, axis=0)])
    kernel = np.ones(window) / window
    out = np.empty_like(pts)
    out[:, 0] = np.convolve(padded[:, 0], kernel, mode="valid")
    out[:, 1] = np.convolve(padded[:, 1], kernel, mode="valid")
    return out


def simplify_polyline(points: np.ndarray, tolerance: float) -> np.ndarray:
    if len(points) < 3 or tolerance <= 0:
        return points
    simplified = LineString(points).simplify(tolerance, preserve_topology=False)
    arr = np.asarray(simplified.coords, dtype=np.float64)
    return arr if len(arr) >= 2 else points


# --------------------------------------------------------------------------- #
# Skeleton -> graph
# --------------------------------------------------------------------------- #

def build_skeleton_graph(feature: FeatureMap) -> nx.MultiGraph:
    """Compress skeleton pixels into a graph of nodes and polyline edges."""
    h, w = feature.skeleton.shape
    ys, xs = np.nonzero(feature.skeleton)
    pixels = set(zip(ys.tolist(), xs.tolist()))
    if not pixels:
        return nx.MultiGraph()

    cache: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def nbs(p):
        got = cache.get(p)
        if got is None:
            got = [q for q in _neighbours(p, w, h) if q in pixels]
            cache[p] = got
        return got

    nodes = {p for p in pixels if len(nbs(p)) != 2}
    graph = nx.MultiGraph()
    used_steps: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    def add(points_px: list[tuple[int, int]], start, end) -> None:
        arr = np.array([(x, y) for (y, x) in points_px], dtype=np.float64)
        imp = float(np.mean([feature.importance[y, x] for (y, x) in points_px])) if points_px else 0.0
        protect = bool(feature.protected is not None and points_px and
                       np.mean([feature.protected[y, x] for (y, x) in points_px]) > 0.15)
        is_connector = bool(feature.connector is not None and points_px and
                            np.mean([feature.connector[y, x] for (y, x) in points_px]) > 0.30)
        graph.add_edge(start, end, points=arr, length=polyline_length(arr), imp=imp,
                       duplicate=False, connector=is_connector,
                       protected=protect and not is_connector)

    for start in sorted(nodes):
        for nb in nbs(start):
            key = _step(start, nb)
            if key in used_steps:
                continue
            used_steps.add(key)
            path_px = [start, nb]
            prev, cur = start, nb
            while cur not in nodes:
                options = [q for q in nbs(cur)
                           if q != prev and _step(cur, q) not in used_steps]
                if not options:
                    break
                nxt = options[0]
                used_steps.add(_step(cur, nxt))
                path_px.append(nxt)
                prev, cur = cur, nxt
            if cur == start and len(path_px) > 2:
                add(path_px, start, start)
            elif cur in nodes and cur != start:
                add(path_px, start, cur)
            # interrupted traces are ignored; they are rare skeleton artefacts

    # Closed loops that never touch a junction/endpoint.
    all_steps = used_steps
    for seed in sorted(pixels):
        if seed in nodes:
            continue
        free = [q for q in nbs(seed) if _step(seed, q) not in all_steps]
        if not free:
            continue
        prev, cur = seed, free[0]
        cycle = [seed, cur]
        all_steps.add(_step(seed, cur))
        closed = False
        while True:
            if cur == seed:
                closed = True
                break
            options = [q for q in nbs(cur)
                       if q != prev and _step(cur, q) not in all_steps]
            if not options:
                break
            nxt = options[0]
            all_steps.add(_step(cur, nxt))
            cycle.append(nxt)
            prev, cur = cur, nxt
        if closed and len(cycle) > 3:
            add(cycle, seed, seed)

    return graph


# --------------------------------------------------------------------------- #
# Pruning and component selection
# --------------------------------------------------------------------------- #

def prune_spurs(graph: nx.MultiGraph, min_length: float) -> None:
    """Iteratively remove short dead-end branches (fur/JPEG noise)."""
    changed = True
    while changed:
        changed = False
        for u, v, key, data in list(graph.edges(keys=True, data=True)):
            if u == v:
                continue
            if data["length"] >= min_length:
                continue
            if data.get("protected"):
                continue
            if graph.degree(u) == 1 or graph.degree(v) == 1:
                graph.remove_edge(u, v, key)
                changed = True
        isolates = [n for n in list(graph.nodes) if graph.degree(n) == 0]
        if isolates:
            graph.remove_nodes_from(isolates)
            changed = True


def prune_components(graph: nx.MultiGraph, max_components: int,
                     min_component_length: float,
                     relative_min_score: float = 0.018) -> int:
    """Keep the most valuable connected components, drop microscopic clutter."""
    comps = list(nx.connected_components(graph))
    if not comps:
        return 0
    scored = []
    for comp in comps:
        sub = graph.subgraph(comp)
        total = sum(d["length"] for _, _, d in sub.edges(data=True))
        wsum = sum(d["length"] * d["imp"] for _, _, d in sub.edges(data=True))
        importance = wsum / total if total > 1e-6 else 0.0
        score = total * (0.35 + importance)
        scored.append((score, total, comp, sub.number_of_edges()))
    scored.sort(key=lambda item: item[0], reverse=True)
    # A tiny, weak island connected by a visible bridge hurts the drawing more
    # than omitting it. Keep only components with meaningful visual weight
    # relative to the strongest feature group.
    minimum_score = scored[0][0] * relative_min_score
    keep: list[set] = []
    for score, total, comp, edge_count in scored:
        protected = any(d.get("protected") for _, _, d in graph.subgraph(comp).edges(data=True))
        if protected:
            keep.append(comp)
            continue
        if len(keep) >= max_components:
            break
        if total < min_component_length:
            continue
        if score < minimum_score:
            continue
        keep.append(comp)
    keep_nodes: set = set()
    for comp in keep:
        keep_nodes.update(comp)
    drop = [n for n in graph.nodes if n not in keep_nodes]
    graph.remove_nodes_from(drop)
    return len(keep)


def prune_short_loops(graph: nx.MultiGraph, min_length: float) -> int:
    """Remove tiny closed loops left by skin/fabric texture.

    A texture island becomes a self-loop in the compressed skeleton graph.
    Such loops are visually meaningless but consume ink and Eulerian parity,
    so they are discarded before optimisation. Large loops (hair, face
    outline, garment hems) are untouched.
    """
    removed = 0
    for u, v, key, data in list(graph.edges(keys=True, data=True)):
        if data.get("protected"):
            continue
        if u == v and float(data.get("length", 0.0)) < min_length:
            graph.remove_edge(u, v, key)
            removed += 1
    isolates = [n for n in list(graph.nodes) if graph.degree(n) == 0]
    if isolates:
        graph.remove_nodes_from(isolates)
    return removed


def prune_short_cycles(graph: nx.MultiGraph, min_length: float,
                       min_duplicate_length: float = 18.0) -> int:
    """Open tiny closed rings and duplicate strokes.

    Canny turns each eyelid or lip into two parallel edges, and the skeleton
    graph then contains small cycles. Keeping them produces the scribbled
    look of an edge map. One low-importance edge is removed from each short
    cycle, turning the ring into a single elegant stroke. Large contours
    (eyes, hair, hems) are longer than the threshold and survive.
    """
    removed = 0
    # Parallel double strokes are the most common source of face scribble.
    groups: dict[tuple, list] = {}
    for u, v, k in graph.edges(keys=True):
        if u != v:
            groups.setdefault((u, v), []).append(k)
    for (u, v), keys in groups.items():
        if len(keys) < 2:
            continue
        pairs = [(graph.edges[u, v, k].get("length", 0.0), k) for k in keys]
        pairs.sort()
        if pairs[0][0] > min_duplicate_length or pairs[1][0] > min_duplicate_length * 2.5:
            continue
        victim = None
        for _, k in pairs:
            if not graph.edges[u, v, k].get("protected"):
                victim = k
                break
        if victim is not None:
            graph.remove_edge(u, v, victim)
            removed += 1

    simple = nx.Graph()
    for u, v, data in graph.edges(data=True):
        length = float(data.get("length", 0.0))
        if simple.has_edge(u, v):
            length = min(length, simple[u][v].get("length", length))
        simple.add_edge(u, v, length=length)
    if simple.number_of_edges() == 0:
        return removed
    try:
        cycles = nx.cycle_basis(simple)
    except nx.NetworkXException:
        cycles = []
    for cycle in cycles:
        if len(cycle) < 3:
            continue
        edges: list[tuple[float, float, tuple, tuple]] = []
        for i, u in enumerate(cycle):
            v = cycle[(i + 1) % len(cycle)]
            if not graph.has_edge(u, v):
                edges = []
                break
            keys = graph[u][v]
            best_key = min(keys, key=lambda k: graph[u][v][k].get("length", 0.0))
            data = graph[u][v][best_key]
            edges.append((float(data.get("length", 0.0)),
                          float(data.get("imp", 0.0)), u, v))
        if not edges:
            continue
        total = sum(e[0] for e in edges)
        if total >= min_length:
            continue
        candidates = [e for e in edges
                      if not any(graph[e[2]][e[3]][k].get("protected")
                                 for k in graph[e[2]][e[3]])]
        if not candidates:
            continue
        _, _, u, v = min(candidates, key=lambda e: e[1])
        keys = list(graph[u][v])
        keys.sort(key=lambda k: graph[u][v][k].get("imp", 0.0))
        graph.remove_edge(u, v, keys[0])
        removed += 1
    isolates = [n for n in list(graph.nodes) if graph.degree(n) == 0]
    if isolates:
        graph.remove_nodes_from(isolates)
    return removed


# --------------------------------------------------------------------------- #
# Connector routing
# --------------------------------------------------------------------------- #

def _route_connector(a: tuple[int, int], b: tuple[int, int],
                     density: np.ndarray | None, optimization: float,
                     width: int, height: int) -> list[tuple[int, int]]:
    """A* over a low-resolution cost map that rewards travelling along strokes."""
    straight = [a, b]
    dist = math.hypot(a[0] - b[0], a[1] - b[1])
    if density is None or optimization < 8 or dist < 14 or density.size == 0:
        return straight
    gh, gw = density.shape
    if gw < 8 or gh < 8:
        return straight

    def to_grid(p):
        return (int(round(p[0] * (gh - 1) / max(1, height - 1))),
                int(round(p[1] * (gw - 1) / max(1, width - 1))))

    def to_full(gy, gx):
        return (gy * (height - 1) / max(1, gh - 1), gx * (width - 1) / max(1, gw - 1))

    sy, sx = to_grid(a)
    gy, gx = to_grid(b)
    if (sy, sx) == (gy, gx):
        return straight
    weight = float(np.clip(optimization / 100.0, 0, 1)) * 5.0
    base_cost = 1.0 + weight * (1.0 - density) ** 2

    start_idx = sy * gw + sx
    goal_idx = gy * gw + gx
    size = gw * gh
    gscore = np.full(size, np.inf, dtype=np.float64)
    parent = np.full(size, -1, dtype=np.int32)
    gscore[start_idx] = 0.0
    heap = [(math.hypot(sy - gy, sx - gx), 0.0, start_idx)]
    closed = np.zeros(size, dtype=bool)
    expansions = 0
    found = False
    while heap and expansions < 26000:
        _, cost, idx = heapq.heappop(heap)
        if closed[idx]:
            continue
        closed[idx] = True
        expansions += 1
        if idx == goal_idx:
            found = True
            break
        cy, cx = divmod(idx, gw)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                ny, nx_ = cy + dy, cx + dx
                if not (0 <= ny < gh and 0 <= nx_ < gw):
                    continue
                nidx = ny * gw + nx_
                if closed[nidx]:
                    continue
                step = 1.41421356 if dx and dy else 1.0
                tentative = cost + base_cost[ny, nx_] * step
                if tentative < gscore[nidx] - 1e-12:
                    gscore[nidx] = tentative
                    parent[nidx] = idx
                    heuristic = math.hypot(ny - gy, nx_ - gx)
                    heapq.heappush(heap, (tentative + heuristic, tentative, nidx))
    if not found:
        return straight

    cells = []
    idx = goal_idx
    while idx != -1:
        cy, cx = divmod(idx, gw)
        cells.append((cy, cx))
        if idx == start_idx:
            break
        idx = int(parent[idx])
    cells.reverse()
    pts = [a]
    for cy, cx in cells[1:-1]:
        fy, fx = to_full(cy, cx)
        pts.append((int(round(fy)), int(round(fx))))
    pts.append(b)
    # Gentle curve so bridges read as intentional strokes.
    arr = np.array([(float(x), float(y)) for y, x in pts])
    arr = resample_polyline(arr, 1.5)
    arr = chaikin_open(arr, 2)
    arr = resample_polyline(arr, 1.2)
    arr = smooth_polyline(arr, 70)
    arr = simplify_polyline(arr, 0.6)
    return [(int(round(y)), int(round(x))) for x, y in arr]


def chaikin_open(points: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Corner-cutting for open polylines, endpoints pinned."""
    arr = np.asarray(points, dtype=np.float64)
    if len(arr) < 3:
        return arr
    for _ in range(max(0, iterations)):
        first, last = arr[0], arr[-1]
        q = 0.75 * arr[:-1] + 0.25 * arr[1:]
        r = 0.25 * arr[:-1] + 0.75 * arr[1:]
        out = np.empty((len(q) * 2 + 2, 2), dtype=np.float64)
        out[0] = first
        out[1:-1:2] = q
        out[2:-1:2] = r
        out[-1] = last
        arr = out
    return arr


def _split_edge(graph: nx.MultiGraph, edge_ref: tuple, index: int):
    """Split an edge at one of its vertices; returns the graph node there."""
    u, v, key = edge_ref
    if u not in graph or v not in graph[u] or key not in graph[u][v]:
        return None
    pts = graph[u][v][key]["points"]
    if index <= 0:
        return u
    if index >= len(pts) - 1:
        return v
    x, y = pts[index]
    node = (int(round(y)), int(round(x)))
    data = graph[u][v][key]
    left = pts[:index + 1]
    right = pts[index:]
    graph.remove_edge(u, v, key)
    graph.add_edge(u, node, points=left, length=polyline_length(left),
                   imp=data["imp"], duplicate=False, connector=data["connector"],
                   protected=data.get("protected", False))
    graph.add_edge(node, v, points=right, length=polyline_length(right),
                   imp=data["imp"], duplicate=False, connector=data["connector"],
                   protected=data.get("protected", False))
    return node


def _attach_point(graph: nx.MultiGraph, target: tuple[int, int]):
    """Return a graph node at *target*, splitting the nearest current edge."""
    if target in graph:
        return target
    coords, meta = _sample_edges(graph)
    if len(coords) == 0:
        graph.add_node(target)
        return target
    tree = cKDTree(coords)
    dist, pos = tree.query([(float(target[1]), float(target[0]))], k=1)
    pos = int(np.atleast_1d(pos)[0])
    if float(np.atleast_1d(dist)[0]) > 4.0:
        graph.add_node(target)
        return target
    ref = meta[pos]["edge"]
    node = _split_edge(graph, ref, meta[pos]["index"])
    if node is None:
        graph.add_node(target)
        return target
    return node


def contract_short_edges(graph: nx.MultiGraph, max_length: float = 2.1) -> int:
    """Merge junction pairs separated by 1-2 px.

    A one-pixel skeleton staircase creates a degree-3 node at nearly every
    corner. Those micro-nodes are artefacts of 8-connectivity, not real
    junctions, and would explode the odd-vertex matching. Contracting them
    keeps the drawn geometry while producing a clean topological graph.
    """
    merged = 0
    # Sweep the edge list once per pass instead of re-scanning the whole graph
    # for every single merge: with thousands of one-pixel skeleton steps the
    # quadratic version needed minutes.
    for _pass in range(24):
        progressed = False
        for u, v, key in list(graph.edges(keys=True)):
            if u == v or not graph.has_edge(u, v, key):
                continue
            if float(graph[u][v][key]["length"]) > max_length:
                continue
            merged += _contract_edge(graph, u, v, key)
            progressed = True
        if not progressed:
            break
    isolates = [n for n in list(graph.nodes) if graph.degree(n) == 0]
    graph.remove_nodes_from(isolates)
    return merged


def _contract_edge(graph: nx.MultiGraph, u, v, key) -> int:
    """Merge one short edge's endpoints, keeping the higher-degree node."""
    keep, remove = u, v
    if graph.degree(remove) > graph.degree(keep):
        keep, remove = remove, keep
    keep_xy = np.array([float(keep[1]), float(keep[0])])
    remove_xy = np.array([float(remove[1]), float(remove[0])])
    contracted = {key}
    incident = [(a, b, k, d) for a, b, k, d in
                graph.edges(remove, keys=True, data=True)
                if not ({a, b} == {u, v} and k in contracted)]
    graph.remove_edge(u, v, key)
    for a, b, k, d in incident:
        if a == b and a == remove:
            pts = np.asarray(d["points"], dtype=np.float64)
            graph.remove_edge(a, b, k)
            new_pts = np.vstack([keep_xy, pts, keep_xy])
            graph.add_edge(keep, keep, points=new_pts,
                           length=polyline_length(new_pts), imp=d["imp"],
                           duplicate=d.get("duplicate", False),
                           connector=d.get("connector", False),
                           protected=d.get("protected", False))
            continue
        other = b if a == remove else a
        pts = np.asarray(d["points"], dtype=np.float64).copy()
        if np.hypot(*(pts[0] - remove_xy)) > np.hypot(*(pts[-1] - remove_xy)):
            pts = pts[::-1]
        new_pts = np.vstack([keep_xy, pts])
        graph.remove_edge(a, b, k)
        graph.add_edge(keep, other, points=new_pts,
                       length=polyline_length(new_pts), imp=d["imp"],
                       duplicate=d.get("duplicate", False),
                       connector=d.get("connector", False),
                       protected=d.get("protected", False))
    if remove in graph:
        graph.remove_node(remove)
    return 1


def _sample_edges(graph: nx.MultiGraph) -> tuple[np.ndarray, list[dict]]:
    coords: list[tuple[float, float]] = []
    meta: list[dict] = []
    for u, v, key, data in graph.edges(keys=True, data=True):
        pts = data["points"]
        if len(pts) < 2:
            continue
        stride = max(1, len(pts) // 24)
        indices = list(range(0, len(pts), stride))
        if indices[-1] != len(pts) - 1:
            indices.append(len(pts) - 1)
        for idx in indices:
            coords.append((float(pts[idx, 0]), float(pts[idx, 1])))
            meta.append({"edge": (u, v, key), "index": idx})
    return np.asarray(coords, dtype=np.float64), meta


class _UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[rb] = ra
        return True


def connect_components(graph: nx.MultiGraph, feature: FeatureMap,
                       density: np.ndarray | None, optimization: float) -> dict:
    """Join all components using a minimum spanning tree and routed connectors."""
    comps = list(nx.connected_components(graph))
    if len(comps) <= 1:
        return {"bridges": 0, "connector_length": 0.0, "components_before": len(comps)}

    labels: dict[object, int] = {}
    for i, comp in enumerate(comps):
        for node in comp:
            labels[node] = i

    nodes = list(graph.nodes)
    coords = np.array([(float(n[1]), float(n[0])) for n in nodes], dtype=np.float64)
    node_labels = np.array([labels[n] for n in nodes])
    if len(coords) == 0:
        return {"bridges": 0, "connector_length": 0.0, "components_before": len(comps)}
    tree = cKDTree(coords)

    # Candidate bridges: nearest nodes belonging to a different component.
    k = min(32, len(coords))
    distances, indices = tree.query(coords, k=k)
    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    other = node_labels[indices] != node_labels[:, None]
    candidates: list[tuple[float, int, int]] = []
    for i in range(len(coords)):
        if not other[i].any():
            continue
        order = np.argsort(np.where(other[i], distances[i], np.inf))[:4]
        for pos in order:
            if np.isfinite(distances[i, pos]):
                candidates.append((float(distances[i, pos]), i, int(indices[i, pos])))
    candidates.sort(key=lambda item: item[0])

    uf = _UnionFind(range(len(comps)))
    chosen: list[tuple[int, int]] = []
    for dist, ia, ib in candidates:
        if uf.union(int(node_labels[ia]), int(node_labels[ib])):
            chosen.append((ia, ib))
    # Guarantee C-1 bridges even if a component had no nearby candidate.
    if len(chosen) < len(comps) - 1:
        for i, comp in enumerate(comps):
            if uf.find(i) == uf.find(0):
                continue
            best = None
            idxs = [j for j, lab in enumerate(node_labels) if lab == i]
            d, js = tree.query(coords[idxs], k=min(32, len(coords)))
            for row, source in enumerate(idxs):
                for dist, target in zip(np.atleast_2d(d)[row], np.atleast_2d(js)[row]):
                    if node_labels[int(target)] == i:
                        continue
                    if best is None or dist < best[0]:
                        best = (float(dist), source, int(target))
                    break
            if best is not None and uf.union(i, int(node_labels[best[2]])):
                chosen.append((best[1], best[2]))

    bridges = 0
    connector_length = 0.0
    for ia, ib in chosen:
        node_a, node_b = nodes[ia], nodes[ib]
        if node_a == node_b:
            continue
        route = _route_connector(node_a, node_b, density, optimization,
                                 feature.work_size[0], feature.work_size[1])
        arr = np.array([(float(x), float(y)) for y, x in route], dtype=np.float64)
        arr = simplify_polyline(arr, 0.5)
        graph.add_edge(node_a, node_b, points=arr, length=polyline_length(arr),
                       imp=0.08, duplicate=False, connector=True)
        bridges += 1
        connector_length += polyline_length(arr)
    # Safety net: candidate generation can miss a far component in unusual
    # geometries. Never leave the graph disconnected; connect the remaining
    # components directly, nearest node to nearest node.
    guard = 0
    while guard < len(comps) + 4:
        guard += 1
        current = list(nx.connected_components(graph))
        if len(current) <= 1:
            break
        current.sort(key=len, reverse=True)
        base = current[0]
        base_nodes = list(base)
        base_coords = np.array([(float(n[1]), float(n[0])) for n in base_nodes])
        base_tree = cKDTree(base_coords)
        best = None
        for comp in current[1:]:
            other_nodes = list(comp)
            other_coords = np.array([(float(n[1]), float(n[0])) for n in other_nodes])
            dist, idx = base_tree.query(other_coords, k=1)
            j = int(np.argmin(dist))
            if best is None or float(dist[j]) < best[0]:
                best = (float(dist[j]), base_nodes[int(idx[j])], other_nodes[j])
        if best is None:
            break
        _, node_a, node_b = best
        route = _route_connector(node_a, node_b, density, optimization,
                                 feature.work_size[0], feature.work_size[1])
        arr = np.array([(float(x), float(y)) for y, x in route], dtype=np.float64)
        arr = simplify_polyline(arr, 0.5)
        graph.add_edge(node_a, node_b, points=arr, length=polyline_length(arr),
                       imp=0.08, duplicate=False, connector=True)
        bridges += 1
        connector_length += polyline_length(arr)
    return {"bridges": bridges, "connector_length": connector_length,
            "components_before": len(comps)}


# --------------------------------------------------------------------------- #
# Eulerian augmentation and trail
# --------------------------------------------------------------------------- #

def _duplicate_path(graph: nx.MultiGraph, a, b) -> int:
    try:
        path = nx.shortest_path(graph, a, b, weight="length")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return 0
    count = 0
    for u, v in zip(path[:-1], path[1:]):
        if graph.number_of_edges(u, v) == 0:
            continue
        key = min(graph[u][v], key=lambda k: graph[u][v][k]["length"])
        data = graph[u][v][key]
        pts = np.array(data["points"], copy=True)
        graph.add_edge(u, v, points=pts, length=data["length"], imp=data["imp"],
                       duplicate=True, connector=data.get("connector", False),
                       protected=data.get("protected", False))
        count += 1
    return count


def eulerize(graph: nx.MultiGraph, density: np.ndarray | None = None) -> dict:
    """Add duplicated edges until every degree is even, then return circuit info."""
    odd = [n for n in graph.nodes if graph.degree(n) % 2 == 1]
    duplicated = 0
    if len(odd) > 1:
        pairs: list[tuple] = []
        if len(odd) <= 90:
            complete = nx.Graph()
            complete.add_nodes_from(odd)
            lengths = nx.all_pairs_dijkstra_path_length(graph, weight="length")
            dist = dict(lengths)
            for i, a in enumerate(odd):
                for b in odd[i + 1:]:
                    if b in dist.get(a, {}):
                        complete.add_edge(a, b, weight=float(dist[a][b]))
            # Keep a connected matching graph even if some vertices were
            # unreachable (should not happen after bridging).
            if complete.number_of_edges() > 0:
                try:
                    matching = nx.min_weight_matching(complete, weight="weight",
                                                      maxcardinality=True)
                    pairs = list(matching)
                except Exception:  # noqa: BLE001 - fall back to greedy below
                    pairs = []
        if not pairs:
            coords = np.array([(n[1], n[0]) for n in odd], dtype=np.float64)
            tree = cKDTree(coords)
            free = set(range(len(odd)))
            while free:
                i = free.pop()
                if not free:
                    break
                order = tree.query(coords[i], k=min(len(odd), 16))[1]
                chosen = None
                for idx in np.atleast_1d(order):
                    idx = int(idx)
                    if idx in free:
                        chosen = idx
                        break
                if chosen is None:
                    chosen = free.pop()
                else:
                    free.remove(chosen)
                pairs.append((odd[i], odd[chosen]))
        for a, b in pairs:
            duplicated += _duplicate_path(graph, a, b)
    # Final safety net for any vertex the matching missed.
    odd = [n for n in graph.nodes if graph.degree(n) % 2 == 1]
    for i in range(0, len(odd) - 1, 2):
        duplicated += _duplicate_path(graph, odd[i], odd[i + 1])
    return {"odd_vertices": len([n for n in graph.nodes if graph.degree(n) % 2]),
            "duplicated_edges": duplicated}


def trail_sequences(graph: nx.MultiGraph) -> list[np.ndarray]:
    """Split a component into open trails, using every edge exactly once.

    ``eulerize`` + ``ordered_euler_trail`` draws a component in one pass, which
    means it first solves a matching over all odd vertices with a full
    Dijkstra sweep.  A photo-derived drawing has hundreds of small, branchy
    components, so that is both unnecessary and far too slow.  Walking trails
    instead gives one clean stroke per branch and costs O(E log E).
    """
    adjacency: dict = {}
    ends: dict = {}
    datas: dict = {}
    for edge_id, (u, v, _key, data) in enumerate(graph.edges(keys=True, data=True)):
        ends[edge_id] = (u, v)
        datas[edge_id] = data
        adjacency.setdefault(u, []).append(edge_id)
        adjacency.setdefault(v, []).append(edge_id)
    alive = set(ends)

    def remaining_degree(node: int) -> int:
        return sum(1 for e in adjacency.get(node, ()) if e in alive)

    nodes = sorted(adjacency)
    trails: list[np.ndarray] = []
    while alive:
        start = next((n for n in nodes if remaining_degree(n) % 2 == 1), None)
        if start is None:
            start = next(n for n in nodes if remaining_degree(n) > 0)
        pieces: list[np.ndarray] = []
        last: np.ndarray | None = None
        heading: np.ndarray | None = None
        node = start
        while True:
            candidates = [e for e in adjacency.get(node, ()) if e in alive]
            if not candidates:
                break
            best = None
            best_score = None
            for edge_id in candidates:
                pts = np.asarray(datas[edge_id]["points"], dtype=np.float64)
                if len(pts) < 2:
                    alive.discard(edge_id)
                    continue
                if last is not None and np.hypot(*(pts[-1] - last)) < np.hypot(*(pts[0] - last)):
                    pts = pts[::-1]
                if heading is None:
                    score = -float(datas[edge_id].get("length", 0.0))
                else:
                    # Continue straight on: a stroke should follow its own
                    # direction through a junction, not zig-zag onto a spur.
                    direction = pts[-1] - pts[0]
                    norm = float(np.hypot(*direction))
                    score = (float(np.dot(heading, direction)) / norm
                             if norm > 1e-6 else -2.0)
                if best_score is None or score > best_score:
                    best_score = score
                    best = (edge_id, pts)
            if best is None:
                break
            edge_id, pts = best
            alive.discard(edge_id)
            u, v = ends[edge_id]
            node = v if u == node else u
            if pieces:
                pts = pts[1:]
            if len(pts) == 0:
                continue
            if len(pts) > 1:
                segment = pts[-1] - pts[0]
                norm = float(np.hypot(*segment))
                if norm > 1e-6:
                    heading = segment / norm
            pieces.append(pts)
            last = pts[-1]
        if pieces:
            trail = np.vstack(pieces)
            if len(trail) >= 2:
                trails.append(trail)
    return trails


def ordered_euler_trail(graph: nx.MultiGraph) -> tuple[np.ndarray, dict]:
    """Walk every edge exactly once and assemble the ordered point sequence."""
    if graph.number_of_edges() == 0:
        return np.zeros((0, 2)), {"components": 0, "retrace_length": 0.0,
                                 "kinds": np.zeros(0, np.uint8)}
    odd = [n for n in graph.nodes if graph.degree(n) % 2 == 1]
    start = min(graph.nodes, key=lambda n: (n[0], n[1]))
    if odd:
        # Should not occur after eulerize, but never emit a broken path: start
        # at an odd vertex and duplicate a short route to close the parity.
        start = min(odd, key=lambda n: (n[0], n[1]))
    circuit = list(nx.eulerian_circuit(graph, source=start, keys=True))
    if not circuit:
        return np.zeros((0, 2)), {"components": 0, "retrace_length": 0.0,
                                 "kinds": np.zeros(0, np.uint8)}

    # Line hierarchy is a property of the drawing, not an afterthought at
    # export time.  Strong/protected contours are MAIN (2), ordinary edges are
    # SECONDARY (1), and artificial bridges/retraces are CONNECTORS (0).
    values = [float(d.get("imp", 0.0)) for _u, _v, _k, d in
              graph.edges(keys=True, data=True)
              if not d.get("connector") and not d.get("duplicate")]
    main_threshold = float(np.percentile(values, 52)) if values else 0.0

    out: list[np.ndarray] = []
    kind_out: list[np.ndarray] = []
    retrace = 0.0
    used_connector = 0.0
    last = None
    for item in circuit:
        if len(item) == 3:
            u, v, key = item
        else:  # pragma: no cover - networkx API guard
            u, v = item
            key = min(graph[u][v], key=lambda k: graph[u][v][k]["length"])
        data = graph[u][v][key]
        pts = np.asarray(data["points"], dtype=np.float64)
        if len(pts) < 2:
            continue
        if data.get("connector"):
            kind = 0
        elif data.get("protected") or float(data.get("imp", 0.0)) >= main_threshold:
            kind = 2
        else:
            kind = 1
        kinds = np.full(len(pts), kind, dtype=np.uint8)
        if last is not None:
            d0 = np.hypot(*(pts[0] - last))
            d1 = np.hypot(*(pts[-1] - last))
            if d1 < d0:
                pts = pts[::-1]
                kinds = kinds[::-1]
        if out:
            pts = pts[1:]
            kinds = kinds[1:]
        out.append(pts)
        kind_out.append(kinds)
        last = pts[-1]
        if data.get("duplicate"):
            retrace += float(data["length"])
        if data.get("connector"):
            used_connector += float(data["length"])
    points = np.vstack(out) if out else np.zeros((0, 2))
    kinds = np.concatenate(kind_out) if kind_out else np.zeros(0, np.uint8)
    return points, {"retrace_length": retrace, "connector_length": used_connector,
                    "closure_gap": float(np.hypot(*(points[-1] - points[0]))) if len(points) else 0.0,
                    "kinds": kinds}
