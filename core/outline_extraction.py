"""Outer-contour-only feature selection.

The default LineForge style is not a filtered tracing of every edge in the
photograph.  It is a deliberately small set of semantic boundaries:

* the subject's external silhouette (head, hair, body, clothing, pet);
* long structural edge components: limbs, clothing boundaries, shoes and the
  gaps that keep separate people readable;
* a short, inferred neckline or lapels and -- for a front-opening garment -- a
  centre opening/zip line for one or two people, replacing noisy collar edges.

Everything else is rejected before the graph is built: facial features, hair
texture, wrinkles, folds, shadows, stitching, buttons and fabric patterns never
reach the path optimizer.  One continuous stroke is still assembled afterwards
by the normal graph connector, which is why the connecting lines remain thin.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.scene_analysis import SceneAnalysis


def _face_clear_mask(scene: SceneAnalysis) -> np.ndarray:
    """Full face area that must stay empty in outline mode.

    Unlike the old ``inner_face_mask`` this reaches the real jaw and temple
    contour as well.  The external head/hair boundary comes from the subject
    silhouette, so clearing the whole face does not remove the likeness.
    """
    h, w = scene.height, scene.width
    clear = np.zeros((h, w), np.uint8)
    for face in scene.faces:
        # Keep the clearing ellipse inside the hairline.  A taller ellipse
        # erases the outer hair contour above the forehead and produces the
        # flat-topped "helmet" that outline mode must avoid.
        cv2.ellipse(
            clear,
            (int(face.cx), int(face.y + face.h * 0.52)),
            (max(3, int(face.w * 0.46)), max(4, int(face.h * 0.40))),
            0, 0, 360, 255, -1,
        )
    return clear


def _inferred_clothing(scene: SceneAnalysis) -> np.ndarray:
    """Draw only the structural clothing cues that identify the garment.

    A neckline is always useful.  A front opening is added only when the
    garment analysis actually saw a zip/shirt front.  There are no shoulder,
    sleeve, cuff or hem guesses: the outer silhouette already carries those,
    and invented lines made the drawing busier rather than clearer.
    """
    h, w = scene.height, scene.width
    out = np.zeros((h, w), np.uint8)
    if scene.people_count > 2:
        # In a family group the small face scale makes inferred arcs read as
        # moustaches.  Individual long contours carry the clothing instead.
        return out
    for face in scene.faces:
        cx = face.cx
        label = str(getattr(scene.garment, "label", "")).lower()
        opening = float(getattr(scene.garment, "opening", 0.0))
        zip_front = opening > 0.34 and "zip" in label
        front_open = opening > 0.34 and "front" in label and not zip_front
        # A high zip collar sits close under the chin; a crew neck is wider
        # and lower.  Both are a single clean arc, never a closed collar band.
        neck_y = face.y + face.h * (1.05 if zip_front else 1.08)
        half = max(4, int(face.w * (0.36 if zip_front else 0.38)))
        dip = max(2, int(face.h * (0.10 if zip_front else 0.14)))
        if neck_y - dip >= h:
            continue
        # Lower half of a shallow ellipse: a clean crew/round neckline.  An
        # open shirt uses a V instead, because a closed arc reads as a
        # necklace rather than a collar.
        if not front_open:
            cv2.ellipse(out, (int(cx), int(neck_y)), (half, dip),
                        0, 0, 180, 255, 3, cv2.LINE_AA)
        if zip_front:
            y1 = int(min(h - 2, neck_y + face.h * 2.4))
            if y1 > neck_y + dip + 4:
                cv2.line(out, (int(cx), int(neck_y + dip)), (int(cx), y1),
                         255, 2, cv2.LINE_AA)
        elif front_open:
            # Open shirt: two short lapel lines make the collar structural
            # instead of leaving a necklace-like crew arc.
            v_y = neck_y + face.h * 0.20
            for sign in (-1, 1):
                cv2.line(out, (int(cx + sign * half), int(neck_y)),
                         (int(cx), int(v_y)), 255, 2, cv2.LINE_AA)
            y1 = int(min(h - 2, neck_y + face.h * 2.2))
            if y1 > v_y + 4:
                cv2.line(out, (int(cx), int(v_y)), (int(cx), y1),
                         255, 2, cv2.LINE_AA)
        elif float(getattr(scene.garment, "collar", 0.0)) > 0.82:
            # Two short collar wings, as in the reference polo.  They are
            # structural rather than a decorative closed collar band.
            for sign in (-1, 1):
                cv2.line(
                    out,
                    (int(cx + sign * half), int(neck_y)),
                    (int(cx + sign * half * 1.55), int(neck_y + face.h * 0.10)),
                    255, 2, cv2.LINE_AA,
                )
    return out


def _head_outlines(scene: SceneAnalysis) -> np.ndarray:
    """Extract one real hair/head arc per detected face.

    The global foreground silhouette merges overlapping heads.  Clipping that
    silhouette to a compact head ellipse gives each person's actual outer hair
    shape again.  The lower part of the ellipse is removed by the face clear
    mask, so no invented oval chin is left behind.
    """
    h, w = scene.height, scene.width
    out = np.zeros((h, w), np.uint8)
    if scene.foreground_mask is None or not scene.foreground_mask.any():
        return out
    fg = (scene.foreground_mask.astype(np.uint8) * 255)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    for face in scene.faces:
        head = np.zeros((h, w), np.uint8)
        cv2.ellipse(
            head,
            (int(face.cx), int(face.y + face.h * 0.40)),
            (max(6, int(face.w * 0.82)), max(7, int(face.h * 0.95))),
            0, 0, 360, 255, -1,
        )
        region = cv2.bitwise_and(fg, head)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(region, 8)
        if count <= 1:
            continue
        best = max(range(1, count), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
        if stats[best, cv2.CC_STAT_AREA] < 20:
            continue
        contour, _ = cv2.findContours((labels == best).astype(np.uint8),
                                      cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contour, -1, 255, 2, cv2.LINE_AA)
    return out


def _face_jaw_outline(scene: SceneAnalysis) -> np.ndarray:
    """One clean jaw/chin/neck contour per face.

    The house reference does not draw eyes or a mouth, but it does keep the
    lower face.  Clearing the whole face box otherwise leaves a floating hair
    mass with no chin.  This arc is derived from the detected face box, is
    empty inside, and stops at the cheekbones so it never becomes a cartoon
    oval drawn over the hair.
    """
    h, w = scene.height, scene.width
    out = np.zeros((h, w), np.uint8)
    for face in scene.faces:
        if face.w < 14 or face.h < 16:
            continue
        cx = float(face.cx)
        half = face.w * 0.36
        cheek_y = face.y + face.h * 0.60
        chin_y = min(h - 1.0, face.y + face.h * 0.98)
        left = np.array([cx - half, cheek_y], np.float32)
        right = np.array([cx + half, cheek_y], np.float32)
        chin = np.array([cx, chin_y], np.float32)
        # Horizontal tangents at the chin keep the two halves from meeting in
        # a pointed beard; the cheeks remain the widest part of the jaw.
        c1 = np.array([cx - face.w * 0.24, chin_y - face.h * 0.015], np.float32)
        c2 = np.array([cx + face.w * 0.24, chin_y - face.h * 0.015], np.float32)
        pts = []
        for t in np.linspace(0.0, 1.0, 18):
            u = 1.0 - t
            pts.append((u * u * left + 2 * u * t * c1 + t * t * chin).tolist())
        for t in np.linspace(0.0, 1.0, 18)[1:]:
            u = 1.0 - t
            pts.append((u * u * chin + 2 * u * t * c2 + t * t * right).tolist())
        cv2.polylines(out, [np.round(np.array(pts)).astype(np.int32)], False,
                      255, 2, cv2.LINE_AA)
        # Short neck sides: they separate the empty face from the shoulder and
        # make the head sit on the body instead of floating above it.
        neck_y = min(h - 1.0, face.y + face.h * 1.17)
        if neck_y > chin_y + face.h * 0.08:
            for side in (-1, 1):
                cv2.line(out,
                         (int(round(cx + side * half)), int(round(cheek_y))),
                         (int(round(cx + side * half * 0.82)), int(round(neck_y))),
                         255, 2, cv2.LINE_AA)
    return out


def outline_only_edges(edges: np.ndarray, scene: SceneAnalysis) -> np.ndarray:
    """Select structured contours instead of tracing photographic texture.

    The scene-guided Canny result is already mostly semantic: it holds hair
    masses, clothing boundaries, limbs, shoes and the gaps between people.  We
    keep those long components and reject small texture, facial detail and
    background objects.  The subject silhouette is added last to guarantee the
    drawing closes.
    """
    if not scene.faces:
        return edges
    h, w = edges.shape[:2]
    clear = _face_clear_mask(scene)
    face_bottom = max(f.y + f.h for f in scene.faces)
    face_left = min(f.cx - f.w * 1.8 for f in scene.faces)
    face_right = max(f.cx + f.w * 1.8 for f in scene.faces)

    mask = np.zeros((h, w), np.uint8)
    hairline = np.zeros((h, w), np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(edges, 8)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        group = scene.people_count >= 3
        if area < max(60, int(h * w * (0.00035 if group else 0.00065))):
            continue
        if max(bw, bh) < max(24, int(min(h, w) * (0.045 if group else 0.070))):
            continue
        if bw > bh * 2.2 and area < h * w * 0.010:
            # A wide, shallow isolated stroke is a fence wire, hem shadow or
            # floor mark.  It is not part of a person's pose.
            continue
        # Facial detail and the hairline live wholly inside the face box.
        # Drop them; the hair/head boundary is part of the large outer arc.
        inside = next((f for f in scene.faces
                       if x >= f.x and x + bw <= f.x + f.w
                       and y >= f.y and y + bh <= f.y + f.h), None)
        if inside is not None:
            # Preserve one wide, shallow component in the upper face: that is
            # the real hairline/fringe.  It is re-applied after the face is
            # cleared.  Eyes, brows and lips are much smaller or deeper.
            if (scene.people_count <= 2 and bw >= inside.w * 0.62
                    and bh <= inside.h * 0.10
                    and y >= inside.y + inside.h * 0.08
                    and y + bh <= inside.y + inside.h * 0.38):
                hairline[labels == label] = 255
            continue
        ys, xs = np.nonzero(labels == label)
        cx = float(xs.mean())
        low_body = y > face_bottom
        if low_body and bw > bh * 1.8:
            # A wide, low component is the rug, grass or a shadow, not a leg or
            # a shoe.  Removing it keeps the reference's empty ground.
            continue
        support_mask = (scene.foreground_mask if scene.foreground_mask is not None
                        else scene.subject_mask)
        support = (float(support_mask[ys, xs].mean())
                   if support_mask is not None else 1.0)
        # Reject a background post or tree.  A low component (a leg, shoe or
        # seated body) is allowed even when GrabCut's upper-body mask misses it,
        # but only directly below the group.
        support_min = 0.30
        if support < support_min:
            continue
        if cx < face_left - w * 0.08 or cx > face_right + w * 0.08:
            continue
        mask[labels == label] = 255

    if scene.people_count <= 2 and scene.silhouette_mask is not None:
        # For a group, the GrabCut silhouette merges overlapping people into
        # one giant envelope.  The individual Canny body contours are better
        # likeness evidence; the silhouette is only a closure aid for a single
        # subject or a couple.
        mask |= (scene.silhouette_mask.astype(np.uint8) * 255)
    if scene.people_count >= 2:
        # Recover one real head/hair arc per face when the group silhouette
        # merges touching people into a single mass.
        mask |= _head_outlines(scene)
    # Small faces make inferred collars unreliable, but for one or two people
    # a single clean neckline is more convincing than Canny's broken collar
    # fragments.  Remove that band and draw the semantic neckline instead.
    if scene.people_count <= 2:
        for face in scene.faces:
            x0 = int(max(0, face.cx - face.w * 0.55))
            x1 = int(min(w, face.cx + face.w * 0.55))
            y0 = int(max(0, face.y + face.h * 0.98))
            y1 = int(min(h, face.y + face.h * 1.55))
            mask[y0:y1, x0:x1] = 0
        mask |= _inferred_clothing(scene)
    close = 5 if scene.people_count >= 3 else 3
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            np.ones((close, close), np.uint8))
    mask[clear > 0] = 0
    mask |= hairline
    # The jaw is deliberately added after the face clear: the interior stays
    # empty, while the chin/neck contour survives.
    mask |= _face_jaw_outline(scene)
    # Keep the real fringe/hairline edge in the narrow band above the cleared
    # features.  It is sourced from the photograph, not invented, and gives the
    # blank head the reference drawing's recognisable hair shape.
    if scene.people_count <= 2:
        for face in scene.faces:
            x0 = int(max(0, face.cx - face.w * 0.55))
            x1 = int(min(w, face.cx + face.w * 0.55))
            y0 = int(max(0, face.y + face.h * 0.05))
            y1 = int(min(h, face.y + face.h * 0.17))
            if y1 > y0:
                mask[y0:y1, x0:x1] |= edges[y0:y1, x0:x1]
    if scene.foreground_mask is not None and scene.foreground_mask.any():
        # Reject objects that are connected to a person's edge component but
        # are actually behind them (fence wire, doorway, branch).  The gate is
        # deliberately looser than the GrabCut silhouette so fringe, ears and
        # shoe edges are not shaved off.
        gate = cv2.dilate(scene.foreground_mask.astype(np.uint8) * 255,
                          np.ones((17, 17), np.uint8))
        mask = cv2.bitwise_and(mask, gate)
    return mask
