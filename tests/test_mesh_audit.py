"""The 3D audit must catch the defects the owner listed, and say so honestly."""

from __future__ import annotations

import numpy as np
import trimesh

from core.mesh_audit import audit_mesh, bridge_mesh, inspect_and_repair


def _stroke(length=60.0, width=0.9, depth=3.0):
    """A printable stroke: a flat bar extruded by ``depth``."""
    box = trimesh.creation.box(extents=(length, width, depth))
    return box


def test_a_good_stroke_passes():
    mesh = _stroke()
    audit = audit_mesh(mesh, target_stroke_mm=0.9)
    assert audit.ok, audit.issues
    assert audit.bodies == 1
    assert audit.watertight


def test_a_floating_island_is_reported_and_joined():
    main = _stroke()
    island = trimesh.creation.box(extents=(2.0, 0.9, 3.0))
    island.apply_translation([40.0, 6.0, 0.0])       # 6 mm away: unreachable
    mesh = trimesh.util.concatenate([main, island])
    audit = audit_mesh(mesh, target_stroke_mm=0.9)
    assert not audit.ok
    assert any(issue.code in {"fragments", "disconnected"} for issue in audit.errors)
    repaired, fresh, approved = inspect_and_repair(mesh, stroke_mm=0.9)
    # An island 6 mm from the artwork cannot be joined honestly.
    assert approved is False and fresh.attempts >= 1

    island = trimesh.creation.box(extents=(2.0, 0.9, 3.0))
    island.apply_translation([30.15, 0.0, 0.0])      # 0.15 mm gap: reachable
    close = trimesh.util.concatenate([_stroke(), island])
    assert not audit_mesh(close, target_stroke_mm=0.9).ok
    repaired, fresh, approved = inspect_and_repair(close, stroke_mm=0.9)
    assert fresh.attempts >= 1 and fresh.repairs
    assert fresh.bodies == 1 and approved


def test_open_geometry_is_not_reported_as_printable():
    mesh = _stroke()
    open_mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces[:-4],
                                process=False)
    audit = audit_mesh(open_mesh, target_stroke_mm=0.9)
    assert not audit.ok
    assert any(issue.code in {"not_watertight", "nonmanifold"} for issue in audit.errors)
    _mesh, fresh, approved = inspect_and_repair(open_mesh, stroke_mm=0.9)
    # A truly open mesh cannot be healed silently; it must stay a failure.
    if not fresh.watertight:
        assert approved is False


def test_thin_strokes_are_flagged():
    mesh = _stroke(width=0.25)
    audit = audit_mesh(mesh, target_stroke_mm=0.9)
    assert any(issue.code == "thin_stroke" for issue in audit.issues)


def test_duplicate_faces_are_detected():
    faces = np.asarray(_stroke().faces)
    doubled = trimesh.Trimesh(vertices=_stroke().vertices.copy(),
                              faces=np.vstack([faces, faces[:6]]),
                              process=False)
    assert audit_mesh(doubled, target_stroke_mm=0.9).duplicate_faces > 0


def test_bridge_mesh_reduces_the_number_of_bodies():
    main = _stroke()
    island = trimesh.creation.box(extents=(2.0, 0.9, 3.0))
    island.apply_translation([31.0, 0.0, 0.0])       # overlaps the main stroke
    mesh = trimesh.util.concatenate([main, island])
    joined = bridge_mesh(mesh)
    assert len(joined.split(only_watertight=False)) < len(mesh.split(only_watertight=False))
