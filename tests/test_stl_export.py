from __future__ import annotations

import struct

import numpy as np
import pytest
import trimesh

from core.stl_exporter import STLExportError, export_stl, inspect_stl


@pytest.mark.parametrize("subject", ["portrait", "dog", "cat", "house", "object",
                                     "high_contrast", "low_contrast"])
def test_export_and_read_back(generated, tmp_path, subject):
    model = generated[subject]["model"]
    target = tmp_path / f"{subject}.stl"
    result = export_stl(model.mesh, target)

    assert target.exists()
    assert result.triangle_count == len(model.mesh.faces)
    assert target.stat().st_size == 84 + 50 * result.triangle_count
    with open(target, "rb") as fh:
        raw = fh.read(84)
    assert raw[:5] != b"solid"
    count = struct.unpack("<I", raw[80:84])[0]
    assert count == result.triangle_count

    info = inspect_stl(target)
    assert info["validation"].ok, info["validation"].issues
    assert info["validation"].component_count == 1
    assert info["triangle_count"] == len(model.mesh.faces)
    for actual, expected in zip(info["dimensions"], result.dimensions):
        assert actual == pytest.approx(expected, abs=0.01)
    assert result.dimensions[0] == pytest.approx(100.0, abs=0.02)
    assert result.dimensions[2] == pytest.approx(3.0, abs=0.02)


def test_invalid_mesh_is_blocked(tmp_path, samples):
    from core.geometry_generator import build_model
    from core.settings import ModelSettings
    from core.continuous_path import generate_continuous_path
    from core.settings import LineParams
    # Deliberately build a two-body mesh (two separate cubes).
    a = trimesh.creation.box((10, 10, 10))
    b = trimesh.creation.box((10, 10, 10))
    b.apply_translation((30, 0, 0))
    two = trimesh.util.concatenate([a, b])
    with pytest.raises(STLExportError):
        export_stl(two, tmp_path / "two.stl")
    assert not (tmp_path / "two.stl").exists()

    # Empty input is also refused.
    with pytest.raises(STLExportError):
        export_stl(trimesh.Trimesh(), tmp_path / "empty.stl")


def test_export_adds_extension(generated, tmp_path):
    model = generated["house"]["model"]
    path = export_stl(model.mesh, tmp_path / "house_export").path
    assert path.suffix == ".stl"
    assert path.exists()


def test_exported_stl_reopens_with_fresh_trimesh(generated, tmp_path):
    model = generated["portrait"]["model"]
    path = export_stl(model.mesh, tmp_path / "portrait.stl").path
    mesh = trimesh.load_mesh(str(path), file_type="stl", process=True)
    assert mesh.is_watertight
    assert len(mesh.faces) == len(model.mesh.faces)
    assert mesh.volume > 100
