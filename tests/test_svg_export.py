from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from core.settings import ModelSettings
from core.svg_exporter import SVGExportError, export_svg, inspect_svg


def test_svg_is_one_black_rounded_path(generated, tmp_path):
    data = generated["portrait"]
    settings = ModelSettings()
    result = export_svg(data["path"], settings, tmp_path / "portrait.svg")
    assert result.path.exists()
    assert result.path.suffix == ".svg"
    assert result.path_count == 1
    assert result.commands > 100
    assert result.width_mm == pytest.approx(100.0, abs=0.01)
    assert result.stroke_mm == pytest.approx(1.8, abs=0.001)

    info = inspect_svg(result.path)
    assert info["path_count"] == 1
    assert info["width_mm"] == pytest.approx(100.0, abs=0.01)
    assert info["height_mm"] > 20
    root = ET.parse(result.path).getroot()
    path = root.find("{http://www.w3.org/2000/svg}path")
    assert path is not None
    d = path.get("d", "")
    assert d.count("M ") == 1
    assert d.count("L ") > 100
    assert path.get("stroke") == "#000000"
    assert path.get("fill") == "none"
    assert path.get("stroke-linecap") == "round"
    assert path.get("stroke-linejoin") == "round"


def test_svg_rejects_bad_extension_request_and_keeps_size(generated, tmp_path):
    result = export_svg(generated["dog"]["path"], ModelSettings(width_mm=75),
                        tmp_path / "dog_export")
    assert result.path.name == "dog_export.svg"
    assert result.width_mm == pytest.approx(75.0, abs=0.01)


def test_svg_inspection_rejects_missing_file(tmp_path):
    with pytest.raises(SVGExportError):
        inspect_svg(tmp_path / "missing.svg")
