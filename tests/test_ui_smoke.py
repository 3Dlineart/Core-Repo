from __future__ import annotations

import time

import cv2
import pytest

from core.settings import BUILTIN_PRESETS, Preset


def _wait_for(qapp, predicate, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.03)
    qapp.processEvents()
    return predicate()


def test_window_end_to_end(qapp, samples, tmp_path):
    from ui import theme
    from ui.main_window import MainWindow
    from ui.dialogs import ExportDialog

    qapp.setStyleSheet(theme.STYLESHEET)
    image_path = tmp_path / "ui_portrait.png"
    cv2.imwrite(str(image_path), samples["portrait"])

    window = MainWindow()
    window.resize(1280, 820)
    window.show()
    window.params.preview_quality = 40
    # This test exercises the classic continuous-line engine explicitly; the
    # app's default engine is the photo-derived hybrid renderer.
    window.params.render_mode = "classic"
    window.import_image(str(image_path))

    assert _wait_for(qapp, lambda: window.model_result is not None)
    assert window.line_path is not None
    assert window.line_path.stats.continuous
    assert window.model_result.validation.ok
    assert window.canvas.has_image()
    assert window.viewer.has_mesh()
    assert "CONTINUOUS" in window.path_badge.text()
    assert "WATERTIGHT" in window.mesh_badge.text()
    assert abs(window.model_result.width_mm - window.model.width_mm) < 0.02
    assert len(window.face_mode_control.buttons) == 2
    assert window.secondary_thickness_slider.value() == pytest.approx(
        window.model.secondary_thickness_mm)
    assert window.connecting_thickness_slider.value() == pytest.approx(
        window.model.connecting_thickness_mm)

    # Face modes can be switched live without re-importing the photograph.
    original_image = window.original
    window._on_face_mode(0)  # Outline (default)
    assert _wait_for(qapp, lambda: (window.line_path is not None
                                    and window.line_path.stats.face_mode == "outline"), 30)
    assert window.original is original_image
    window._on_face_mode(1)  # Detailed (experimental)
    # The synthetic sample contains no detectable face, so the rendered result
    # remains outline; the user's explicit mode is retained for the next
    # photograph.  Face-mode behaviour on real faces is covered separately.
    assert window.params.face_mode == "detailed"

    # 2D modes
    window.preview_mode.set_index(0)
    window._on_preview_mode(0)
    assert window.canvas.mode() == "original"
    window.preview_mode.set_index(2)
    window._on_preview_mode(2)
    assert window.canvas.mode() == "compare"
    assert not window.canvas.grab().isNull()

    # 3D viewport paints the actual mesh
    window.view_mode.set_index(1)
    window._on_view_mode(1)
    assert window.stack.currentIndex() == 1
    window.viewer.set_wireframe(True)
    assert not window.viewer.grab().isNull()
    window.viewer.set_wireframe(False)
    window.solid_toggle.setChecked(False)
    assert not window.viewer._solid
    window.solid_toggle.setChecked(True)

    # Background removal runs off the GUI thread and regenerates the model.
    previous_model = window.model_result
    window._on_background_toggle(True)
    assert _wait_for(qapp, lambda: window._bg_pending, 5.0)
    assert _wait_for(qapp, lambda: (not window._bg_pending
                                    and window.model_result is not previous_model), 25.0)
    assert window.model_result.validation.ok
    window._on_background_toggle(False)
    assert _wait_for(qapp, lambda: not window._bg_pending, 10.0)

    # Live dimension change triggers a background mesh rebuild.
    window._on_width_changed(120.0)
    window.width_slider.set_value(120.0)
    assert _wait_for(qapp, lambda: window.model_result is not None
                     and abs(window.model_result.width_mm - 120.0) < 0.05, 25)

    # Undo restores the previous settings snapshot.
    before = window.params.copy()
    window.apply_preset(BUILTIN_PRESETS[0])
    assert window.params != before or window.adjust != window._history[0]["adjust"]
    window.undo()
    qapp.processEvents()
    assert window.params == before

    # Custom presets saved by the user appear in the preset picker and apply.
    custom = Preset("UI Custom", "test preset", window.params.copy(),
                    window.adjust.copy())
    custom.params.detail = 33
    window.preset_manager.save_user(custom)
    window._refresh_preset_combo()
    index = window.preset_combo.findData("UI Custom")
    assert index >= 0
    window.preset_combo.setCurrentIndex(index)
    window._apply_combo_preset()
    assert window.params.detail == 33

    # Export dialog validation and file writing (no modal exec).
    dialog = ExportDialog(window.model_result, window.model, str(tmp_path),
                          "UI_Export.stl", window)
    assert dialog.export_button.isEnabled()
    dialog._do_export()
    assert dialog.exported_path is not None
    assert dialog.exported_path.exists()
    assert dialog.exported_path.stat().st_size > 1000

    # Project save from the window.
    window.project_path = str(tmp_path / "ui_project.lforge")
    window.project_name = "UI Project"
    assert window.save_project()
    assert (tmp_path / "ui_project.lforge").exists()
    assert not window.dirty

    window.dirty = False
    window.close()
    qapp.processEvents()


def test_canvas_erase_maps_to_illustration(qapp):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QImage
    from PySide6.QtTest import QTest
    from ui.canvas import PreviewCanvas

    canvas = PreviewCanvas()
    canvas.resize(900, 700)
    canvas.show()
    image = QImage(576, 768, QImage.Format_RGB888)
    image.fill(Qt.white)
    canvas.set_image(image)
    canvas.set_erase_mode(True)
    got = []
    canvas.eraseRequested.connect(lambda points, radius: got.append((points, radius)))
    # The sheet is centred, so the widget centre is the illustration centre.
    QTest.mousePress(canvas, Qt.LeftButton, pos=QPoint(450, 350))
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=QPoint(450, 350))
    qapp.processEvents()
    assert got
    points, radius = got[0]
    assert len(points) == 1
    assert points[0].x() == pytest.approx(288, abs=2)
    assert points[0].y() == pytest.approx(384, abs=2)
    assert radius == 11
    canvas.set_erase_mode(False)
    canvas.close()
    qapp.processEvents()


def test_window_without_image_is_stable(qapp):
    from ui.main_window import MainWindow
    window = MainWindow()
    window.show()
    qapp.processEvents()
    assert window.original is None
    assert window.stack.count() == 2
    window.new_project()
    assert not window.canvas.has_image()
    window.dirty = False
    window.close()
    qapp.processEvents()
