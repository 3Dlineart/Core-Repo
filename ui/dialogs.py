"""Modal workflows: crop, export review and custom preset saving."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.geometry_generator import ModelResult
from core.settings import ModelSettings
from core.stl_exporter import STLExportError, export_stl
from . import theme
from .widgets import Divider, StatusBadge, make_button


class CropCanvas(QWidget):
    selectionChanged = Signal(object)

    def __init__(self, image: QImage, parent=None) -> None:
        super().__init__(parent)
        self._image = image
        self._selection = QRectF(0.0, 0.0, 1.0, 1.0)
        self._origin = None
        self._current = None
        self.setMinimumSize(640, 420)
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)

    def selection(self) -> QRectF:
        return QRectF(self._selection)

    def reset(self) -> None:
        self._selection = QRectF(0.0, 0.0, 1.0, 1.0)
        self._origin = self._current = None
        self.update()
        self.selectionChanged.emit(self._selection)

    def _image_rect(self) -> QRectF:
        iw, ih = self._image.width(), self._image.height()
        avail_w = max(80, self.width() - 44)
        avail_h = max(80, self.height() - 44)
        s = min(avail_w / iw, avail_h / ih)
        return QRectF((self.width() - iw * s) / 2, (self.height() - ih * s) / 2,
                      iw * s, ih * s)

    def _to_norm(self, pos) -> tuple[float, float]:
        rect = self._image_rect()
        x = (pos.x() - rect.left()) / max(1.0, rect.width())
        y = (pos.y() - rect.top()) / max(1.0, rect.height())
        return max(0.0, min(1.0, x)), max(0.0, min(1.0, y))

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor("#080B10"))
        rect = self._image_rect()
        p.drawImage(rect, self._image)

        sel = QRectF(rect.left() + self._selection.x() * rect.width(),
                     rect.top() + self._selection.y() * rect.height(),
                     self._selection.width() * rect.width(),
                     self._selection.height() * rect.height())
        shade = QColor(5, 8, 12, 170)
        p.setPen(Qt.NoPen)
        p.setBrush(shade)
        p.drawRect(QRectF(rect.left(), rect.top(), rect.width(), sel.top() - rect.top()))
        p.drawRect(QRectF(rect.left(), sel.bottom(), rect.width(), rect.bottom() - sel.bottom()))
        p.drawRect(QRectF(rect.left(), sel.top(), sel.left() - rect.left(), sel.height()))
        p.drawRect(QRectF(sel.right(), sel.top(), rect.right() - sel.right(), sel.height()))

        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(theme.ACCENT), 1.4))
        p.drawRect(sel)
        p.setPen(QPen(QColor(255, 255, 255, 55), 1, Qt.DashLine))
        for i in (1, 2):
            x = sel.left() + sel.width() * i / 3
            y = sel.top() + sel.height() * i / 3
            p.drawLine(int(x), int(sel.top()), int(x), int(sel.bottom()))
            p.drawLine(int(sel.left()), int(y), int(sel.right()), int(y))

        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.ACCENT))
        handle = 7
        for hx, hy in ((sel.left(), sel.top()), (sel.right(), sel.top()),
                       (sel.left(), sel.bottom()), (sel.right(), sel.bottom())):
            p.drawRect(QRectF(hx - handle / 2, hy - handle / 2, handle, handle))

        p.setPen(QColor(theme.MUTED))
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(QRectF(16, self.height() - 26, self.width() - 32, 18),
                   Qt.AlignLeft,
                   f"Selection {self._selection.width()*100:.0f}% × "
                   f"{self._selection.height()*100:.0f}% of the image")
        p.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.LeftButton:
            return
        self._origin = self._to_norm(event.position())
        self._current = self._origin
        self._selection = QRectF(self._origin[0], self._origin[1], 0, 0)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._origin is None:
            return
        self._current = self._to_norm(event.position())
        x0, y0 = self._origin
        x1, y1 = self._current
        self._selection = QRectF(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
        self.update()
        self.selectionChanged.emit(self._selection)

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        if self._selection.width() < 0.02 or self._selection.height() < 0.02:
            self._selection = QRectF(0, 0, 1, 1)
        self._origin = self._current = None
        self.update()
        self.selectionChanged.emit(self._selection)


class CropDialog(QDialog):
    def __init__(self, image: QImage, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Crop image")
        self.setModal(True)
        self.resize(820, 600)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)

        title = QLabel("Crop photograph")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)
        hint = QLabel("Drag a rectangle. The original file is never modified.")
        hint.setObjectName("hint")
        layout.addWidget(hint)

        self.canvas = CropCanvas(image)
        layout.addWidget(self.canvas, 1)
        self.apply_button = make_button("Apply crop", "accent")
        self.apply_button.clicked.connect(self.accept)

        buttons = QHBoxLayout()
        reset = make_button("Reset")
        reset.clicked.connect(self.canvas.reset)
        cancel = make_button("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(reset)
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(self.apply_button)
        layout.addLayout(buttons)

    def crop_rect(self) -> QRectF:
        return self.canvas.selection()


class ExportDialog(QDialog):
    def __init__(self, model: ModelResult, settings: ModelSettings,
                 default_dir: str, default_name: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export STL")
        self.setModal(True)
        self.setMinimumWidth(620)
        self._model = model
        self._settings = settings
        self._folder = default_dir
        self.exported_path: Path | None = None
        self._build(default_name)
        self._refresh_validation()

    def _build(self, default_name: str) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)

        title = QLabel("Export printable STL")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)
        subtitle = QLabel("Binary STL · millimetres · verified mesh")
        subtitle.setObjectName("hint")
        layout.addWidget(subtitle)

        grid_card = QFrame()
        grid_card.setObjectName("card")
        grid = QGridLayout(grid_card)
        grid.setContentsMargins(16, 14, 16, 14)
        grid.setHorizontalSpacing(22)
        grid.setVerticalSpacing(9)
        dims = (self._model.width_mm, self._model.height_mm,
                self._model.depth_mm, self._model.thickness_mm)
        entries = [
            ("Width", f"{dims[0]:.1f} mm"),
            ("Height", f"{dims[1]:.1f} mm"),
            ("Max depth", f"{dims[2]:.1f} mm"),
            ("Line hierarchy", " / ".join(f"{v:.2f}" for v in
                                           self._model.line_widths_mm) + " mm"),
            ("Components", f"{self._model.validation.component_count}"),
            ("Triangles", f"{self._model.triangle_count:,}"),
            ("Volume", f"{self._model.validation.volume_mm3:,.0f} mm³"),
        ]
        for i, (label, value) in enumerate(entries):
            row, col = divmod(i, 4)
            key = QLabel(label.upper())
            key.setObjectName("panelTitle")
            val = QLabel(value)
            val.setObjectName("strong")
            grid.addWidget(key, row * 2, col)
            grid.addWidget(val, row * 2 + 1, col)
        layout.addWidget(grid_card)

        self.validation_card = QFrame()
        self.validation_card.setObjectName("card")
        v_layout = QVBoxLayout(self.validation_card)
        v_layout.setContentsMargins(14, 12, 14, 12)
        v_layout.setSpacing(6)
        head = QHBoxLayout()
        caption = QLabel("MESH VALIDATION")
        caption.setObjectName("panelTitle")
        self.validation_badge = StatusBadge("CHECKING", "idle")
        head.addWidget(caption)
        head.addStretch(1)
        head.addWidget(self.validation_badge)
        v_layout.addLayout(head)
        self.validation_text = QLabel()
        self.validation_text.setWordWrap(True)
        self.validation_text.setObjectName("hint")
        v_layout.addWidget(self.validation_text)
        layout.addWidget(self.validation_card)

        dest_label = QLabel("DESTINATION")
        dest_label.setObjectName("panelTitle")
        layout.addWidget(dest_label)
        dest_row = QHBoxLayout()
        self.folder_label = QLabel()
        self.folder_label.setObjectName("filename")
        self.folder_label.setMinimumWidth(280)
        browse = make_button("Change folder…")
        browse.clicked.connect(self._choose_folder)
        dest_row.addWidget(self.folder_label, 1)
        dest_row.addWidget(browse)
        layout.addLayout(dest_row)

        name_row = QHBoxLayout()
        name_label = QLabel("Filename")
        name_label.setObjectName("sectionLabel")
        self.name_edit = QLineEdit(default_name)
        name_row.addWidget(name_label)
        name_row.addWidget(self.name_edit, 1)
        layout.addLayout(name_row)

        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        self.result_label.setObjectName("hint")
        layout.addWidget(self.result_label)

        layout.addStretch(1)
        buttons = QHBoxLayout()
        self.open_button = make_button("Show folder")
        self.open_button.clicked.connect(self._open_folder)
        self.open_button.setVisible(False)
        cancel = make_button("Close")
        cancel.clicked.connect(self.reject if not self.exported_path else self.accept)
        self.export_button = make_button("Export STL", "accent")
        self.export_button.clicked.connect(self._do_export)
        buttons.addWidget(self.open_button)
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(self.export_button)
        layout.addLayout(buttons)
        self._refresh_folder()

    def _refresh_validation(self) -> None:
        v = self._model.validation
        if v.ok:
            self.validation_badge.set_state("VALID", "ok")
            self.validation_text.setText(
                "Watertight, single connected component, consistent winding, "
                "no degenerate faces. Ready for printing."
            )
            self.export_button.setEnabled(True)
        else:
            self.validation_badge.set_state("ATTENTION", "error")
            issues = " · ".join(v.issues) if v.issues else "Mesh did not pass validation."
            self.validation_text.setText(
                f"{issues}. Export is disabled; adjust thickness, width or detail."
            )
            self.validation_text.setObjectName("error")
            self.validation_text.style().unpolish(self.validation_text)
            self.validation_text.style().polish(self.validation_text)
            self.export_button.setEnabled(False)

    def _refresh_folder(self) -> None:
        self.folder_label.setText(self._folder)
        self.folder_label.setToolTip(self._folder)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Export folder", self._folder)
        if folder:
            self._folder = folder
            self._refresh_folder()

    def _filename(self) -> str:
        name = self.name_edit.text().strip() or "LineForge_Export.stl"
        if not name.lower().endswith(".stl"):
            name += ".stl"
        return name

    @property
    def folder(self) -> str:
        return self._folder

    @property
    def filename(self) -> str:
        return self._filename()

    def _do_export(self) -> None:
        path = Path(self._folder) / self._filename()
        try:
            result = export_stl(self._model.mesh, path)
        except Exception as exc:  # noqa: BLE001 - report any writer failure inline
            self.result_label.setObjectName("error")
            self.result_label.setText(str(exc))
            self.result_label.style().unpolish(self.result_label)
            self.result_label.style().polish(self.result_label)
            return
        self.exported_path = result.path
        self.result_label.setObjectName("stateOk")
        self.result_label.setText(
            f"Exported {result.triangle_count:,} triangles · {result.bytes_written/1_048_576:.2f} MB\n"
            f"{result.path.name} · {result.dimensions[0]:.1f} × {result.dimensions[1]:.1f} × "
            f"{result.dimensions[2]:.1f} mm"
        )
        self.result_label.style().unpolish(self.result_label)
        self.result_label.style().polish(self.result_label)
        self.export_button.setText("Exported ✓")
        self.export_button.setEnabled(False)
        self.open_button.setVisible(True)

    def _open_folder(self) -> None:
        folder = Path(self._folder)
        if folder.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


class SavePresetDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save preset")
        self.setModal(True)
        self.setMinimumWidth(400)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        title = QLabel("Save current settings")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)
        hint = QLabel("Presets store generation and image adjustment values.")
        hint.setObjectName("hint")
        layout.addWidget(hint)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Preset name")
        layout.addWidget(self.name_edit)
        self.description_edit = QLineEdit()
        self.description_edit.setPlaceholderText("Optional description")
        layout.addWidget(self.description_edit)
        buttons = QHBoxLayout()
        cancel = make_button("Cancel")
        cancel.clicked.connect(self.reject)
        save = make_button("Save preset", "accent")
        save.clicked.connect(self._accept)
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        layout.addLayout(buttons)
        self.name_edit.returnPressed.connect(self._accept)

    def _accept(self) -> None:
        if self.name_edit.text().strip():
            self.accept()

    def values(self) -> tuple[str, str]:
        return self.name_edit.text().strip(), self.description_edit.text().strip()


REPOSITORY_URL = "https://github.com/3Dlineart/Core-Repo"


class AboutDialog(QDialog):
    """Compact about window with version, links and licence information."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        from core import __version__
        from core.assets import resource_path

        self.setWindowTitle("About LineForge")
        self.setModal(True)
        self.setFixedWidth(460)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(14)
        logo = QLabel()
        icon_path = resource_path("assets", "icon.png")
        if icon_path.exists():
            pixmap = QPixmap(str(icon_path))
            if not pixmap.isNull():
                logo.setPixmap(pixmap.scaled(64, 64, Qt.KeepAspectRatio,
                                             Qt.SmoothTransformation))
        head.addWidget(logo)
        names = QVBoxLayout()
        names.setSpacing(2)
        title = QLabel("LineForge")
        title.setObjectName("dialogTitle")
        names.addWidget(title)
        version = QLabel(f"Version {__version__}")
        version.setObjectName("hint")
        names.addWidget(version)
        head.addLayout(names)
        head.addStretch(1)
        layout.addLayout(head)

        tagline = QLabel("Turn any photograph into a 3D-printable line sculpture.")
        tagline.setWordWrap(True)
        layout.addWidget(tagline)
        body = QLabel(
            "LineForge converts a photograph into clean line art and a watertight, "
            "printable STL model. Three engines are built in: Hybrid (photo-derived, "
            "default), AI illustration (local FLUX.2 [klein] 4B) and Classic. "
            "Everything runs on this computer \u2014 no account, no API key, no cloud.")
        body.setObjectName("hint")
        body.setWordWrap(True)
        layout.addWidget(body)
        layout.addWidget(Divider())

        links = QHBoxLayout()
        links.setSpacing(6)
        for label, url in (
            ("GitHub", REPOSITORY_URL),
            ("Releases", f"{REPOSITORY_URL}/releases"),
            ("Docs", f"{REPOSITORY_URL}/tree/main/docs"),
            ("Issues", f"{REPOSITORY_URL}/issues"),
        ):
            button = make_button(label)
            button.setToolTip(url)
            button.clicked.connect(
                lambda _checked=False, target=url: QDesktopServices.openUrl(QUrl(target)))
            links.addWidget(button)
        links.addStretch(1)
        layout.addLayout(links)

        licence = QLabel(
            "Apache License 2.0. Third-party models (FLUX.2 [klein], SAM, SegFormer, "
            "YuNet) keep their own licences \u2014 see CREDITS.md in the repository.")
        licence.setObjectName("hint")
        licence.setWordWrap(True)
        layout.addWidget(licence)

        row = QHBoxLayout()
        row.addStretch(1)
        close = make_button("Close", "accent")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)
