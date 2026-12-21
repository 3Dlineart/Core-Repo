"""The LineForge desktop application window."""

from __future__ import annotations

import time
from dataclasses import asdict

import cv2
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer, QUrl, Qt
from PySide6.QtGui import QCloseEvent, QDragEnterEvent, QDropEvent, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QComboBox,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.local_ai import LocalAIService
from core.appconfig import add_recent_project, load_config, save_config
from core.continuous_path import LinePath, PathStats
from core.geometry_generator import ModelResult
from core.image_processing import (
    ImageLoadError,
    load_image,
    process_image,
    transform_base,
    SUPPORTED_EXTENSIONS,
    to_qimage_rgb,
)
from core.presets import PresetManager
from core.project import ProjectData, ProjectError, load_project, save_project
from core.settings import BUILTIN_PRESETS, ImageAdjust, LineParams, ModelSettings, Preset
from core.svg_exporter import export_svg
from core.workers import (
    ImagePrepWorker,
    HybridLineartWorker,
    LineArtVectorWorker,
    LocalIllustrationWorker,
    PipelineWorker,
)
from . import theme
from .ai_dialogs import AISettingsDialog
from .canvas import PreviewCanvas
from .dialogs import AboutDialog, CropDialog, ExportDialog, SavePresetDialog
from .viewer3d import ModelViewer
from .widgets import (
    BrandHeader,
    Divider,
    Panel,
    SegmentedControl,
    SliderRow,
    StatusBadge,
    ToggleRow,
    elide_label,
    make_button,
    small_label,
)

PARAM_FIELDS = [
    ("detail", "Detail level", "How much of the photograph's structure survives."),
    ("contrast", "Contrast", "Edge threshold and local contrast strength."),
    ("smoothness", "Smoothness", "Rounds corners and calms hand-drawn jitter."),
    ("edge_sensitivity", "Edge sensitivity", "Detects fainter features; higher is busier."),
    ("num_details", "Number of details", "Maximum feature groups kept in the drawing."),
    ("connect_optimization", "Connector optimization", "Routes bridges along existing strokes."),
    ("simplification", "Path simplification", "Removes redundant points; lower keeps detail."),
    ("preview_quality", "Preview quality", "Analysis resolution; higher is slower."),
]


class MainWindow(QMainWindow):
    def __init__(self, ai_service: LocalAIService | None = None) -> None:
        super().__init__()
        self.config = load_config()
        self.ai_service = ai_service or LocalAIService()
        self.preset_manager = PresetManager()
        self.original: np.ndarray | None = None
        self.display_bgr: np.ndarray | None = None
        self.image_path: str = ""
        self.project_path: str = ""
        self.project_name: str = "Untitled"
        self.adjust = ImageAdjust()
        self.params = LineParams()
        self.model = ModelSettings()
        self.line_path: LinePath | None = None
        self.model_result: ModelResult | None = None
        self.illustration: np.ndarray | None = None
        self.ai_meta: dict | None = None
        self._ai_worker: LocalIllustrationWorker | None = None
        self._hybrid_worker: HybridLineartWorker | None = None
        self._vector_worker: LineArtVectorWorker | None = None
        self._ai_blocked = False
        self._ai_blocked_message = ""
        self._mode_user_selected = False
        self._seen_3d = False
        self.dirty = False
        self._loading = False
        self._restoring = False
        self._token = 0
        self._workers: list[PipelineWorker] = []
        self._image_workers: list[ImagePrepWorker] = []
        self._image_token = 0
        self._image_worker: ImagePrepWorker | None = None
        self._image_pending = False
        self._bg_pending = False
        self._active_worker: PipelineWorker | None = None
        self._active_mode: str = ""
        self._full_pending = False
        self._mesh_after_current = False
        self._export_folder = self.config.get("last_export_dir") or str(Path.home())
        self._export_name = self.config.get("last_export_name") or "LineForge_Export.stl"
        self._history: list[dict] = []
        self._history_index = -1
        self._compare_pos = 0.5

        self._restore_last_settings()
        self._build_ui()
        self._build_timers()
        self._populate_controls()
        self._reset_history()
        self._restore_window()

        self.setWindowTitle("LineForge — Untitled")
        self.setMinimumSize(1180, 760)
        self.resize(1460, 920)
        self.setAcceptDrops(True)

        for sequence, slot in (
            (QKeySequence.New, self.new_project),
            (QKeySequence.Open, self.open_project),
            (QKeySequence.Save, self.save_project),
            (QKeySequence.Undo, self.undo),
            (QKeySequence.Redo, self.redo),
            (QKeySequence("Ctrl+E"), self.open_export_dialog),
        ):
            shortcut = QShortcut(sequence, self)
            shortcut.activated.connect(slot)

        self._rebuild_recents()
        self._on_preview_mode(self.preview_mode.index())
        self._update_title()
        self.export_button_top.setEnabled(False)
        self.export_panel_button.setEnabled(False)
        self._refresh_history_buttons()
        self._set_badges(idle=True)
        self._status("Ready — import a photograph or drop one onto the workspace.")
        self.progress.setValue(0)

    # ------------------------------------------------------------------ setup
    def _default_render_mode(self) -> str:
        """The local redraw is the default when its model is installed.

        Only the generative line art keeps the sketch lines, the dog's face and
        the garment openings that make the reference sculpture readable.  The
        photo-derived instance engine is the fallback when the model is absent;
        it needs no model but can only give a clean outer silhouette.
        """
        explicit = str(self.config.get("engine_choice_explicit", ""))
        if explicit in self.RENDER_MODES:
            return explicit
        try:
            if self.ai_service is not None and self.ai_service.is_ready():
                return "ai"
        except Exception:  # noqa: BLE001 - a broken model must not block startup
            pass
        return "hybrid"

    def _restore_last_settings(self) -> None:
        try:
            self.adjust = ImageAdjust.from_dict(self.config.get("last_adjust", {}))
            self.params = LineParams.from_dict(self.config.get("last_params", {}))
            self.model = ModelSettings.from_dict(self.config.get("last_model", {}))
        except Exception:  # noqa: BLE001
            self.adjust = ImageAdjust()
            self.params = LineParams()
            self.model = ModelSettings()
        # The engine the owner picked in the selector is always preserved.
        # Without an explicit choice the photo-derived instance engine starts:
        # it needs no model and cannot invent content.
        if not self.config.get("engine_choice_explicit"):
            self.params.render_mode = self._default_render_mode()
        # A new project should show the wire-sculpture foot, not the thin
        # cutout tab values it inherited from older files.
        if not self.config.get("last_model"):
            self.model.mount_width_mm = 60.0
            self.model.mount_depth_mm = 12.0
            self.model.mount_insertion_mm = 8.0

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_topbar())

        content = QHBoxLayout()
        content.setContentsMargins(14, 12, 14, 12)
        content.setSpacing(12)
        content.addWidget(self._build_left_sidebar())
        content.addLayout(self._build_center(), 1)
        content.addWidget(self._build_right_sidebar())
        outer.addLayout(content, 1)
        outer.addWidget(self._build_statusbar())

    def _build_topbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("topbar")
        bar.setFixedHeight(64)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(18, 0, 18, 0)
        layout.setSpacing(4)
        layout.addWidget(BrandHeader())
        layout.addSpacing(22)
        self.project_label = QLabel("Untitled")
        self.project_label.setObjectName("filename")
        layout.addWidget(self.project_label)
        layout.addSpacing(10)
        layout.addStretch(1)

        def top_button(text: str, slot, tooltip: str = "") -> QPushButton:
            button = QPushButton(text)
            button.setObjectName("top")
            button.setCursor(Qt.PointingHandCursor)
            if tooltip:
                button.setToolTip(tooltip)
            button.clicked.connect(slot)
            layout.addWidget(button)
            return button

        top_button("New", self.new_project, "New project (Ctrl+N)")
        top_button("Open", self.open_project, "Open project (Ctrl+O)")
        self.recent_button = QPushButton("Recent")
        self.recent_button.setObjectName("top")
        self.recent_button.setCursor(Qt.PointingHandCursor)
        self._recent_menu = QMenu(self)
        self.recent_button.setMenu(self._recent_menu)
        layout.addWidget(self.recent_button)
        self.save_button = top_button("Save", self.save_project, "Save project (Ctrl+S)")
        layout.addSpacing(8)
        self.undo_button = top_button("Undo", self.undo, "Undo (Ctrl+Z)")
        self.redo_button = top_button("Redo", self.redo, "Redo (Ctrl+Y)")
        for b in (self.undo_button, self.redo_button):
            b.setFixedWidth(52)
        layout.addSpacing(10)
        self.export_button_top = QPushButton("Export STL")
        self.export_button_top.setObjectName("accent")
        self.export_button_top.setCursor(Qt.PointingHandCursor)
        self.export_button_top.setToolTip("Review and export the printable model (Ctrl+E)")
        self.export_button_top.clicked.connect(self.open_export_dialog)
        layout.addWidget(self.export_button_top)
        self.export_svg_button = QPushButton("Export SVG")
        self.export_svg_button.setObjectName("top")
        self.export_svg_button.setCursor(Qt.PointingHandCursor)
        self.export_svg_button.setToolTip("Export the black-on-white continuous SVG")
        self.export_svg_button.clicked.connect(self.export_svg_file)
        layout.addWidget(self.export_svg_button)
        top_button("About", self.open_about, "About LineForge, version and links")
        return bar

    def _scroll_sidebar(self, width: int) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(width)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(11)
        scroll.setWidget(inner)
        scroll._inner_layout = layout  # type: ignore[attr-defined]
        return scroll

    def _build_left_sidebar(self) -> QWidget:
        self.left_scroll = self._scroll_sidebar(318)
        layout: QVBoxLayout = self.left_scroll._inner_layout  # type: ignore[attr-defined]

        # ---- import + image adjustments
        panel = Panel("Image")
        self.import_button = make_button("Import photograph", "accent")
        self.import_button.clicked.connect(self.browse_image)
        panel.add(self.import_button)
        self.image_meta = small_label("No image loaded. Drop a JPG, PNG, WEBP or BMP anywhere.")
        panel.add(self.image_meta)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.rotate_button = make_button("Rotate 90°")
        self.rotate_button.clicked.connect(self.rotate_image)
        self.flip_button = make_button("Flip H")
        self.flip_button.clicked.connect(self.flip_image)
        self.crop_button = make_button("Crop")
        self.crop_button.clicked.connect(self.crop_image)
        for b in (self.rotate_button, self.flip_button, self.crop_button):
            actions.addWidget(b)
        panel.add_layout(actions)
        panel.add(Divider())

        self.brightness_slider = SliderRow("Brightness", -100, 100, self.adjust.brightness,
                                           tooltip="Lifts or lowers the photograph's exposure.")
        self.brightness_slider.valueChanged.connect(
            lambda v: self._set_adjust_field("brightness", int(v)))
        self.contrast_slider = SliderRow("Image contrast", -100, 100, self.adjust.contrast,
                                        tooltip="Tonal contrast before edge analysis.")
        self.contrast_slider.valueChanged.connect(
            lambda v: self._set_adjust_field("contrast", int(v)))
        panel.add(self.brightness_slider)
        panel.add(self.contrast_slider)
        self.grayscale_toggle = ToggleRow("Grayscale analysis", self.adjust.grayscale,
                                          "Line art is always derived from luminance; this "
                                          "controls the photographic preview.")
        self.grayscale_toggle.toggled.connect(self._on_grayscale)
        panel.add(self.grayscale_toggle)
        self.bg_toggle = ToggleRow("Remove background", self.adjust.remove_background,
                                   "GrabCut subject isolation. Best on clean, contrasting backgrounds.")
        self.bg_toggle.toggled.connect(self._on_background_toggle)
        panel.add(self.bg_toggle)
        reset = make_button("Reset image adjustments", "ghost")
        reset.clicked.connect(self.reset_adjustments)
        panel.add(reset)
        layout.addWidget(panel)

        # ---- Local AI illustration
        panel = Panel("Local AI illustration")
        self.ai_badge = StatusBadge("LOCAL AI · —", "idle")
        panel.header.addWidget(self.ai_badge)
        self.render_mode_control = SegmentedControl(
            ["Hybrid (photo)", "AI illustration", "Classic"])
        self.render_mode_control.changed.connect(self._on_render_mode)
        panel.add(self.render_mode_control)
        self.keep_background_toggle = ToggleRow(
            "Keep the background", bool(self.params.keep_background),
            "Hybrid only: trace the whole photograph instead of removing the "
            "background with the local subject segmenter.")
        self.keep_background_toggle.toggled.connect(self._on_keep_background)
        panel.add(self.keep_background_toggle)
        self.line_style_label = small_label("Illustration style", "hint")
        panel.add(self.line_style_label)
        self.line_style_control = SegmentedControl(
            ["Minimal", "Balanced", "Detailed"])
        self.line_style_control.setToolTip(
            "Minimal: silhouette, hair mass and three facial features only. "
            "Balanced: major internal forms and eyebrows. Detailed: more "
            "region boundaries, still an illustration and never a tracing.")
        self.line_style_control.changed.connect(self._on_line_style)
        panel.add(self.line_style_control)
        self.ai_status_label = small_label("Checking the local engine…", "hint")
        self.ai_status_label.setWordWrap(True)
        panel.add(self.ai_status_label)
        self.ai_model_label = small_label("", "hint")
        self.ai_model_label.setWordWrap(True)
        panel.add(self.ai_model_label)
        self.ai_generate_button = make_button("Generate illustration", "accent")
        self.ai_generate_button.setToolTip(
            "Generate the line art for the selected engine. Hybrid traces the "
            "photograph itself; AI redraws it locally with FLUX.2 [klein]. No "
            "API or credits are used.")
        self.ai_generate_button.clicked.connect(self._generate_ai_now)
        panel.add(self.ai_generate_button)
        self.ai_settings_button = make_button("Local AI settings", "ghost")
        self.ai_settings_button.clicked.connect(self._open_ai_settings)
        panel.add(self.ai_settings_button)
        layout.addWidget(panel)

        # ---- generation
        panel = Panel("Line art tuning")
        self.param_sliders: dict[str, SliderRow] = {}
        for key, label, tip in PARAM_FIELDS:
            slider = SliderRow(label, 0, 100, getattr(self.params, key), suffix="%", tooltip=tip)
            slider.valueChanged.connect(lambda v, k=key: self._set_param(k, int(v)))
            panel.add(slider)
            self.param_sliders[key] = slider
        self.detail_slider = self.param_sliders["detail"]
        self.scene_label = small_label(
            "Scene analysis is automatic: people, faces and clothing set the ink budget.",
            "hint")
        self.scene_label.setWordWrap(True)
        panel.add(self.scene_label)
        layout.addWidget(panel)

        # ---- presets
        panel = Panel("Presets")
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        self._preset_buttons = {}
        for i, preset in enumerate(BUILTIN_PRESETS):
            button = QPushButton(preset.name)
            button.setObjectName("chip")
            button.setCursor(Qt.PointingHandCursor)
            button.setToolTip(preset.description)
            button.clicked.connect(lambda _=False, p=preset: self.apply_preset(p))
            grid.addWidget(button, i // 2, i % 2)
            self._preset_buttons[preset.name.lower()] = button
        panel.add_layout(grid)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.preset_combo = QComboBox()
        self.preset_combo.setCursor(Qt.PointingHandCursor)
        self.preset_combo.setToolTip("Built-in and custom presets")
        apply_button = make_button("Apply")
        apply_button.clicked.connect(self._apply_combo_preset)
        row.addWidget(self.preset_combo, 1)
        row.addWidget(apply_button)
        panel.add_layout(row)
        self.save_preset_button = make_button("Save current as preset…")
        self.save_preset_button.clicked.connect(self.save_preset)
        panel.add(self.save_preset_button)
        self._refresh_preset_combo()
        layout.addWidget(panel)
        layout.addStretch(1)
        version = small_label(
            "LineForge 2.0 · Hybrid photo, local AI and classic engines", "hint")
        version.setAlignment(Qt.AlignCenter)
        layout.addWidget(version)
        return self.left_scroll

    def _build_center(self) -> QVBoxLayout:
        column = QVBoxLayout()
        column.setSpacing(10)

        toolbar = QFrame()
        toolbar.setObjectName("toolbar")
        toolbar.setFixedHeight(50)
        layout = QHBoxLayout(toolbar)
        layout.setContentsMargins(9, 6, 9, 6)
        layout.setSpacing(8)
        self.preview_mode = SegmentedControl(["Original", "Line", "Compare"])
        self.preview_mode.set_index({"original": 0, "line": 1, "compare": 2}.get(
            self.config.get("preview_mode", "line"), 1))
        self.preview_mode.changed.connect(self._on_preview_mode)
        layout.addWidget(self.preview_mode)
        self.erase_button = make_button(
            "Erase", "ghost",
            "Drag over a wrong line in the illustration. This edits the saved "
            "drawing locally and rebuilds the 3D model; the AI is not run again.")
        self.erase_button.setCheckable(True)
        self.erase_button.toggled.connect(self._on_erase_toggled)
        layout.addWidget(self.erase_button)
        self.path_summary = QLabel("No line yet")
        self.path_summary.setObjectName("hint")
        layout.addSpacing(6)
        layout.addWidget(self.path_summary)
        layout.addStretch(1)
        self.view_mode = SegmentedControl(["2D", "3D"])
        self.view_mode.changed.connect(self._on_view_mode)
        layout.addWidget(self.view_mode)
        self.fit_button = make_button("Fit", "ghost", "Fit the drawing to the workspace")
        self.fit_button.clicked.connect(self._fit_view)
        layout.addWidget(self.fit_button)
        column.addWidget(toolbar)

        self.stack = QStackedWidget()
        self.canvas = PreviewCanvas()
        self.canvas.imageDropped.connect(self.import_image)
        self.canvas.viewChanged.connect(self._on_zoom)
        self.canvas.eraseRequested.connect(self._on_erase_requested)
        self.canvas.set_mode({0: "original", 1: "line", 2: "compare"}.get(
            self.preview_mode.index(), "line"))
        self.viewer = ModelViewer()
        self.stack.addWidget(self.canvas)
        self.stack.addWidget(self.viewer)
        column.addWidget(self.stack, 1)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(4, 0, 4, 0)
        self.zoom_label = QLabel("100%")
        self.zoom_label.setObjectName("hint")
        self.meta_label = QLabel(            "Vector engine · the preview, SVG and STL share the same geometry")
        self.meta_label.setObjectName("hint")
        meta_row.addWidget(self.zoom_label)
        meta_row.addStretch(1)
        meta_row.addWidget(self.meta_label)
        column.addLayout(meta_row)
        return column

    def _build_right_sidebar(self) -> QWidget:
        self.right_scroll = self._scroll_sidebar(324)
        layout: QVBoxLayout = self.right_scroll._inner_layout  # type: ignore[attr-defined]

        # ---- dimensions
        panel = Panel("Physical scale")
        self.width_slider = SliderRow("Width", 20, 200, self.model.width_mm,
                                      suffix=" mm", step=0.5, decimals=1)
        self.width_slider.valueChanged.connect(self._on_width_changed)
        panel.add(self.width_slider)

        dim_card = QFrame()
        dim_card.setObjectName("card")
        card_layout = QVBoxLayout(dim_card)
        card_layout.setContentsMargins(12, 9, 12, 9)
        card_layout.setSpacing(2)
        cap = QLabel("REAL SIZE")
        cap.setObjectName("panelTitle")
        self.dimension_label = QLabel("100.0 × 137.5 × 3.0 mm")
        self.dimension_label.setObjectName("bigValue")
        self.height_caption = QLabel("Height · estimated from the photograph")
        self.height_caption.setObjectName("hint")
        card_layout.addWidget(cap)
        card_layout.addWidget(self.dimension_label)
        card_layout.addWidget(self.height_caption)
        panel.add(dim_card)

        self.lock_aspect = ToggleRow("Preserve proportions", self.model.preserve_aspect,
                                     "Height follows the artwork's aspect ratio.")
        self.lock_aspect.toggled.connect(self._on_lock_aspect)
        panel.add(self.lock_aspect)
        self.height_slider = SliderRow("Height", 20, 300, self.model.height_mm,
                                       suffix=" mm", step=0.5, decimals=1)
        self.height_slider.valueChanged.connect(self._on_height_changed)
        self.height_slider.setVisible(not self.model.preserve_aspect)
        panel.add(self.height_slider)
        layout.addWidget(panel)

        # ---- line + depth
        panel = Panel("Line & depth")
        self.depth_slider = SliderRow("Model depth", 1.0, 10.0, self.model.depth_mm,
                                      suffix=" mm", step=0.5, decimals=1,
                                      tooltip="Front-to-back thickness of the artwork.")
        self.depth_slider.valueChanged.connect(self._on_model_depth)
        panel.add(self.depth_slider)
        cap = QLabel("SCULPTURE DETAIL")
        cap.setObjectName("sectionLabel")
        panel.add(cap)
        self.wire_detail_control = SegmentedControl(
            ["Minimal", "Balanced", "Detailed"])
        for button, tip in zip(self.wire_detail_control.buttons, (
            "Fewest lines: outer contours only, no facial details, strongest wires.",
            "Default. Key contours and recognisable features, no small clutter.",
            "More internal detail, still one connected and printable body.",
        )):
            button.setToolTip(tip)
        self.wire_detail_control.changed.connect(self._on_wire_detail)
        panel.add(self.wire_detail_control)
        self.wire_detail_hint = small_label(
            "Balanced keeps the head, hair mass, body pose and animal outlines. "
            "Floating eyes, brows and mouths are dropped by design. The 2D and "
            "3D previews show exactly this final geometry.", "hint")
        self.wire_detail_hint.setWordWrap(True)
        panel.add(self.wire_detail_hint)
        layout.addWidget(panel)

        # ---- artistic style
        panel = Panel("Artistic style")
        cap = QLabel("FACE DETAIL MODE")
        cap.setObjectName("sectionLabel")
        panel.add(cap)
        self.face_mode_control = SegmentedControl(["Outline", "Detailed"])
        for button, tip in zip(self.face_mode_control.buttons, (
            "Default. Empty face; only the outer head, hair and clothing contours.",
            "Experimental: adds eyes, brows, nose and mouth under the old rules.",
        )):
            button.setToolTip(tip)
        self.face_mode_control.changed.connect(self._on_face_mode)
        panel.add(self.face_mode_control)
        self.face_mode_hint = small_label(
            "Outline is the default for every portrait and family photograph. "
            "Faces are intentionally empty; Detailed is experimental.", "hint")
        self.face_mode_hint.setWordWrap(True)
        panel.add(self.face_mode_hint)
        panel.add(Divider())

        self.thickness_slider = SliderRow(
            "Main line thickness", 0.4, 5.0, self.model.thickness_mm,
            suffix=" mm", step=0.1, decimals=2,
            tooltip="Physical width of the line in the drawing plane. "
                    "The sculpture keeps at least 1.6 mm.")
        self.thickness_slider.valueChanged.connect(self._on_model_thickness)
        panel.add(self.thickness_slider)
        self.secondary_thickness_slider = SliderRow(
            "Secondary line thickness", 0.4, 3.0, self.model.secondary_thickness_mm,
            suffix=" mm", step=0.05, decimals=2,
            tooltip="Width of quieter interior and artistic detail lines.")
        self.secondary_thickness_slider.valueChanged.connect(self._on_secondary_thickness)
        panel.add(self.secondary_thickness_slider)
        self.connecting_thickness_slider = SliderRow(
            "Connecting line thickness", 0.3, 2.0, self.model.connecting_thickness_mm,
            suffix=" mm", step=0.05, decimals=2,
            tooltip="Bridges between separate features; intentionally the finest strokes.")
        self.connecting_thickness_slider.valueChanged.connect(self._on_connecting_thickness)
        panel.add(self.connecting_thickness_slider)
        self.min_thickness_slider = SliderRow(
            "Minimum printable thickness", 0.3, 1.0, self.model.min_thickness_mm,
            suffix=" mm", step=0.05, decimals=2,
            tooltip="No line class is allowed below this physical width.")
        self.min_thickness_slider.valueChanged.connect(self._on_min_thickness)
        panel.add(self.min_thickness_slider)
        panel.add(small_label("Each class is buffered separately, then unioned into "
                              "one watertight printable body.", "hint"))
        panel.add(Divider())

        self.artistic_simplification_slider = SliderRow(
            "Outline simplification", 0, 100,
            self.params.artistic_simplification, suffix="%",
            tooltip="Higher values smooth the selected outer contours further.")
        self.artistic_simplification_slider.valueChanged.connect(
            lambda v: self._set_style_param("artistic_simplification", int(v)))
        panel.add(self.artistic_simplification_slider)
        layout.addWidget(panel)

        # ---- mounting
        panel = Panel("Base")
        self.mount_width_slider = SliderRow("Base width", 5, 200, self.model.mount_width_mm,
                                            suffix=" mm", step=1, decimals=0,
                                            tooltip="Length of the foot. If a line would "
                                                    "float, the app widens the foot to the "
                                                    "full model width.")
        self.mount_width_slider.valueChanged.connect(self._on_mount_width)
        panel.add(self.mount_width_slider)
        self.mount_depth_slider = SliderRow("Base depth", 0.5, 30.0, self.model.mount_depth_mm,
                                            suffix=" mm", step=0.5, decimals=1)
        self.mount_depth_slider.valueChanged.connect(self._on_mount_depth)
        panel.add(self.mount_depth_slider)
        self.insertion_slider = SliderRow("Base height", 0.0, 30.0,
                                          self.model.mount_insertion_mm,
                                          suffix=" mm", step=0.5, decimals=1)
        self.insertion_slider.valueChanged.connect(self._on_insertion)
        panel.add(self.insertion_slider)
        self.tab_toggle = ToggleRow("Standing base", self.model.mount_tab,
                                    "A solid foot under the line sculpture. Off "
                                    "gives a flat cutout without a stand.")
        self.tab_toggle.toggled.connect(self._on_tab_toggle)
        panel.add(self.tab_toggle)
        hint = small_label("The lowest lines end in a rail that sinks into "
                           "this printed foot, so the sculpture stands on its own.")
        panel.add(hint)
        layout.addWidget(panel)

        # ---- 3D
        panel = Panel("3D preview")
        views = QGridLayout()
        views.setSpacing(6)
        for i, (label, slot) in enumerate([
            ("Front", self.viewer.front_view),
            ("Side", self.viewer.side_view),
            ("Perspective", self.viewer.perspective_view),
            ("Reset", self.viewer.reset_camera),
        ]):
            button = make_button(label)
            button.clicked.connect(slot)
            views.addWidget(button, i // 2, i % 2)
        panel.add_layout(views)
        self.wireframe_toggle = ToggleRow("Wireframe overlay", False)
        self.wireframe_toggle.toggled.connect(self.viewer.set_wireframe)
        panel.add(self.wireframe_toggle)
        self.solid_toggle = ToggleRow("Solid preview", True)
        self.solid_toggle.toggled.connect(self.viewer.set_solid)
        panel.add(self.solid_toggle)
        self.dims_toggle = ToggleRow("Show dimensions", self.config.get("show_dimensions", True))
        self.dims_toggle.toggled.connect(self.viewer.set_dimensions_visible)
        panel.add(self.dims_toggle)
        self.viewer.set_dimensions_visible(self.dims_toggle.isChecked())
        panel.add(small_label("The viewport renders the exported triangles, not a mockup."))
        layout.addWidget(panel)

        # ---- export
        panel = Panel("Export")
        folder_row = QHBoxLayout()
        folder_row.setSpacing(6)
        self.export_folder_label = QLabel()
        self.export_folder_label.setObjectName("filename")
        self.export_folder_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        change_folder = make_button("…")
        change_folder.setFixedWidth(30)
        change_folder.setToolTip("Choose export folder")
        change_folder.clicked.connect(self.choose_export_folder)
        folder_row.addWidget(self.export_folder_label, 1)
        folder_row.addWidget(change_folder)
        panel.add_layout(folder_row)
        self.export_name_edit = QLineEdit(self._export_name)
        self.export_name_edit.textChanged.connect(self._on_export_name)
        panel.add(self.export_name_edit)
        self.export_panel_button = make_button("Export STL", "accent")
        self.export_panel_button.clicked.connect(self.open_export_dialog)
        panel.add(self.export_panel_button)
        self.validation_label = small_label("Generate a model to validate the mesh.")
        panel.add(self.validation_label)
        layout.addWidget(panel)
        layout.addStretch(1)
        self._refresh_export_folder()
        return self.right_scroll

    def _build_statusbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("statusbar")
        bar.setFixedHeight(46)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(18, 0, 18, 0)
        layout.setSpacing(12)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedWidth(190)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("value")
        layout.addWidget(self.status_label, 1)
        self.path_badge = StatusBadge("PATH · —", "idle")
        self.mesh_badge = StatusBadge("MESH · —", "idle")
        layout.addWidget(self.path_badge)
        layout.addWidget(self.mesh_badge)
        self.export_status = QLabel("")
        self.export_status.setObjectName("hint")
        layout.addWidget(self.export_status)
        return bar

    def _build_timers(self) -> None:
        self._image_timer = QTimer(self)
        self._image_timer.setSingleShot(True)
        self._image_timer.setInterval(45)
        self._image_timer.timeout.connect(self._apply_adjustments)

        self._gen_timer = QTimer(self)
        self._gen_timer.setSingleShot(True)
        self._gen_timer.setInterval(450)
        self._gen_timer.timeout.connect(self._start_generation)

        self._mesh_timer = QTimer(self)
        self._mesh_timer.setSingleShot(True)
        self._mesh_timer.setInterval(280)
        self._mesh_timer.timeout.connect(self._start_mesh_update)

        self._history_timer = QTimer(self)
        self._history_timer.setSingleShot(True)
        self._history_timer.setInterval(800)
        self._history_timer.timeout.connect(self._commit_history)

        self._progress_reset = QTimer(self)
        self._progress_reset.setSingleShot(True)
        self._progress_reset.setInterval(900)
        self._progress_reset.timeout.connect(lambda: self.progress.setValue(0))

    # ------------------------------------------------------------------ state
    def _populate_controls(self) -> None:
        self._loading = True
        try:
            self.brightness_slider.set_value(self.adjust.brightness)
            self.contrast_slider.set_value(self.adjust.contrast)
            self.grayscale_toggle.setChecked(self.adjust.grayscale)
            self.bg_toggle.setChecked(self.adjust.remove_background)
            self.keep_background_toggle.setChecked(bool(self.params.keep_background))
            self.line_style_control.set_index(
                {"minimal": 0, "balanced": 1, "detailed": 2}.get(
                    self.params.line_style, 1))
            for key, _label, _tip in PARAM_FIELDS:
                self.param_sliders[key].set_value(getattr(self.params, key))
            self.width_slider.set_value(self.model.width_mm)
            self.height_slider.set_value(self.model.height_mm)
            self.lock_aspect.setChecked(self.model.preserve_aspect)
            self.height_slider.setVisible(not self.model.preserve_aspect)
            self.thickness_slider.set_value(self.model.thickness_mm)
            self.secondary_thickness_slider.set_value(self.model.secondary_thickness_mm)
            self.connecting_thickness_slider.set_value(self.model.connecting_thickness_mm)
            self.min_thickness_slider.set_value(self.model.min_thickness_mm)
            self.depth_slider.set_value(self.model.depth_mm)
            self.wire_detail_control.set_index(
                {"minimal": 0, "balanced": 1, "detailed": 2}.get(
                    self.model.detail_mode, 1))
            self.face_mode_control.set_index(
                1 if self.params.face_mode == "detailed" else 0)
            self.render_mode_control.set_index(
                self.RENDER_MODES.index(self.params.render_mode)
                if self.params.render_mode in self.RENDER_MODES else 0)
            self.artistic_simplification_slider.set_value(self.params.artistic_simplification)
            self.mount_width_slider.set_value(self.model.mount_width_mm)
            self.mount_depth_slider.set_value(self.model.mount_depth_mm)
            self.insertion_slider.set_value(self.model.mount_insertion_mm)
            self.tab_toggle.setChecked(self.model.mount_tab)
            self.insertion_slider.setEnabled(self.model.mount_tab)
            self.dims_toggle.setChecked(bool(self.config.get("show_dimensions", True)))
            self.viewer.set_dimensions_visible(self.dims_toggle.isChecked())
            self.export_name_edit.setText(self._export_name)
            self._refresh_dimensions()
            self._refresh_ai_panel()
        finally:
            self._loading = False

    def _restore_window(self) -> None:
        geometry = self.config.get("window_geometry", "")
        if geometry:
            try:
                from PySide6.QtCore import QByteArray
                self.restoreGeometry(QByteArray.fromBase64(geometry.encode("ascii")))
            except Exception:  # noqa: BLE001
                pass

    def _snapshot(self) -> dict:
        return {
            "adjust": self.adjust.copy(),
            "params": self.params.copy(),
            "model": self.model.copy(),
        }

    def _apply_snapshot(self, snapshot: dict) -> None:
        self.adjust = snapshot["adjust"].copy()
        self.params = snapshot["params"].copy()
        self.model = snapshot["model"].copy()

    def _reset_history(self) -> None:
        self._history = [self._snapshot()]
        self._history_index = 0
        self._refresh_history_buttons()

    def _schedule_history(self) -> None:
        if self._loading or self._restoring:
            return
        self._history_timer.start()

    def _commit_history(self) -> None:
        if self._restoring:
            return
        snapshot = self._snapshot()
        current = self._history[self._history_index] if self._history else None
        if current is not None and self._same_state(current, snapshot):
            return
        self._history = self._history[: self._history_index + 1]
        self._history.append(snapshot)
        if len(self._history) > 60:
            self._history.pop(0)
        self._history_index = len(self._history) - 1
        self._refresh_history_buttons()

    @staticmethod
    def _same_state(a: dict, b: dict) -> bool:
        return (a["adjust"] == b["adjust"] and a["params"] == b["params"]
                and a["model"] == b["model"])

    def _refresh_history_buttons(self) -> None:
        self.undo_button.setEnabled(self._history_index > 0)
        self.redo_button.setEnabled(0 <= self._history_index < len(self._history) - 1)

    def undo(self) -> None:
        if self._history_index <= 0:
            return
        self._history_timer.stop()
        self._history_index -= 1
        self._apply_snapshot(self._history[self._history_index])
        self._restore_from_snapshot()

    def redo(self) -> None:
        if self._history_index >= len(self._history) - 1:
            return
        self._history_timer.stop()
        self._history_index += 1
        self._apply_snapshot(self._history[self._history_index])
        self._restore_from_snapshot()

    def _restore_from_snapshot(self) -> None:
        self._restoring = True
        try:
            self._populate_controls()
            self._refresh_image_now()
            self._mark_dirty()
            self._schedule_full_generation()
            self._refresh_history_buttons()
        finally:
            self._restoring = False

    def _mark_dirty(self) -> None:
        self.dirty = True
        self._update_title()

    def _update_title(self) -> None:
        name = self.project_name or "Untitled"
        star = " ·" if self.dirty else ""
        self.setWindowTitle(f"LineForge — {name}{star}")
        self.project_label.setText(f"{name}{star}")
        self.save_button.setEnabled(self.original is not None)

    # ------------------------------------------------------------------ image
    def _allowed_image(self, path: str) -> bool:
        return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS

    def browse_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import photograph", self.config.get("last_image_dir", ""),
            "Images (*.jpg *.jpeg *.png *.webp *.bmp);;All files (*)")
        if path:
            self.import_image(path)

    def import_image(self, path: str) -> None:
        if not self._allowed_image(path):
            QMessageBox.warning(self, "Unsupported image",
                                "Use JPG, JPEG, PNG, WEBP or BMP.")
            return
        try:
            image = load_image(path)
        except ImageLoadError as exc:
            QMessageBox.critical(self, "Could not open image", str(exc))
            return
        if self.original is not None and self.dirty:
            if not self._confirm_discard():
                return
        self.original = image
        self.image_path = path
        self.project_path = ""
        self.project_name = Path(path).stem
        self.adjust = ImageAdjust()
        self.line_path = None
        self.model_result = None
        self.illustration = None
        self.ai_meta = None
        self._ai_blocked = False
        self._ai_blocked_message = ""
        self.canvas.set_path(None)
        self.viewer.clear()
        self._populate_controls()
        self._refresh_image_now()
        self._reset_history()
        self.dirty = False
        self._update_title()
        self._set_badges(idle=True)
        self._status(f"Imported {Path(path).name} · {image.shape[1]} × {image.shape[0]} px")
        self.export_status.setText("")
        save_config({"last_image_dir": str(Path(path).parent)})
        self._schedule_full_generation(immediate=True)
        self._mark_dirty()

    def _refresh_image_now(self) -> None:
        if self.original is None:
            self._image_token += 1
            self._bg_pending = False
            self.display_bgr = None
            self.canvas.set_image(None)
            return
        if self.adjust.remove_background:
            self._start_image_prep()
            return
        self._image_token += 1
        self._bg_pending = False
        try:
            self.display_bgr = process_image(self.original, self.adjust)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Image processing failed", str(exc))
            return
        self._show_display_image()

    def _show_display_image(self) -> None:
        if self.display_bgr is None:
            self.canvas.set_image(None)
            return
        rgb = to_qimage_rgb(self.display_bgr)
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.canvas.set_image(image)
        h, w = self.display_bgr.shape[:2]
        name = Path(self.image_path).name if self.image_path else "Imported image"
        self.image_meta.setText(
            f"{name}\n{w} × {h} px" + ("  ·  background removed" if self.adjust.remove_background else "")
        )
        self.image_meta.setToolTip(self.image_path)

    def _start_image_prep(self) -> None:
        if self.original is None:
            return
        if hasattr(self, "erase_button") and self.erase_button.isChecked():
            self.erase_button.setChecked(False)
        if self._image_worker is not None:
            if self._image_worker.adjust != self.adjust:
                self._image_pending = True
            return
        self._image_token += 1
        token = self._image_token
        worker = ImagePrepWorker(token, self.original, self.adjust, parent=self)
        worker.ready.connect(self._on_image_prep_ready)
        worker.failure.connect(self._on_image_prep_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_image_worker(w))
        self._image_workers.append(worker)
        self._image_worker = worker
        self._bg_pending = True
        self._full_pending = True
        self.image_meta.setText("Removing background…\nGrabCut is running in the background.")
        self._status("Removing background…")
        self.progress.setValue(0)
        worker.start()

    def _cleanup_image_worker(self, worker: ImagePrepWorker) -> None:
        try:
            self._image_workers.remove(worker)
        except ValueError:
            pass
        if self._image_worker is worker:
            self._image_worker = None
        if self._image_pending:
            self._image_pending = False
            if self.adjust.remove_background and self.original is not None:
                QTimer.singleShot(0, self._start_image_prep)

    def _on_image_prep_ready(self, token: int, result) -> None:
        if token != self._image_token:
            return
        if self._image_pending:
            # A newer adjustment set arrived while this one was running.
            return
        self._bg_pending = False
        self.display_bgr = result
        self._show_display_image()
        self._refresh_dimensions()
        self._status("Background removed.")
        if self.original is not None:
            self._schedule_full_generation(immediate=True)

    def _on_image_prep_failed(self, token: int, message: str) -> None:
        if token != self._image_token:
            return
        self._bg_pending = False
        if self._image_pending:
            self._image_pending = False
            if self.adjust.remove_background:
                QTimer.singleShot(0, self._start_image_prep)
                return
        self.adjust.remove_background = False
        self._populate_controls()
        self._status(f"Background removal failed: {message}. Using the full photograph.")
        self._refresh_image_now()
        if self.original is not None:
            self._schedule_full_generation(immediate=True)

    def _apply_adjustments(self) -> None:
        self._refresh_image_now()
        self._refresh_dimensions()

    def _schedule_image_refresh(self) -> None:
        self._image_timer.start()

    def _set_adjust_field(self, field: str, value) -> None:
        if self._loading:
            return
        setattr(self.adjust, field, value)
        self._schedule_image_refresh()
        self._schedule_full_generation()
        self._mark_dirty()
        self._schedule_history()

    def _on_grayscale(self, value: bool) -> None:
        self._set_adjust_field("grayscale", bool(value))

    def _on_background_toggle(self, value: bool) -> None:
        self._set_adjust_field("remove_background", bool(value))
        self._schedule_history()

    def reset_adjustments(self) -> None:
        if self.original is None:
            return
        if self.adjust.crop is not None or self.adjust.rotation or self.adjust.flip_h:
            self._invalidate_ai_for_geometry("The photograph framing was reset.")
        self.adjust = ImageAdjust()
        self._populate_controls()
        self._refresh_image_now()
        self._schedule_full_generation(immediate=True)
        self._mark_dirty()
        self._schedule_history()
        self._status("Image adjustments reset.")

    @staticmethod
    def _rotate_crop_cw(crop):
        if crop is None:
            return None
        x, y, w, h = crop
        return (1.0 - (y + h), x, h, w)

    @staticmethod
    def _flip_crop(crop, horizontal: bool):
        if crop is None:
            return None
        x, y, w, h = crop
        if horizontal:
            return (1.0 - x - w, y, w, h)
        return (x, 1.0 - y - h, w, h)

    def _invalidate_ai_for_geometry(self, reason: str) -> None:
        """Do not re-trace an AI drawing made from a different framing."""
        if self.illustration is None:
            return
        self.illustration = None
        self.ai_meta = None
        self._ai_blocked = True
        self._ai_blocked_message = (
            f"{reason} Press Generate illustration to redraw the new framing."
        )

    def rotate_image(self) -> None:
        if self.original is None:
            return
        self.adjust.rotation = (self.adjust.rotation + 90) % 360
        self.adjust.crop = self._rotate_crop_cw(self.adjust.crop)
        self._invalidate_ai_for_geometry("The photograph was rotated.")
        self._refresh_image_now()
        self._schedule_full_generation(immediate=True)
        self._mark_dirty()
        self._schedule_history()
        self._status("Rotated 90° clockwise.")

    def flip_image(self) -> None:
        if self.original is None:
            return
        self.adjust.flip_h = not self.adjust.flip_h
        self.adjust.crop = self._flip_crop(self.adjust.crop, True)
        self._invalidate_ai_for_geometry("The photograph was flipped.")
        self._refresh_image_now()
        self._schedule_full_generation(immediate=True)
        self._mark_dirty()
        self._schedule_history()
        self._status("Flipped horizontally.")

    def crop_image(self) -> None:
        if self.original is None or self.display_bgr is None:
            return
        rgb = to_qimage_rgb(self.display_bgr)
        h, w = rgb.shape[:2]
        qimage = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        dialog = CropDialog(qimage, self)
        if not dialog.exec():
            return
        rect = dialog.crop_rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        existing = self.adjust.crop
        if existing is None:
            self.adjust.crop = (rect.x(), rect.y(), rect.width(), rect.height())
        else:
            cx, cy, cw, ch = existing
            self.adjust.crop = (cx + rect.x() * cw, cy + rect.y() * ch,
                                rect.width() * cw, rect.height() * ch)
        self._invalidate_ai_for_geometry("The photograph was cropped.")
        self._refresh_image_now()
        self._schedule_full_generation(immediate=True)
        self._mark_dirty()
        self._schedule_history()
        self._status(f"Cropped to {rect.width()*100:.0f}% × {rect.height()*100:.0f}%.")

    # ------------------------------------------------------------------ params
    def _set_param(self, key: str, value: int) -> None:
        if self._loading:
            return
        setattr(self.params, key, int(value))
        self._mark_dirty()
        self._schedule_full_generation()
        self._schedule_history()

    def _set_style_param(self, key: str, value: int) -> None:
        if self._loading:
            return
        setattr(self.params, key, int(value))
        self._mark_dirty()
        self._schedule_full_generation()
        self._schedule_history()

    def _on_face_mode(self, index: int) -> None:
        if self._loading:
            return
        mode = {0: "outline", 1: "detailed"}.get(index, "outline")
        if self.params.face_mode == mode:
            return
        self.params.face_mode = mode
        self._mark_dirty()
        self._schedule_full_generation()
        self._schedule_history()
        self._status(f"Face detail mode · {mode}.")

    # ------------------------------------------------------------------ AI
    RENDER_MODES = ("hybrid", "ai", "classic")

    def _refresh_ai_panel(self) -> None:
        """Reflect the selected engine, the local model and GPU readiness."""
        if not hasattr(self, "ai_badge"):
            return
        status = self.ai_service.status()
        ready = status.ready
        mode = self.params.render_mode
        if mode == "hybrid":
            self.ai_badge.set_state("HYBRID · PHOTO-DERIVED", "ok")
            self.ai_status_label.setText(
                "SAM segments every person and pet, YuNet places the facial "
                "features and SegFormer separates the background; each outline "
                "is traced as one clean silhouette. No generative model runs, "
                "so no person, hand or object can be added.")
            self.ai_model_label.setText(
                "Hybrid line art · faces, hair and contours kept from the photo")
            self.ai_status_label.setToolTip(
                "Hybrid mode needs no model download and no API key.")
        else:
            self.ai_badge.set_state(status.badge, "ok" if ready else "warn")
            if ready:
                self.ai_status_label.setText(
                    f"Ready · {status.gpu} · {status.precision}. Illustrations run on "
                    "this computer; no API, account or credits are used.")
            elif status.installed:
                self.ai_status_label.setText(status.message)
            else:
                self.ai_status_label.setText(
                    "The local model is not installed yet. The classic engine works "
                    "meanwhile; open Local AI settings to download the model once.")
            self.ai_model_label.setText(
                f"{status.model_name} · {status.license} · commercial use "
                f"{'allowed' if status.commercial_use else 'not allowed'}")
            self.ai_status_label.setToolTip(status.message)
        can_generate = (mode == "hybrid") or ready or self.illustration is not None
        self.ai_generate_button.setEnabled(can_generate and self.original is not None)
        verb = "Regenerate" if self.line_path is not None else "Generate"
        self.ai_generate_button.setText(f"{verb} line art")
        can_select_ai = ready or self.illustration is not None
        self.render_mode_control.buttons[0].setEnabled(True)
        self.render_mode_control.buttons[1].setEnabled(can_select_ai)
        if (not can_select_ai and self.params.render_mode == "ai"
                and self.illustration is None):
            # Never leave the app in a mode that cannot run.  Installing the
            # model at any time makes AI mode selectable again.
            self.params.render_mode = "classic"
        self.render_mode_control.set_index(
            self.RENDER_MODES.index(self.params.render_mode))

    def _on_line_style(self, index: int) -> None:
        if self._loading:
            return
        style = ("minimal", "balanced", "detailed")[int(np.clip(index, 0, 2))]
        if self.params.line_style == style:
            return
        self.params.line_style = style
        self._mark_dirty()
        self._schedule_history()
        if self.original is not None:
            if self.params.render_mode == "ai" and self.illustration is not None:
                # The style is part of the generation prompt, so a saved
                # illustration belongs to the previous style.
                self.illustration = None
                self.ai_meta = None
            self._schedule_full_generation(immediate=True)
        self._status(f"Illustration style · {style}.")

    def _on_keep_background(self, value: bool) -> None:
        self.params.keep_background = bool(value)
        if self._loading:
            return
        self._mark_dirty()
        if self.params.render_mode == "hybrid" and self.original is not None:
            self._schedule_full_generation(immediate=True)

    def _on_render_mode(self, index: int) -> None:
        if self._loading:
            return
        self._mode_user_selected = True
        mode = self.RENDER_MODES[int(np.clip(index, 0, 2))]
        try:
            save_config({"engine_choice_explicit": mode})
        except Exception:  # noqa: BLE001 - a preference write must not block rendering
            pass
        if mode == "ai" and not self.ai_service.is_ready():
            self._status(self.ai_service.status().message)
            self._open_ai_settings()
            if not self.ai_service.is_ready():
                self._refresh_ai_panel()
                return
        if self.params.render_mode == mode:
            self._refresh_ai_panel()
            return
        self.params.render_mode = mode
        self._ai_blocked = False
        self._ai_blocked_message = ""
        self._mark_dirty()
        self._schedule_history()
        self._refresh_ai_panel()
        self._schedule_full_generation(immediate=True)

    def _open_ai_settings(self) -> None:
        dialog = AISettingsDialog(self.ai_service, self)
        dialog.exec()
        self._refresh_ai_panel()
        if (self.ai_service.is_ready() and not self._mode_user_selected
                and self.params.render_mode == "classic"):
            # A freshly installed model should become the default without the
            # customer having to understand engine settings.
            self.params.render_mode = "ai"
            self._refresh_ai_panel()
            if self.original is not None and self.illustration is None:
                self._status("Local model ready · redrawing this photograph…")
                self._schedule_full_generation(immediate=True)
        elif (self.ai_service.is_ready() and self.original is not None
                and self.illustration is None):
            self._status("Local model ready · press Generate illustration to redraw "
                         "this photograph.")
        self._schedule_history()

    def _generate_ai_now(self) -> None:
        if self.original is None:
            self._status("Import a photograph before generating line art.")
            return
        if self.params.render_mode == "hybrid":
            # Photo-derived tracing is fast and cannot invent content, so a
            # regeneration needs no confirmation dialog.
            self.illustration = None
            self.ai_meta = None
            self._ai_blocked = False
            self._ai_blocked_message = ""
            self._refresh_ai_panel()
            self._schedule_full_generation(immediate=True)
            return
        if not self.ai_service.is_ready():
            self._open_ai_settings()
            return
        if self.illustration is not None:
            answer = QMessageBox.question(
                self, "Generate a new illustration?",
                "This redraws the photograph locally and may take a minute. No API "
                "request or credits are involved. The current illustration is kept "
                "until the new result arrives.\n\nContinue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        self._ai_blocked = False
        self._ai_blocked_message = ""
        self.illustration = None
        self.ai_meta = None
        self.params.render_mode = "ai"
        self._refresh_ai_panel()
        self._schedule_full_generation(immediate=True)

    def apply_preset(self, preset: Preset) -> None:
        self.params = preset.params.copy()
        self.adjust.brightness = preset.adjust.brightness
        self.adjust.contrast = preset.adjust.contrast
        self.adjust.grayscale = preset.adjust.grayscale
        self.adjust.remove_background = preset.adjust.remove_background
        self._populate_controls()
        self._refresh_image_now()
        self._schedule_full_generation(immediate=True)
        self._mark_dirty()
        self._commit_history()
        self._status(f"{preset.name} preset applied.")
        if self.original is None:
            self._status(f"{preset.name} preset loaded — import a photograph.")

    def _refresh_preset_combo(self) -> None:
        if not hasattr(self, "preset_combo"):
            return
        current = self.preset_combo.currentText()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        for preset in self.preset_manager.all():
            label = preset.name + ("" if preset.builtin else "  · custom")
            self.preset_combo.addItem(label, preset.name)
        self.preset_combo.blockSignals(False)
        index = self.preset_combo.findText(current)
        if index >= 0:
            self.preset_combo.setCurrentIndex(index)

    def _apply_combo_preset(self) -> None:
        name = self.preset_combo.currentData()
        preset = self.preset_manager.get(name) if name else None
        if preset is not None:
            self.apply_preset(preset)

    def save_preset(self) -> None:
        dialog = SavePresetDialog(self)
        if not dialog.exec():
            return
        name, description = dialog.values()
        if not name:
            return
        clean_adjust = self.adjust.copy()
        clean_adjust.rotation = 0
        clean_adjust.flip_h = False
        clean_adjust.flip_v = False
        clean_adjust.crop = None
        preset = Preset(name=name, description=description or "Custom preset",
                        params=self.params.copy(), adjust=clean_adjust)
        try:
            path = self.preset_manager.save_user(preset)
        except OSError as exc:
            QMessageBox.critical(self, "Could not save preset", str(exc))
            return
        self._refresh_preset_combo()
        index = self.preset_combo.findData(name)
        if index >= 0:
            self.preset_combo.setCurrentIndex(index)
        self._status(f"Preset “{name}” saved · {path.name}")

    # ------------------------------------------------------------------ model
    def _on_width_changed(self, value: float) -> None:
        if self._loading:
            return
        old_width = max(0.001, float(self.model.width_mm))
        self.model.width_mm = float(value)
        # The house weight is a fraction of the artwork width, not a fixed
        # physical value.  Keep the 0.9% proportion when the plaque grows or
        # shrinks; the editable millimetre fields remain the final authority.
        scale = float(value) / old_width
        if 0.2 <= scale <= 5.0:
            self.model.thickness_mm = max(0.4, min(5.0, self.model.thickness_mm * scale))
            self.model.secondary_thickness_mm = max(
                0.4, min(5.0, self.model.secondary_thickness_mm * scale))
            self.model.connecting_thickness_mm = max(
                0.4, min(5.0, self.model.connecting_thickness_mm * scale))
        if self.model.preserve_aspect and self.model_result is not None:
            ratio = value / max(0.001, self.model_result.width_mm)
            self.model.height_mm = max(20.0, min(300.0,
                                      self.model_result.height_mm * ratio))
        self._refresh_dimensions()
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _on_height_changed(self, value: float) -> None:
        if self._loading:
            return
        self.model.height_mm = float(value)
        self._refresh_dimensions()
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _on_lock_aspect(self, value: bool) -> None:
        if self._loading:
            return
        self.model.preserve_aspect = bool(value)
        if value and self.model_result is not None:
            self.model.height_mm = self.model_result.height_mm
        self.height_slider.setVisible(not self.model.preserve_aspect)
        self._populate_controls()
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _on_model_thickness(self, value: float) -> None:
        if self._loading:
            return
        self.model.thickness_mm = max(self.model.min_thickness_mm, float(value))
        self._sync_thickness_controls()
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _on_secondary_thickness(self, value: float) -> None:
        if self._loading:
            return
        self.model.secondary_thickness_mm = max(self.model.min_thickness_mm, float(value))
        self._sync_thickness_controls()
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _on_connecting_thickness(self, value: float) -> None:
        if self._loading:
            return
        self.model.connecting_thickness_mm = max(self.model.min_thickness_mm, float(value))
        self._sync_thickness_controls()
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _on_min_thickness(self, value: float) -> None:
        if self._loading:
            return
        self.model.min_thickness_mm = float(value)
        self._sync_thickness_controls()
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _sync_thickness_controls(self) -> None:
        main, secondary, connecting = self.model.effective_thicknesses()
        self.model.thickness_mm = main
        self.model.secondary_thickness_mm = secondary
        self.model.connecting_thickness_mm = connecting
        self._loading = True
        try:
            self.thickness_slider.set_value(main)
            self.secondary_thickness_slider.set_value(secondary)
            self.connecting_thickness_slider.set_value(connecting)
            self.min_thickness_slider.set_value(self.model.min_thickness_mm)
        finally:
            self._loading = False

    def _on_model_depth(self, value: float) -> None:
        if self._loading:
            return
        self.model.depth_mm = float(value)
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _on_wire_detail(self, index: int) -> None:
        if self._loading:
            return
        mode = {0: "minimal", 1: "balanced", 2: "detailed"}.get(
            index, "balanced")
        if self.model.detail_mode == mode:
            return
        self.model.detail_mode = mode
        self._mark_dirty()
        self._schedule_history()
        # The tracer chooses its strokes per mode, so re-trace the saved
        # illustration instead of only rebuilding the old line set.
        if self.illustration is not None:
            self._start_vector_worker()
        else:
            self._schedule_full_generation(immediate=True)
        self._status(f"Sculpture detail · {mode}.")

    def _on_mount_width(self, value: float) -> None:
        if self._loading:
            return
        self.model.mount_width_mm = float(value)
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _on_mount_depth(self, value: float) -> None:
        if self._loading:
            return
        self.model.mount_depth_mm = float(value)
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _on_insertion(self, value: float) -> None:
        if self._loading:
            return
        self.model.mount_insertion_mm = float(value)
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _on_tab_toggle(self, value: bool) -> None:
        if self._loading:
            return
        self.model.mount_tab = bool(value)
        self.insertion_slider.setEnabled(bool(value))
        self._schedule_mesh()
        self._mark_dirty()
        self._schedule_history()

    def _estimated_height(self) -> float:
        if self.model_result is not None:
            return self.model_result.height_mm
        if self.original is not None:
            h, w = self.original.shape[:2]
            aspect = h / float(max(1, w))
            extra = (self.model.mount_insertion_mm if self.model.mount_tab else 0.0)
            return self.model.width_mm * aspect + extra
        return self.model.width_mm * 1.375

    def _refresh_dimensions(self) -> None:
        if self.model_result is not None:
            if self.model.preserve_aspect:
                height = self.model_result.height_mm * (
                    self.model.width_mm / max(0.001, self.model_result.width_mm))
            else:
                height = self.model.height_mm
            depth = self.model_result.depth_mm
            caption = "Height · validated model"
        else:
            height = self._estimated_height()
            depth = self.model.depth_mm
            caption = "Height · estimated until the model is generated"
        height = max(20.0, min(320.0, height))
        self.dimension_label.setText(
            f"{self.model.width_mm:.1f} × {height:.1f} × {depth:.1f} mm")
        self.height_caption.setText(caption)
        if not self._loading:
            self.height_slider.set_value(height)

    # ------------------------------------------------------------------ scheduling
    def _schedule_full_generation(self, immediate: bool = False) -> None:
        if self.original is None:
            return
        if self._bg_pending:
            self._full_pending = True
            return
        self._full_pending = True
        self._mesh_timer.stop()
        self._status("Analyzing features…" if immediate else "Updating continuous line…")
        if immediate:
            self._gen_timer.stop()
            self._start_generation()
        else:
            self._gen_timer.start()

    def _schedule_mesh(self) -> None:
        if self.line_path is None:
            self._refresh_dimensions()
            return
        if self._full_pending or self._active_mode == "full":
            return
        if self._active_mode == "mesh":
            return
        self._mesh_timer.start()

    def _start_generation(self) -> None:
        self._gen_timer.stop()
        if self._bg_pending:
            self._full_pending = True
            return
        self._full_pending = False
        if self.original is None:
            return
        if self.display_bgr is None:
            self._refresh_image_now()
        if self.display_bgr is None:
            return

        # Hybrid mode always re-traces the photograph: it is fast, fully
        # deterministic and the only source of ink.
        if self.params.render_mode == "hybrid":
            self._start_hybrid_worker()
            return

        # AI mode: an existing illustration is reused and only its clean
        # vectors are rebuilt.  A new local generation happens only when no
        # illustration exists, or when the owner explicitly presses Generate.
        if self.params.render_mode == "ai":
            if self.illustration is not None:
                self._start_vector_worker()
                return
            if self.ai_service.is_ready() and not self._ai_blocked:
                self._start_ai_worker()
                return
            message = self._ai_blocked_message or (
                "The local AI model is not available — using the classic engine.")
            self._status(message)
            self.ai_status_label.setText(message)
            self.ai_badge.set_state("LOCAL AI · FALLBACK", "warn")
        self._start_worker(self.display_bgr.copy(), line_path=None)

    def _start_hybrid_worker(self) -> None:
        if self.original is None:
            return
        if self._hybrid_worker is not None and self._hybrid_worker.isRunning():
            return
        source = transform_base(self.original, self.adjust)
        self._token += 1
        token = self._token
        if self._active_worker is not None:
            self._active_worker.cancel()
        worker = HybridLineartWorker(token, source, self.params, self.model,
                                     parent=self)
        worker.progress.connect(self._on_progress)
        worker.success.connect(self._on_ai_success)
        worker.failure.connect(self._on_ai_failure)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._workers.append(worker)
        self._active_worker = worker
        self._hybrid_worker = worker
        self._active_mode = "hybrid"
        self.progress.setValue(2)
        self.export_button_top.setEnabled(False)
        self.export_panel_button.setEnabled(False)
        self.export_svg_button.setEnabled(False)
        self.ai_badge.set_state("HYBRID · TRACING", "warn")
        self._status("Tracing the photograph itself (no generative model)…")
        worker.start()

    def _start_ai_worker(self) -> None:
        if self.original is None:
            return
        if self._ai_worker is not None and self._ai_worker.isRunning():
            return
        # Send geometry/rotation/crop, but not the grayscale preview: colour
        # and tone help the model understand the photograph.
        source = transform_base(self.original, self.adjust)
        self._token += 1
        token = self._token
        if self._active_worker is not None:
            self._active_worker.cancel()
        worker = LocalIllustrationWorker(token, source, self.params, self.model,
                                         self.ai_service, parent=self)
        worker.progress.connect(self._on_progress)
        worker.success.connect(self._on_ai_success)
        worker.failure.connect(self._on_ai_failure)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._workers.append(worker)
        self._active_worker = worker
        self._ai_worker = worker
        self._active_mode = "ai"
        self.progress.setValue(2)
        self.export_button_top.setEnabled(False)
        self.export_panel_button.setEnabled(False)
        self.export_svg_button.setEnabled(False)
        self.ai_badge.set_state("LOCAL AI · DRAWING", "warn")
        self._status("The local model is redrawing the photograph on this computer…")
        worker.start()

    def _start_vector_worker(self) -> None:
        if self.illustration is None:
            self._start_generation()
            return
        if self._vector_worker is not None and self._vector_worker.isRunning():
            return
        self._token += 1
        token = self._token
        if self._active_worker is not None:
            self._active_worker.cancel()
        worker = LineArtVectorWorker(token, self.illustration, self.params,
                                     self.model, parent=self)
        worker.progress.connect(self._on_progress)
        worker.success.connect(self._on_vector_success)
        worker.failure.connect(self._on_worker_failure)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._workers.append(worker)
        self._active_worker = worker
        self._vector_worker = worker
        self._active_mode = "vector"
        self.progress.setValue(2)
        self.export_button_top.setEnabled(False)
        self.export_panel_button.setEnabled(False)
        self.export_svg_button.setEnabled(False)
        self.ai_badge.set_state("LOCAL AI · TRACING", "warn")
        self._status("Re-tracing the saved illustration locally (no model run)…")
        worker.start()

    def _start_mesh_update(self) -> None:
        if self.line_path is None:
            return
        if self._full_pending or self._active_mode == "full":
            return
        self._start_worker(None, line_path=self.line_path)

    def _start_worker(self, image, line_path) -> None:
        self._token += 1
        token = self._token
        if self._active_worker is not None:
            self._active_worker.cancel()
        worker = PipelineWorker(token, image, self.params, self.model,
                               line_path=line_path, parent=self)
        worker.progress.connect(self._on_progress)
        worker.success.connect(self._on_worker_success)
        worker.failure.connect(self._on_worker_failure)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._workers.append(worker)
        self._active_worker = worker
        self._active_mode = "full" if line_path is None else "mesh"
        self.progress.setValue(2)
        self.export_button_top.setEnabled(False)
        self.export_panel_button.setEnabled(False)
        worker.start()

    def _cleanup_worker(self, worker: PipelineWorker) -> None:
        try:
            self._workers.remove(worker)
        except ValueError:
            pass
        if self._ai_worker is worker:
            self._ai_worker = None
        if self._hybrid_worker is worker:
            self._hybrid_worker = None
        if self._vector_worker is worker:
            self._vector_worker = None
        if self._active_worker is worker:
            self._active_worker = None
            self._active_mode = ""
            if getattr(self, "_mesh_after_current", False):
                self._mesh_after_current = False
                self._mesh_timer.start(40)

    def _on_progress(self, value: int, message: str) -> None:
        self.progress.setValue(int(value))
        if message:
            self._status(message)

    def _apply_pipeline_result(self, result: dict) -> None:
        path = result.get("path")
        model = result.get("model")
        if path is not None:
            self.line_path = path
            widths = (model.line_widths_mm if model is not None
                      else self.model.effective_thicknesses())
            art_width = model.width_mm if model is not None else self.model.width_mm
            parts = (model.preview_parts if model is not None
                     and model.preview_parts else
                     (path.to_source_parts() if path.parts else None))
            self.canvas.set_path(path.to_source(), path.kinds, widths, art_width,
                                 parts=parts)
        if model is not None:
            self.model_result = model
            self.canvas.set_line_widths(model.line_widths_mm, model.width_mm)
            self.viewer.set_mesh(model.mesh, model.width_mm, model.height_mm, model.depth_mm)
            # Show the real model once, like a slicer, instead of leaving the
            # owner on the flat line sheet.
            if (not self._seen_3d and not self.erase_button.isChecked()
                    and self.preview_mode.index() == 1):
                self._seen_3d = True
                self.view_mode.set_index(1)
                self._on_view_mode(1)
            self._last_width_for_ratio = self.model.width_mm
            if self.model.preserve_aspect:
                self.model.height_mm = model.height_mm
                if not self._loading:
                    self.height_slider.set_value(model.height_mm)
        worker_settings = result.get("model_settings")
        if worker_settings is not None and not self._same_model(worker_settings, self.model):
            self._mesh_after_current = True
        self._refresh_dimensions()
        self._update_after_result()
        self._mark_dirty()
        self.export_status.setText("")
        self.export_button_top.setEnabled(self.model_result is not None)
        self.export_panel_button.setEnabled(self.model_result is not None)
        self.export_svg_button.setEnabled(self.model_result is not None)
        self._progress_reset.start()

    def _on_worker_success(self, token: int, result: dict) -> None:
        if token != self._token:
            return
        self._apply_pipeline_result(result)
        path = result.get("path")
        model = result.get("model")
        if path is not None and model is not None:
            self._status(
                f"Continuous line · {path.stats.point_count:,} points · "
                f"{model.width_mm:.0f} × {model.height_mm:.0f} mm · "
                f"{path.stats.duration_s + model.duration_s:.1f}s"
            )
        elif model is not None:
            self._status(
                f"Model rebuilt · {model.width_mm:.0f} × {model.height_mm:.0f} × "
                f"{model.depth_mm:.1f} mm · {model.triangle_count:,} triangles"
            )
        self._schedule_history()

    def _on_ai_success(self, token: int, result: dict) -> None:
        if token != self._token:
            return
        illustration = result.get("illustration")
        if illustration is not None:
            self.illustration = illustration
        self.ai_meta = result.get("ai_meta") or {}
        self._ai_blocked = False
        self._ai_blocked_message = ""
        self._apply_pipeline_result(result)
        path = result.get("path")
        model = result.get("model")
        cached = bool(result.get("ai_from_cache"))
        source = "cached" if cached else "local generation"
        if path is not None and model is not None:
            self._status(
                f"Illustration · {self.ai_meta.get('model_name', 'local AI')} · "
                f"{path.stats.point_count:,} points · "
                f"{model.width_mm:.0f} × {model.height_mm:.0f} mm · {source}")
        self._refresh_ai_panel()
        self._schedule_history()

    def _on_ai_failure(self, token: int, message: str, kind: str) -> None:
        if token != self._token or kind == "cancelled":
            return
        self.progress.setValue(0)
        self._ai_blocked = True
        self._ai_blocked_message = message
        hybrid = self.params.render_mode == "hybrid"
        self.ai_badge.set_state(
            "HYBRID · ERROR" if hybrid else "LOCAL AI · ERROR", "error")
        self.ai_status_label.setText(message)
        self.ai_status_label.setToolTip(message)
        self.export_status.setText(
            "Hybrid line art failed" if hybrid else "Local AI failed — classic fallback")
        self.export_status.setObjectName("error")
        self.export_status.style().unpolish(self.export_status)
        self.export_status.style().polish(self.export_status)
        self._status(message)
        if hybrid:
            # No automatic engine switch: keep the user's chosen mode and the
            # previous result; the message says what to change.
            self.export_button_top.setEnabled(self.model_result is not None)
            self.export_panel_button.setEnabled(self.model_result is not None)
            self.export_svg_button.setEnabled(self.model_result is not None)
            return
        if kind in {"model_missing", "dependency", "model_corrupt", "hardware",
                    "input"}:
            self.params.render_mode = "classic"
            self.render_mode_control.set_index(self.RENDER_MODES.index("classic"))
        # Keep the existing generator available as an automatic, clearly
        # labelled fallback.  The API is not retried until the owner presses
        # Generate again or changes mode.
        QTimer.singleShot(0, self._start_generation)

    def _on_vector_success(self, token: int, result: dict) -> None:
        if token != self._token:
            return
        self._on_worker_success(token, result)
        self._refresh_ai_panel()

    def _on_worker_failure(self, token: int, message: str) -> None:
        if token != self._token:
            return
        if message == "Cancelled":
            return
        self.progress.setValue(0)
        self.path_badge.set_state("PATH · ERROR", "error")
        self.status_label.setText(message)
        self.status_label.setToolTip(message)
        self.export_status.setText("Generation failed")
        self.export_status.setObjectName("error")
        self.export_status.style().unpolish(self.export_status)
        self.export_status.style().polish(self.export_status)
        self.export_button_top.setEnabled(self.model_result is not None)
        self.export_panel_button.setEnabled(self.model_result is not None)
        self.export_svg_button.setEnabled(self.model_result is not None)

    def _update_after_result(self) -> None:
        path = self.line_path
        if self.params.render_mode == "hybrid" and self.ai_meta and path is not None:
            hybrid = self.ai_meta.get("hybrid") or {}
            faces = int(hybrid.get("face_count", 0) or 0)
            removed = "background removed" if hybrid.get("background_removed") else (
                "background kept")
            self.scene_label.setText(
                f"Hybrid line art · photo-derived · {faces} face"
                f"{'s' if faces != 1 else ''} · {removed}")
            self.face_mode_hint.setText(
                "Hybrid: every line comes from the photograph. Detail and "
                "smoothness tune the trace; line thickness is set in Model.")
        elif self.params.render_mode == "ai" and self.ai_meta and path is not None:
            cached = " · cached" if self.ai_meta.get("from_cache") else ""
            resolution = self.ai_meta.get("resolution") or []
            size = "×".join(str(int(v)) for v in resolution) if resolution else ""
            self.scene_label.setText(
                f"Local AI · {self.ai_meta.get('model_name', 'FLUX.2 [klein] 4B')} · "
                f"{size} · {self.ai_meta.get('precision', '')}{cached}")
            self.face_mode_hint.setText(
                "Local AI: the model defines hair, face and clothing. "
                "Outline/Detailed sliders apply only to the classic engine.")
        if path is not None:
            if path.parts:
                self.path_badge.set_state(
                    f"STROKES · {len(path.parts)} CLEAN", "ok")
                self.path_summary.setText(
                    f"{path.stats.point_count:,} points · {len(path.parts)} clean "
                    f"stroke{'s' if len(path.parts) != 1 else ''} · "
                    f"{path.stats.duration_s:.1f}s vector")
            else:
                continuous = path.stats.continuous and path.stats.breaks == 0
                self.path_badge.set_state(
                    f"PATH · {'CONTINUOUS' if continuous else 'BROKEN'}",
                    "ok" if continuous else "error")
                self.path_summary.setText(
                    f"{path.stats.point_count:,} points · "
                    f"{path.stats.components_before} feature group"
                    f"{'s' if path.stats.components_before != 1 else ''} unified" +
                    (f"  ·  {path.stats.people_count} people" if path.stats.people_count > 1 else
                     ("  ·  1 person" if path.stats.people_count == 1 else "")))
            if path.stats.scene is not None:
                scene = path.stats.scene
                self.scene_label.setText(
                    f"Scene · {scene.summary}  ·  outline-first")
                self.scene_label.setToolTip("\n".join(scene.notes))
                self.face_mode_hint.setText(
                    f"Active: {scene.face_mode.upper()} · preferred: "
                    f"{scene.face_mode_recommended.upper()} "
                    f"({scene.people_count} person"
                    f"{'s' if scene.people_count != 1 else ''} detected). "
                    "Faces stay empty unless you enable Experimental Detailed.")
            elif path.stats.people_count:
                self.scene_label.setText(
                    f"Scene · {path.stats.people_count} people  ·  "
                    f"outline-first"
                    + (f"  ·  {path.stats.garment_hint}" if path.stats.garment_hint else ""))
                self.face_mode_hint.setText(
                    f"Active: {path.stats.face_mode.upper()} · preferred: "
                    f"{path.stats.face_mode_recommended.upper()}.")
        model = self.model_result
        if model is not None:
            ok = model.validation.ok
            self.mesh_badge.set_state("MESH · WATERTIGHT" if ok else "MESH · CHECK",
                                      "ok" if ok else "error")
            v = model.validation
            if ok:
                self.validation_label.setObjectName("stateOk")
                self.validation_label.setText(
                    f"Valid · 1 component · watertight · {v.triangle_count:,} triangles"
                )
            else:
                self.validation_label.setObjectName("stateError")
                self.validation_label.setText(v.summary)
            self.validation_label.style().unpolish(self.validation_label)
            self.validation_label.style().polish(self.validation_label)
        self._refresh_dimensions()

    @staticmethod
    def _same_model(a: ModelSettings, b: ModelSettings) -> bool:
        """Height is derived when proportions are locked, so ignore it there."""
        if a.preserve_aspect and b.preserve_aspect:
            return (a.width_mm, a.thickness_mm, a.secondary_thickness_mm,
                    a.connecting_thickness_mm, a.min_thickness_mm, a.depth_mm,
                    a.mount_width_mm, a.mount_depth_mm, a.mount_insertion_mm,
                    a.mount_tab) == (
                    b.width_mm, b.thickness_mm, b.secondary_thickness_mm,
                    b.connecting_thickness_mm, b.min_thickness_mm, b.depth_mm,
                    b.mount_width_mm, b.mount_depth_mm, b.mount_insertion_mm,
                    b.mount_tab)
        return a == b

    def _set_badges(self, idle: bool = False) -> None:
        if idle:
            self.path_badge.set_state("PATH · —", "idle")
            self.mesh_badge.set_state("MESH · —", "idle")
            if hasattr(self, "scene_label"):
                self.scene_label.setText(
                    "Outline-only style: external silhouettes, hairstyles and "
                    "essential clothing structure.")
            if hasattr(self, "face_mode_hint"):
                self.face_mode_hint.setText(
                    "Faces are intentionally empty in Outline mode. Detailed is "
                    "an optional experimental setting.")
            self.path_summary.setText("No line yet")
            self.validation_label.setObjectName("hint")
            self.validation_label.setText("Generate a model to validate the mesh.")
            self.validation_label.style().unpolish(self.validation_label)
            self.validation_label.style().polish(self.validation_label)
            self.export_button_top.setEnabled(False)
            self.export_panel_button.setEnabled(False)
            self.export_svg_button.setEnabled(False)
        self._refresh_ai_panel()

    def _status(self, text: str) -> None:
        self.status_label.setText(text)
        self.status_label.setToolTip(text)

    def _fit_view(self) -> None:
        if self.stack.currentIndex() == 0:
            self.canvas.fit_to_view()
        else:
            self.viewer.reset_camera()

    def _on_zoom(self, zoom: float) -> None:
        self.zoom_label.setText(f"{zoom*100:.0f}%")

    def _on_preview_mode(self, index: int) -> None:
        mode = {0: "original", 1: "line", 2: "compare"}.get(index, "line")
        self.canvas.set_mode(mode)
        self.zoom_label.setVisible(mode != "original")
        self.fit_button.setVisible(mode != "original")
        if index == 0:
            self.path_summary.setText("Original photograph")
        elif self.line_path is not None:
            self._update_after_result()

    def _on_erase_toggled(self, active: bool) -> None:
        if active and self.illustration is None:
            self.erase_button.setChecked(False)
            self._status("Erase works on an AI or hybrid illustration. Generate "
                         "one first; the classic engine has no drawing to edit.")
            return
        if active:
            if self.preview_mode.index() != 1:
                self.preview_mode.set_index(1)
                self._on_preview_mode(1)
            if self.view_mode.index() != 0:
                self.view_mode.set_index(0)
                self._on_view_mode(0)
            self._status("Drag over the wrong line in the 2D view. The model is "
                         "rebuilt locally without a new AI run.")
        self.canvas.set_erase_mode(active)
        self.erase_button.setText("Erase · on" if active else "Erase")

    def _on_erase_requested(self, points, radius: float) -> None:
        if self.illustration is None or not points:
            return
        edited = self.illustration.copy()
        for point in points:
            cv2.circle(edited, (int(round(point.x())), int(round(point.y()))),
                       max(2, int(round(radius))), (255, 255, 255), -1)
        removed = int(len(points))
        self.illustration = edited
        self._mark_dirty()
        self._status(f"Removed the marked ink ({removed} dabs) · re-tracing and "
                     "rebuilding the 3D model…")
        self._start_vector_worker()

    def _on_view_mode(self, index: int) -> None:
        self.stack.setCurrentIndex(0 if index == 0 else 1)
        is_3d = index == 1
        for button in self.preview_mode.buttons:
            button.setEnabled(not is_3d)
        if hasattr(self, "erase_button"):
            self.erase_button.setEnabled(not is_3d)
        self.zoom_label.setVisible(not is_3d)
        self.meta_label.setText(
            "Orbit with the left mouse button · wheel to zoom · double-click to reset"
            if is_3d else             "Vector engine · the preview, SVG and STL share the same geometry")
        if is_3d and not self.viewer.has_mesh():
            self._status("No 3D model yet — generate a continuous line first.")

    # ------------------------------------------------------------------ project
    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        answer = QMessageBox.question(
            self, "Unsaved changes",
            "Save the current project before continuing?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save)
        if answer == QMessageBox.Cancel:
            return False
        if answer == QMessageBox.Save:
            return self.save_project()
        return True

    def new_project(self) -> None:
        if not self._confirm_discard():
            return
        self._token += 1
        self._image_token += 1
        self._bg_pending = False
        self._gen_timer.stop()
        self._mesh_timer.stop()
        self._history_timer.stop()
        self._full_pending = False
        if self._active_worker is not None:
            self._active_worker.cancel()
        self.original = None
        self.display_bgr = None
        self.image_path = ""
        self.project_path = ""
        self.project_name = "Untitled"
        self.adjust = ImageAdjust()
        self.params = LineParams()
        self.params.render_mode = self._default_render_mode()
        self.model = ModelSettings()
        self.line_path = None
        self.model_result = None
        self.illustration = None
        self.ai_meta = None
        self._ai_blocked = False
        self._ai_blocked_message = ""
        if hasattr(self, "erase_button"):
            self.erase_button.setChecked(False)
        self.canvas.set_image(None)
        self.canvas.set_path(None)
        self.viewer.clear()
        self._populate_controls()
        self._refresh_dimensions()
        self.dirty = False
        self._update_title()
        self._set_badges(idle=True)
        self._reset_history()
        self.progress.setValue(0)
        self.export_status.setText("")
        self._status("New project. Import or drop a photograph.")

    def open_project(self) -> None:
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open LineForge project", self.config.get("last_project_dir", ""),
            "LineForge project (*.lforge);;All files (*)")
        if path:
            self.load_project_file(path)

    def load_project_file(self, path: str) -> None:
        try:
            project = load_project(path)
        except ProjectError as exc:
            QMessageBox.critical(self, "Could not open project", str(exc))
            return
        self._token += 1
        if self._active_worker is not None:
            self._active_worker.cancel()
        self.original = project.original
        self.image_path = project.image_name
        self.project_path = str(Path(path))
        self.project_name = project.name or Path(path).stem
        self.adjust = project.adjust
        self.params = project.params
        self.model = project.model
        self.line_path = project.path
        self.model_result = None
        self.illustration = project.illustration
        self.ai_meta = project.ai_meta
        if hasattr(self, "erase_button"):
            self.erase_button.setChecked(False)
        self._ai_blocked = False
        self._ai_blocked_message = ""
        if project.path is not None:
            self.canvas.set_path(
                project.path.to_source(), project.path.kinds,
                self.model.effective_thicknesses(), self.model.width_mm,
                parts=project.path.to_source_parts() if project.path.parts else None)
        else:
            self.canvas.set_path(None)
        self.viewer.clear()
        self._populate_controls()
        self._refresh_image_now()
        self._refresh_dimensions()
        self._reset_history()
        self.dirty = False
        self._update_title()
        self._set_badges(idle=True)
        self.export_status.setText("")
        add_recent_project(str(Path(path)))
        self._rebuild_recents()
        save_config({"last_project_dir": str(Path(path).parent)})
        if self.line_path is not None:
            self._update_after_result()
            self._status(f"Opened {Path(path).name} · rebuilding 3D preview…")
            self._start_mesh_update()
        else:
            self._status(f"Opened {Path(path).name} · generating line…")
            self._schedule_full_generation(immediate=True)

    def save_project(self) -> bool:
        if self.original is None:
            self._status("Import a photograph before saving a project.")
            return False
        path = self.project_path
        if not path:
            default_dir = self.config.get("last_project_dir", str(Path.home()))
            suggested = str(Path(default_dir) / f"{self.project_name or 'LineForge'}.lforge")
            path, _ = QFileDialog.getSaveFileName(
                self, "Save LineForge project", suggested,
                "LineForge project (*.lforge)")
            if not path:
                return False
        project = ProjectData(
            name=self.project_name or Path(path).stem,
            original=self.original,
            adjust=self.adjust,
            params=self.params,
            model=self.model,
            image_name=self.image_path,
            path=self.line_path,
            illustration=self.illustration,
            ai_meta=self.ai_meta,
        )
        try:
            saved = save_project(path, project)
        except ProjectError as exc:
            QMessageBox.critical(self, "Could not save project", str(exc))
            return False
        self.project_path = str(saved)
        self.project_name = saved.stem
        self.dirty = False
        self._update_title()
        self._commit_history()
        add_recent_project(str(saved))
        self._rebuild_recents()
        save_config({"last_project_dir": str(saved.parent)})
        self._status(f"Saved {saved.name}")
        return True

    def _rebuild_recents(self) -> None:
        self._recent_menu.clear()
        recents = self.config.get("recent_projects", [])
        # refresh from disk so newly added entries appear immediately
        from core.appconfig import load_config as _load
        recents = _load().get("recent_projects", [])
        self.config["recent_projects"] = recents
        if not recents:
            action = self._recent_menu.addAction("No recent projects")
            action.setEnabled(False)
            return
        for item in recents:
            action = self._recent_menu.addAction(Path(item).name)
            action.setToolTip(item)
            action.triggered.connect(lambda _=False, p=item: self.load_project_file(p))
        self._recent_menu.addSeparator()
        clear = self._recent_menu.addAction("Clear list")
        clear.triggered.connect(self._clear_recents)

    def _clear_recents(self) -> None:
        save_config({"recent_projects": []})
        self._rebuild_recents()

    # ------------------------------------------------------------------ export
    def choose_export_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Export folder", self._export_folder)
        if folder:
            self._export_folder = folder
            self._refresh_export_folder()
            save_config({"last_export_dir": folder})

    def _refresh_export_folder(self) -> None:
        elide_label(self.export_folder_label, self._export_folder, 36)

    def _on_export_name(self, text: str) -> None:
        self._export_name = text.strip() or "LineForge_Export.stl"

    def open_export_dialog(self) -> None:
        if self.model_result is None:
            self._status("Generate a 3D model before exporting.")
            return
        dialog = ExportDialog(self.model_result, self.model, self._export_folder,
                              self._export_name, self)
        dialog.exec()
        self._export_folder = dialog.folder
        self._export_name = dialog.filename
        self._refresh_export_folder()
        self.export_name_edit.setText(self._export_name)
        save_config({"last_export_dir": self._export_folder,
                     "last_export_name": self._export_name})
        if dialog.exported_path is not None:
            self.export_status.setText(f"Exported {dialog.exported_path.name}")
            self._status(f"STL exported · {dialog.exported_path}")
        else:
            self._status("Export cancelled.")

    def open_about(self) -> None:
        AboutDialog(self).exec()

    def export_svg_file(self) -> None:
        if self.line_path is None:
            self._status("Generate a continuous line before exporting an SVG.")
            return
        folder = self.config.get("last_export_dir", str(Path.home()))
        stem = Path(self.project_path).stem if self.project_path else "LineForge_Export"
        target, _ = QFileDialog.getSaveFileName(
            self, "Export continuous SVG", str(Path(folder) / f"{stem}.svg"),
            "SVG illustration (*.svg)")
        if not target:
            return
        try:
            result = export_svg(self.line_path, self.model, target)
        except Exception as exc:  # noqa: BLE001 - show the real writer error
            QMessageBox.critical(self, "Could not export SVG", str(exc))
            return
        self._export_folder = str(result.path.parent)
        save_config({"last_export_dir": self._export_folder})
        self.export_status.setText(f"Exported {result.path.name}")
        self._status(
            f"SVG exported · {result.path_count} clean path"
            f"{'s' if result.path_count != 1 else ''} · "
            f"{result.stroke_mm:.2f} mm stroke · "
            f"{result.width_mm:.1f} × {result.height_mm:.1f} mm"
        )

    # ------------------------------------------------------------------ misc
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and self._allowed_image(url.toLocalFile()):
                    event.acceptProposedAction()
                    return
                if url.isLocalFile() and url.toLocalFile().lower().endswith(".lforge"):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            path = url.toLocalFile()
            if self._allowed_image(path):
                self.import_image(path)
                event.acceptProposedAction()
                return
            if path.lower().endswith(".lforge"):
                if self._confirm_discard():
                    self.load_project_file(path)
                event.acceptProposedAction()
                return
        event.ignore()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._confirm_discard():
            event.ignore()
            return
        self._token += 1
        self._image_token += 1
        for worker in list(self._workers):
            worker.cancel()
        for worker in list(self._image_workers):
            worker.wait(4000)
        for worker in list(self._workers):
            if not worker.wait(6000):
                # A model inference cannot be cancelled cooperatively inside a
                # CUDA kernel; at shutdown never destroy a running QThread with
                # the application object.
                worker.terminate()
                worker.wait(1000)
        try:
            geometry = bytes(self.saveGeometry().toBase64()).decode("ascii")
        except Exception:  # noqa: BLE001
            geometry = ""
        save_config({
            "window_geometry": geometry,
            "last_adjust": self.adjust.to_dict(),
            "last_params": self.params.to_dict(),
            "last_model": self.model.to_dict(),
            "preview_mode": self.canvas.mode(),
            "show_dimensions": self.dims_toggle.isChecked(),
            "last_export_dir": self._export_folder,
            "last_export_name": self._export_name,
        })
        event.accept()
