"""Local AI engine administration.

This dialog replaces the former API-key setup.  There is no key field, no
account and no cost.  It shows hardware and model facts, installs or removes
the local weights, and can run one genuinely small generation to prove the
engine works on this machine.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.local_ai import LocalAIService, LocalAISettings
from core.local_ai.config import (
    MODEL_CATALOG,
    PRECISION_OPTIONS,
    RESOLUTION_OPTIONS,
    model_spec,
)
from core.local_ai.engine import GeneratedIllustration
from core.workers import LocalTestWorker, ModelInstallWorker
from . import theme
from .widgets import Divider, StatusBadge, make_button, small_label


class LocalAISettingsDialog(QDialog):
    """Admin panel for the free, fully local illustration engine."""

    def __init__(self, service: LocalAIService, parent=None) -> None:
        super().__init__(parent)
        self.service = service
        self._install_worker: ModelInstallWorker | None = None
        self._test_worker: LocalTestWorker | None = None
        self._busy = False
        self.setWindowTitle("Local AI engine")
        self.setModal(True)
        self.setMinimumWidth(720)
        self.setMinimumHeight(600)
        self._build()
        self._populate()
        self._refresh()

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        self.model_combo_items = [(m.id, m.name) for m in MODEL_CATALOG.values()]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 22, 26, 20)
        layout.setSpacing(12)

        brand = QLabel("LINEART STUDIO")
        brand.setObjectName("panelTitle")
        brand.setStyleSheet(f"color: {theme.ACCENT}; letter-spacing: 2px;")
        layout.addWidget(brand)

        title = QLabel("Local AI engine")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)

        subtitle = QLabel(
            "Free, private illustration generation on this computer. No OpenAI "
            "account, API key, subscription, credits or external image service is used."
        )
        subtitle.setObjectName("value")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        layout.addWidget(Divider())

        # ---- status cards --------------------------------------------------
        status_frame = QFrame()
        status_frame.setObjectName("card")
        grid = QGridLayout(status_frame)
        grid.setContentsMargins(14, 12, 14, 12)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(8)

        self.badge = StatusBadge("LOCAL AI · —", "idle")
        grid.addWidget(self.badge, 0, 0, 1, 2)

        rows = [
            ("Provider", "provider_value"),
            ("Model", "model_value"),
            ("Installation", "install_value"),
            ("License", "license_value"),
            ("GPU", "gpu_value"),
            ("Memory", "memory_value"),
            ("Precision", "precision_value"),
            ("Model folder", "path_value"),
        ]
        for row, (caption, attr) in enumerate(rows, start=1):
            label = small_label(caption.upper())
            value = QLabel("—")
            value.setObjectName("value")
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            grid.addWidget(label, row, 0, Qt.AlignTop)
            grid.addWidget(value, row, 1)
            setattr(self, attr, value)
        grid.setColumnStretch(1, 1)
        layout.addWidget(status_frame)

        self.message_label = QLabel("")
        self.message_label.setObjectName("hint")
        self.message_label.setWordWrap(True)
        layout.addWidget(self.message_label)

        # ---- generation settings ------------------------------------------
        layout.addWidget(small_label("GENERATION SETTINGS"))
        settings_frame = QFrame()
        settings_frame.setObjectName("card")
        form = QGridLayout(settings_frame)
        form.setContentsMargins(14, 12, 14, 12)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)

        form.addWidget(QLabel("Model"), 0, 0)
        self.model_combo = QComboBox()
        for model_id, model_name in self.model_combo_items:
            self.model_combo.addItem(model_name, model_id)
        self.model_combo.setToolTip(
            "Only models listed in core/local_ai/config.py appear here. Each must "
            "be commercially usable and fit the detected hardware.")
        self.model_combo.setEnabled(len(self.model_combo_items) > 1)
        if len(self.model_combo_items) == 1:
            self.model_combo.setToolTip(
                "FLUX.2 [klein] 4B is the verified model for this engine. Add a "
                "compatible model to the catalogue to offer another choice.")
        form.addWidget(self.model_combo, 0, 1)

        form.addWidget(QLabel("Resolution"), 0, 2)
        self.resolution_combo = QComboBox()
        for value in RESOLUTION_OPTIONS:
            self.resolution_combo.addItem(f"{value} px long edge", value)
        self.resolution_combo.setToolTip(
            "1024 gives the best line quality. 768 is faster and uses less VRAM.")
        form.addWidget(self.resolution_combo, 0, 3)

        form.addWidget(QLabel("Steps"), 1, 2)
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(1, 12)
        self.steps_spin.setToolTip(
            "FLUX.2 klein is distilled for 4 steps. More steps are slower and do "
            "not necessarily improve the drawing.")
        form.addWidget(self.steps_spin, 1, 3)

        form.addWidget(QLabel("Precision"), 2, 0)
        self.precision_combo = QComboBox()
        for value in PRECISION_OPTIONS:
            label = {"auto": "Auto (recommended)", "4bit": "4-bit (low VRAM)",
                     "bf16": "bfloat16 (13 GB+ VRAM)", "cpu": "CPU (very slow)"}
            self.precision_combo.addItem(label[value], value)
        form.addWidget(self.precision_combo, 2, 1)

        form.addWidget(QLabel("Seed"), 2, 2)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(-1, 2_147_483_647)
        self.seed_spin.setSpecialValueText("Random")
        form.addWidget(self.seed_spin, 2, 3)

        self.style_toggle = QCheckBox("Use the approved line-art stroke reference")
        self.style_toggle.setToolTip(
            "The customer photograph defines the people and composition; a figure-free "
            "sample of the approved illustration defines line weight and curve style.")
        form.addWidget(self.style_toggle, 2, 0, 1, 4)

        self.keep_loaded = QCheckBox("Keep the model loaded between illustrations")
        self.keep_loaded.setToolTip(
            "Faster repeated generations. Disable it to release VRAM after each drawing.")
        form.addWidget(self.keep_loaded, 3, 0, 1, 4)

        self.quality_toggle = QCheckBox("Check every drawing and repair it before 3D")
        self.quality_toggle.setToolTip(
            "Measures line weight, clothing surfaces, contours, stray lines and "
            "background ink; repairs them and regenerates up to twice when a "
            "problem remains.")
        form.addWidget(self.quality_toggle, 4, 0, 1, 4)
        self.clean_toggle = QCheckBox("Keep clothing surfaces empty (no folds or seams)")
        form.addWidget(self.clean_toggle, 5, 0, 1, 4)
        self.bold_toggle = QCheckBox("Thicken lines that are too thin")
        form.addWidget(self.bold_toggle, 6, 0, 1, 4)
        self.vision_toggle = QCheckBox(
            "Second check with a local vision model (nothing is uploaded)")
        self.vision_toggle.setToolTip(
            "An optional 7 GB model that compares the drawing with the photograph. "
            "Without it the local pixel checks alone decide.")
        form.addWidget(self.vision_toggle, 7, 0, 1, 3)
        self.vision_button = make_button("Install checker", "ghost")
        self.vision_button.setToolTip(
            "Downloads Qwen2.5-VL-3B from Hugging Face into this computer's "
            "LineForge folder. It runs locally; no drawing is sent anywhere.")
        self.vision_button.clicked.connect(self._install_vision)
        form.addWidget(self.vision_button, 7, 3)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        layout.addWidget(settings_frame)

        self.save_settings_button = make_button("Save settings", "ghost")
        self.save_settings_button.clicked.connect(self._save_settings)
        layout.addWidget(self.save_settings_button, 0, Qt.AlignRight)

        # ---- progress and actions -----------------------------------------
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        self.action_status = QLabel("")
        self.action_status.setObjectName("hint")
        self.action_status.setWordWrap(True)
        layout.addWidget(self.action_status)

        self.preview = QLabel("")
        self.preview.setFixedHeight(190)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setObjectName("card")
        self.preview.setVisible(False)
        layout.addWidget(self.preview)

        layout.addStretch(1)

        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.install_button = make_button("Download model", "accent")
        self.install_button.clicked.connect(self._install)
        buttons.addWidget(self.install_button)

        self.check_button = make_button("Check installation", "ghost")
        self.check_button.clicked.connect(self._refresh)
        buttons.addWidget(self.check_button)

        self.test_button = make_button("Test generator", "ghost")
        self.test_button.clicked.connect(self._test)
        buttons.addWidget(self.test_button)

        self.remove_button = make_button("Remove model", "ghost")
        self.remove_button.clicked.connect(self._remove)
        buttons.addWidget(self.remove_button)

        self.reset_button = make_button("Reset settings", "ghost")
        self.reset_button.clicked.connect(self._reset)
        buttons.addWidget(self.reset_button)

        buttons.addStretch(1)
        self.close_button = make_button("Close", "ghost")
        self.close_button.clicked.connect(self.accept)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

    # ------------------------------------------------------------------ data
    def _populate(self) -> None:
        settings = self.service.settings
        spec = model_spec(settings.model_id)
        self.model_combo_items = [(m.id, m.name) for m in MODEL_CATALOG.values()]
        self.model_combo.setCurrentIndex(
            max(0, self.model_combo.findData(settings.model_id)))
        self.resolution_combo.setCurrentIndex(
            max(0, self.resolution_combo.findData(settings.resolution)))
        self.steps_spin.setValue(max(1, min(12, settings.steps)))
        self.precision_combo.setCurrentIndex(
            max(0, self.precision_combo.findData(settings.precision)))
        self.seed_spin.setValue(settings.seed)
        self.style_toggle.setChecked(settings.use_style_references)
        self.keep_loaded.setChecked(settings.keep_model_loaded)
        self.quality_toggle.setChecked(settings.quality_gate)
        self.clean_toggle.setChecked(settings.clean_garments)
        self.bold_toggle.setChecked(settings.bolden_lines)
        self.vision_toggle.setChecked(settings.vision_review)
        try:
            from core.local_ai import vision as _vision
            installed = _vision.vision_installed()
        except Exception:  # noqa: BLE001
            installed = False
        self.vision_button.setText("Checker installed" if installed else "Install checker")
        self.vision_button.setEnabled(not installed)
        self.steps_spin.setToolTip(
            f"{spec.name} is distilled for {spec.steps} steps.")

    def _refresh(self) -> None:
        status = self.service.status()
        self.badge.set_state(status.badge, "ok" if status.ready else "warn")
        self.provider_value.setText("Local AI · runs on this computer · free")
        self.model_value.setText(
            f"{status.model_name}  ·  {status.model_id}")
        model = self.service.model_status()
        self.install_value.setText(
            f"{model.label}  ·  {model.size_gb:.1f} GB on disk  ·  "
            f"{status.model_path}")
        self.license_value.setText(
            f"{status.license}  ·  commercial use: "
            f"{'allowed' if status.commercial_use else 'NOT allowed'}")
        self.gpu_value.setText(status.gpu or "No CUDA GPU detected")
        self.memory_value.setText(
            f"VRAM {status.vram_gb:.1f} GB  ·  system RAM {status.ram_gb:.1f} GB")
        self.precision_value.setText(
            f"{status.precision}  ·  {'GPU (CUDA)' if status.gpu_available else 'CPU fallback'}")
        self.path_value.setText(status.model_path)
        self.path_value.setToolTip(status.model_path)
        self.message_label.setText(status.message)
        installed = model.installed
        self.install_button.setText("Resume download" if model.state.value == "partial"
                                    else ("Reinstall model" if installed else "Download model"))
        self.test_button.setEnabled(installed and not self._busy)
        self.remove_button.setEnabled(installed and not self._busy)
        self.check_button.setEnabled(not self._busy)
        self.install_button.setEnabled(not self._busy)

    def _save_settings(self) -> None:
        settings = LocalAISettings.from_dict(self.service.settings.to_dict())
        settings.model_id = str(self.model_combo.currentData() or settings.model_id)
        settings.resolution = int(self.resolution_combo.currentData())
        settings.steps = int(self.steps_spin.value())
        settings.precision = str(self.precision_combo.currentData())
        settings.seed = int(self.seed_spin.value())
        settings.use_style_references = self.style_toggle.isChecked()
        settings.keep_model_loaded = self.keep_loaded.isChecked()
        settings.quality_gate = self.quality_toggle.isChecked()
        settings.clean_garments = self.clean_toggle.isChecked()
        settings.bolden_lines = self.bold_toggle.isChecked()
        settings.vision_review = self.vision_toggle.isChecked()
        self.service.save_settings(settings)
        self.action_status.setText("Generation settings saved.")
        self._refresh()

    # ------------------------------------------------------------------ actions
    def _set_busy(self, busy: bool, message: str = "") -> None:
        self._busy = busy
        self.progress.setVisible(busy)
        if busy:
            self.progress.setValue(0)
        self.install_button.setEnabled(not busy)
        self.test_button.setEnabled(not busy and self.service.model_status().installed)
        self.remove_button.setEnabled(not busy and self.service.model_status().installed)
        self.check_button.setEnabled(not busy)
        self.save_settings_button.setEnabled(not busy)
        if message:
            self.action_status.setText(message)

    def _install_vision(self) -> None:
        """Download the optional local vision checker (explicit, offline after)."""
        from core.local_ai import vision

        if vision.vision_installed():
            self.action_status.setText("The vision checker is already installed and runs locally.")
            return
        answer = QMessageBox.question(
            self, "Download the vision checker",
            "This downloads about 7 GB (Qwen2.5-VL-3B, Apache-2.0) once from "
            "Hugging Face into your LineForge model folder and then runs entirely "
            "on this computer. No photograph is uploaded. Continue?")
        if answer != QMessageBox.Yes:
            return
        self._set_busy(True, "Downloading the vision checker…")

        class _Worker(QThread):
            done = Signal(str)

            def run(self) -> None:  # noqa: D401 - QThread
                try:
                    vision.it_download(vision.vision_directory())
                    self.done.emit("")
                except Exception as exc:  # noqa: BLE001
                    self.done.emit(f"{type(exc).__name__}: {exc}")

        worker = _Worker(self)
        self._vision_worker = worker

        def finished(error: str) -> None:
            self._set_busy(False)
            self.action_status.setText(
                "Vision checker installed; it now runs locally." if not error
                else f"Vision checker download failed: {error}")

        worker.done.connect(finished)
        worker.start()

    def _install(self) -> None:
        if self._install_worker is not None and self._install_worker.isRunning():
            return
        self._set_busy(True, "Starting the model download…")
        worker = ModelInstallWorker(self.service, self)
        worker.progress.connect(self._on_install_progress)
        worker.success.connect(self._on_install_success)
        worker.failure.connect(self._on_install_failure)
        worker.finished.connect(self._on_install_finished)
        self._install_worker = worker
        worker.start()

    def _on_install_progress(self, value: int, message: str) -> None:
        self.progress.setValue(int(value))
        self.action_status.setText(message)

    def _on_install_success(self, _status) -> None:
        self.action_status.setText(
            "Model installed and verified. Local AI generation is ready.")
        self._set_busy(False)
        self._refresh()

    def _on_install_failure(self, message: str) -> None:
        self._set_busy(False)
        self.action_status.setText(message)
        self._refresh()

    def _on_install_finished(self) -> None:
        self._install_worker = None
        if self._busy:
            self._set_busy(False)

    def _test(self) -> None:
        if self._test_worker is not None and self._test_worker.isRunning():
            return
        self.preview.setVisible(False)
        self._set_busy(True, "Loading the model and generating a small test drawing…")
        worker = LocalTestWorker(self.service, self)
        worker.progress.connect(self._on_test_progress)
        worker.success.connect(self._on_test_success)
        worker.failure.connect(self._on_test_failure)
        worker.finished.connect(self._on_test_finished)
        self._test_worker = worker
        worker.start()

    def _on_test_progress(self, value: int, message: str) -> None:
        self.progress.setValue(int(value))
        self.action_status.setText(message)

    def _on_test_success(self, result: GeneratedIllustration) -> None:
        self._set_busy(False)
        self.action_status.setText(
            f"Test passed in {result.duration_s:.1f} s · {result.width}×{result.height} "
            f"· seed {result.seed} · {result.precision} on {result.device}. "
            "The local model generated a real illustration."
        )
        try:
            rgb = result.image[:, :, ::-1].copy()
            h, w = rgb.shape[:2]
            image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            pix = QPixmap.fromImage(image).scaledToHeight(
                180, Qt.SmoothTransformation)
            self.preview.setPixmap(pix)
            self.preview.setVisible(True)
        except Exception:  # noqa: BLE001 - the result is already reported
            pass
        self._refresh()

    def _on_test_failure(self, message: str) -> None:
        self._set_busy(False)
        self.action_status.setText(message)
        QMessageBox.warning(self, "Local generator test failed", message)
        self._refresh()

    def _on_test_finished(self) -> None:
        self._test_worker = None

    def _remove(self) -> None:
        answer = QMessageBox.question(
            self, "Remove local model",
            "Delete the downloaded model weights? The application and existing "
            "projects are not deleted. You can download the model again at any time.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        try:
            self.service.remove_model()
            self.action_status.setText("The local model was removed.")
        except Exception as exc:  # noqa: BLE001
            self.action_status.setText(str(exc))
        self._refresh()

    def _reset(self) -> None:
        settings = self.service.settings
        settings.resolution = 1024
        settings.steps = model_spec(settings.model_id).steps
        settings.guidance = model_spec(settings.model_id).guidance
        settings.seed = -1
        settings.precision = "auto"
        settings.use_style_references = True
        settings.keep_model_loaded = True
        self.service.save_settings(settings)
        self._populate()
        self.action_status.setText("Generation settings reset to the recommended values.")
        self._refresh()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        running = [w for w in (self._install_worker, self._test_worker)
                   if w is not None and w.isRunning()]
        if running and self._install_worker in running:
            answer = QMessageBox.question(
                self, "Model download still running",
                "Stop waiting for the download? The partial files are kept and the "
                "download resumes next time. The transfer itself may take a moment "
                "to stop in the background.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                event.ignore()
                return
        for worker in running:
            worker.cancel()
            # A blocking Hugging Face transfer cannot be cancelled cooperatively.
            # Terminate only after the user explicitly chose to stop waiting; the
            # partial files stay on disk and are resumed later.
            if not worker.wait(2500):
                worker.terminate()
                worker.wait(1500)
        event.accept()


# The rest of the application refers to this shorter name.
AISettingsDialog = LocalAISettingsDialog
