"""LineForge — turn a photograph into one continuous, printable line.

Run with:  python main.py [image or .lforge project]
"""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QMessageBox

from core.appconfig import load_config
from core.local_ai import LocalAIService
from core.presets import user_data_dir
from ui import theme
from ui.main_window import MainWindow


def _setup_logging() -> Path:
    log_dir = user_data_dir()
    log_path = log_dir / "lineforge.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s  %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8", errors="replace")],
    )
    return log_path


def _make_icon() -> QIcon:
    """Load the shipped LineForge icon; fall back to a painted mark."""
    from core.assets import resource_path

    icon_file = resource_path("assets", "icon.ico")
    if icon_file.exists():
        icon = QIcon(str(icon_file))
        if not icon.isNull():
            return icon
    icon = QIcon()
    for size in (32, 64, 128, 256):
        pix = QPixmap(size, size)
        pix.fill(Qt.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#12161D"))
        p.drawRoundedRect(1, 1, size - 2, size - 2, size * 0.24, size * 0.24)
        p.setPen(QPen(QColor(theme.ACCENT), max(1.0, size * 0.055)))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(1.5, 1.5, size - 3, size - 3, size * 0.24, size * 0.24)
        path = QPainterPath()
        s = size / 36.0
        path.moveTo(9 * s, 25 * s)
        path.cubicTo(11 * s, 10 * s, 18 * s, 10 * s, 19 * s, 16 * s)
        path.cubicTo(20 * s, 22 * s, 13 * s, 26 * s, 16 * s, 13 * s)
        path.cubicTo(17.5 * s, 7 * s, 22 * s, 9 * s, 27 * s, 24 * s)
        pen = QPen(QColor(theme.ACCENT), max(1.2, size * 0.05))
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.drawPath(path)
        p.end()
        icon.addPixmap(pix)
    return icon


def _excepthook(exc_type, exc_value, exc_tb) -> None:
    message = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    logging.getLogger("LineForge").critical("Unhandled exception\n%s", message)
    app = QApplication.instance()
    if app is not None:
        QMessageBox.critical(
            None, "LineForge error",
            "An unexpected error occurred. The details were written to the LineForge log.\n\n"
            f"{exc_type.__name__}: {exc_value}",
        )


def main() -> int:
    if "--probe" in sys.argv[1:]:
        return _probe()
    log_path = _setup_logging()
    logging.getLogger("LineForge").info("Starting LineForge")
    sys.excepthook = _excepthook
    QApplication.setApplicationName("LineForge")
    QApplication.setOrganizationName("LineForge")
    from core import __version__ as app_version
    QApplication.setApplicationVersion(app_version)

    app = QApplication(sys.argv)
    app.setStyleSheet(theme.STYLESHEET)
    app.setWindowIcon(_make_icon())
    try:
        font = QFont("Segoe UI Variable Text")
        if not font.exactMatch():
            font = QFont("Segoe UI")
        font.setPointSizeF(9.5)
        app.setFont(font)
    except Exception:  # noqa: BLE001
        pass

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LineForge.Studio.1")
        except Exception:  # noqa: BLE001
            pass

    # Fully local workflow: no key, no account, no first-run credential window.
    # The local model is detected lazily; a missing model simply means the
    # classic engine is used until the owner downloads it from Local AI settings.
    local_ai_service = LocalAIService()

    window = MainWindow(ai_service=local_ai_service)
    window.show()

    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if args:
        target = args[0]
        logging.getLogger("LineForge").info("Opening %s", target)
        QTimer.singleShot(150, lambda: _open_startup(window, target))

    logging.getLogger("LineForge").info("Log file: %s", log_path)
    return app.exec()


def _probe() -> int:
    """Report importability and bundled assets without opening a window."""
    import json
    from core.assets import app_entry, resource_path

    checks = {
        "entry": str(app_entry() or ""),
        "icon": resource_path("assets", "icon.ico").exists(),
        "yunet": resource_path("assets", "models",
                               "face_detection_yunet_2023mar.onnx").exists(),
        "presets": resource_path("presets").exists(),
        "style_references": resource_path("assets", "style_references").exists(),
    }
    try:
        from core.presets import PresetManager, user_data_dir
        from core.local_ai import LocalAIService
        service = LocalAIService()
        checks.update({
            "presets_loaded": len(PresetManager().all()),
            "data_dir": str(user_data_dir()),
            "model": service.model_status().state.value,
        })
        ok = checks["presets_loaded"] > 0
    except Exception as exc:  # noqa: BLE001
        checks["error"] = f"{type(exc).__name__}: {exc}"
        ok = False
    if "--json" in sys.argv[1:]:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(
            json.dumps(checks), encoding="utf-8")
    else:
        print(json.dumps(checks))
    return 0 if ok else 1


def _open_startup(window: MainWindow, path: str) -> None:
    from pathlib import Path as _Path
    from PySide6.QtWidgets import QMessageBox as _MB
    if not _Path(path).exists():
        window._status(f"File not found: {path}")
        return
    try:
        if path.lower().endswith(".lforge"):
            window.load_project_file(path)
        else:
            window.import_image(path)
    except Exception as exc:  # noqa: BLE001
        _MB.critical(window, "Could not open file", str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
