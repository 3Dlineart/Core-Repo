"""Large, zoomable 2D workspace: photograph, generated line and split compare."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from core.image_processing import SUPPORTED_EXTENSIONS
from . import theme


class PreviewCanvas(QWidget):
    imageDropped = Signal(str)
    viewChanged = Signal(float)
    compareMoved = Signal(float)
    # (points in illustration pixels, brush radius in illustration pixels)
    eraseRequested = Signal(object, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 360)
        self.setCursor(Qt.ArrowCursor)

        self._image: QImage | None = None
        self._path: QPainterPath | None = None
        self._kind_paths: dict[int, QPainterPath] = {}
        self._part_paths: list[QPainterPath] = []
        self._line_widths_mm: tuple[float, float, float] = (0.9, 0.9, 0.8)
        self._model_width_mm: float = 100.0
        self._point_count = 0
        self._mode = "line"
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self._fit_scale = 1.0
        self._compare = 0.5
        self._drag_pan = False
        self._drag_compare = False
        self._last_mouse = QPointF()
        self._line_color = QColor("#000000")
        self._empty_hover = False
        self._erase_mode = False
        self._erasing = False
        self._erase_points: list[QPointF] = []
        self._erase_radius = 11.0

    # ------------------------------------------------------------------ data
    def set_image(self, image: QImage | None) -> None:
        self._image = image.copy() if image is not None else None
        self.fit_to_view()
        self.update()

    def has_image(self) -> bool:
        return self._image is not None

    def set_path(self, points: np.ndarray | None, kinds: np.ndarray | None = None,
                 widths_mm: tuple[float, float, float] | None = None,
                 model_width_mm: float | None = None,
                 parts: list[np.ndarray] | None = None) -> None:
        self._path = None
        self._kind_paths = {}
        self._part_paths = []
        self._point_count = 0
        if widths_mm is not None:
            self._line_widths_mm = tuple(float(v) for v in widths_mm)  # type: ignore[assignment]
        if model_width_mm is not None and model_width_mm > 0:
            self._model_width_mm = float(model_width_mm)
        if points is not None and len(points) >= 2:
            path = QPainterPath()
            path.moveTo(float(points[0, 0]), float(points[0, 1]))
            for x, y in points[1:]:
                path.lineTo(float(x), float(y))
            self._path = path
            self._point_count = int(len(points))
            for part in parts or []:
                if part is None or len(part) < 2:
                    continue
                sub = QPainterPath()
                sub.moveTo(float(part[0][0]), float(part[0][1]))
                for x, y in part[1:]:
                    sub.lineTo(float(x), float(y))
                self._part_paths.append(sub)
            if kinds is not None and len(kinds) == len(points):
                labels = np.asarray(kinds, dtype=np.uint8)
                runs: list[tuple[int, int, int]] = []
                start = 0
                for i in range(1, len(labels)):
                    if labels[i] != labels[i - 1]:
                        runs.append((int(labels[i - 1]), start, i))
                        start = i
                runs.append((int(labels[-1]), start, len(labels)))
                for kind, a, b in runs:
                    sub = self._kind_paths.setdefault(kind, QPainterPath())
                    a0 = max(0, a - 1)
                    sub.moveTo(float(points[a0, 0]), float(points[a0, 1]))
                    for x, y in points[a0 + 1:b]:
                        sub.lineTo(float(x), float(y))
        self.update()

    def set_line_widths(self, widths_mm: tuple[float, float, float],
                        model_width_mm: float | None = None) -> None:
        self._line_widths_mm = tuple(float(v) for v in widths_mm)  # type: ignore[assignment]
        if model_width_mm is not None and model_width_mm > 0:
            self._model_width_mm = float(model_width_mm)
        self.update()

    def set_mode(self, mode: str) -> None:
        if mode not in ("original", "line", "compare"):
            return
        self._mode = mode
        self.update()

    def mode(self) -> str:
        return self._mode

    def set_compare(self, position: float) -> None:
        self._compare = max(0.04, min(0.96, float(position)))
        self.update()

    def set_empty_hover(self, hover: bool) -> None:
        self._empty_hover = hover
        self.update()

    def set_erase_mode(self, enabled: bool) -> None:
        """Turn the canvas into a local eraser for the illustration."""
        self._erase_mode = bool(enabled)
        self._erasing = False
        self._erase_points.clear()
        if self._erase_mode:
            self.set_mode("line")
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        self.update()

    def erase_mode(self) -> bool:
        return self._erase_mode

    def _to_image_point(self, pos: QPointF) -> QPointF:
        target = self._image_rect()
        if self._image is None or target.width() <= 0:
            return QPointF(0, 0)
        sx = target.width() / max(1, self._image.width())
        return QPointF((pos.x() - target.left()) / sx,
                       (pos.y() - target.top()) / max(1e-6, sx))

    # ------------------------------------------------------------------ view
    def fit_to_view(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self.update()
        self.viewChanged.emit(1.0)

    def zoom_in(self) -> None:
        self._set_zoom(self._zoom * 1.25)

    def zoom_out(self) -> None:
        self._set_zoom(self._zoom / 1.25)

    def _set_zoom(self, zoom: float, anchor: QPointF | None = None) -> None:
        zoom = max(0.2, min(14.0, zoom))
        if abs(zoom - self._zoom) < 1e-6 or self._image is None:
            return
        anchor = anchor or QPointF(self.width() / 2, self.height() / 2)
        center = QPointF(self.width() / 2, self.height() / 2)
        if self._fit_scale <= 0:
            self._fit_scale = 1.0
        u = (anchor - center - self._pan) / (self._fit_scale * self._zoom)
        self._zoom = zoom
        self._pan = anchor - center - u * (self._fit_scale * self._zoom)
        self.update()
        self.viewChanged.emit(self._zoom)

    def _image_rect(self) -> QRectF:
        if self._image is None:
            return QRectF()
        iw, ih = self._image.width(), self._image.height()
        avail_w = max(80.0, self.width() - 76.0)
        avail_h = max(80.0, self.height() - 76.0)
        self._fit_scale = min(avail_w / iw, avail_h / ih)
        s = self._fit_scale * self._zoom
        cx = self.width() / 2.0 + self._pan.x()
        cy = self.height() / 2.0 + self._pan.y()
        return QRectF(cx - iw * s / 2.0, cy - ih * s / 2.0, iw * s, ih * s)

    # ------------------------------------------------------------------ paint
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        bg = QLinearGradient(0, 0, 0, self.height())
        bg.setColorAt(0, QColor("#0D1117"))
        bg.setColorAt(1, QColor("#090C11"))
        p.fillRect(self.rect(), bg)

        if self._image is None:
            self._paint_empty(p)
            p.end()
            return

        target = self._image_rect()
        radius = 10.0
        # soft shadow behind the sheet
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 90))
        p.drawRoundedRect(target.adjusted(-4, 6, 6, 10), radius + 3, radius + 3)

        clip = QPainterPath()
        clip.addRoundedRect(target, radius, radius)
        p.save()
        p.setClipPath(clip)

        if self._mode in ("original", "compare"):
            p.drawImage(target, self._image)
        if self._mode == "line":
            p.fillRect(target, QColor("#FFFFFF"))
        elif self._mode == "compare":
            divider_x = target.left() + target.width() * self._compare
            p.fillRect(QRectF(divider_x, target.top(),
                              target.right() - divider_x, target.height()),
                       QColor("#FFFFFF"))

        # The line sheet is always drawn first; in compare mode it is clipped to
        # the right of the divider so the photograph remains visible on the left.
        if self._path is not None and self._mode in ("line", "compare"):
            if self._mode == "compare":
                divider_x = target.left() + target.width() * self._compare
                p.save()
                p.setClipRect(QRectF(divider_x, target.top(),
                                     target.right() - divider_x, target.height()))
                self._paint_line(p, target)
                p.restore()
            else:
                self._paint_line(p, target)

        if self._erase_mode and self._erase_points:
            sx = target.width() / max(1, self._image.width())
            brush = max(4.0, self._erase_radius * 2.0 * sx)
            pen = QPen(QColor(242, 120, 92, 190), brush)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            poly = QPolygonF([QPointF(target.left() + pt.x() * sx,
                                      target.top() + pt.y() * sx)
                              for pt in self._erase_points])
            if len(poly) == 1:
                p.drawPoint(poly[0])
            else:
                p.drawPolyline(poly)

        p.restore()

        # sheet border
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(18, 22, 28, 45), 1))
        p.drawRoundedRect(target, radius, radius)

        if self._mode == "compare":
            self._paint_compare_overlay(p, target)
        elif self._mode == "original":
            self._pill(p, QRectF(target.left() + 12, target.top() + 12, 82, 24), "ORIGINAL")
        else:
            self._pill(p, QRectF(target.right() - 100, target.top() + 12, 88, 24),
                       f"LINEFORGE · {self._zoom:.1f}×" if self._zoom > 1.05 else "LINEFORGE")

        if (self._path is None and not self._part_paths
                and self._mode != "original"):
            p.setPen(QColor(theme.MUTED))
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(QRectF(target.left(), target.bottom() + 10, target.width(), 22),
                       Qt.AlignHCenter | Qt.AlignTop, "Generating line…")
        p.end()

    def _paint_line(self, p: QPainter, target: QRectF) -> None:
        if (self._path is None and not self._kind_paths
                and not self._part_paths) or self._image is None:
            return
        iw = max(1, self._image.width())
        sx = target.width() / iw
        if sx <= 0:
            return
        p.save()
        p.translate(target.topLeft())
        p.scale(sx, sx)
        if self._part_paths:
            art_width = max(0.01, self._model_width_mm)
            bbox = self._path.boundingRect() if self._path is not None else QRectF()
            art_span_px = max(1.0, bbox.width())
            width_px = max(0.9 / sx, self._line_widths_mm[2] / art_width * art_span_px)
            pen = QPen(self._line_color, width_px)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen)
            for part in self._part_paths:
                p.drawPath(part)
        elif self._kind_paths:
            art_width = max(0.01, self._model_width_mm)
            bbox = self._path.boundingRect() if self._path is not None else QRectF()
            art_span_px = max(1.0, bbox.width())
            # Draw fine connectors first, then increasingly important strokes.
            for kind in (0, 1, 2):
                path = self._kind_paths.get(kind)
                if path is None:
                    continue
                physical = max(0.1, self._line_widths_mm[kind])
                # Model width applies to the path's bounding box, not to the
                # photograph's margins.  Using the full image width here made
                # thick and thin copies of the same stroke look different.
                width_px = max(0.8 / sx, physical / art_width * art_span_px)
                pen = QPen(self._line_color, width_px)
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                p.setPen(pen)
                p.drawPath(path)
        else:
            # Fallback for a path opened without hierarchy metadata.
            base_width = max(0.75, 1.5 / sx)
            pen = QPen(self._line_color, base_width)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen)
            p.drawPath(self._path)
        p.restore()

    def _paint_compare_overlay(self, p: QPainter, target: QRectF) -> None:
        x = target.left() + target.width() * self._compare
        p.setPen(QPen(QColor(255, 255, 255, 140), 1))
        p.drawLine(QPointF(x, target.top()), QPointF(x, target.bottom()))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#F2B25C"))
        p.drawEllipse(QPointF(x, target.center().y()), 12, 12)
        p.setBrush(QColor("#151A21"))
        p.drawEllipse(QPointF(x, target.center().y()), 8, 8)
        p.setPen(QPen(QColor("#F2B25C"), 1.2))
        for dx in (-2.5, 2.5):
            p.drawLine(QPointF(x + dx, target.center().y() - 3),
                       QPointF(x + dx, target.center().y() + 3))
        self._pill(p, QRectF(target.left() + 12, target.top() + 12, 82, 24), "ORIGINAL")
        self._pill(p, QRectF(target.right() - 92, target.top() + 12, 80, 24), "LINE")

    def _pill(self, p: QPainter, rect: QRectF, text: str) -> None:
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(10, 13, 18, 165))
        p.drawRoundedRect(rect, 12, 12)
        p.setPen(QColor(200, 208, 220, 220))
        p.setFont(QFont("Segoe UI", 8, QFont.DemiBold))
        p.drawText(rect, Qt.AlignCenter, text)

    def _paint_empty(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        rect = QRectF(w * 0.5 - 260, h * 0.5 - 210, 520, 420)
        p.setPen(QPen(QColor(255, 255, 255, 22), 1, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(rect, 18, 18)

        # a loose continuous-line face, drawn faintly
        p.save()
        p.translate(rect.center().x(), rect.center().y() - 46)
        p.scale(1.15, 1.15)
        path = QPainterPath(QPointF(-96, 52))
        path.cubicTo(-112, -30, -64, -92, -10, -92)
        path.cubicTo(46, -92, 100, -38, 92, 34)
        path.cubicTo(86, 96, 32, 118, -10, 112)
        path.cubicTo(-46, 106, -72, 84, -96, 52)
        path.moveTo(-48, -6)
        path.cubicTo(-38, -20, -22, -22, -14, -8)
        path.cubicTo(-8, 2, -16, 10, -28, 10)
        path.cubicTo(-40, 10, -50, 2, -48, -6)
        path.moveTo(22, -8)
        path.cubicTo(30, -22, 46, -22, 54, -6)
        path.cubicTo(58, 2, 52, 10, 40, 10)
        path.cubicTo(28, 10, 20, 2, 22, -8)
        path.moveTo(-4, -8)
        path.cubicTo(-10, 16, -16, 34, -2, 40)
        path.cubicTo(4, 42, 10, 50, 4, 56)
        path.moveTo(-38, 72)
        path.cubicTo(-16, 86, 18, 84, 40, 68)
        pen = QPen(QColor(242, 178, 92, 110 if self._empty_hover else 80), 1.4)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.drawPath(path)
        p.restore()

        p.setPen(QColor(theme.TEXT))
        p.setFont(QFont("Segoe UI", 15, QFont.DemiBold))
        p.drawText(QRectF(rect.left(), rect.center().y() + 92, rect.width(), 28),
                   Qt.AlignHCenter, "Drop a photograph to begin")
        p.setPen(QColor(theme.MUTED))
        p.setFont(QFont("Segoe UI", 10))
        p.drawText(QRectF(rect.left(), rect.center().y() + 124, rect.width(), 38),
                   Qt.AlignHCenter | Qt.TextWordWrap,
                   "JPG  ·  PNG  ·  WEBP  ·  BMP    —    or use Import photo")

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._image is None:
            return
        if self._erase_mode and event.button() == Qt.LeftButton:
            self._erasing = True
            self._erase_points = [self._to_image_point(event.position())]
            self.update()
            return
        if event.button() == Qt.LeftButton:
            target = self._image_rect()
            divider_x = target.left() + target.width() * self._compare
            if self._mode == "compare" and abs(event.position().x() - divider_x) < 16:
                self._drag_compare = True
                self.setCursor(Qt.SizeHorCursor)
            else:
                self._drag_pan = True
                self._last_mouse = event.position()
                self.setCursor(Qt.ClosedHandCursor)
        elif event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._drag_pan = True
            self._last_mouse = event.position()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._erasing and self._image is not None:
            point = self._to_image_point(event.position())
            if (not self._erase_points
                    or (point - self._erase_points[-1]).manhattanLength() > 1.0):
                self._erase_points.append(point)
                self.update()
            return
        if self._drag_compare and self._image is not None:
            target = self._image_rect()
            if target.width() > 0:
                pos = (event.position().x() - target.left()) / target.width()
                self.set_compare(pos)
                self.compareMoved.emit(self._compare)
            return
        if self._drag_pan:
            delta = event.position() - self._last_mouse
            self._pan += delta
            self._last_mouse = event.position()
            self.update()
            return
        if self._erase_mode:
            self.setCursor(Qt.CrossCursor)
            return
        if self._image is not None and self._mode == "compare":
            target = self._image_rect()
            divider_x = target.left() + target.width() * self._compare
            if abs(event.position().x() - divider_x) < 16:
                self.setCursor(Qt.SizeHorCursor)
                return
        self.setCursor(Qt.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._erasing:
            self._erasing = False
            points = list(self._erase_points)
            self._erase_points.clear()
            self.update()
            if points:
                self.eraseRequested.emit(points, self._erase_radius)
            return
        self._drag_pan = False
        self._drag_compare = False
        self.setCursor(Qt.CrossCursor if self._erase_mode else Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, _event: QMouseEvent) -> None:
        self.fit_to_view()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._image is None:
            return
        steps = event.angleDelta().y() / 120.0
        if abs(steps) < 0.01:
            return
        self._set_zoom(self._zoom * math.pow(1.18, steps), event.position())

    # ------------------------------------------------------------------ dnd
    def _is_image_path(self, path: str) -> bool:
        return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and self._is_image_path(url.toLocalFile()):
                    event.acceptProposedAction()
                    self.set_empty_hover(True)
                    return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.set_empty_hover(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self.set_empty_hover(False)
        for url in event.mimeData().urls():
            if url.isLocalFile() and self._is_image_path(url.toLocalFile()):
                self.imageDropped.emit(url.toLocalFile())
                event.acceptProposedAction()
                return
        event.ignore()
