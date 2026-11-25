"""Lightweight, dependency-free 3D viewport rendered with QPainter.

It displays the *actual* exported mesh (same vertices/faces), shaded with a
painter's algorithm and optional wireframe. This avoids a VTK/PyVista runtime
dependency while remaining responsive for the ~10k-30k triangle models.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from . import theme


class ModelViewer(QWidget):
    cameraChanged = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 360)
        self.setMouseTracking(True)
        self._vertices: np.ndarray | None = None
        self._faces: np.ndarray | None = None
        self._normals: np.ndarray | None = None
        self._edges: np.ndarray | None = None
        self._center = np.zeros(3)
        self._extent = np.ones(3)
        self._dims = (0.0, 0.0, 0.0)
        self._yaw = -26.0
        self._pitch = 14.0
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self._wireframe = False
        self._solid = True
        self._show_dimensions = True
        self._drag = None
        self._last = QPointF()

    # ------------------------------------------------------------------ data
    def set_mesh(self, mesh, width: float = 0.0, height: float = 0.0,
                 depth: float = 0.0) -> None:
        if mesh is None or len(getattr(mesh, "faces", [])) == 0:
            self.clear()
            return
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        self._vertices = verts
        self._faces = faces
        normals = np.asarray(mesh.face_normals, dtype=np.float64)
        self._normals = np.nan_to_num(normals, nan=0.0)
        try:
            self._edges = np.asarray(mesh.edges_unique, dtype=np.int64)
        except Exception:  # noqa: BLE001
            self._edges = None
        bounds = mesh.bounds
        self._center = (bounds[0] + bounds[1]) / 2.0
        ext = bounds[1] - bounds[0]
        self._extent = np.maximum(ext, 1e-3)
        self._dims = (float(width or ext[0]), float(height or ext[1]), float(depth or ext[2]))
        self.update()

    def clear(self) -> None:
        self._vertices = self._faces = self._normals = self._edges = None
        self.update()

    def has_mesh(self) -> bool:
        return self._vertices is not None and len(self._vertices) > 0

    def set_wireframe(self, enabled: bool) -> None:
        self._wireframe = bool(enabled)
        self.update()

    def set_solid(self, enabled: bool) -> None:
        self._solid = bool(enabled)
        self.update()

    def set_dimensions_visible(self, enabled: bool) -> None:
        self._show_dimensions = bool(enabled)
        self.update()

    # ------------------------------------------------------------------ camera
    def front_view(self) -> None:
        self._yaw, self._pitch, self._zoom, self._pan = 0.0, 0.0, 1.0, QPointF(0, 0)
        self.update()
        self.cameraChanged.emit()

    def side_view(self) -> None:
        self._yaw, self._pitch, self._zoom, self._pan = 90.0, 0.0, 1.0, QPointF(0, 0)
        self.update()
        self.cameraChanged.emit()

    def perspective_view(self) -> None:
        self._yaw, self._pitch, self._zoom, self._pan = -26.0, 14.0, 1.0, QPointF(0, 0)
        self.update()
        self.cameraChanged.emit()

    def reset_camera(self) -> None:
        self.perspective_view()

    # ------------------------------------------------------------------ render
    def _matrix(self) -> np.ndarray:
        yaw = math.radians(self._yaw)
        pitch = math.radians(self._pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return ry @ rx

    def _projection(self) -> tuple[np.ndarray, float, float, float]:
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        scale = min(self.width(), self.height()) * 0.66 / float(np.max(self._extent))
        scale *= self._zoom
        cx = center.x() + self._pan.x()
        cy = center.y() + self._pan.y()
        return np.array([[cx, cy]]), scale, cx, cy

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        bg = QLinearGradient(0, 0, 0, self.height())
        bg.setColorAt(0, QColor("#0E1219"))
        bg.setColorAt(1, QColor("#090C11"))
        p.fillRect(self.rect(), bg)

        if not self.has_mesh():
            self._paint_empty(p)
            p.end()
            return

        R = self._matrix()
        verts = (self._vertices - self._center) @ R.T
        origin, scale, cx, cy = self._projection()
        sx = cx + verts[:, 0] * scale
        sy = cy - verts[:, 1] * scale
        screen = np.column_stack([sx, sy])
        depth = verts[:, 2]

        faces = self._faces
        tris = screen[faces]
        face_depth = depth[faces].mean(axis=1)
        normals = self._normals @ R.T
        visible = normals[:, 2] > 0.015
        light = np.array([-0.35, 0.55, 0.80])
        light = light / np.linalg.norm(light)
        intensity = 0.34 + 0.66 * np.clip(normals @ light, 0.0, 1.0)
        levels = 14
        buckets = np.clip((intensity * levels).astype(int), 0, levels - 1)

        # Painter's algorithm: far triangles first.
        order = np.argsort(face_depth)
        order = order[visible[order]]
        paths = [QPainterPath() for _ in range(levels)]
        for idx in order:
            tri = tris[idx]
            b = buckets[idx]
            path = paths[b]
            path.moveTo(tri[0, 0], tri[0, 1])
            path.lineTo(tri[1, 0], tri[1, 1])
            path.lineTo(tri[2, 0], tri[2, 1])
            path.closeSubpath()

        if self._solid:
            base = QColor(226, 219, 205)
            for level, path in enumerate(paths):
                if path.isEmpty():
                    continue
                f = 0.30 + 0.70 * (level + 0.5) / levels
                color = QColor(int(base.red() * f), int(base.green() * f),
                               int(base.blue() * f))
                p.setPen(QPen(color, 0.4))
                p.setBrush(color)
                p.drawPath(path)

        if (self._wireframe or not self._solid) and self._edges is not None:
            p.setPen(QPen(QColor(242, 178, 92, 58), 0.55))
            wire = QPainterPath()
            for a, b in self._edges:
                wire.moveTo(screen[a, 0], screen[a, 1])
                wire.lineTo(screen[b, 0], screen[b, 1])
            p.setBrush(Qt.NoBrush)
            p.drawPath(wire)

        if self._show_dimensions:
            self._paint_dimensions(p, R, origin, scale, cx, cy)

        # caption
        p.setPen(QColor(theme.MUTED))
        p.setFont(QFont("Segoe UI", 8))
        p.drawText(QRectF(16, self.height() - 28, 320, 18),
                   Qt.AlignLeft | Qt.AlignVCenter,
                   f"{len(faces):,} triangles  ·  millimetres  ·  drag to orbit")
        p.end()

    def _paint_dimensions(self, p: QPainter, R, origin, scale, cx, cy) -> None:
        lo = -self._extent / 2.0
        hi = self._extent / 2.0
        corners = np.array([
            [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
        ])
        proj = corners @ R.T
        pts = np.column_stack([cx + proj[:, 0] * scale, cy - proj[:, 1] * scale])
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                 (0, 4), (1, 5), (2, 6), (3, 7)]
        p.setPen(QPen(QColor(130, 180, 255, 55), 0.8, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        for a, b in edges:
            p.drawLine(QPointF(*pts[a]), QPointF(*pts[b]))
        w, h, d = self._dims
        card = QRectF(self.width() - 238, 18, 220, 54)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(12, 16, 22, 190))
        p.drawRoundedRect(card, 9, 9)
        p.setPen(QColor(140, 150, 165, 220))
        p.setFont(QFont("Segoe UI", 7, QFont.DemiBold))
        p.drawText(card.adjusted(12, 7, -12, -28), Qt.AlignLeft, "WIDTH × HEIGHT × DEPTH")
        p.setPen(QColor(230, 235, 242, 235))
        p.setFont(QFont("Segoe UI", 10, QFont.DemiBold))
        p.drawText(card.adjusted(12, 22, -12, -6), Qt.AlignLeft,
                   f"{w:.1f} × {h:.1f} × {d:.1f} mm")

    def _paint_empty(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2 - 24
        p.setPen(QPen(QColor(130, 180, 255, 70), 1.0))
        p.setBrush(Qt.NoBrush)
        s = 72
        front = QRectF(cx - s / 2, cy - s / 2, s, s)
        p.drawRect(front)
        p.drawRect(front.translated(24, -20))
        for a, b in (((front.topLeft()), (front.topLeft() + QPointF(24, -20))),
                     ((front.topRight()), (front.topRight() + QPointF(24, -20))),
                     ((front.bottomLeft()), (front.bottomLeft() + QPointF(24, -20))),
                     ((front.bottomRight()), (front.bottomRight() + QPointF(24, -20)))):
            p.drawLine(a, b)
        p.setPen(QColor(theme.TEXT))
        p.setFont(QFont("Segoe UI", 13, QFont.DemiBold))
        p.drawText(QRectF(0, cy + s, w, 28), Qt.AlignHCenter, "No 3D model yet")
        p.setPen(QColor(theme.MUTED))
        p.setFont(QFont("Segoe UI", 10))
        p.drawText(QRectF(0, cy + s + 28, w, 24), Qt.AlignHCenter,
                   "Generate a continuous line to build the printable mesh")

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._drag = "orbit"
        elif event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._drag = "pan"
        self._last = event.position()
        if self._drag == "orbit":
            self.setCursor(Qt.ClosedHandCursor)
        elif self._drag == "pan":
            self.setCursor(Qt.SizeAllCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._drag:
            return
        delta = event.position() - self._last
        self._last = event.position()
        if self._drag == "orbit":
            self._yaw += delta.x() * 0.55
            self._pitch = max(-89.0, min(89.0, self._pitch + delta.y() * 0.45))
        else:
            self._pan += delta
        self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        self._drag = None
        self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, _event: QMouseEvent) -> None:
        self.reset_camera()

    def wheelEvent(self, event: QWheelEvent) -> None:
        steps = event.angleDelta().y() / 120.0
        if abs(steps) < 0.01:
            return
        self._zoom = max(0.25, min(7.0, self._zoom * math.pow(1.15, steps)))
        self.update()
