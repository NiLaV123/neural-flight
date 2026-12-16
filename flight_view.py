"""Native perspective view. World coordinates and joint order match BirdEnv."""

from math import atan2, cos, pi, sin

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget


def rotation(axis, angle):
    a, b = (axis + 1) % 3, (axis + 2) % 3
    r = np.eye(3)
    r[a, a] = r[b, b] = cos(angle)
    r[b, a], r[a, b] = sin(angle), -sin(angle)
    return r


def attitude(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _place_wing(poly, scale, side, wrist_y, fold, cf, sf, r, shoulder, outer):
    pts = np.asarray(poly, dtype=float) * scale
    if outer and fold > 1e-4:
        lx = pts[:, 0].copy()
        dy = side * pts[:, 1] - wrist_y
        pts[:, 0] = cf * lx - sf * dy
        pts[:, 1] = side * (wrist_y + sf * lx + cf * dy)
    return pts @ r.T + shoulder


def bird_mesh(meta, j):
    """Faceted body and individual flight feathers in the bird's local frame."""
    k = meta["scale"]
    body, wing, tail = map(QColor, meta["colors"])
    has_fold = len(j) >= 11
    half_span = meta["half_span"]
    chord = meta["chord"]
    wrist_y = half_span / 3.0
    for side_idx, (side, offset) in enumerate([(1, 0), (-1, 3)]):
        flap, sweep, twist = j[offset : offset + 3]
        fold = float(j[9 + side_idx]) if has_fold else 0.0
        cf, sf = cos(fold), sin(fold)
        r = rotation(0, side * flap) @ rotation(2, side * sweep) @ rotation(1, -twist - meta["incidence"])
        shoulder = np.array(meta["shoulder"]) * [1, side, 1]
        scale = np.array([chord, side * half_span, k])
        for i in range(12):
            u, v = i / 12, (i + 1) / 12
            outer = has_fold and i >= 4
            front = 0.55 - 0.45 * u**3
            back = -0.58 - 0.25 * u**4
            strip = [
                [front, u, 0],
                [front - 0.08 * u * u, v, 0],
                [back, v + 0.026 * u, -0.018],
                [back - 0.04, u + 0.025, -0.018],
                [back + 0.09, u, -0.012],
            ]
            yield _place_wing(strip, scale, side, wrist_y, fold, cf, sf, r, shoulder, outer), wing.darker(
                100 + i * 2 + i % 2 * 4
            )
            band = [
                [front, u, 0],
                [front - 0.08 * u * u, v, 0],
                [front - 0.38, v, 0.01],
                [front - 0.38, u, 0.01],
            ]
            yield _place_wing(band, scale, side, wrist_y, fold, cf, sf, r, shoulder, outer), wing.lighter(108)
    low, high = meta["tail_area"]
    width = (low + (high - low) * j[8]) / (0.24 * k) + 0.02 * k
    r = rotation(0, j[7]) @ rotation(1, -j[6])
    for i in range(-4, 4):
        fan = np.array([[0.23 * k, 0, 0], [-0.12 * k, width * i / 4, 0], [-0.13 * k, width * (i + 1) / 4, 0]])
        yield fan @ r.T + meta["tail_pos"], tail.lighter(105 + 8 * (i % 2))
    for center, size, color in [
        ((0, 0, 0), (0.275, 0.078, 0.082), body),
        ((0.22, 0, 0.04), (0.076, 0.061, 0.064), body.lighter(125)),
        ((0.3, 0, 0.032), (0.052, 0.026, 0.021), QColor("#ffac46")),
    ]:
        for i in range(10):
            a, b = i * pi / 5, (i + 1) * pi / 5
            patch = [[-1, 0, 0], [0, cos(a), sin(a)], [1, 0, 0], [0, cos(b), sin(b)]]
            yield (np.array(patch) * size + center) * k, color.lighter(int(115 + 27 * sin(a)))


class FlightView(QWidget):
    mode = "Chase"
    detail = False
    message = "Preparing flight…"
    frame = None
    heading = None

    def __init__(self):
        super().__init__()
        self.setMinimumSize(380, 260)
        self.setToolTip("Drag to orbit  ·  Scroll to zoom  ·  Double-click to reset")
        self.reset_camera()

    def reset_camera(self):
        self.yaw, self.pitch, self.zoom = 0, 0, 1
        self.update()

    def mousePressEvent(self, event):
        self.last = event.position()

    def mouseMoveEvent(self, event):
        if event.buttons():
            d = event.position() - self.last
            self.last = event.position()
            self.yaw -= d.x() * 0.008
            self.pitch = np.clip(self.pitch + d.y() * 0.005, -0.95, 1.05)
            self.update()

    def mouseDoubleClickEvent(self, event):
        self.reset_camera()

    def wheelEvent(self, event):
        self.zoom = np.clip(self.zoom * 0.999 ** event.angleDelta().y(), 0.45, 10)
        self.update()

    def display(self, meta, frames, index, ring, passed, thermals, wind):
        self.meta, self.ring, self.passed = meta, ring, passed
        self.thermals, self.wind = thermals, wind
        self.frame = np.array(frames[index])
        self.trail = np.array([f[:3] for f in frames[max(0, index - 200) : index + 1]])
        delta = self.trail[-1] - self.trail[max(0, len(self.trail) - 5)]
        self.speed = np.linalg.norm(delta) / (meta["dt"] * max(1, min(4, index)))
        if len(self.trail) == 1:
            delta = attitude(self.frame[3:7])[:, 0]
        angle = atan2(delta[1], delta[0])
        if self.heading is None or index == 0:
            self.heading = angle
        else:
            self.heading += 0.16 * ((angle - self.heading + pi) % (2 * pi) - pi)
        self.update()

    def project(self, points):
        local = (np.asarray(points) - self.eye) @ self.axes
        depth = local[:, 2]
        return self.center + self.focal * local[:, :2] / np.maximum(0.03, depth[:, None]), depth

    def line(self, points, color, width=1):
        xy, z = self.project(points)
        self.p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap))
        # Split at the near plane so lines behind the camera never cross the view.
        for part in np.split(xy, np.where(np.diff(z > 0.03))[0] + 1):
            if len(part) > 1 and z[0] > 0.03:
                self.p.drawPolyline(QPolygonF([QPointF(*v) for v in part]))
            z = z[len(part) :]

    def landscape(self, angle, horizon):
        w, h = self.width(), self.height()
        sky = QLinearGradient(0, horizon - h * 0.65, 0, horizon)
        sky.setColorAt(0, QColor("#438cc6"))
        sky.setColorAt(0.74, QColor("#a9d8ec"))
        sky.setColorAt(1, QColor("#ffe6c3"))
        self.p.fillRect(self.rect(), sky)
        ground = QLinearGradient(0, horizon, 0, horizon + h)
        ground.setColorAt(0, QColor("#98bdba"))
        ground.setColorAt(1, QColor("#315f64"))
        self.p.fillRect(QRectF(0, horizon, w, max(0, h - horizon)), ground)
        self.p.setPen(Qt.NoPen)
        for i, color in enumerate(["#a1bbca", "#7099ae", "#50828f"]):
            ridge = [QPointF(0, horizon + 2)]
            for x in range(0, w + 9, 8):
                a = angle - atan2(x - w / 2, h * 0.96) + i * 4
                height = (
                    (3 - i) * 0.032
                    + 0.024 * sin(9 * a)
                    + 0.014 * sin(25 * a)
                    + 0.006 * cos(82 * a)
                    + 0.004 * sin(144 * a)
                )
                ridge.append(QPointF(x, horizon - max(0.002, height) * h))
            ridge.append(QPointF(w + 8, horizon + 2))
            self.p.setBrush(QColor(color))
            self.p.drawPolygon(QPolygonF(ridge))
        self.p.setBrush(Qt.NoBrush)
        # Intersect screen rays with a fixed world grid, fading into the distance.
        if self.frame is not None and horizon < h and self.eye[2] > 0:
            # Clip in camera space before projecting, keeping coordinates small.
            base = np.round(self.eye[:2] / 10) * 10
            ticks = np.arange(-300, 301, 10)
            grid = np.zeros((2, len(ticks), 2, 3))
            grid[0, :, :, 0] = ticks[:, None]
            grid[0, :, :, 1] = [-320, 320]
            grid[1] = grid[0][:, :, [1, 0, 2]]
            grid[:, :, :, :2] += base
            lines = (grid.reshape(-1, 2, 3) - self.eye) @ self.axes
            lines = lines[lines[:, :, 2].max(axis=1) > 1]
            for a, b in [(0, 1), (1, 0)]:
                mask = lines[:, a, 2] < 1
                delta = lines[mask, b] - lines[mask, a]
                lines[mask, a] += delta * ((1 - lines[mask, a, 2]) / delta[:, 2])[:, None]
            xy = self.center + self.focal * lines[:, :, :2] / lines[:, :, 2:]
            self.p.setPen(QPen(QColor("#30dcffed"), 1))
            for start, end in xy:
                self.p.drawLine(QPointF(*start), QPointF(*end))

    def scene(self):
        f, m = self.frame, self.meta
        pos, rot = f[:3], attitude(f[3:7])
        angle = self.heading + self.yaw
        pitch = 0.22 + self.pitch
        dist = 3.45 * m["scale"] * self.zoom
        if self.mode == "Side":
            angle -= pi / 2
        if self.mode == "Overview":
            pitch, dist = min(1.5, 0.9 + self.pitch), 38 * self.zoom
        if self.mode == "First person":
            self.eye = pos + rot @ np.array([0.32, 0, 0.14]) * m["scale"]
            angle = atan2(rot[1, 0], rot[0, 0])
            pitch = -np.arcsin(np.clip(rot[2, 0], -0.999, 0.999))
        forward = np.array([cos(angle) * cos(pitch), sin(angle) * cos(pitch), -sin(pitch)])
        right = np.array([sin(angle), -cos(angle), 0])
        if self.mode != "First person":
            self.eye = pos - dist * forward
        self.axes = np.column_stack((right, np.cross(forward, right), forward))
        self.center = np.array([self.width() * 0.5, self.height() * 0.56])
        self.focal = self.height() * 0.96
        self.landscape(angle, self.center[1] - self.focal * np.tan(pitch))
        for x, y, strength, radius in self.thermals or []:
            self.line([[x, y, 0], [x, y, m["thermal_top"]]], "#48ffda87", max(2, radius * 3))
        self.line(self.trail, "#99ecfffc", 2)
        n = np.asarray(self.ring["n"])
        u = np.cross(n, [0, 0, 1] if abs(n[2]) < 0.95 else [1, 0, 0])
        u /= np.linalg.norm(u)
        a = np.linspace(0, 2 * pi, 97)[:, None]
        circle = self.ring["p"] + m["ring_radius"] * (u * np.cos(a) + np.cross(n, u) * np.sin(a))
        self.line(circle, "#ab9a531c", 7)
        self.line(circle, "#ffcb46", 5)
        self.line(circle, "#fff4a8", 1.5)
        n_act = m.get("n_act", 11 if len(f) >= 20 else 9)
        if self.mode != "First person":
            faces = []
            for patch, color in bird_mesh(m, f[7 : 7 + n_act]):
                xy, z = self.project(patch @ rot.T + pos)
                if z.min() > 0.03:
                    faces.append((z.mean(), color, xy))
            for _, color, xy in sorted(faces, key=lambda item: -item[0]):
                self.p.setBrush(color)
                self.p.setPen(QPen(color.darker(115), 0.65))
                self.p.drawPolygon(QPolygonF([QPointF(*v) for v in xy]))
        self.overlay()

    def overlay(self):
        p, f, m = self.p, self.frame, self.meta
        n_act = m.get("n_act", 11 if len(f) >= 20 else 9)

        def badge(x, y, label):
            width = p.fontMetrics().horizontalAdvance(label) + 24
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#cf102439"))
            p.drawRoundedRect(QRectF(x, y, width, 30), 7, 7)
            p.setPen(QColor("#f2faff"))
            p.drawText(x + 12, y + 20, label)
            return width + 6

        sp = m["species"].title()
        if m.get("species") == "custom" and "mass" in m:
            sp = f"Evolved ({m['mass']:.2f} kg · {2 * m['half_span']:.2f} m)"
        badge(16, 16, f"{sp}    /    Iteration {m['iter']}    /    {self.passed} rings")
        distance = np.linalg.norm(self.ring["p"] - f[:3])
        y = self.height() - 46
        x = 16
        for label in [f"{f[2]:.1f} m altitude", f"{self.speed:.1f} m/s", f"{distance:.1f} m to ring"]:
            x += badge(x, y, label)
        if self.detail:
            labels = [
                "L flap",
                "L sweep",
                "L twist",
                "R flap",
                "R sweep",
                "R twist",
                "Tail pitch",
                "Tail tilt",
                "Spread",
            ]
            if n_act == 11:
                labels += ["L fold", "R fold"]
            for i, label in enumerate(labels):
                badge(self.width() - 150, 16 + 32 * i, f"{label}   {f[i + 7]:+.2f}")
        if m["physics"] != "massless":
            e_idx = 7 + n_act
            badge(16, y - 36, f"{f[e_idx + 1]:.1f} W    /    Energy {f[e_idx]:.0%}    /    Wind {self.wind[0]:.1f} m/s")

    def paintEvent(self, event):
        self.p = QPainter(self)
        try:
            self.p.setRenderHint(QPainter.Antialiasing)
            if self.frame is None:
                self.landscape(0, self.height() * 0.6)
            else:
                self.scene()
            if self.message:
                self.p.fillRect(self.rect(), QColor("#70112539"))
                self.p.setPen(Qt.white)
                self.p.drawText(
                    self.rect().adjusted(20, 10, -20, -10), Qt.AlignCenter | Qt.TextWordWrap, self.message
                )
        finally:
            self.p.end()
