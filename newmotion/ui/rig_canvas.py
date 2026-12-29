"""Interactive skeleton editor drawn over a calibration still.

Every bone of the Mixamo rig is drawn as a tapered solid.  The side of a bone
that faces the camera decides its colour: blue when we see the bone's front,
orange when we see its back.  A fin sticks out of the front of each bone; drag
the fin to roll the bone.  The three dots along a bone are its tracking markers.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ..core import rot
from ..core import skeleton as sk
from ..core.project import RigView
from . import theme
from .widgets import to_qimage

_CHILDREN = [[c for c in range(sk.N) if sk.PARENT[c] == j] for j in range(sk.N)]
_AIM = {a: b for a, b in sk.SEGMENTS}


def descendants(j):
    return np.flatnonzero(sk.ANCESTORS[:, j])


def pretty(j) -> str:
    n = sk.BONES[j]
    for s in ("Left", "Right"):
        if n.startswith(s):
            return f"{s} {n[len(s):]}"
    return n


def mix(a: QColor, b: QColor, t: float) -> QColor:
    return QColor(*(int(x + (y - x) * t) for x, y in zip((a.red(), a.green(), a.blue()), (b.red(), b.green(), b.blue()))))


def draw_skeleton(p: QPainter, uv, depth, facing, fins, scale, selected=-1, hover=-1, fin_hover=-1, edited=None, markers=True, thin=1.0):
    """Paint the rig.  ``uv`` (65, 2) in painter units; ``facing`` (65,) is +1 when a bone's front faces us."""
    px = 1 / scale  # one screen pixel in painter units
    mid = lambda s: -(depth[s[0]] + depth[s[1]]) / 2  # noqa: E731
    for hip in ("LeftUpLeg", "RightUpLeg"):  # sockets, not bones
        p.setPen(QPen(QColor(225, 230, 240, 200), 2 * px, Qt.DashLine))
        p.drawLine(QPointF(*uv[0]), QPointF(*uv[sk.INDEX[hip]]))
    for a, b in sorted(sk.SEGMENTS, key=mid):
        A, B = uv[a], uv[b]
        d = B - A
        n = np.linalg.norm(d)
        finger = sk.IS_FINGER[a]
        f = facing[a]
        base = mix(theme.BACK_Q, theme.FRONT_Q, 1.0 if f > 0 else 0.0)
        shade = 0.55 + 0.45 * abs(f)
        fill = QColor(int(base.red() * shade), int(base.green() * shade), int(base.blue() * shade), 225 if a == selected else 165)
        w = np.clip(0.11 * n, 1.6 * px, (3.5 if finger else 9) * px) * thin
        if n > 1e-6:
            u = d / n
            v = np.array([-u[1], u[0]])
            q = A + d * 0.16
            p.setPen(QPen(QColor("#ffffff") if a in (selected, hover) else QColor(10, 14, 22, 220), (1.6 if a == selected else 1.0) * px))
            p.setBrush(fill)
            p.drawPolygon(QPolygonF([QPointF(*A), QPointF(*(q + v * w)), QPointF(*B), QPointF(*(q - v * w))]))
        if markers and n > 14 * px:
            p.setPen(QPen(QColor(10, 14, 22), 0.8 * px))
            p.setBrush(QColor("#fff27a"))
            r = (1.5 if finger else 2.4) * px
            for t in sk.MARKER_FRACTIONS:
                p.drawEllipse(QPointF(*(A + d * t)), r, r)
        if fins is not None and n > (9 if finger else 4) * px and (not finger or scale > 2 or a == selected):
            c, tip = A + d * 0.5, fins[a]
            toward = f > 0
            colour = QColor(theme.FRONT if toward else theme.BACK)
            p.setPen(QPen(colour, (2.4 if a in (selected, fin_hover) else 1.5) * px, Qt.SolidLine if toward else Qt.DotLine))
            p.drawLine(QPointF(*c), QPointF(*tip))
            p.setPen(QPen(colour if not toward else QColor(10, 14, 22), 1.2 * px))
            p.setBrush(colour if toward else QColor(theme.BG))
            r = (4.6 if a == fin_hover else 3.2) * px * (0.75 if finger else 1)
            p.drawEllipse(QPointF(*tip), r, r)
    for j in np.argsort(-depth):
        r = (2.2 if sk.IS_FINGER[j] else 4.2) * px
        if j in (selected, hover):
            r *= 1.5
        name = sk.BONES[j]
        ring = QColor("#7dff9a") if name.startswith("Left") else QColor("#ff7ad9") if name.startswith("Right") else QColor("#ffffff")
        p.setPen(QPen(ring, 1.6 * px))
        p.setBrush(QColor(theme.WARN) if edited is not None and edited[j] else QColor(20, 24, 32, 230))
        p.drawEllipse(QPointF(*uv[j]), r, r)


class RigCanvas(QWidget):
    """Editor for one :class:`RigView`."""

    edited = Signal()  # a completed change
    selected = Signal(int)
    FIN = 0.10  # metres

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(230, 320)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.view: RigView | None = None
        self.image = None
        self.centre = np.zeros(2)
        self.side = False  # look at the pose from the character's side to judge depth
        self.show_markers = self.show_fins = self.show_fingers = True
        self.sel = self.hover = self.fin_hover = -1
        self.zoom, self.origin = 1.0, np.zeros(2)
        self._drag = None
        self._undo, self._redo = [], []

    # -- content --------------------------------------------------------------
    def set_view(self, view: RigView | None, bgr=None):
        self.view = view
        if view is not None:
            self.image = to_qimage(bgr)
            self.centre = np.array([bgr.shape[1], bgr.shape[0]]) / 2
        self._undo.clear()
        self._redo.clear()
        self.sel = self.hover = self.fin_hover = -1
        self.fit()

    def fit(self):
        if self.view is None:
            return
        x0, y0, x1, y1 = self._bounds()
        w, h = max(x1 - x0, 1), max(y1 - y0, 1)
        self.zoom = 0.92 * min(self.width() / w, self.height() / h)
        self.origin = np.array([self.width() / 2 - (x0 + x1) / 2 * self.zoom, self.height() / 2 - (y0 + y1) / 2 * self.zoom])
        self.update()

    def _bounds(self):
        uv = self._project(self.view.joints)
        lo, hi = uv.min(0), uv.max(0)
        if not self.side:
            lo, hi = np.minimum(lo, self.view.box[:2]), np.maximum(hi, self.view.box[2:])
        pad = 0.04 * (hi - lo).max()
        return (*(lo - pad), *(hi + pad))

    def resizeEvent(self, _):
        self.fit()

    def _project(self, pts):
        v = self.view
        if self.side:
            # Orthographic: camera depth runs to the right, in the still's own pixel scale.
            s = v.focal / v.joints[0, 2]
            return np.stack([(pts[..., 2] - v.joints[0, 2]) * s, (pts[..., 1] - v.joints[0, 1]) * s], -1)
        return pts[..., :2] / np.maximum(pts[..., 2:], 0.05) * v.focal + self.centre

    def _fin_tips(self):
        v = self.view
        mid = np.array(v.joints)
        for a, b in sk.SEGMENTS:
            mid[a] = (v.joints[a] + v.joints[b]) / 2
        front = np.einsum("nij,nj->ni", v.rotations, sk.FRONT)
        size = np.where(sk.IS_FINGER, 0.028, self.FIN)
        return mid + front * size[:, None], front, mid

    def _facing(self, front, mid):
        eye = np.array([1.0, 0, 0]) if self.side else rot.unit(-mid)
        return (front * eye).sum(-1)

    # -- painting ----------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#0c0d11"))
        if self.view is None:
            return
        p.translate(*self.origin)
        p.scale(self.zoom, self.zoom)
        if not self.side:
            p.drawImage(QRectF(0, 0, self.image.width(), self.image.height()), self.image)
        tips, front, mid = self._fin_tips()
        uv = self._project(self.view.joints)
        depth = self.view.joints[:, 0] if self.side else self.view.joints[:, 2]
        facing = self._facing(front, mid)
        draw_skeleton(p, uv, depth, facing, self._project(tips) if self.show_fins else None, self.zoom, self.sel, self.hover, self.fin_hover, self.view.edited | self.view.turned, self.show_markers)
        p.resetTransform()
        p.setPen(QColor(theme.TEXT))
        if self.side:
            p.drawText(QRectF(8, self.height() - 24, self.width() - 16, 18), Qt.AlignLeft, "← nearer to camera")
            p.drawText(QRectF(8, self.height() - 24, self.width() - 16, 18), Qt.AlignRight, "further away →")
        if self.sel >= 0:
            seen = "front" if facing[self.sel] > 0 else "back"
            p.fillRect(QRectF(0, 0, self.width(), 24), QColor(0, 0, 0, 150))
            p.setPen(QColor(theme.FRONT if seen == "front" else theme.BACK))
            p.drawText(QRectF(8, 0, self.width() - 16, 24), Qt.AlignVCenter, f"{pretty(self.sel)}  ·  {seen} of bone visible")

    # -- picking --------------------------------------------------------------------
    def _to_view(self, pos):
        return (np.array([pos.x(), pos.y()]) - self.origin) / self.zoom

    def _pick(self, pos):
        """Return ('joint' | 'fin' | None, index)."""
        m = self._to_view(pos)
        uv = self._project(self.view.joints)
        d = np.linalg.norm(uv - m, axis=1) * self.zoom
        near = np.where(sk.IS_FINGER, 6.0, 11.0)
        ok = np.flatnonzero(d < near)
        if self.show_fins:
            tips = self._project(self._fin_tips()[0])
            fd = np.linalg.norm(tips - m, axis=1) * self.zoom
            fd[sk.IS_END] = 1e9
            if self.zoom <= 2:
                fd[sk.IS_FINGER & (np.arange(sk.N) != self.sel)] = 1e9
            k = int(np.argmin(fd))
            if fd[k] < 8 and (not len(ok) or fd[k] < d[ok].min()):
                return "fin", k
        if len(ok):
            return "joint", int(ok[np.argmin(d[ok])])
        return None, -1

    def _pick_bone(self, pos):
        m = self._to_view(pos)
        uv = self._project(self.view.joints)
        best, idx = 8.0, -1
        for a, b in sk.SEGMENTS:
            ab = uv[b] - uv[a]
            t = np.clip((m - uv[a]) @ ab / max(ab @ ab, 1e-9), 0, 1)
            d = np.linalg.norm(uv[a] + t * ab - m) * self.zoom
            if d < best:
                best, idx = d, a
        return idx

    # -- editing ----------------------------------------------------------------------
    def _snapshot(self):
        v = self.view
        return tuple(x.copy() for x in (v.joints, v.rotations, v.edited, v.turned))

    def _restore(self, s):
        v = self.view
        v.joints, v.rotations, v.edited, v.turned = (x.copy() for x in s)
        self.update()
        self.edited.emit()

    def _push(self, s):
        self._undo.append(s)
        del self._undo[:-100]
        self._redo.clear()

    def undo(self):
        if self._undo:
            self._redo.append(self._snapshot())
            self._restore(self._undo.pop())

    def redo(self):
        if self._redo:
            self._undo.append(self._snapshot())
            self._restore(self._redo.pop())

    def select(self, j):
        if j != self.sel:
            self.sel = j
            self.selected.emit(j)
            self.update()

    def move_joint(self, j, target, whole_limb=False):
        """Place joint ``j`` at a camera-space position, keeping bones aimed at their children."""
        v = self.view
        old = v.joints.copy()
        delta = np.asarray(target, float) - old[j]
        follow = descendants(j) if whole_limb else np.array([c for c in descendants(j) if sk.IS_FINGER[c] and not sk.IS_FINGER[j]], int)
        moved = np.r_[j, follow]
        v.joints[moved] += delta
        # Re-aim every bone with exactly one end moved.
        for a, b in sk.SEGMENTS:
            d0, d1 = old[b] - old[a], v.joints[b] - v.joints[a]
            if np.linalg.norm(d0 - d1) > 1e-9 and np.linalg.norm(d1) > 1e-6:
                v.rotations[a] = rot.between(d0, d1) @ v.rotations[a]
        v.edited[j] = True
        self.update()

    def set_depth(self, j, depth, whole_limb=False):
        """Slide a joint along its line of sight: its position in the picture does not change."""
        p = self.view.joints[j]
        self.move_joint(j, p * (max(depth, 0.2) / p[2]), whole_limb)

    def roll(self, j, angle, whole=True):
        """Turn bone ``j`` about its own length."""
        v = self.view
        axis = v.joints[_AIM[j]] - v.joints[j] if j in _AIM else v.rotations[j] @ np.array([0, 1.0, 0])
        v.rotations[j] = rot.exp(rot.unit(axis) * angle) @ v.rotations[j]
        v.turned[j] = True
        self.update()

    def flip_selected(self):
        if self.sel >= 0 and self.sel in _AIM:
            self._push(self._snapshot())
            self.roll(self.sel, np.pi)
            self.edited.emit()

    def nudge_depth(self, j, metres, whole=False):
        self._push(self._snapshot())
        self.set_depth(j, self.view.joints[j, 2] + metres, whole)
        self.edited.emit()

    # -- events ------------------------------------------------------------------------------
    def mousePressEvent(self, e):
        if self.view is None:
            return
        self.setFocus()
        if e.button() in (Qt.MiddleButton, Qt.RightButton):
            self._drag = ("pan", e.position(), self.origin.copy())
            return
        kind, k = self._pick(e.position())
        if kind is None:
            b = self._pick_bone(e.position())
            self.select(b)
            self._drag = ("pan", e.position(), self.origin.copy()) if b < 0 else None
            return
        self.select(k)
        self._drag = (kind, k, self._snapshot(), False)

    def mouseMoveEvent(self, e):
        if self.view is None:
            return
        if self._drag is None:
            kind, k = self._pick(e.position())
            h, f = (k, -1) if kind == "joint" else (-1, k) if kind == "fin" else (-1, -1)
            if (h, f) != (self.hover, self.fin_hover):
                self.hover, self.fin_hover = h, f
                self.setCursor(Qt.PointingHandCursor if kind else Qt.ArrowCursor)
                if k >= 0:
                    QToolTip.showText(e.globalPosition().toPoint(), pretty(k) + (": drag to roll" if kind == "fin" else ""), self)
                self.update()
            return
        if self._drag[0] == "pan":
            d = e.position() - self._drag[1]
            self.origin = self._drag[2] + [d.x(), d.y()]
            self.update()
            return
        kind, k, snap, _ = self._drag
        m = self._to_view(e.position())
        v = self.view
        if kind == "joint":
            limb = bool(e.modifiers() & Qt.ShiftModifier)
            if self.side:
                s = v.focal / snap[0][0, 2]
                self.set_depth(k, snap[0][0, 2] + m[0] / s if k else v.joints[0, 2], limb)
            else:
                z = v.joints[k, 2]
                xy = (m - self.centre) / v.focal * z
                self.move_joint(k, np.r_[xy, z], limb)
        else:
            self._roll_towards(k, m)
        self._drag = (kind, k, snap, True)

    def _roll_towards(self, k, m):
        """Choose the roll whose fin tip lands closest to the cursor."""
        v = self.view
        tips, front, mid = self._fin_tips()
        axis = rot.unit(v.joints[_AIM[k]] - v.joints[k])
        turns = np.radians(np.arange(-60, 61, 2.0))
        size = 0.028 if sk.IS_FINGER[k] else self.FIN
        ring = mid[k] + np.einsum("aij,j->ai", rot.exp(axis * turns[:, None]), front[k]) * size
        uv = self._project(ring)
        # Compare directions rather than lengths so the drag may continue past the fin's reach.
        c = self._project(mid[k][None])[0]
        to = m - c
        cost = np.linalg.norm(uv - c - to * min(1.0, np.linalg.norm(uv - c, axis=1).max() / max(np.linalg.norm(to), 1e-6)), axis=1) + 1e-3 * np.abs(turns)
        self.roll(k, float(turns[np.argmin(cost)]))

    def mouseReleaseEvent(self, _):
        if self._drag and self._drag[0] != "pan" and self._drag[3]:
            self._push(self._drag[2])
            self.edited.emit()
        self._drag = None

    def wheelEvent(self, e):
        if self.view is None:
            return
        step = e.angleDelta().y() / 120
        if e.modifiers() & Qt.ControlModifier and self.sel >= 0:
            self.nudge_depth(self.sel, -0.01 * step, bool(e.modifiers() & Qt.ShiftModifier))
            return
        k = 1.18**step
        m = np.array([e.position().x(), e.position().y()])
        self.origin = m - (m - self.origin) * k
        self.zoom *= k
        self.update()

    def mouseDoubleClickEvent(self, _):
        self.fit()

    def keyPressEvent(self, e):
        if self.view is not None and self.sel >= 0 and e.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down) and not self.side:
            step = (5.0 if e.modifiers() & Qt.ShiftModifier else 1.0) / self.zoom
            d = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}[e.key()]
            p = self.view.joints[self.sel]
            self._push(self._snapshot())
            self.move_joint(self.sel, p + np.r_[np.array(d) * step * p[2] / self.view.focal, 0])
            self.edited.emit()
        elif e.key() == Qt.Key_F:
            self.flip_selected()
        else:
            super().keyPressEvent(e)
