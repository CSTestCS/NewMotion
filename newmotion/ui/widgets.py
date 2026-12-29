"""Shared widgets: video view, timeline and transport controls."""
from __future__ import annotations

from collections import OrderedDict

import cv2
import numpy as np
from PySide6.QtCore import QElapsedTimer, QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QToolButton, QWidget

from . import theme


def to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()


def thumbnail(bgr, box, size=64) -> QPixmap:
    """Square crop around a box."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = box
    side = min(max(x1 - x0, y1 - y0) * 1.05, max(w, h))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    crop = bgr[b : int(min(h, cy + side / 2)) + 1, a : int(min(w, cx + side / 2)) + 1]
    s = size / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    pad = np.zeros((size, size, 3), np.uint8)
    pad[:] = (37, 30, 27)
    ch, cw = min(size, crop.shape[0]), min(size, crop.shape[1])
    oy, ox = (size - ch) // 2, (size - cw) // 2
    pad[oy : oy + ch, ox : ox + cw] = crop[:ch, :cw]
    return QPixmap.fromImage(to_qimage(pad))


def label(text, kind="", wrap=False) -> QLabel:
    w = QLabel(text)
    if kind:
        w.setObjectName(kind)
    w.setWordWrap(wrap)
    return w


class Thumbnails(QObject):
    """Makes small pictures one at a time between other events, so that the window never waits for them."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.video, self._known, self._todo = None, OrderedDict(), []
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._next)

    def use(self, video):
        """Set the video and forget what was asked for but not made yet."""
        if video is not self.video:
            self.video = video
            self._known.clear()
        self.stop()

    def stop(self):
        self._todo.clear()
        self._timer.stop()

    @property
    def busy(self):
        return bool(self._todo)

    def ask(self, frame, box, size, show):
        """Call ``show(pixmap)``: at once if the picture is known, otherwise as soon as it is made."""
        key = (int(frame), tuple(int(round(float(v))) for v in box), size)
        if key in self._known:
            self._known.move_to_end(key)
            show(self._known[key])
            return
        self._todo.append((key, box, show))
        self._timer.start(0)

    def _next(self):
        if not self._todo:
            self._timer.stop()
            return
        # In the order of the film, because jumping back and forth is slow.
        k = min(range(len(self._todo)), key=lambda i: self._todo[i][0][0])
        key, box, show = self._todo.pop(k)
        try:
            pix = thumbnail(self.video[key[0]], box, key[2])
        except Exception:  # an unreadable frame leaves an empty picture
            return
        self._known[key] = pix
        while len(self._known) > 3000:
            self._known.popitem(last=False)
        show(pix)


class VideoView(QWidget):
    """Shows one frame, letterboxed, and lets an overlay draw in video pixel coordinates."""

    pressed = Signal(QPointF, object)
    released = Signal(QPointF, object)
    moved = Signal(QPointF, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(320, 200)
        self.setMouseTracking(True)
        self._image: QImage | None = None
        self.overlay = None  # callable(painter, scale)

    def set_frame(self, bgr):
        self._image = to_qimage(bgr) if bgr is not None else None
        self.update()

    def frame_rect(self) -> QRectF:
        if self._image is None:
            return QRectF(self.rect())
        s = min(self.width() / self._image.width(), self.height() / self._image.height())
        w, h = self._image.width() * s, self._image.height() * s
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def to_video(self, pos) -> QPointF:
        r = self.frame_rect()
        s = r.width() / max(self._image.width() if self._image else 1, 1)
        return QPointF((pos.x() - r.x()) / s, (pos.y() - r.y()) / s)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0c0d11"))
        if self._image is None:
            return
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        r = self.frame_rect()
        p.drawImage(r, self._image)
        if self.overlay:
            s = r.width() / self._image.width()
            p.translate(r.topLeft())
            p.scale(s, s)
            self.overlay(p, s)

    def mousePressEvent(self, e):
        self.pressed.emit(self.to_video(e.position()), e)

    def mouseMoveEvent(self, e):
        self.moved.emit(self.to_video(e.position()), e)

    def mouseReleaseEvent(self, e):
        self.released.emit(self.to_video(e.position()), e)


class Timeline(QWidget):
    """Scrubber with shot boundaries and one lane per character."""

    seeked = Signal(int)
    LANE, TOP = 13, 24

    def __init__(self, parent=None):
        super().__init__(parent)
        self.count, self.frame, self.fps = 1, 0, 25.0
        self.shots, self.lanes = [], []  # lanes: (name, colour, list of (first, last))
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self._resize()

    def _resize(self):
        self.setFixedHeight(self.TOP + max(1, len(self.lanes)) * self.LANE + 8)

    def setup(self, count, fps, shots, lanes=()):
        self.count, self.fps, self.shots, self.lanes = max(count, 1), fps, list(shots), list(lanes)
        self._resize()
        self.update()

    def set_frame(self, f):
        self.frame = f
        self.update()

    def x_of(self, f):
        return 8 + (self.width() - 16) * f / max(self.count - 1, 1)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.PANEL))
        for i, (a, b) in enumerate(self.shots):
            r = QRectF(self.x_of(a), 0, max(1.0, self.x_of(b) - self.x_of(a)), self.height())
            p.fillRect(r, QColor("#1f232c" if i % 2 else "#191c23"))
        p.setPen(QColor(theme.MUTED))
        f = p.font()
        f.setPixelSize(10)
        p.setFont(f)
        seconds = self.count / self.fps
        step = next((s for s in (0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600) if s * self.width() / max(seconds, 1e-6) > 62), 1200)
        t = 0.0
        while t <= seconds:
            x = self.x_of(t * self.fps)
            p.drawLine(QPointF(x, 0), QPointF(x, 4))
            p.drawText(QPointF(x + 3, 12), f"{int(t // 60)}:{t % 60:04.1f}" if step < 1 else f"{int(t // 60)}:{int(t % 60):02d}")
            t += step
        p.setPen(Qt.NoPen)
        for k, (_, colour, spans) in enumerate(self.lanes):
            y = self.TOP + k * self.LANE
            p.setBrush(QColor(colour))
            for a, b in spans:
                p.drawRoundedRect(QRectF(self.x_of(a), y, max(3.0, self.x_of(b) - self.x_of(a)), self.LANE - 4), 3, 3)
        x = self.x_of(self.frame)
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))

    def _seek(self, e):
        self.seeked.emit(int(np.clip(round((e.position().x() - 8) / max(self.width() - 16, 1) * (self.count - 1)), 0, self.count - 1)))

    def mousePressEvent(self, e):
        self._seek(e)

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self._seek(e)
        else:
            k = int((e.position().y() - self.TOP) // self.LANE)
            self.setToolTip(self.lanes[k][0] if 0 <= k < len(self.lanes) else "")


class Transport(QWidget):
    """Play, step and shot navigation; owns the current frame number."""

    changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.count, self.fps, self.frame, self.shots = 1, 25.0, 0, []
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        def button(text, tip, fn):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            lay.addWidget(b)
            return b

        button("|◄", "Previous shot (Page Up)", lambda: self.jump(-1))
        button("◄", "Previous frame (Left arrow)", lambda: self.set(self.frame - 1))
        self.play_button = button("►  Play", "Play or pause (Space)", self.toggle)
        button("►", "Next frame (Right arrow)", lambda: self.set(self.frame + 1))
        button("►|", "Next shot (Page Down)", lambda: self.jump(1))
        self.info = label("", "muted")
        lay.addSpacing(8)
        lay.addWidget(self.info)
        lay.addStretch(1)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self._clock = QElapsedTimer()
        self._from = 0

    @property
    def playing(self):
        return self._timer.isActive()

    def setup(self, count, fps, shots):
        self.pause()
        self.count, self.fps, self.shots = max(count, 1), fps, list(shots)
        self.set(min(self.frame, self.count - 1), force=True)

    def set(self, f, force=False):
        f = int(np.clip(f, 0, self.count - 1))
        if f == self.frame and not force:
            return
        self.frame = f
        shot = next((i for i, (a, b) in enumerate(self.shots) if a <= f < b), 0)
        t = f / self.fps
        self.info.setText(f"Frame {f + 1} / {self.count}   {int(t // 60)}:{t % 60:05.2f}   Shot {shot + 1} of {max(len(self.shots), 1)}")
        if self.playing:
            pass
        self.changed.emit(f)

    def seek(self, f):
        self._restart(f)
        self.set(f)

    def _restart(self, f):
        self._from = f
        self._clock.restart()

    def jump(self, d):
        starts = [a for a, _ in self.shots] or [0]
        i = max(k for k, a in enumerate(starts) if a <= self.frame) if self.shots else 0
        if d < 0 and self.frame > starts[i] + 3:
            d = 0
        self.seek(starts[int(np.clip(i + d, 0, len(starts) - 1))])

    def toggle(self):
        self.pause() if self.playing else self.play()

    def play(self):
        self._restart(0 if self.frame >= self.count - 1 else self.frame)
        self._timer.start(max(5, int(500 / self.fps)))
        self.play_button.setText("⏸ Pause")

    def pause(self):
        self._timer.stop()
        self.play_button.setText("►  Play")

    def _tick(self):
        f = self._from + int(self._clock.elapsed() * self.fps / 1000)
        if f >= self.count:
            self.set(self.count - 1)
            self.pause()
        else:
            self.set(f)

    def key(self, e) -> bool:
        k = e.key()
        if k == Qt.Key_Space:
            self.toggle()
        elif k in (Qt.Key_Left, Qt.Key_Right):
            n = 10 if e.modifiers() & Qt.ShiftModifier else 1
            self.seek(self.frame + (n if k == Qt.Key_Right else -n))
        elif k == Qt.Key_PageUp:
            self.jump(-1)
        elif k == Qt.Key_PageDown:
            self.jump(1)
        else:
            return False
        return True
