"""Window for separating two people that share one identity."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QComboBox, QDialog, QFrame, QHBoxLayout, QLineEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ..pipeline import scan
from . import theme
from .widgets import label

SIZE = 84
_TICK = [QPointF(SIZE - 18, 12), QPointF(SIZE - 14.5, 16), QPointF(SIZE - 8.5, 8)]


class Picture(QWidget):
    """One moment of an appearance; click to say it shows the other person."""

    toggled = Signal()

    def __init__(self, when):
        super().__init__()
        self.setFixedSize(SIZE + 6, SIZE + 6)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setToolTip(when)
        self.setAccessibleName(when)
        self.pixmap, self.marked = None, False

    def show_picture(self, pixmap):
        self.pixmap = pixmap
        self.update()

    def flip(self):
        self.marked = not self.marked
        self.update()
        self.toggled.emit()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.flip()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self.flip()
        else:
            super().keyPressEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(3, 3, SIZE, SIZE)
        if self.pixmap is not None:
            p.drawPixmap(3, 3, self.pixmap)
        else:
            p.fillRect(r, QColor(theme.PANEL))
        if self.marked:
            p.fillRect(r, QColor(255, 184, 77, 45))
            p.setPen(QPen(QColor(theme.WARN), 3))
            p.drawRect(r)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.WARN))
            p.drawEllipse(QRectF(SIZE - 19, 6, 18, 18))
            p.setPen(QPen(QColor("#0b0d12"), 2.2))
            p.drawPolyline([r.topLeft() + d for d in _TICK])
        elif self.hasFocus():
            p.setPen(QPen(QColor(theme.ACCENT), 2))
            p.drawRect(r)


class SplitDialog(QDialog):
    def __init__(self, parent, project, thumbs, cid):
        super().__init__(parent)
        self.project, self.cid = project, cid
        who = project.character(cid)
        self.setWindowTitle(f"Separate {who.name}")
        self.resize(1000, 700)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)
        lay.addWidget(label(f"Is someone else in “{who.name}”?", "h1"))
        guess = scan.suggest_split(project, cid)
        lay.addWidget(label(
            ("The marked pictures look most like a different person. Check them, and click any picture to change it." if guess.any() else "Click every picture that shows someone else.")
            + " A picture stands for the stretch of footage around it.", "muted", True))  # fmt: skip
        area = QScrollArea()
        area.setWidgetResizable(True)
        inside = QWidget()
        self.rows = QVBoxLayout(inside)
        self.rows.setContentsMargins(0, 0, 8, 0)
        area.setWidget(inside)
        lay.addWidget(area, 1)
        self.buttons = []
        self.parts = []  # (detections of an appearance, which of them are pictured, pictures)
        self._build(guess)
        self.rows.addStretch(1)

        foot = QHBoxLayout()
        foot.addWidget(label("The marked pictures show"))
        self.who = QComboBox()
        self.who.setMinimumWidth(170)
        self.who.addItem("a new character", "new")
        for c in project.characters:
            if c.id != cid:
                self.who.addItem(c.name, c.id)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Name (optional)")
        self.name.setMaximumWidth(200)
        self.who.currentIndexChanged.connect(lambda *_: self.name.setVisible(self.who.currentData() == "new"))
        self.count = label("", "muted")
        cancel, self.ok = QPushButton("Cancel"), QPushButton("Separate")
        self.ok.setObjectName("primary")
        self.ok.setDefault(True)
        cancel.clicked.connect(self.reject)
        self.ok.clicked.connect(self.accept)
        for w in (self.who, self.name, self.count):
            foot.addWidget(w)
        foot.addStretch(1)
        foot.addWidget(cancel)
        foot.addWidget(self.ok)
        lay.addLayout(foot)
        self._update()
        d = project.detections
        for idx, at, pics in self.parts:
            for i, w in zip(idx[at], pics):
                thumbs.ask(d.frame[i], d.box[i], SIZE, w.show_picture)

    def _build(self, guess):
        p, d = self.project, self.project.detections
        mine = np.flatnonzero(d.char == self.cid)
        tracks = sorted(np.unique(d.track[mine]), key=lambda t: d.frame[mine[d.track[mine] == t][0]])
        per_row = int(np.clip(240 // max(len(tracks), 1), 3, 9))
        for t in tracks:
            idx = mine[d.track[mine] == t]
            at = np.unique(np.linspace(0, len(idx) - 1, min(per_row, len(idx))).round().astype(int))
            # Show both sides of a change of person inside one appearance.
            for k in np.flatnonzero(np.diff(guess[idx].astype(int))):
                at = np.union1d(at, [k, k + 1])
            box = QFrame()
            box.setObjectName("card")
            v = QVBoxLayout(box)
            v.setContentsMargins(10, 8, 10, 8)
            when = lambda i: f"{int(d.frame[i] / p.fps // 60)}:{d.frame[i] / p.fps % 60:04.1f}"  # noqa: E731
            head = QHBoxLayout()
            head.addWidget(label(f"Shot {p.shot_of(int(d.frame[idx[0]])) + 1}   {when(idx[0])} – {when(idx[-1])}"))
            head.addStretch(1)
            whole = QPushButton("Mark all")
            head.addWidget(whole)
            v.addLayout(head)
            line = QHBoxLayout()
            line.setSpacing(4)
            pics = []
            for k in at:
                w = Picture(f"Frame {d.frame[idx[k]] + 1}, {when(idx[k])}")
                w.marked = bool(guess[idx[k]])
                w.toggled.connect(self._update)
                line.addWidget(w)
                pics.append(w)
            line.addStretch(1)
            v.addLayout(line)
            whole.clicked.connect(lambda *_, q=pics: self._whole(q))
            self.rows.addWidget(box)
            self.parts.append((idx, at, pics))
            self.buttons.append((whole, pics))

    def _whole(self, pics):
        on = not all(w.marked for w in pics)
        for w in pics:
            w.marked = on
            w.update()
        self._update()

    def _update(self):
        for b, pics in self.buttons:
            b.setText("Unmark all" if all(w.marked for w in pics) else "Mark all")
        n, total = len(self.chosen()), sum(len(idx) for idx, _, _ in self.parts)
        sec = n * self.project.sample_step / self.project.fps
        self.count.setText("Everything is marked: leave at least one picture unmarked" if n == total else f"{sec:.1f} s of footage" if n else "")
        self.ok.setEnabled(0 < n < total)

    def chosen(self) -> np.ndarray:
        """Indices of all sightings that belong to the other person."""
        d, out = self.project.detections, []
        for idx, at, pics in self.parts:
            on = np.zeros(len(idx), bool)
            start = 0
            for k, w in enumerate(pics):
                end = len(idx)
                if k + 1 < len(pics):
                    a, b = int(at[k]), int(at[k + 1])
                    end = (a + b + 1) // 2
                    if w.marked != pics[k + 1].marked:  # look for the exact moment in between
                        end = a + 1 + int(np.argmin([d.emb[idx[q]] @ d.emb[idx[q + 1]] for q in range(a, b)]))
                on[start:end] = w.marked
                start = end
            out.append(idx[on])
        return np.concatenate(out) if out else np.zeros(0, int)
