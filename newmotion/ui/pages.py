"""The five working pages of the application."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLineEdit, QMenu, QMessageBox,
    QPushButton, QRadioButton, QScrollArea, QSlider, QSplitter, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)  # fmt: skip

from ..core import models
from ..core import skeleton as sk
from ..core.camera import Cameras
from ..core.project import IGNORED, UNASSIGNED
from ..core.solver import Pose
from . import theme
from .rig_canvas import RigCanvas, draw_skeleton, pretty
from .viewport import Viewport
from .widgets import Thumbnails, Timeline, Transport, VideoView, label

VIDEO_FILTER = "Video files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.mpg *.mpeg *.wmv *.flv *.ts *.mts);;All files (*)"


def button(text, fn=None, kind="", tip="", checkable=False):
    b = QPushButton(text)
    if kind:
        b.setObjectName(kind)
    if tip:
        b.setToolTip(tip)
    b.setCheckable(checkable)
    if fn:
        b.clicked.connect(lambda *_: fn())
    return b


def row(*items, spacing=8):
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    for i in items:
        if i is None:
            lay.addStretch(1)
        elif isinstance(i, QWidget):
            lay.addWidget(i)
        else:
            lay.addLayout(i)
    return lay


class Page(QWidget):
    title = ""

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(20, 16, 20, 16)
        self.lay.setSpacing(10)

    @property
    def project(self):
        return self.app.project

    @property
    def video(self):
        return self.app.video

    def enter(self):
        """Refresh from the project when shown."""

    def leave(self):
        pass


# ------------------------------------------------------------------------------------------------------
class StartPage(Page):
    def __init__(self, app):
        super().__init__(app)
        self.setAcceptDrops(True)
        self.lay.addStretch(1)
        self.lay.addWidget(label("Turn footage into a Mixamo animation", "h1"), 0, Qt.AlignHCenter)
        self.drop = QFrame()
        self.drop.setObjectName("panel")
        self.drop.setFixedSize(560, 210)
        d = QVBoxLayout(self.drop)
        d.addStretch(1)
        d.addWidget(label("Drop a video here", "h2"), 0, Qt.AlignHCenter)
        d.addWidget(label("MP4, MOV, MKV, AVI, WebM and most other formats", "muted"), 0, Qt.AlignHCenter)
        d.addSpacing(10)
        self.browse = button("Choose video…", self.choose, "primary")
        self.open_button = button("Open project…", lambda: app.open_project())
        d.addLayout(row(None, self.browse, self.open_button, None))
        d.addStretch(1)
        self.lay.addSpacing(8)
        self.lay.addWidget(self.drop, 0, Qt.AlignHCenter)
        self.model_box = QFrame()
        self.model_box.setObjectName("card")
        self.model_box.setFixedWidth(560)
        m = QHBoxLayout(self.model_box)
        self.model_text = label("", wrap=True)
        m.addWidget(self.model_text, 1)
        self.model_button = button("Download models", self.download, "primary")
        m.addWidget(self.model_button)
        self.lay.addSpacing(6)
        self.lay.addWidget(self.model_box, 0, Qt.AlignHCenter)
        self.recent = QVBoxLayout()
        self.lay.addLayout(self.recent)
        self.device = label("", "muted")
        self.lay.addStretch(2)
        self.lay.addWidget(self.device, 0, Qt.AlignHCenter)

    def enter(self):
        missing = models.missing_models()
        self.model_box.setVisible(bool(missing))
        if missing:
            mb = sum(m.size for m in missing) / 1e6
            self.model_text.setText(f"NewMotion needs its vision models before the first scan: a one-time download of {mb:.0f} MB. Everything then runs on this computer; your footage is never uploaded.")
        self.browse.setEnabled(not missing)
        self.device.setText(f"Processing on {models.device_name()}")
        while self.recent.count():
            w = self.recent.takeAt(0).widget()
            if w:
                w.deleteLater()
        for p in self.app.recent_projects()[:4]:
            b = button(f"Recent: {Path(p).stem}", lambda p=p: self.app.open_project(p), tip=p)
            b.setFlat(True)
            b.setFixedWidth(560)
            self.recent.addWidget(b, 0, Qt.AlignHCenter)

    def download(self):
        self.app.tasks.run("Downloading models", models.download_models, lambda _: self.enter())

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose video", self.app.last_dir(), VIDEO_FILTER)
        if path:
            self.app.import_video(path)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        path = e.mimeData().urls()[0].toLocalFile()
        if path.lower().endswith(".nmproj"):
            self.app.open_project(path)
        elif models.missing_models():
            QMessageBox.information(self, "Models needed", "Download the vision models first, then drop the video again.")
        elif path:
            self.app.import_video(path)


# ------------------------------------------------------------------------------------------------------
class CharacterCard(QFrame):
    clicked = Signal(int)
    changed = Signal()
    split = Signal(int)

    def __init__(self, page, char, thumbs, stats):
        super().__init__()
        self.setObjectName("card")
        self.page, self.char = page, char
        lay = QVBoxLayout(self)
        lay.setContentsMargins(9, 8, 9, 8)
        lay.setSpacing(6)
        top = QHBoxLayout()
        dot = QFrame()
        dot.setFixedSize(12, 12)
        dot.setStyleSheet(f"background:{char.color}; border-radius:6px;")
        self.name = QLineEdit(char.name)
        self.name.editingFinished.connect(self._rename)
        self.pick = QCheckBox()
        self.pick.setToolTip("Select for merging")
        self.pick.toggled.connect(lambda *_: page.update_buttons())
        top.addWidget(dot)
        top.addWidget(self.name, 1)
        top.addWidget(self.pick)
        lay.addLayout(top)
        pics = QHBoxLayout()
        pics.setSpacing(3)
        for frame, box in thumbs:
            w = label("")
            w.setFixedSize(66, 66)
            page.thumbs.ask(frame, box, 66, w.setPixmap)
            pics.addWidget(w)
        pics.addStretch(1)
        lay.addLayout(pics)
        two = button("Two people in one?", lambda: self.split.emit(self.char.id), tip="Look through this character's appearances and separate those that show someone else")
        lay.addLayout(row(label(stats, "muted"), None, two))
        self.ok = button("Confirm", lambda: self._status("confirmed"), "good", checkable=True)
        self.no = button("Reject", lambda: self._status("rejected"), "bad", "Not a character you want, or not a character at all", True)
        self.ok.setChecked(char.status == "confirmed")
        self.no.setChecked(char.status == "rejected")
        lay.addLayout(row(self.ok, self.no, spacing=6))

    def _rename(self):
        if self.name.text().strip() and self.name.text() != self.char.name:
            self.char.name = self.name.text().strip()
            self.changed.emit()

    def _status(self, s):
        self.char.status = "pending" if self.char.status == s else s
        self.ok.setChecked(self.char.status == "confirmed")
        self.no.setChecked(self.char.status == "rejected")
        self.changed.emit()

    def set_selected(self, on):
        self.setProperty("selected", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, e):
        self.clicked.emit(self.char.id)
        super().mousePressEvent(e)


class CharactersPage(Page):
    def __init__(self, app):
        super().__init__(app)
        self.current = None
        self.cards = {}
        self.thumbs = Thumbnails(self)
        self.lay.addLayout(row(label("Characters", "h1"), None))
        self.lay.addWidget(label("Confirm who is who. If one character shows two people, press “Two people in one?”. If one person was found twice, tick both and merge. You can also click any box in the video to correct it.", "muted", True))
        split = QSplitter()
        self.lay.addWidget(split, 1)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list = QWidget()
        self.list_lay = QVBoxLayout(self.list)
        self.list_lay.setContentsMargins(0, 0, 6, 0)
        self.scroll.setWidget(self.list)
        ll.addWidget(self.scroll, 1)
        self.merge_button = button("Merge selected", self.merge, tip="Tick two or more characters that are the same person")
        self.all_button = button("Confirm remaining", self.confirm_all)
        ll.addLayout(row(self.merge_button, self.all_button))
        g = QHBoxLayout()
        g.addWidget(label("Looser", "muted"))
        self.strict = QSlider(Qt.Horizontal)
        self.strict.setRange(-10, 10)
        self.strict.setToolTip("How similar two appearances must be to count as one character")
        g.addWidget(self.strict, 1)
        g.addWidget(label("Stricter", "muted"))
        g.addWidget(button("Regroup", self.regroup, tip="Group all appearances again with this strictness. Corrections are discarded."))
        ll.addLayout(g)
        left.setMinimumWidth(362)
        split.addWidget(left)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.view = VideoView()
        self.view.overlay = self._overlay
        self.view.pressed.connect(self._press)
        self.view.moved.connect(self._move)
        self.view.released.connect(self._release)
        rl.addWidget(self.view, 1)
        self.transport = Transport()
        self.transport.changed.connect(self._frame)
        self.add_button = button("Add missed character", tip="Draw a box around someone the scan did not find, or found under the wrong name", checkable=True)
        self.only = QCheckBox("Jump to unassigned")
        self.only.hide()
        rl.addLayout(row(self.transport, self.add_button))
        self.timeline = Timeline()
        self.timeline.seeked.connect(self.transport.seek)
        rl.addWidget(self.timeline)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([366, 900])
        self.next_button = button("Save and continue", self.finish, "primary")
        self.status = label("", "muted")
        self.lay.addLayout(row(self.status, None, self.next_button))
        self._draw = None
        self._mouse = None

    # -- refresh ----------------------------------------------------------------------------
    def enter(self):
        p = self.project
        self.transport.setup(p.count, p.fps, p.shots)
        self.refresh()

    def leave(self):
        self.transport.pause()
        self.thumbs.stop()

    def spans(self, cid):
        d, step = self.project.detections, self.project.sample_step
        out = []
        for a, b in self.project.shots:
            f = np.unique(d.frame[(d.char == cid) & (d.frame >= a) & (d.frame < b)])
            for x in f:
                if out and out[-1][1] >= a and x - out[-1][1] <= step * 2:
                    out[-1][1] = int(x)
                else:
                    out.append([int(x), int(x)])
        return out

    def refresh(self):
        p, d = self.project, self.project.detections
        self.cards = {}
        self.thumbs.use(self.video)  # drops requests of the cards that go away now
        while self.list_lay.count():
            w = self.list_lay.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        for c in list(p.characters):
            idx = np.flatnonzero(d.char == c.id)
            if not len(idx):
                p.characters.remove(c)
                continue
            thumbs = [(int(d.frame[i]), d.box[i].copy()) for i in self._examples(idx)]
            shots = len({p.shot_of(int(f)) for f in d.frame[idx]})
            sec = len(idx) * p.sample_step / p.fps
            card = CharacterCard(self, c, thumbs, f"On screen {sec:.1f} s in {shots} shot{'s' if shots != 1 else ''}")
            card.clicked.connect(self.select)
            card.changed.connect(self._changed)
            card.split.connect(self.separate, Qt.QueuedConnection)
            self.cards[c.id] = card
            self.list_lay.addWidget(card)
        self.list_lay.addStretch(1)
        self._lanes()
        self.select(self.current if self.current in self.cards else next(iter(self.cards), None), seek=False)
        self.update_buttons()
        self._frame(self.transport.frame)

    def _examples(self, idx, n=4):
        """Sightings that look unlike each other, so mistakes stand out."""
        d = self.project.detections
        if len(idx) <= n:
            return idx
        pick = [int(np.argmax(d.score[idx]))]
        while len(pick) < n:
            far = 1 - (d.emb[idx] @ d.emb[idx[pick]].T).max(1)
            pick.append(int(np.argmax(far * d.score[idx])))
        return idx[sorted(set(pick))]

    def _lanes(self):
        p = self.project
        self.timeline.setup(p.count, p.fps, p.shots, [(c.name, c.color if c.status != "rejected" else "#4a4f5c", self.spans(c.id)) for c in p.characters])

    def update_buttons(self):
        n = sum(c.pick.isChecked() for c in self.cards.values())
        self.merge_button.setEnabled(n >= 2)
        p = self.project
        waiting = sum(c.status == "pending" for c in p.characters)
        ready = any(c.status == "confirmed" for c in p.characters)
        self.next_button.setEnabled(ready and not waiting)
        self.all_button.setEnabled(waiting > 0)
        self.status.setText(f"{waiting} character{'s' if waiting != 1 else ''} still to confirm or reject" if waiting else "Every character has been reviewed" if p.characters else "No characters were found. Use 'Add missed character' to mark one.")

    def _changed(self):
        self.app.touch()
        self._lanes()
        self.update_buttons()
        self.view.update()

    def select(self, cid, seek=True):
        self.current = cid
        for k, c in self.cards.items():
            c.set_selected(k == cid)
        if seek and cid is not None:
            spans = self.spans(cid)
            if spans and not any(a <= self.transport.frame <= b for a, b in spans):
                self.transport.seek(spans[0][0])
        self.view.update()

    # -- edits --------------------------------------------------------------------------------
    def merge(self):
        ids = [k for k, c in self.cards.items() if c.pick.isChecked()]
        d = self.project.detections
        for k in ids[1:]:
            if len(np.intersect1d(d.frame[d.char == ids[0]], d.frame[d.char == k])):
                if QMessageBox.question(self, "Seen together", "These characters appear on screen at the same time, so they are probably different people. Merge them anyway?") != QMessageBox.Yes:
                    return
                break
        for k in ids[1:]:
            self.project.merge(ids[0], k)
        self.app.touch()
        self.refresh()

    def separate(self, cid):
        from ..pipeline import scan
        from .split_dialog import SplitDialog

        if self.project.character(cid) is None:
            return
        self.transport.pause()
        self.select(cid, seek=False)
        self.thumbs.stop()
        dlg = SplitDialog(self, self.project, self.thumbs, cid)
        if dlg.exec() == SplitDialog.Accepted:
            who = dlg.who.currentData()
            target = self._named(dlg.name.text()) if who == "new" else who
            if target != cid:
                scan.reassign(self.project, dlg.chosen(), target)
                self.app.touch()
                self.current = target
        self.refresh()  # also asks again for pictures that had to wait
        dlg.deleteLater()

    def _edited(self, *cids):
        """Show the result of a correction, with the last of ``cids`` selected."""
        if self.project.character(cids[-1]):
            self.current = cids[-1]
        self.app.touch()
        self.refresh()

    def confirm_all(self):
        for c in self.project.characters:
            if c.status == "pending":
                c.status = "confirmed"
        self.app.touch()
        self.refresh()

    def regroup(self):
        from ..pipeline import scan

        if any(c.status != "pending" for c in self.project.characters) and QMessageBox.question(self, "Regroup characters", "This replaces your confirmations and corrections. Continue?") != QMessageBox.Yes:
            return
        scan.assign_characters(self.project, self.strict.value() * 0.12)
        self.app.touch()
        self.refresh()

    def finish(self):
        self.project.confirmed = True
        if self.app.save():
            self.app.go(2)

    # -- video ------------------------------------------------------------------------------------
    def _frame(self, f):
        if self.video is None:
            return
        self.view.set_frame(self.video[f])
        self.timeline.set_frame(f)

    def _boxes(self):
        """(detection index or None, box, character id) for the current frame."""
        p, f = self.project, self.transport.frame
        d = p.detections
        out = [(int(i), d.box[i].astype(float), int(d.char[i])) for i in d.at(f)]
        if not out:  # between samples: show interpolated boxes
            for c in p.characters:
                b = p.box_at(c.id, f)
                if b is not None:
                    near = np.flatnonzero(d.char == c.id)
                    i = near[np.argmin(np.abs(d.frame[near] - f))]
                    out.append((int(i), b, c.id))
        return out

    def _overlay(self, q, s):
        p = self.project
        if p.detections is None:
            return
        for _, b, cid in self._boxes():
            c = p.character(cid)
            colour = QColor(c.color if c and c.status != "rejected" else "#8b93a3")
            pen = QPen(colour, (3 if cid == self.current else 1.8) / s, Qt.SolidLine if c else Qt.DashLine)
            q.setPen(pen)
            q.setBrush(Qt.NoBrush)
            r = QRectF(b[0], b[1], b[2] - b[0], b[3] - b[1])
            q.drawRect(r)
            name = c.name if c else "Ignored" if cid == IGNORED else "Unassigned"
            f = q.font()
            f.setPixelSize(max(1, int(13 / s)))
            q.setFont(f)
            w = q.fontMetrics().horizontalAdvance(name) + 10 / s
            tag = QRectF(r.x(), max(0, r.y() - 20 / s), w, 20 / s)
            q.fillRect(tag, colour)
            q.setPen(QColor("#0b0d12"))
            q.drawText(tag, Qt.AlignCenter, name)
        if self._draw:
            q.setPen(QPen(QColor(theme.WARN), 2 / s, Qt.DashLine))
            q.drawRect(QRectF(self._draw, self._mouse).normalized())

    def _press(self, pos, e):
        if self.project.detections is None:
            return
        self.transport.pause()
        if self.add_button.isChecked():
            self._draw = self._mouse = pos
            return
        hits = [(b[2] - b[0]) * (b[3] - b[1]) for _, b, _ in self._boxes()]
        order = sorted(range(len(hits)), key=hits.__getitem__)
        for i in order:
            k, b, cid = self._boxes()[i]
            if b[0] <= pos.x() <= b[2] and b[1] <= pos.y() <= b[3]:
                if cid in self.cards:
                    self.select(cid, seek=False)
                self._menu(k, cid)
                return

    def _move(self, pos, e):
        if self._draw:
            self._mouse = pos
            self.view.update()

    def _release(self, pos, e):
        if not self._draw:
            return
        r = QRectF(self._draw, pos).normalized()
        self._draw = None
        self.add_button.setChecked(False)
        self.view.update()
        if r.width() < 10 or r.height() < 10:
            return
        p, f = self.project, self.transport.frame
        box = (max(0.0, r.left()), max(0.0, r.top()), min(float(p.width), r.right()), min(float(p.height), r.bottom()))
        if box[2] - box[0] < 10 or box[3] - box[1] < 10:
            return
        from ..pipeline import scan

        there = scan.overlapping(p, f, box)
        if there is not None:  # someone who was found already, but under the wrong name
            self._menu(there, int(p.detections.char[there]))
            return
        m = QMenu(self)
        chosen = self._character_actions(m)
        act = m.exec(QCursor.pos())
        target = chosen.get(act)
        name = self._ask_name() if target == "new" else None
        if target is None or (target == "new" and name is None):
            return

        def done(found):
            cid = self._named(name) if target == "new" else target
            scan.add_found(p, found, cid)
            self._edited(cid)

        self.app.tasks.run("Adding character", lambda pr: scan.find_missed(p, self.video, f, box, pr), done)

    def _character_actions(self, menu, skip=None):
        acts = {}
        for c in self.project.characters:
            if c.id != skip:
                acts[menu.addAction(c.name)] = c.id
        menu.addSeparator()
        acts[menu.addAction("New character…")] = "new"
        return acts

    def _ask_name(self):
        name, ok = QInputDialog.getText(self, "New character", "Name (optional)")
        return name if ok else None

    def _named(self, name):
        """The character called ``name``, or a new one."""
        name = name.strip()
        known = next((c.id for c in self.project.characters if name and c.name.casefold() == name.casefold()), None)
        if known is not None:
            return known
        c = self.project.new_character(name or None)
        c.status = "confirmed"  # nobody has to confirm what they just said themselves
        return c.id

    def _menu(self, det, cid):
        from ..pipeline import scan

        m = QMenu(self)
        c = self.project.character(cid)
        head = m.addAction(f"This box is {c.name if c else 'ignored'}. Correct it:")
        head.setEnabled(False)
        m.addSeparator()
        acts = {}
        for text, scope in (("This whole appearance is…", "track"), ("From here on it is…", "after"), ("Up to here it is…", "before"), ("Only this frame is…", "one")):
            sub = m.addMenu(text)
            for a, v in self._character_actions(sub, cid).items():
                acts[a] = (scope, v)
            sub.addSeparator()
            acts[sub.addAction("Not a character")] = (scope, IGNORED)
        act = m.exec(QCursor.pos())
        if act in acts:
            scope, target = acts[act]
            if target == "new":
                name = self._ask_name()
                if name is None:
                    return
                target = self._named(name)
            if target != cid:
                scan.split_track(self.project, det, target, scope)
                self._edited(cid, target)

    def keyPressEvent(self, e):
        if not self.transport.key(e):
            super().keyPressEvent(e)


# ------------------------------------------------------------------------------------------------------
class StillPanel(QFrame):
    """One calibration still with its own tools."""

    def __init__(self, page, index):
        super().__init__()
        self.setObjectName("panel")
        self.page, self.index = page, index
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        self.title = label(f"Still {index + 1}", "h2")
        self.side = QToolButton()
        self.side.setText("Side view")
        self.side.setCheckable(True)
        self.side.setToolTip("See the pose from the side and drag joints nearer or further")
        self.swap = QToolButton()
        self.swap.setText("Change")
        self.swap.setToolTip("Replace this still with a different moment")
        self.swap.clicked.connect(lambda: page.swap(index))
        lay.addLayout(row(self.title, None, self.side, self.swap, spacing=2))
        self.canvas = RigCanvas()
        lay.addWidget(self.canvas, 1)
        self.side.toggled.connect(self._side)
        self.canvas.edited.connect(page.on_edit)
        self.canvas.selected.connect(lambda j: page.on_select(self, j))

    def _side(self, on):
        self.canvas.side = on
        self.canvas.fit()


class RigPage(Page):
    def __init__(self, app):
        super().__init__(app)
        self.cid = None
        self.choice = QComboBox()
        self.choice.setMinimumWidth(200)
        self.choice.activated.connect(lambda *_: self.load_character(self.choice.currentData()))
        self.lay.addLayout(row(label("Skeleton", "h1"), None, label("Character", "muted"), self.choice))
        self.lay.addWidget(label("Drag joints onto the body and drag a bone's fin to roll it. Then compare the three stills to fix this character's proportions for the whole video.", "muted", True))
        stills = QHBoxLayout()
        stills.setSpacing(10)
        self.stills = [StillPanel(self, i) for i in range(3)]
        for s in self.stills:
            stills.addWidget(s, 1)
        self.lay.addLayout(stills, 1)
        bar = QFrame()
        bar.setObjectName("panel")
        b = QGridLayout(bar)
        b.setContentsMargins(12, 8, 12, 8)
        self.bone = label("No bone selected", "h2")
        self.bone.setMinimumWidth(170)
        self.near = button("Nearer", lambda: self._depth(-0.02), tip="Move the joint towards the camera (Ctrl + wheel)")
        self.far = button("Further", lambda: self._depth(0.02), tip="Move the joint away from the camera (Ctrl + wheel)")
        self.flip = button("Flip front/back", lambda: self.active and self.active.canvas.flip_selected(), tip="Roll the bone by half a turn (F)")
        self.undo = button("Undo", lambda: self.active and self.active.canvas.undo(), tip="Ctrl+Z")
        self.redo = button("Redo", lambda: self.active and self.active.canvas.redo(), tip="Ctrl+Y")
        b.addLayout(row(self.bone, self.near, self.far, self.flip, self.undo, self.redo, None), 0, 0)
        self.fins, self.dots = QCheckBox("Front fins"), QCheckBox("Markers")
        for c, attr in ((self.fins, "show_fins"), (self.dots, "show_markers")):
            c.setChecked(True)
            c.toggled.connect(lambda on, a=attr: [(setattr(s.canvas, a, on), s.canvas.update()) for s in self.stills])
        legend = label(
            f"<span style='color:{theme.FRONT}'>■</span> front of bone&nbsp;&nbsp;<span style='color:{theme.BACK}'>■</span> back of bone&nbsp;&nbsp;"
            f"<span style='color:#fff27a'>●</span> tracking marker&nbsp;&nbsp;<span style='color:#7dff9a'>○</span> left&nbsp;&nbsp;<span style='color:#ff7ad9'>○</span> right&nbsp;&nbsp;"
            f"<span style='color:{theme.WARN}'>●</span> corrected&nbsp;&nbsp;·&nbsp;&nbsp;Shift-drag moves the whole limb, wheel zooms, right-drag pans, double-click resets",
            "muted",
        )
        legend.setTextFormat(Qt.RichText)
        legend.setWordWrap(True)
        key = row(legend, self.fins, self.dots)
        key.setStretch(0, 1)
        b.addLayout(key, 1, 0)
        self.lay.addWidget(bar)
        self.height_box = QDoubleSpinBox()
        self.height_box.setRange(0.3, 4.0)
        self.height_box.setSingleStep(0.01)
        self.height_box.setSuffix(" m")
        self.height_box.setToolTip("Footage alone cannot reveal absolute size. If you know the character's height, set it here.")
        self.height_box.valueChanged.connect(self._height)
        self.result = label("", "muted", True)
        self.solve_button = button("Compare stills", self.solve, tip="Work out one set of bone lengths that explains all three stills")
        self.lock_button = button("Confirm skeleton", self.lock, "primary")
        foot = row(label("Height"), self.height_box, self.result, self.solve_button, self.lock_button)
        foot.setStretch(2, 1)
        self.lay.addLayout(foot)
        self.active = None
        self.solved = False
        self.pool, self.cursor = [], 0

    @property
    def rig(self):
        return self.project.rigs.get(self.cid)

    def enter(self):
        self.choice.clear()
        for c in self.project.characters:
            if c.status == "confirmed":
                self.choice.addItem(c.name, c.id)
        ids = [self.choice.itemData(i) for i in range(self.choice.count())]
        cid = self.cid if self.cid in ids else (self.app.current_character if self.app.current_character in ids else (ids[0] if ids else None))
        if cid is not None:
            self.choice.setCurrentIndex(ids.index(cid))
            self.load_character(cid)

    def load_character(self, cid):
        from ..pipeline import calibrate

        self.cid = self.app.current_character = cid
        self.pool = calibrate.rank_views(self.project, cid)
        self.cursor = 0
        if self.rig is None:
            picks = calibrate.choose_views(self.project, cid)
            if not picks:
                self.show_rig()
                return
            self._propose(picks)
        else:
            self.solved = self.rig.locked
            self.show_rig()

    def _propose(self, picks, height=None):
        from ..pipeline import calibrate

        cid, h = self.cid, height or (self.rig.height if self.rig else 1.75)

        def done(rig):
            self.project.rigs[cid] = rig
            self.project.motions.pop(cid, None)
            self.solved = False
            self.app.touch()
            self.show_rig()

        self.app.tasks.run("Placing the skeleton", lambda pr: calibrate.auto_rig(self.project, self.video, cid, picks, h, pr), done)

    def show_rig(self):
        rig = self.rig
        for i, s in enumerate(self.stills):
            v = rig.views[i] if rig and i < len(rig.views) else None
            s.canvas.set_view(v, self.video[v.frame] if v else None)
            s.title.setText(f"Frame {v.frame + 1}" if v else f"Still {i + 1}")
            s.swap.setEnabled(v is not None)
        if rig:
            self.height_box.blockSignals(True)
            self.height_box.setValue(rig.height)
            self.height_box.blockSignals(False)
        self.active = self.stills[0]
        self._update()

    def swap(self, i):
        d, rig = self.project.detections, self.rig
        used = {v.frame for v in rig.views}
        if any(v.edited.any() or v.turned.any() for v in rig.views) and QMessageBox.question(self, "Replace still", "Changing a still places the skeleton again on all three and discards your corrections. Continue?") != QMessageBox.Yes:
            return
        gap = max(2, self.project.sample_step * 2)
        cand = [k for k, _, _ in self.pool if all(abs(int(d.frame[k]) - f) >= gap for f in used)]
        if not cand:
            return
        self.cursor = (self.cursor + 1) % min(len(cand), 40)
        picks = [int(np.flatnonzero((d.char == self.cid) & (d.frame == v.frame))[0]) for v in rig.views]
        picks[i] = cand[self.cursor]
        self._propose(picks)

    def on_select(self, panel, j):
        self.active = panel
        for s in self.stills:
            if s is not panel and s.canvas.sel != j:
                s.canvas.sel = j
                s.canvas.update()
        self._update()

    def on_edit(self):
        self.solved = False
        if self.rig:
            self.rig.locked = False
            self.project.motions.pop(self.cid, None)
        self.app.touch()
        self._update()

    def _depth(self, m):
        if self.active and self.active.canvas.sel >= 0:
            self.active.canvas.nudge_depth(self.active.canvas.sel, m)

    def _height(self, v):
        if self.rig and abs(v - self.rig.height) > 1e-6:
            self.rig.height = v
            self.on_edit()

    def _update(self):
        rig = self.rig
        j = self.active.canvas.sel if self.active else -1
        self.bone.setText(pretty(j) if j >= 0 else "No bone selected")
        for b in (self.near, self.far, self.flip):
            b.setEnabled(j >= 0)
        self.solve_button.setEnabled(rig is not None)
        self.lock_button.setEnabled(rig is not None and self.solved)
        self.lock_button.setText("Skeleton confirmed" if rig and rig.locked else "Confirm skeleton")
        if rig is None:
            self.result.setText("There is no usable view of this character." if self.cid is not None else "")
        elif self.solved and rig.proportions:
            p = rig.proportions
            cm = lambda b: f"{p.length(b) * 100:.0f}"  # noqa: E731
            self.result.setText(f"All stills agree within {rig.error_px:.1f} px.  Upper arm {cm('LeftArm')} cm, forearm {cm('LeftForeArm')} cm, thigh {cm('LeftUpLeg')} cm, shin {cm('LeftLeg')} cm")
        else:
            self.result.setText("Correct the stills if needed, then compare them.")

    def solve(self):
        from ..pipeline import calibrate

        rig = self.rig
        centre = (self.project.width / 2, self.project.height / 2)

        def done(_):
            self.solved = True
            self.app.touch()
            for s in self.stills:
                s.canvas.update()
            self._update()

        self.app.tasks.run("Comparing the stills", lambda pr: calibrate.solve_proportions(rig, centre), done)

    def lock(self):
        self.rig.locked = True
        self.app.touch()
        if self.app.save():
            self.app.go(3)

    def keyPressEvent(self, e):
        if e.modifiers() & Qt.ControlModifier and self.active and e.key() in (Qt.Key_Z, Qt.Key_Y):
            self.active.canvas.undo() if e.key() == Qt.Key_Z else self.active.canvas.redo()
        else:
            super().keyPressEvent(e)


# ------------------------------------------------------------------------------------------------------
class MotionPage(Page):
    def __init__(self, app):
        super().__init__(app)
        self.lay.addLayout(row(label("Camera and motion", "h1"), None))
        self.lay.addWidget(label("First the locations are scanned and the camera is tracked, then the character is followed through them.", "muted", True))
        split = QSplitter()
        self.lay.addWidget(split, 1)
        left = QWidget()
        left.setMinimumWidth(350)
        l1 = QVBoxLayout(left)
        l1.setContentsMargins(0, 0, 0, 0)
        c1 = QFrame()
        c1.setObjectName("panel")
        a = QVBoxLayout(c1)
        a.addWidget(label("1. Locations and camera", "h2"))
        self.scene_text = label("", "muted", True)
        a.addWidget(self.scene_text)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Shot", "Location", "Camera", "Error"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellClicked.connect(lambda r, _: self.transport.seek(self.project.shots[r][0]))
        a.addWidget(self.table, 1)
        self.scene_button = button("Scan locations", self.solve_scene, "primary")
        a.addWidget(self.scene_button)
        l1.addWidget(c1, 1)
        c2 = QFrame()
        c2.setObjectName("panel")
        b = QVBoxLayout(c2)
        b.addWidget(label("2. Motion", "h2"))
        self.char_text = label("", "", True)
        b.addWidget(self.char_text)
        self.outline = QCheckBox("Separate overlapping characters")
        self.outline.setToolTip("Cuts the character out of every frame, so that limbs are not confused with someone else's in crowded shots. Several times slower.")
        self.mirror = QCheckBox("Double-check every frame")
        self.mirror.setToolTip("Reads each frame twice, once mirrored, which cancels detector bias. Twice the time.")
        self.mirror.setChecked(True)
        self.contacts = QCheckBox("Keep planted feet still")
        self.contacts.setChecked(True)
        for w in (self.outline, self.mirror, self.contacts):
            b.addWidget(w)
        self.smooth = QSlider(Qt.Horizontal)
        self.smooth.setRange(-10, 10)
        self.smooth.setToolTip("How strongly to suppress jitter")
        b.addLayout(row(label("Crisp", "muted"), self.smooth, label("Smooth", "muted")))
        self.track_button = button("Track motion", self.track, "primary")
        b.addWidget(self.track_button)
        self.motion_text = label("", "muted", True)
        b.addWidget(self.motion_text)
        l1.addWidget(c2)
        split.addWidget(left)
        right = QWidget()
        r = QVBoxLayout(right)
        r.setContentsMargins(0, 0, 0, 0)
        self.view = VideoView()
        self.view.overlay = self._overlay
        r.addWidget(self.view, 1)
        self.transport = Transport()
        self.transport.changed.connect(self._frame)
        self.show_scan = QCheckBox("Scan points")
        self.show_scan.setChecked(True)
        self.show_scan.toggled.connect(lambda *_: self.view.update())
        r.addLayout(row(self.transport, self.show_scan))
        self.timeline = Timeline()
        self.timeline.seeked.connect(self.transport.seek)
        r.addWidget(self.timeline)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([350, 900])
        self.next_button = button("Preview and export", lambda: app.go(4), "primary")
        self.lay.addLayout(row(None, self.next_button))
        self._cache = None

    @property
    def cid(self):
        return self.app.current_character

    def enter(self):
        p = self.project
        if self.cid is None or self.cid not in p.rigs or not p.rigs[self.cid].locked:
            locked = [c for c, r in p.rigs.items() if r.locked]
            self.app.current_character = locked[0] if locked else self.cid
        self.transport.setup(p.count, p.fps, p.shots)
        self.refresh()

    def leave(self):
        self.transport.pause()

    def refresh(self):
        p = self.project
        s, c = p.scene, p.character(self.cid)
        self.table.setRowCount(len(p.shots))
        for i, (a, b) in enumerate(p.shots):
            vals = [f"{i + 1}  ({(b - a) / p.fps:.1f} s)", "–", "–", "–"]
            if s:
                e = np.nanmedian(s.error[a:b]) if np.isfinite(s.error[a:b]).any() else np.nan
                vals[1:] = [f"Location {s.shot_location[i] + 1}", "Locked off" if s.static[i] else "Moving", f"{e:.2f} px" if np.isfinite(e) else "no texture"]
            for k, v in enumerate(vals):
                self.table.setItem(i, k, QTableWidgetItem(v))
        self.table.resizeColumnsToContents()
        if s:
            n = len(s.locations)
            self.scene_text.setText(f"{n} location{'s' if n != 1 else ''} scanned, {sum(len(x.points) for x in s.locations):,} points.")
        else:
            self.scene_text.setText("Tracks the background, solves the camera path for every shot and builds a 3D scan of each location.")
        self.scene_button.setText("Scan again" if s else "Scan locations")
        ready = self.cid in p.rigs and p.rigs[self.cid].locked
        self.scene_button.setEnabled(ready)
        self.track_button.setEnabled(bool(s) and ready)
        m = p.motions.get(self.cid)
        self.char_text.setText(f"Character: {c.name}" if c else "")
        self.track_button.setText("Track again" if m else "Track motion")
        if m:
            low = float(((m.confidence < 0.45) & m.valid).sum() / max(m.valid.sum(), 1))
            self.motion_text.setText(f"{m.valid.sum() / p.fps:.1f} s captured, typical joint error {m.error_px:.1f} px." + (f" {low:.0%} of frames are uncertain (dim bars in the timeline)." if low > 0.02 else ""))
        else:
            self.motion_text.setText("")
        self.next_button.setEnabled(m is not None)
        self._cache = None
        lanes = []
        if m and c:
            good, weak = [], []
            state = np.where(~m.valid, 0, np.where(m.confidence < 0.45, 1, 2))
            cut = np.r_[0, np.flatnonzero(np.diff(state)) + 1, len(state)]
            for x, y in zip(cut[:-1], cut[1:]):
                (good if state[x] == 2 else weak if state[x] == 1 else []).append((int(x), int(y - 1)))
            lanes = [(c.name, c.color, good), ("Uncertain", "#6a6f7d", weak)]
        self.timeline.setup(p.count, p.fps, p.shots, lanes)
        self._frame(self.transport.frame)

    def solve_scene(self):
        from ..pipeline import scene

        def done(s):
            self.project.scene = s
            self.project.motions.clear()
            self.app.touch()
            self.refresh()

        self.app.tasks.run("Scanning locations", lambda pr: scene.solve_scene(self.project, self.video, pr), done)

    def track(self):
        from ..pipeline import track

        opt = track.Options(self.mirror.isChecked(), self.outline.isChecked(), True, self.contacts.isChecked(), 10 ** (self.smooth.value() / 10))
        cid = self.cid

        def done(_):
            self.app.touch()
            if self.project.path:
                self.app.save()
            self.refresh()

        self.app.tasks.run("Tracking motion", lambda pr: track.track_character(self.project, self.video, cid, opt, pr), done)

    def _frame(self, f):
        if self.video is not None:
            self.view.set_frame(self.video[f])
            self.timeline.set_frame(f)

    def _overlay(self, q, s):
        p, f = self.project, self.transport.frame
        if p.scene is None:
            return
        S = p.scene
        cam = Cameras(S.rotation[f : f + 1], S.translation[f : f + 1], S.focal[f : f + 1], np.array([p.width, p.height]) / 2)
        if self.show_scan.isChecked():
            loc = S.locations[S.shot_location[p.shot_of(f)]]
            step = max(1, len(loc.points) // 5000)
            uv, z = cam.project(loc.points[None, ::step].astype(float))
            uv, z = uv[0], z[0]
            ok = (z > 0.1) & (uv > 0).all(1) & (uv < [p.width, p.height]).all(1)
            q.setPen(QPen(QColor(91, 140, 255, 150), 2.2 / s, Qt.SolidLine, Qt.RoundCap))
            q.drawPoints([QPointF(*x) for x in uv[ok]])
        m = p.motions.get(self.cid)
        if m is None or not m.valid[f]:
            return
        offs = p.rigs[self.cid].proportions.offsets()
        g, pos = Pose(m.local[f : f + 1], m.root[f : f + 1]).fk(offs)
        uv, z = cam.project(pos)
        front = np.einsum("nij,nj->ni", g[0], sk.FRONT)
        mid = pos[0].copy()
        for a, b in sk.SEGMENTS:
            mid[a] = (pos[0, a] + pos[0, b]) / 2
        fins, _ = cam.project((mid + front * np.where(sk.IS_FINGER, 0.028, 0.10)[:, None])[None])
        eye = S.camera_centers()[f]
        d = eye - mid
        facing = (front * d).sum(1) / np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        draw_skeleton(q, uv[0], z[0], facing, fins[0], s)

    def keyPressEvent(self, e):
        if not self.transport.key(e):
            super().keyPressEvent(e)


# ------------------------------------------------------------------------------------------------------
class PreviewPage(Page):
    def __init__(self, app):
        super().__init__(app)
        self.char3d = None
        self.lay.addLayout(row(label("Preview and export", "h1"), None))
        split = QSplitter()
        self.lay.addWidget(split, 1)
        mid = QWidget()
        m = QVBoxLayout(mid)
        m.setContentsMargins(0, 0, 0, 0)
        self.view = Viewport()
        self.view.key_pressed.connect(self.keyPressEvent)
        self.view.failed.connect(lambda t: self.message.setText(t))
        m.addWidget(self.view, 1)
        self.transport = Transport()
        self.transport.changed.connect(self._frame)
        self.orbit = button("Free view", lambda: self._film(False), checkable=True)
        self.film = button("Film camera", lambda: self._film(True), tip="Look through the tracked camera, over the original footage", checkable=True)
        grp = QButtonGroup(self)
        grp.addButton(self.orbit)
        grp.addButton(self.film)
        self.orbit.setChecked(True)
        m.addLayout(row(self.transport, self.orbit, self.film))
        self.timeline = Timeline()
        self.timeline.seeked.connect(self.transport.seek)
        m.addWidget(self.timeline)
        split.addWidget(mid)
        side = QFrame()
        side.setObjectName("panel")
        side.setMinimumWidth(290)
        r = QVBoxLayout(side)
        r.addWidget(label("Motion", "h2"))
        self.choice = QComboBox()
        self.choice.activated.connect(lambda *_: self._select(self.choice.currentData()))
        r.addWidget(self.choice)
        r.addSpacing(6)
        r.addWidget(label("Model", "h2"))
        self.model_text = label("Import a character rigged by Mixamo to see it perform the motion.", "muted", True)
        r.addWidget(self.model_text)
        r.addWidget(button("Import FBX model…", self.import_model))
        r.addSpacing(6)
        r.addWidget(label("Show", "h2"))
        for key, text in (("mesh", "Model"), ("skeleton", "Skeleton"), ("scan", "Location scan"), ("path", "Camera path"), ("video", "Footage behind film camera")):
            c = QCheckBox(text)
            c.setChecked(True)
            c.toggled.connect(lambda on, k=key: (self.view.layers.__setitem__(k, on), self.view.update()))
            r.addWidget(c)
        r.addStretch(1)
        r.addWidget(label("Export", "h2"))
        self.with_mesh = QRadioButton("Animation with model")
        self.no_mesh = QRadioButton("Animation only")
        self.no_mesh.setChecked(True)
        r.addWidget(self.with_mesh)
        r.addWidget(self.no_mesh)
        self.range = QComboBox()
        r.addWidget(self.range)
        self.in_place = QCheckBox("Start at the origin")
        self.in_place.setToolTip("Moves the first exported frame to x = 0, z = 0")
        self.in_place.setChecked(True)
        r.addWidget(self.in_place)
        self.export_button = button("Export FBX…", self.export, "primary")
        r.addWidget(self.export_button)
        self.message = label("", "muted", True)
        r.addWidget(self.message)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([940, 300])
        self.cid = None

    def enter(self):
        p = self.project
        self.choice.clear()
        for cid in p.motions:
            c = p.character(cid)
            self.choice.addItem(c.name if c else f"Character {cid}", cid)
        self.transport.setup(p.count, p.fps, p.shots)
        self.view.set_scene(p.scene, p.shots, (p.width, p.height))
        if self.char3d is None and p.model_path and Path(p.model_path).is_file():
            self.load_model(p.model_path)
        cid = self.app.current_character if self.app.current_character in p.motions else next(iter(p.motions), None)
        if cid is not None:
            self.choice.setCurrentIndex(self.choice.findData(cid))
            self._select(cid)
        self._models()

    def leave(self):
        self.transport.pause()

    def _models(self):
        self.with_mesh.setEnabled(self.char3d is not None)
        if self.char3d is None:
            self.no_mesh.setChecked(True)

    def _select(self, cid):
        p = self.project
        self.cid = self.app.current_character = cid
        m = p.motions[cid]
        self.offs = p.rigs[cid].proportions.offsets()
        g, pos = Pose(m.local, m.root).fk(self.offs)
        self.g, self.pos = g, pos
        self.view.set_motion(pos, g, m.valid)
        self._retarget()
        c = p.character(cid)
        on = np.flatnonzero(np.diff(np.r_[0, m.valid.astype(int), 0]))
        self.timeline.setup(p.count, p.fps, p.shots, [(c.name, c.color, [(int(a), int(b - 1)) for a, b in zip(on[::2], on[1::2])])])
        self.range.clear()
        self.range.addItem("Whole video", None)
        for i, (a, b) in enumerate(p.shots):
            v = np.flatnonzero(m.valid[a:b])
            if len(v) >= 2:
                self.range.addItem(f"Shot {i + 1}  ({len(v) / p.fps:.1f} s)", (int(a + v[0]), int(a + v[-1] + 1)))
        if not m.valid[self.transport.frame] and m.valid.any():
            self.transport.seek(int(np.flatnonzero(m.valid)[0]))
        self._frame(self.transport.frame)

    def _retarget(self):
        if self.char3d is None or self.cid is None:
            self.view.set_character(None, None)
            return
        m = self.project.motions[self.cid]
        self._glob = self.char3d.retarget(self.g, m.root, self.project.rigs[self.cid].proportions.hip_height)[2]
        self.view.set_character(self.char3d, self._place(self._glob))

    def _place(self, glob):
        """In the preview the model is scaled to the tracked character, so it fits the footage."""
        ratio = self.project.rigs[self.cid].proportions.hip_height / self.char3d.hip_height()
        out = glob.copy()
        out[..., :3, :] *= ratio
        return out

    def _film(self, on):
        self.view.film = on
        self._frame(self.transport.frame)

    def _frame(self, f):
        if self.video is None:
            return
        self.timeline.set_frame(f)
        self.view.set_frame(f, self.video[f] if self.view.film and self.view.layers["video"] else None)

    def import_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import FBX model", self.app.last_dir(), "FBX model (*.fbx)")
        if path:
            self.load_model(path)
            self._retarget()
            self._models()

    def load_model(self, path):
        from ..core.fbx import FbxError
        from ..core.fbx_scene import FbxCharacter

        try:
            self.char3d = FbxCharacter(path)
        except (FbxError, OSError) as exc:
            QMessageBox.warning(self, "Could not import the model", str(exc))
            return
        self.project.model_path = path
        self.app.touch()
        tris = sum(len(m.positions) for m in self.char3d.meshes) // 3
        self.model_text.setText(f"{Path(path).name}\n{len(self.char3d.map)} bones matched, {tris:,} triangles")
        self.with_mesh.setChecked(bool(tris))

    def reset(self):
        self.char3d = None
        self.cid = None
        self.view.set_character(None, None)
        self.model_text.setText("Import a character rigged by Mixamo to see it perform the motion.")

    def export(self):
        c = self.project.character(self.cid)
        safe = "".join(ch for ch in c.name if ch.isalnum() or ch in " -_").strip() or "animation"
        path, _ = QFileDialog.getSaveFileName(self, "Export animation", str(Path(self.app.last_dir()) / f"{safe}.fbx"), "FBX animation (*.fbx)")
        if path:
            self.export_to(path if path.lower().endswith(".fbx") else path + ".fbx")

    def export_to(self, path):
        from ..core.fbx_scene import FbxCharacter, skeleton_document

        p = self.project
        m, prop = p.motions[self.cid], p.rigs[self.cid].proportions
        a, b = self.range.currentData() or (0, p.count)
        root = m.root[a:b].copy()
        if self.in_place.isChecked():
            root[:, [0, 2]] -= root[0, [0, 2]]
        model = self.char3d or FbxCharacter(doc=skeleton_document(prop))
        try:
            model.export(path, self.g[a:b], root, prop.hip_height, p.fps, p.character(self.cid).name, self.char3d is not None and self.with_mesh.isChecked())
        except OSError as exc:
            QMessageBox.warning(self, "Could not export", str(exc))
            return
        self.message.setText(f"Exported {b - a} frames to {Path(path).name}")

    def keyPressEvent(self, e):
        if not self.transport.key(e):
            super().keyPressEvent(e)
