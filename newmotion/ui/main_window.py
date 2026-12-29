"""Main window: navigation, project handling and the progress bar."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QMainWindow, QMessageBox, QProgressBar, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from .. import APP_NAME
from ..core.project import Project, ProjectError
from ..core.video import VideoError, VideoReader
from . import pages
from .tasks import TaskRunner
from .widgets import label

STEPS = ["Footage", "Characters", "Skeleton", "Camera and motion", "Preview and export"]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.project = Project()
        self.video: VideoReader | None = None
        self.current_character = None
        self.dirty = False
        self.settings = QSettings("NewMotion", "NewMotion")
        self.tasks = TaskRunner(self)
        self.setWindowIcon(QIcon(str(Path(__file__).with_name("icon.png"))))
        self.resize(1440, 900)
        self.setMinimumSize(1080, 680)

        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        body = QHBoxLayout()
        body.setSpacing(0)
        side = QWidget()
        side.setObjectName("side")
        side.setAttribute(Qt.WA_StyledBackground)
        side.setFixedWidth(196)
        s = QVBoxLayout(side)
        s.setContentsMargins(10, 16, 10, 12)
        s.addWidget(label(APP_NAME, "brand"))
        s.addSpacing(12)
        self.steps, group = [], QButtonGroup(self)
        for i, name in enumerate(STEPS):
            b = QPushButton(f"{i + 1}   {name}")
            b.setObjectName("step")
            b.setCheckable(True)
            b.clicked.connect(lambda _, i=i: self.go(i))
            group.addButton(b)
            s.addWidget(b)
            self.steps.append(b)
        s.addStretch(1)
        self.file_label = label("", "muted", True)
        s.addWidget(self.file_label)
        body.addWidget(side)
        self.stack = QStackedWidget()
        self.pages = [pages.StartPage(self), pages.CharactersPage(self), pages.RigPage(self), pages.MotionPage(self), pages.PreviewPage(self)]
        for p in self.pages:
            self.stack.addWidget(p)
        body.addWidget(self.stack, 1)
        outer.addLayout(body, 1)

        self.bar = QFrame()
        self.bar.setObjectName("panel")
        t = QHBoxLayout(self.bar)
        t.setContentsMargins(14, 8, 14, 8)
        self.bar_text = label("")
        self.bar_text.setMinimumWidth(380)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel)
        t.addWidget(self.bar_text)
        t.addWidget(self.progress, 1)
        t.addWidget(self.cancel_button)
        self.bar.hide()
        outer.addWidget(self.bar)
        self.setCentralWidget(root)

        self.tasks.started.connect(self._started)
        self.tasks.progressed.connect(self._progressed)
        self.tasks.finished.connect(self._finished)
        self.tasks.failed.connect(self._failed)
        self._menus()
        self.go(0)

    def _menus(self):
        m = self.menuBar().addMenu("File")
        for text, key, fn in (("New from video…", QKeySequence.New, lambda: self.pages[0].choose()), ("Open project…", QKeySequence.Open, lambda: self.open_project()), ("Save", QKeySequence.Save, lambda: self.save()), ("Save as…", QKeySequence.SaveAs, lambda: self.save(ask=True)), ("Quit", QKeySequence.Quit, self.close)):
            a = QAction(text, self)
            a.setShortcut(key)
            a.triggered.connect(lambda *_, f=fn: f())
            m.addAction(a)

    # -- navigation -----------------------------------------------------------------------
    def available(self, i) -> bool:
        p = self.project
        if i == 0:
            return True
        if self.video is None or p.detections is None:
            return False
        return [True, True, p.confirmed, any(r.locked for r in p.rigs.values()), bool(p.motions)][i]

    def go(self, i):
        if self.tasks.busy or not self.available(i):
            self._sync()
            return
        self.stack.currentWidget().leave()
        self.stack.setCurrentIndex(i)
        self.stack.currentWidget().enter()
        self._sync()

    def _sync(self):
        cur = self.stack.currentIndex()
        for i, b in enumerate(self.steps):
            b.setEnabled(self.available(i) and (not self.tasks.busy or i == cur))
            b.setChecked(i == cur)
        name = Path(self.project.path).stem if self.project.path else (Path(self.project.video).stem if self.project.video else "")
        self.setWindowTitle((f"{name}{' •' if self.dirty else ''} – " if name else "") + APP_NAME)
        self.file_label.setText(name)

    def touch(self):
        self.dirty = True
        self._sync()

    # -- jobs --------------------------------------------------------------------------------
    def _started(self, title):
        self.bar_text.setText(title)
        self.progress.setValue(0)
        self.cancel_button.setEnabled(True)
        self.bar.show()
        self.stack.setEnabled(False)
        self.menuBar().setEnabled(False)
        self._sync()

    def _progressed(self, f, msg):
        self.progress.setValue(int(f * 1000))
        if msg:
            self.bar_text.setText(msg)

    def _finished(self):
        self.bar.hide()
        self.stack.setEnabled(True)
        self.menuBar().setEnabled(True)
        self._sync()

    def _failed(self, message, details):
        box = QMessageBox(QMessageBox.Warning, "Something went wrong", message, QMessageBox.Ok, self)
        box.setDetailedText(details)
        box.exec()

    def _cancel(self):
        self.cancel_button.setEnabled(False)
        self.bar_text.setText("Stopping…")
        self.tasks.cancel()

    # -- files ----------------------------------------------------------------------------------
    def last_dir(self):
        return self.settings.value("last_dir", str(Path.home()))

    def recent_projects(self):
        r = self.settings.value("recent", []) or []
        r = [r] if isinstance(r, str) else list(r)
        return [p for p in r if Path(p).is_file()]

    def _remember(self, path):
        path = str(Path(path).resolve())
        self.settings.setValue("last_dir", str(Path(path).parent))
        if path.endswith(".nmproj"):
            self.settings.setValue("recent", [path] + [p for p in self.recent_projects() if p != path][:7])

    def _may_discard(self) -> bool:
        if not self.dirty or self.project.detections is None:
            return True
        a = QMessageBox.question(self, "Save changes?", "Save the changes to this project first?", QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        return a == QMessageBox.Discard or (a == QMessageBox.Save and self.save())

    def import_video(self, path):
        from ..pipeline import scan

        if self.tasks.busy or not self._may_discard():
            return
        try:
            video = VideoReader(path)
        except VideoError as exc:
            QMessageBox.warning(self, "Could not open the video", str(exc))
            return
        self._remember(path)

        def done(project):
            self._adopt(project, video)
            self.dirty = True
            self.go(1)

        self.tasks.run("Scanning footage", lambda pr: scan.scan(video, pr), done)

    def _adopt(self, project, video):
        if self.video is not None and self.video is not video:
            self.video.close()
        self.project, self.video = project, video
        self.current_character = None
        self.pages[2].cid = None
        self.pages[4].reset()

    def open_project(self, path=None):
        if self.tasks.busy or not self._may_discard():
            return
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Open project", self.last_dir(), "NewMotion project (*.nmproj)")
            if not path:
                return
        try:
            p = Project.load(path)
            if not Path(p.video).is_file():
                QMessageBox.information(self, "Find the video", f"The video for this project has moved:\n{p.video}\n\nPlease show where it is now.")
                v, _ = QFileDialog.getOpenFileName(self, "Locate video", str(Path(path).parent), pages.VIDEO_FILTER)
                if not v:
                    return
                p.video = v
            video = VideoReader(p.video)
            if len(video) != p.count:
                raise ProjectError("That video is not the one this project was made from (its length differs).")
        except (ProjectError, VideoError, OSError) as exc:
            QMessageBox.warning(self, "Could not open the project", str(exc))
            return
        self._adopt(p, video)
        self.dirty = False
        self._remember(path)
        self.go(max(i for i in range(5) if self.available(i)))

    def save(self, ask=False) -> bool:
        if self.project.detections is None:
            return False
        path = self.project.path
        if ask or not path:
            start = path or str(Path(self.project.video).with_suffix(".nmproj"))
            path, _ = QFileDialog.getSaveFileName(self, "Save project", start, "NewMotion project (*.nmproj)")
            if not path:
                return False
            if not path.endswith(".nmproj"):
                path += ".nmproj"
        try:
            self.project.save(path)
        except OSError as exc:
            QMessageBox.warning(self, "Could not save", str(exc))
            return False
        self.dirty = False
        self._remember(path)
        self._sync()
        return True

    def closeEvent(self, e):
        if not self._may_discard():
            e.ignore()
            return
        self.tasks.shutdown()
        e.accept()
