"""``NewMotion --self-test OUT [VIDEO [MODEL.fbx]]``: exercise the installed application end to end.

Used by the build to prove that the packaged executable works, and useful for
support.  Writes ``selftest.log``, screenshots and an exported animation to OUT.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path


def run(args) -> int:
    out = Path(args[0] if args else "selftest").resolve()
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "selftest.log", "w", encoding="utf-8", buffering=1)

    def say(*a):
        print(f"[{time.perf_counter() - t0:7.1f}s]", *a, file=log)
        if sys.stdout:
            print(*a, flush=True)

    from newmotion import crashlog

    errors = []
    crashlog.install(out / "crash.log", errors.append)
    t0 = time.perf_counter()
    try:
        _run(out, args[1:], say)
    except BaseException:
        say("FAILED\n" + traceback.format_exc())
        log.close()
        return 1
    if errors:
        say("FAILED\n" + "\n".join(errors))
        return 1
    say("PASSED")
    log.close()
    return 0


def _run(out: Path, args, say):
    os.environ.setdefault("QT_OPENGL", "software")
    import numpy as np
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from newmotion import __version__
    from newmotion.core import models
    from newmotion.core import skeleton as sk
    from newmotion.core.fbx_scene import FbxCharacter, skeleton_document
    from newmotion.core.jobs import Progress
    from newmotion.ui import theme
    from newmotion.ui.main_window import MainWindow
    from newmotion.ui.viewport import configure_format

    say("NewMotion", __version__, "| device:", models.device_name())
    configure_format()
    app = QApplication.instance() or QApplication(["NewMotion"])
    app.setStyle("Fusion")
    app.setStyleSheet(theme.QSS)

    # No dialog may block an unattended run.
    def refuse(*a, **k):
        raise RuntimeError(f"Unexpected dialog: {[x for x in a if isinstance(x, str)]}")

    QMessageBox.warning = QMessageBox.question = QMessageBox.information = refuse
    QMessageBox.exec = lambda self: refuse(self.text() + "\n" + self.detailedText())
    QFileDialog.getSaveFileName = staticmethod(refuse)

    win = MainWindow()
    win.show()

    def settle():
        while win.tasks.busy:
            app.processEvents()
            time.sleep(0.01)
        for _ in range(8):
            app.processEvents()

    def shot(name):
        settle()
        win.grab().save(str(out / f"{name}.png"))
        say("screen:", name)

    shot("1_footage")
    prop = sk.Proportions()
    rig = FbxCharacter(doc=skeleton_document(prop))
    rig.export(out / "skeleton.fbx", np.tile(np.eye(3), (4, sk.N, 1, 1)), np.tile([0, prop.hip_height, 0], (4, 1)), prop.hip_height, 24)
    assert len(FbxCharacter(out / "skeleton.fbx").map) == sk.N
    say("FBX round trip ok")
    from newmotion.ui.viewport import Viewport

    view, trouble = Viewport(), []
    view.failed.connect(trouble.append)
    view.resize(320, 240)
    view.show()
    settle()
    if view.ctx is None:
        raise RuntimeError("OpenGL did not start: " + " ".join(trouble))
    say("OpenGL:", view.ctx.info["GL_RENDERER"], view.ctx.info["GL_VERSION"])
    view.close()
    if not args:
        win.dirty = False
        win.close()
        return

    models.download_models(Progress())
    used, run_model = {}, models.run_model

    def noted(name, feeds):
        used[name] = None
        return run_model(name, feeds)

    models.run_model = noted
    say("models ready")
    win.go(0)
    win.import_video(args[0])
    settle()
    p = win.project
    assert p.characters, "no characters found"
    say("scan:", len(p.shots), "shots,", len(p.detections), "sightings,", len(p.characters), "characters")
    best = max(p.characters, key=lambda c: int((p.detections.char == c.id).sum()))
    win.current_character = best.id
    win.pages[1].confirm_all()
    win.pages[1].transport.seek(int(p.detections.frame[p.detections.char == best.id][0]))
    shot("2_characters")
    p.path = str(out / "selftest.nmproj")
    win.pages[1].finish()
    shot("3_skeleton_proposal")
    page = win.pages[2]
    page.solve()
    settle()
    say("proportions:", page.result.text())
    shot("3_skeleton")
    page.lock()
    settle()
    win.pages[3].solve_scene()
    settle()
    say("scene:", win.pages[3].scene_text.text())
    win.pages[3].track()
    settle()
    say("motion:", win.pages[3].motion_text.text())
    say("device:", models.device_report())
    say("networks:", *used)
    assert not models._untunable, f"could not adapt {models._untunable}"
    assert any("@any" in n for n in used)
    m = win.project.motions[best.id]
    assert np.isfinite(m.local).all() and np.isfinite(m.root).all() and m.valid.sum() > 5
    win.pages[3].transport.seek(int(np.flatnonzero(m.valid)[m.valid.sum() // 2]))
    shot("4_motion")
    win.go(4)
    pv = win.pages[4]
    if len(args) > 1:
        pv.load_model(args[1])
        pv._retarget()
        pv._models()
    pv.transport.seek(win.pages[3].transport.frame)
    shot("5_preview")
    if pv.view.ctx is None:
        raise RuntimeError("OpenGL preview did not start: " + pv.message.text())
    pv.film.click()
    shot("5_preview_film")
    pv.export_to(str(out / "animation.fbx"))
    c = FbxCharacter(out / "animation.fbx")
    assert len(c.map) >= 20
    say("exported:", pv.message.text())
    assert win.save()
    win.open_project(str(out / "selftest.nmproj"))
    settle()
    assert win.project.motions, "project did not reload"
    say("project reloaded")
    _wrong_identity(app, win, out, settle, shot, say)
    win.dirty = False
    win.close()


def _wrong_identity(app, win, out, settle, shot, say):
    """Two people were taken for one: tell them apart with the mouse, in every way the page offers."""
    from PySide6.QtCore import QPoint, Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QInputDialog, QLineEdit, QPushButton

    start = str(Path(win.project.path).with_name("identity.nmproj"))
    win.project.path = start
    ids = [c.id for c in win.project.characters]
    for k in ids[1:]:
        win.project.merge(ids[0], k)
    win.project.characters[0].status = "pending"
    win.project.save()

    def name_it():
        m = app.activeModalWidget()
        if isinstance(m, QInputDialog):
            e = m.findChild(QLineEdit)
            QTest.keyClicks(e, "Second")
            QTest.keyClick(e, Qt.Key_Return)

    names = QTimer()
    names.timeout.connect(name_it)
    names.start(150)

    def choose(*texts):
        m = app.activePopupWidget()
        if m is None:
            QTimer.singleShot(50, lambda: choose(*texts))
            return
        for t in texts[:-1]:
            a = next(a for a in m.actions() if a.text() == t)
            QTest.mouseMove(m, m.actionGeometry(a).center())
            m.setActiveAction(a)
            QTest.keyClick(m, Qt.Key_Right)
            app.processEvents()
            m = a.menu()
        a = next(a for a in m.actions() if a.text() == texts[-1])
        QTest.mouseClick(m, Qt.LeftButton, Qt.NoModifier, m.actionGeometry(a).center())

    import shutil

    keep = start + ".original"
    shutil.copy(start, keep)
    for way in ("Two people in one?", "This whole appearance is…", "From here on it is…", "Only this frame is…", "drawn", "missed"):
        win.dirty = False
        shutil.copy(keep, start)
        win.open_project(start)
        settle()
        win.go(1)
        settle()
        page, d = win.pages[1], win.project.detections
        page.transport.seek(int(np_median(d.frame)))
        settle()
        cid = win.project.characters[0].id
        page.select(cid, seek=False)
        box = page._boxes()[-1][1]
        if way == "missed":  # as if the scan had never seen this person
            there = d.track != d.track[page._boxes()[-1][0]]
            for f in d.FIELDS:
                setattr(d, f, getattr(d, f)[there])
        r = page.view.frame_rect()
        s = r.width() / win.project.width
        pos = lambda x, y: QPoint(int(r.x() + x * s), int(r.y() + y * s))  # noqa: E731
        if way == "Two people in one?":

            def separate():
                m = app.activeModalWidget()
                if m is None or not hasattr(m, "chosen"):
                    QTimer.singleShot(50, separate)
                    return
                if page.thumbs.busy:  # wait for the pictures
                    QTimer.singleShot(50, separate)
                    return
                m.grab().save(str(out / "6_two_people.png"))
                QTest.keyClicks(m.name, "Second")
                QTest.mouseClick(m.ok, Qt.LeftButton)

            QTimer.singleShot(100, separate)
            b = next(b for b in page.cards[cid].findChildren(QPushButton) if b.text() == way)
            QTest.mouseClick(b, Qt.LeftButton)
        elif way in ("drawn", "missed"):
            QTest.mouseClick(page.add_button, Qt.LeftButton)
            QTest.mousePress(page.view, Qt.LeftButton, Qt.NoModifier, pos(box[0] + 2, box[1] + 2))
            QTest.mouseMove(page.view, pos((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
            settle()
            QTimer.singleShot(100, lambda: choose(*(["This whole appearance is…"] if way == "drawn" else []), "New character…"))
            QTest.mouseRelease(page.view, Qt.LeftButton, Qt.NoModifier, pos(box[2] - 2, box[3] - 2))
        else:
            QTimer.singleShot(100, lambda: choose(way, "New character…"))
            QTest.mouseClick(page.view, Qt.LeftButton, Qt.NoModifier, pos((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
        settle()
        say("identity,", way, [(c.name, int((d.char == c.id).sum())) for c in win.project.characters])
        assert [c.name for c in win.project.characters][1:] == ["Second"]
        shot("6_identity")
        page.confirm_all()
        page.finish()
        settle()
        rig = win.pages[2]
        for i in range(rig.choice.count()):
            rig.choice.setCurrentIndex(i)
            rig.load_character(rig.choice.itemData(i))
            settle()
            say("  skeleton of", rig.choice.itemText(i), "from", len(rig.rig.views) if rig.rig else 0, "stills")
            if rig.rig:
                rig.solve()
                settle()
                rig.lock()
                settle()
                win.go(2)
                settle()
    names.stop()


def np_median(x):
    import numpy as np

    return np.median(x)
