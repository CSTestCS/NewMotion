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

    t0 = time.perf_counter()
    try:
        _run(out, args[1:], say)
    except BaseException:
        say("FAILED\n" + traceback.format_exc())
        log.close()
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
    win.dirty = False
    win.close()
