import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path

import numpy as np
import pytest
from newmotion.core import skeleton as sk
from newmotion.core.project import Detections, Project, RigView
from newmotion.pipeline import scan
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

SAMPLE = Path(__file__).parent / "data" / "sample.mp4"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def canvas(app):
    from newmotion.ui.rig_canvas import RigCanvas

    rest = sk.Proportions().rescaled(1.75).rest_positions()
    joints = rest @ np.diag([1.0, -1, -1]) + [0, 0.9, 4.0]
    view = RigView(0, 800.0, np.zeros((133, 4)), joints, np.tile(np.diag([1.0, -1, -1]), (sk.N, 1, 1)), np.zeros(sk.N, bool), np.zeros(sk.N, bool), np.array([300.0, 60, 660, 500]))
    c = RigCanvas()
    c.resize(700, 700)
    c.set_view(view, np.zeros((540, 960, 3), np.uint8))
    c.show()
    app.processEvents()
    return c


def at(c, points):
    uv = c._project(points) * c.zoom + c.origin
    return QPoint(*(int(round(v)) for v in uv))


def drag(c, a, b, mod=Qt.NoModifier):
    QTest.mousePress(c, Qt.LeftButton, mod, a)
    for u in (0.3, 0.7, 1.0):
        q = QPointF(a + (b - a) * u)
        c.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, q, c.mapToGlobal(q), Qt.NoButton, Qt.LeftButton, mod))
    QTest.mouseRelease(c, Qt.LeftButton, mod, b)


def test_dragging_a_joint_moves_only_that_joint_and_can_be_undone(canvas):
    j, before = sk.INDEX["LeftForeArm"], canvas.view.joints.copy()
    start = at(canvas, before[j])
    drag(canvas, start, start + QPoint(30, 40))
    after = canvas.view.joints
    assert (at(canvas, after[j]) - start - QPoint(30, 40)).manhattanLength() <= 3
    assert after[j, 2] == pytest.approx(before[j, 2])
    assert np.allclose(after[sk.INDEX["LeftHand"]], before[sk.INDEX["LeftHand"]])
    assert canvas.view.edited[j]
    canvas.undo()
    assert np.allclose(canvas.view.joints, before) and not canvas.view.edited.any()
    canvas.redo()
    assert canvas.view.edited[j]


def test_shift_drag_moves_the_limb(canvas):
    j, before = sk.INDEX["LeftForeArm"], canvas.view.joints.copy()
    start = at(canvas, before[j])
    drag(canvas, start, start + QPoint(0, 40), Qt.ShiftModifier)
    d = canvas.view.joints - before
    assert np.allclose(d[sk.INDEX["LeftHand"]], d[j]) and d[j, 1] > 0.05


def test_side_view_changes_depth_but_not_the_picture(canvas):
    j, before = sk.INDEX["LeftFoot"], canvas._project(canvas.view.joints).copy()
    z = canvas.view.joints[j, 2]
    canvas.side = True
    canvas.fit()
    start = at(canvas, canvas.view.joints[j])
    drag(canvas, start, start + QPoint(40, 0))
    canvas.side = False
    assert canvas.view.joints[j, 2] > z + 0.03
    assert np.allclose(canvas._project(canvas.view.joints)[j], before[j], atol=0.01)


def test_rolling_a_bone_by_its_fin(canvas):
    j = sk.INDEX["RightArm"]
    joints = canvas.view.joints.copy()
    canvas.roll(j, np.pi / 2)  # start with the fin pointing up or down in the picture
    tip = canvas._fin_tips()[0][j]
    start = at(canvas, tip)
    front = canvas._fin_tips()[1][j].copy()
    canvas.view.turned[:] = False
    drag(canvas, start, start + QPoint(0, 25 if front[1] < 0 else -25))
    assert canvas.view.turned[j] and np.allclose(canvas.view.joints, joints)
    now = canvas._fin_tips()[1][j]
    assert now @ front < 0.99
    canvas.select(j)
    canvas.flip_selected()
    assert canvas._fin_tips()[1][j] @ now == pytest.approx(-1, abs=1e-6)


@pytest.fixture
def window(app, monkeypatch, tmp_path):
    from newmotion.ui.main_window import MainWindow

    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path))
    p = Project()
    p.video, p.fps, p.count, p.width, p.height, p.shots, p.sample_step = str(SAMPLE), 24.0, 36, 960, 400, [(0, 36)], 4
    frames = np.repeat(np.arange(0, 36, 4), 2)
    n = len(frames)
    who = np.tile([0, 1], n // 2)
    box = np.where(who[:, None] == 0, [200, 20, 380, 390], [500, 30, 700, 390]).astype(np.float32)
    emb = np.eye(8, dtype=np.float32)[who]
    p.detections = Detections(
        frame=frames, box=box, score=np.ones(n, np.float32), track=who.copy(), char=who.copy(), kps=np.zeros((n, 133, 4), np.float32), emb=emb, face=np.zeros((n, 128), np.float32),
        face_size=np.zeros(n, np.float32), colour=np.zeros((n, 8, 40), np.float32), parts=np.zeros((n, 8), np.float32), build=np.zeros((n, 6), np.float32),
    )  # fmt: skip
    p.new_character("Ada")
    p.new_character("Bo")
    p.save(tmp_path / "p.nmproj")
    w = MainWindow()
    w.show()
    w.open_project(str(tmp_path / "p.nmproj"))
    while w.tasks.busy:
        app.processEvents()
    w.go(1)
    yield w
    w.dirty = False
    w.close()


def test_characters_must_be_reviewed_before_continuing(window):
    page = window.pages[1]
    assert not page.next_button.isEnabled()
    window.project.characters[0].status = "confirmed"
    page.refresh()
    assert not page.next_button.isEnabled()
    window.project.characters[1].status = "rejected"
    page.refresh()
    assert page.next_button.isEnabled()


def test_reassigning_part_of_an_appearance(window):
    p = window.project
    d = p.detections
    i = int(np.flatnonzero((d.char == 0) & (d.frame == 16))[0])
    scan.split_track(p, i, 1, "after")
    assert set(d.frame[d.char == 0]) == {0, 4, 8, 12}
    window.pages[1].refresh()
    p.merge(1, 0)
    window.pages[1].refresh()
    assert [c.name for c in p.characters] == ["Bo"] and (d.char == 1).all()


def test_slow_graphics_draw_fewer_points_only_while_moving(app):
    from newmotion.ui.viewport import Viewport

    v = Viewport()
    for _ in range(20):
        v._pace(200)
    assert v._detail == pytest.approx(0.03)
    for _ in range(30):
        v._pace(5)
    assert v._detail == 1
    v._move()
    assert v._moving
    QTest.qWait(400)
    assert not v._moving


def test_bone_shapes_skip_bones_without_length(app):
    from newmotion.ui.viewport import bone_shapes

    P, R = np.random.default_rng(0).normal(size=(sk.N, 3)), np.tile(np.eye(3), (sk.N, 1, 1))
    tris, cols = bone_shapes(P, R)
    assert tris.shape == (len(sk.SEGMENTS) * 24, 3) and cols.shape == (len(tris), 4)
    a, b = sk.SEGMENTS[0]
    P[b] = P[a]
    tris, cols = bone_shapes(P, R)
    assert np.isfinite(tris).all() and np.isfinite(cols).all() and len(tris) < len(sk.SEGMENTS) * 24


def one_identity(window):
    """Both people are taken for Ada."""
    p = window.project
    truth = p.detections.char.copy()
    p.merge(0, 1)
    window.pages[1].refresh()
    return p, truth


def test_separating_two_people_that_share_an_identity(window, app):
    from newmotion.ui.split_dialog import SplitDialog

    p, truth = one_identity(window)
    page = window.pages[1]

    def answer():
        dlg = app.activeModalWidget()
        if not isinstance(dlg, SplitDialog):
            QTimer.singleShot(20, answer)
            return
        dlg.name.setText("Bo")
        QTest.mouseClick(dlg.ok, Qt.LeftButton)

    QTimer.singleShot(50, answer)
    page.separate(0)
    assert [c.name for c in p.characters] == ["Ada", "Bo"]
    assert len(set(zip(truth.tolist(), p.detections.char.tolist()))) == 2  # exactly the two people
    assert p.characters[1].status == "confirmed" and page.current == p.characters[1].id


def test_split_window_needs_someone_on_each_side(window):
    from newmotion.ui.split_dialog import SplitDialog

    p, truth = one_identity(window)
    dlg = SplitDialog(window, p, window.pages[1].thumbs, 0)
    assert dlg.ok.isEnabled()  # a suggestion is marked already
    pics = [w for _, _, ws in dlg.parts for w in ws]
    for w in pics:
        w.marked = True
    dlg._update()
    assert not dlg.ok.isEnabled()
    for w in pics:
        w.marked = False
    dlg._update()
    assert not dlg.ok.isEnabled()
    QTest.mouseClick(pics[0], Qt.LeftButton)
    assert dlg.ok.isEnabled() and 0 < len(dlg.chosen()) < len(p.detections)
    dlg.reject()


def test_change_of_person_within_an_appearance_is_cut_exactly(window):
    from newmotion.ui.split_dialog import SplitDialog

    p, _ = one_identity(window)
    d = p.detections
    keep = d.track == 0
    for f in d.FIELDS:
        setattr(d, f, getattr(d, f)[keep])
    d.emb[:6], d.emb[6:] = np.eye(8)[0], np.eye(8)[1]
    dlg = SplitDialog(window, p, window.pages[1].thumbs, 0)
    assert dlg.chosen().tolist() == [6, 7, 8]
    assert scan.reassign(p, dlg.chosen(), p.new_character("Bo").id) == 3
    assert len(set(d.track.tolist())) == 2
    dlg.reject()


def test_drawing_over_someone_corrects_them_instead_of_adding_them_twice(window, monkeypatch):
    p, _ = one_identity(window)
    page = window.pages[1]
    page.transport.seek(8)
    asked = []
    monkeypatch.setattr(page, "_menu", lambda det, cid: asked.append((det, cid)))
    n = len(p.detections)
    page.add_button.setChecked(True)
    page._press(QPointF(505, 40), None)
    page._release(QPointF(690, 380), None)
    assert asked == [(int(np.flatnonzero((p.detections.frame == 8) & (p.detections.track == 1))[0]), 0)]
    assert len(p.detections) == n
    # Off the picture there is nothing to add.
    page.add_button.setChecked(True)
    page._press(QPointF(1200, 40), None)
    page._release(QPointF(1300, 380), None)
    assert len(asked) == 1 and not window.tasks.busy


def test_a_name_in_use_means_that_character(window):
    page = window.pages[1]
    assert page._named(" bo ") == 1
    c = window.project.character(page._named(""))
    assert c.name == "Character 3" and c.status == "confirmed"


def test_editing_does_not_wait_for_pictures(window, monkeypatch, app):
    from newmotion.core.video import VideoReader

    page = window.pages[1]
    asked = []
    real = VideoReader.__getitem__
    monkeypatch.setattr(VideoReader, "__getitem__", lambda self, f: asked.append(f) or real(self, f))
    page.thumbs._known.clear()
    page.refresh()
    assert len(asked) <= 1  # only the picture on show
    while page.thumbs.busy:
        app.processEvents()
    assert all(not w.pixmap().isNull() for c in page.cards.values() for w in c.findChildren(QLabel) if w.width() == 66)
    asked.clear()
    page.refresh()
    assert len(asked) <= 1 and not page.thumbs.busy  # they are remembered
