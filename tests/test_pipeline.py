from pathlib import Path

import av
import cv2
import numpy as np
import pytest
from newmotion.core import rot, solver
from newmotion.core import skeleton as sk
from newmotion.core.camera import Cameras
from newmotion.core.jobs import Progress
from newmotion.core.project import Detections, Location, Motion, Project, ProjectError, Rig, RigView, Scene
from newmotion.core.video import VideoReader
from newmotion.pipeline import calibrate, scan, track

SAMPLE = Path(__file__).parent / "data" / "sample.mp4"


def textured(seed, h=300, w=900):
    rng = np.random.default_rng(seed)
    a = cv2.resize(rng.integers(0, 255, (h // 12, w // 12, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(a, (5, 5), 0)


def write_video(path, frames, fps=24):
    with av.open(str(path), "w") as f:
        s = f.add_stream("mpeg4", rate=fps)
        c = s.codec_context
        c.height, c.width, c.pix_fmt, c.bit_rate = *frames[0].shape[:2], "yuv420p", 4_000_000
        for a in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(a, format="bgr24")):
                f.mux(p)
        for p in s.encode():
            f.mux(p)


def test_cuts_are_found_but_pans_are_not(tmp_path):
    a, b = textured(1), textured(2)
    # A fast pan, a cut to another place, and a cut to elsewhere in the same place.
    frames = [a[30:270, 9 * i : 9 * i + 320] for i in range(20)] + [b[30:270, 5 * i : 5 * i + 320] for i in range(20)] + [b[30:270, 500 + 2 * i : 820 + 2 * i] for i in range(15)]
    write_video(tmp_path / "v.mp4", frames)
    v = VideoReader(str(tmp_path / "v.mp4"))
    assert len(v) == 55
    assert scan.find_shots(v, Progress()) == [(0, 20), (20, 40), (40, 55)]


def test_flash_is_not_a_cut(tmp_path):
    a = textured(3)
    frames = [a[30:270, 3 * i : 3 * i + 320].copy() for i in range(30)]
    frames[14] = np.clip(frames[14].astype(int) + 190, 0, 255).astype(np.uint8)
    write_video(tmp_path / "v.mp4", frames)
    assert scan.find_shots(VideoReader(str(tmp_path / "v.mp4")), Progress()) == [(0, 30)]


def test_video_seeking_is_frame_accurate():
    v = VideoReader(str(SAMPLE))
    forward = [v[i].copy() for i in range(len(v))]
    v = VideoReader(str(SAMPLE))
    for i in (30, 3, 17, 35, 0, 16):
        assert np.array_equal(v[i], forward[i])


def walking(t=48):
    """A figure walking past a moving camera, with exact joint observations."""
    prop = sk.Proportions().rescaled(1.75)
    offs = prop.offsets()
    local = np.tile(np.eye(3), (t, sk.N, 1, 1))
    ph = np.arange(t) / 24 * 2 * np.pi * 0.9
    turn = lambda name, axis: local.__setitem__((slice(None), sk.INDEX[name]), rot.exp(axis))  # noqa: E731
    zero = np.zeros(t)
    for side, sign in (("Left", 1), ("Right", -1)):
        turn(f"{side}UpLeg", np.stack([-0.5 * sign * np.sin(ph), zero, zero], 1))
        turn(f"{side}Leg", np.stack([0.5 + 0.4 * sign * np.cos(ph), zero, zero], 1))
        turn(f"{side}Arm", np.stack([0.6 * sign * np.sin(ph), zero, zero - 1.1 * sign], 1))
        turn(f"{side}ForeArm", np.stack([zero, zero - sign * 0.6, zero], 1))
    local[:, 0] = rot.exp(np.stack([zero, zero + 0.6, zero], 1))
    pose = solver.Pose(local, np.stack([np.linspace(-0.8, 0.8, t), 0.98 + 0.02 * np.cos(2 * ph), np.linspace(0, 1.2, t)], 1))
    R = rot.exp(np.stack([zero, np.linspace(-0.05, 0.05, t), zero], 1)) @ np.diag([1.0, -1, -1])
    centre = np.stack([np.linspace(-0.2, 0.2, t), zero + 1.4, zero + 5.0], 1)
    cams = Cameras(R, -np.einsum("tij,tj->ti", R, centre), np.full(t, 900.0), np.array([640.0, 360.0]))
    g, p = pose.fk(offs)
    x = solver.PointSet(sk.KP_JOINT, prop.kp_offsets).positions(g, p)
    uv, z = cams.project(x)
    kps = np.zeros((t, 133, 4))
    kps[:, sk.KP_ID, :2] = uv
    kps[:, sk.KP_ID, 2] = (z - z[:, :1]) * 900 / 5.0
    kps[:, sk.KP_ID, 3] = 0.9
    return prop, pose, cams, kps, p


def joint_error(prop, pose, truth):
    return np.linalg.norm(pose.fk(prop.offsets())[1] - truth, axis=2)[:, sk.BODY]


def test_motion_and_distance_are_recovered():
    prop, _, cams, kps, truth = walking()
    kps[..., :2] += np.random.default_rng(0).normal(0, 1.5, kps[..., :2].shape)
    size = np.ptp(kps[:, sk.KP_ID, 1], axis=1)
    ev = track.Evidence(0, kps, np.ones(len(kps), bool), [None] * len(kps), size)
    project = Project()
    project.fps = 24.0
    pose, err = track.fit_appearance(project, None, ev, prop, cams, track.Options(outline=False, markers=False), Progress())
    e = joint_error(prop, pose, truth)
    assert np.median(e) < 0.04 and np.percentile(e, 95) < 0.12, (np.median(e), np.percentile(e, 95))


def test_hidden_joints_are_inferred_from_the_rest():
    prop, _, cams, kps, truth = walking()
    kps[15:27, 9, 3] = kps[15:27, 91:112, 3] = 0.0  # left wrist and hand vanish for half a second
    kps[15:27, 9, :2] = 0
    size = np.ptp(kps[:, sk.KP_ID, 1], axis=1).clip(200)
    ev = track.Evidence(0, kps, np.ones(len(kps), bool), [None] * len(kps), np.full(len(kps), np.median(size)))
    project = Project()
    project.fps = 24.0
    pose, _ = track.fit_appearance(project, None, ev, prop, cams, track.Options(outline=False, markers=False), Progress())
    e = np.linalg.norm(pose.fk(prop.offsets())[1] - truth, axis=2)[15:27, sk.INDEX["LeftHand"]]
    assert e.max() < 0.25


def test_legs_that_are_never_seen_hang_naturally():
    prop, truth, cams, kps, _ = walking()
    below = [13, 14, 15, 16, *range(17, 23)]
    kps[:, below, 3] = 0.0
    kps[3, 13] = [*(kps[3, 11, :2] + [15, -25]), kps[3, 11, 2] - 60, 0.7]  # a single invented knee, above the hip
    kps[..., :2] += np.random.default_rng(0).normal(0, 2, kps[..., :2].shape)
    fit = track.Fit(prop, cams, kps, np.full(len(kps), 330.0), 24.0, track.Options(outline=False, markers=False))
    pose = fit.run(truth.copy(), 18, 1e-3)
    p = pose.fk(prop.offsets())[1][20:]
    for side in ("Left", "Right"):
        thigh = rot.unit(p[:, sk.INDEX[side + "Leg"]] - p[:, sk.INDEX[side + "UpLeg"]])
        assert np.degrees(np.arccos(-thigh[:, 1])).max() < 30


def test_joints_cut_off_by_the_picture_are_not_believed():
    from newmotion.core.models import guessed_joints

    k = np.zeros((133, 4))
    k[:, :2] = [300, 200]
    k[[5, 6, 11, 12, 13, 14, 15, 16], :2] = [[330, 150], [270, 150], [320, 300], [280, 300], [325, 420], [275, 420], [325, 520], [275, 520]]
    k[17:23, :2] = [300, 530]
    full = np.array([240, 60, 360, 545])
    assert not guessed_joints(k, (720, 1280), full).any()
    # The same figure cut off below the hips, with knees on the edge and ankles invented further up.
    cut = k.copy()
    cut[[13, 14], 1] = 398
    cut[15:23, 1] = 370
    g = guessed_joints(cut, (400, 1280), np.array([240, 60, 360, 399]))
    assert g[13:23].all() and not g[:13].any()
    # A knee pushed up to the hip is an invention even if the network is sure of it.
    cut[13] = [330, 310, 0, 0.75]
    assert guessed_joints(cut, (400, 1280), np.array([240, 60, 360, 399]))[13]
    # Something in front of a complete figure may stretch the box to the edge: feet that are clearly seen stay.
    k[:, 3] = 0.87
    assert not guessed_joints(k, (720, 1280), np.array([240, 60, 360, 719])).any()


def test_scale_from_known_proportions():
    prop, _, cams, kps, truth = walking()
    mpp = calibrate.metres_per_pixel(kps, prop)
    z = cams.project(truth[:, :1])[1][:, 0]
    assert np.abs(mpp * cams.f / z - 1).max() < 0.12


def test_project_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    p = Project()
    p.video, p.fps, p.count, p.width, p.height, p.shots = str(SAMPLE), 24.0, 36, 960, 400, [(0, 20), (20, 36)]
    n = 5
    shapes = {"frame": (n,), "box": (n, 4), "score": (n,), "track": (n,), "char": (n,), "kps": (n, 133, 4), "emb": (n, 8), "face": (n, 8), "face_size": (n,), "colour": (n, 3), "parts": (n, 3), "build": (n, 3)}
    p.detections = Detections(**{f: rng.random(s).astype(np.float32) for f, s in shapes.items()})
    c = p.new_character("Ada")
    c.status = "confirmed"
    view = RigView(3, 800.0, rng.random((133, 4)), rng.random((65, 3)), rng.random((65, 3, 3)), np.zeros(65, bool), np.ones(65, bool))
    p.rigs[c.id] = Rig([view], 1.8, sk.Proportions().rescaled(1.8), True, 2.0)
    p.scene = Scene(rng.random((36, 3, 3)), rng.random((36, 3)), rng.random(36), rng.random(36), [0, 0], [Location(rng.random((9, 3)), np.zeros((9, 3), np.uint8), [0, 1], True)], [True, False])
    p.motions[c.id] = Motion(rng.random((36, 65, 3, 3)), rng.random((36, 3)), np.ones(36, bool), rng.random(36), 3.0)
    p.save(tmp_path / "a.nmproj")
    q = Project.load(tmp_path / "a.nmproj")
    assert (q.shots, q.fps, q.characters[0].name, q.characters[0].status) == (p.shots, 24.0, "Ada", "confirmed")
    assert np.array_equal(q.detections.kps, p.detections.kps)
    assert q.rigs[c.id].locked and np.allclose(q.rigs[c.id].proportions.offsets(), p.rigs[c.id].proportions.offsets())
    assert np.array_equal(q.rigs[c.id].views[0].turned, view.turned)
    assert np.array_equal(q.scene.locations[0].points, p.scene.locations[0].points) and q.scene.static == [True, False]
    assert np.array_equal(q.motions[c.id].local, p.motions[c.id].local)
    (tmp_path / "bad.nmproj").write_bytes(b"nonsense")
    with pytest.raises(ProjectError):
        Project.load(tmp_path / "bad.nmproj")


def test_frames_decoded_ahead_are_the_same():
    v, w = VideoReader(str(SAMPLE)), VideoReader(str(SAMPLE))
    want = [0, 3, 4, 9, 20]
    got = list(v.ahead(want))
    assert [f for f, _ in got] == want
    assert all(np.array_equal(img, w[f]) for f, img in got)
    for f, _ in v.ahead(range(30)):  # stopping early must not hang
        if f == 2:
            break


def test_errors_while_decoding_ahead_are_reported():
    v = VideoReader(str(SAMPLE))
    with pytest.raises(IndexError):
        list(v.ahead([0, 1, 2, len(v) + 5]))


class Clip:
    """A textured wall sliding past, as a video."""

    fps, width, height = 24.0, 400, 300

    def __init__(self, step, scale=1):
        self.width, self.height, self.step = 400 * scale, 300 * scale, step
        self.wall = cv2.resize(textured(5), None, fx=scale, fy=scale)

    def __getitem__(self, i):
        x = i * self.step
        return self.wall[: self.height, x : x + self.width]


@pytest.mark.parametrize("scale", [1, 8])
def test_points_are_followed_in_close_ups(scale):
    clip = Clip(5 * scale, scale)
    boxes = np.array([[150 - 5 * i, 60, 270 - 5 * i, 240] for i in range(4)], float) * scale
    close = track.CloseUps(clip, 0, boxes)
    assert (close.k > 1) == (scale > 1)
    p = np.array([[200, 100], [210, 150], [190, 200]], float) * scale
    q, ok, err = close.follow(0, 1, p, 12 * scale, True)
    assert ok.all() and np.abs(q - (p - [5 * scale, 0])).max() < 0.3 * scale and err.max() < scale


def test_frames_are_carried_over_only_when_both_sides_agree():
    clip = Clip(5)
    boxes = np.array([[150 - 5 * i, 60, 270 - 5 * i, 240] for i in range(4)], float)
    close = track.CloseUps(clip, 0, boxes)
    g = np.random.default_rng(0)
    a = np.c_[g.uniform([160, 80], [260, 220], (133, 2)), np.zeros(133), np.full(133, 0.9)]
    b = a - [10, 0, 0, 0]
    mid = track._in_between(close, 0, 2, a, b, 180, track.EASY)
    assert mid is not None and np.median(np.abs(mid[0, :, :2] - (a - [5, 0, 0, 0])[:, :2])) < 0.5
    # The joints moved differently from the picture: the network has to look.
    b[9:15, 0] += 40
    assert track._in_between(close, 0, 2, a, b, 180, track.EASY) is None
    # A joint that is only guessed on one side is no evidence in between.
    b = a - [10, 0, 0, 0]
    b[60, 3] = 0.1
    assert track._in_between(close, 0, 2, a, b, 180, track.EASY)[0, 60, 3] <= 0.1


def test_a_full_store_still_serves_the_latest_pictures():
    clip = Clip(5)
    boxes = np.tile([100.0, 60, 220, 240], (40, 1))
    close = track.CloseUps(clip, 0, boxes, budget=1)
    for i in range(40):
        close.add(i, clip[i % 4])
    assert not close.kept and 39 in close.recent and len(close.recent) <= 16
