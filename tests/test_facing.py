"""Turning around: the course must neither come back halfway nor run on when the character really turns back."""
import numpy as np
import pytest

from newmotion.core import skeleton as sk
from newmotion.core.camera import Cameras
from newmotion.core.solver import PointSet, Pose
from newmotion.pipeline import facing

FPS = 24
PROP = sk.Proportions()


def film(degrees, seed=0, orbit=0.0, wrong_depth=True):
    """Keypoints of a standing figure facing ``degrees`` (T,), with noise and with depths that mistake its side."""
    rng = np.random.default_rng(seed)
    t = len(degrees)
    a = np.radians(degrees)
    pose = Pose.rest(t)
    c, s, o = np.cos(a), np.sin(a), np.zeros(t)
    pose.local[:, 0] = np.stack([np.stack([c, o, s], 1), np.stack([o, o + 1, o], 1), np.stack([-s, o, c], 1)], 1)
    pose.root[:, 1] = 1.0
    g, p = pose.fk(PROP.offsets())
    pts = PointSet(sk.KP_JOINT, PROP.kp_offsets).positions(g, p)
    b = np.radians(np.linspace(0, orbit, t))  # the camera circles round the character
    eye = np.stack([4 * np.sin(b), o + 1.2, 4 * np.cos(b)], 1)
    ahead = np.stack([-np.sin(b), o, -np.cos(b)], 1)
    right = np.stack([np.cos(b), o, -np.sin(b)], 1)
    R = np.stack([right, np.tile([0.0, -1, 0], (t, 1)), ahead], 1)
    cams = Cameras(R, -np.einsum("tij,tj->ti", R, eye), np.full(t, 800.0), np.array([480.0, 270.0]))
    uv, z = cams.project(pts)
    k = np.zeros((t, 133, 4))
    mpp = np.full(t, 4 / 800.0)
    k[:, sk.KP_ID, :2] = uv + rng.normal(0, 3, uv.shape)
    k[:, sk.KP_ID, 2] = (z - 4) / mpp[:, None]
    k[:, sk.KP_ID, 3] = 0.7
    if wrong_depth:  # the depth network takes the second half of every turn for its mirror image
        back = (np.degrees(a) % 360) > 180
        k[back, :, 2] *= -1
    return k, mpp, cams


def ramp(*points):
    f, d = zip(*points)
    return np.interp(np.arange(f[-1] + 1), f, d)


MOVES = {
    "half turn": ramp((0, 0), (10, 0), (34, 180), (60, 180)),
    "full turn": ramp((0, 0), (10, 0), (46, 360), (60, 360)),
    "fast spin": ramp((0, 0), (12, 0), (30, 360), (42, 360)),
    "two spins the other way": ramp((0, 0), (12, 0), (60, -720), (72, -720)),
    "slow turn": ramp((0, 0), (120, 360)),
    "half turn and back": ramp((0, 0), (10, 0), (34, 180), (50, 180), (74, 0), (84, 0)),
    "turn aside and back": ramp((0, 0), (10, 0), (28, 110), (46, 0), (60, 0)),
}


@pytest.mark.parametrize("orbit", [0, 70])
@pytest.mark.parametrize("name", MOVES)
def test_course_follows_turns(name, orbit):
    true = MOVES[name]
    k, mpp, cams = film(true, orbit=orbit, wrong_depth=name not in ("half turn and back", "turn aside and back"))
    seen = np.ones(len(k), bool)
    world, rel, _ = facing.find(k, seen, mpp, PROP, cams, FPS)
    got = np.degrees(world)
    assert abs((got[-1] - got[0]) - (true[-1] - true[0])) < 25
    assert np.abs((got - true + 180) % 360 - 180).max() < 35
    fixed = facing.align_depth(k, rel, mpp, PROP)
    d = np.einsum("tji,tj->ti", cams.R, fixed[:, 11, :3] - fixed[:, 12, :3] + 0.6 * (fixed[:, 5, :3] - fixed[:, 6, :3]))
    seen_yaw = np.degrees(np.arctan2(-d[:, 2], d[:, 0]))
    assert np.abs((seen_yaw - true + 180) % 360 - 180).max() < 40


def test_short_and_hidden_appearances():
    for n in (1, 2, 3, 5):
        k, mpp, cams = film(np.zeros(n))
        world, _, _ = facing.find(k, np.ones(n, bool), mpp, PROP, cams, FPS)
        assert world.shape == (n,) and np.isfinite(world).all()
    k, mpp, cams = film(np.zeros(20))
    k[5:15, :, 3] = 0
    assert np.isfinite(facing.find(k, np.ones(20, bool), mpp, PROP, cams, FPS)[0]).all()


@pytest.mark.parametrize("name", ["half turn", "full turn", "half turn and back"])
def test_backs_labelled_as_fronts(name):
    """In poor pictures most backs are labelled as if the character faced the camera."""
    from newmotion.pipeline.calibrate import MIRRORED

    true = MOVES[name]
    k, mpp, cams = film(true)
    k[:, :, 2] = 0  # and depth does not help
    k[:, :, 3] *= 0.8
    wrong = (np.cos(np.radians(true)) < -0.2) & (np.random.default_rng(3).random(len(k)) < 0.6)
    k[wrong] = k[wrong][:, MIRRORED]
    world, _, mixed = facing.find(k, np.ones(len(k), bool), mpp, PROP, cams, FPS)
    got = np.degrees(world)
    assert np.abs((got - true + 180) % 360 - 180).max() < 45
    assert abs((got[-1] - got[0]) - (true[-1] - true[0])) < 30
    assert (mixed == wrong).mean() > 0.95


def test_dark_pictures_are_brightened_and_others_left_alone():
    from newmotion.core import models

    rng = np.random.default_rng(0)
    m, box = np.array([[1.0, 0, 0], [0, 1, 0]]), (40, 30, 240, 350)
    good = rng.integers(0, 256, (models.POSE_H, models.POSE_W, 3), np.uint8)
    assert models._exposed(good, m, box) is good
    dark = (good * 0.2 + 15).astype(np.uint8)
    out = models._exposed(dark, m, box)
    assert out.max() > 200 and out.min() < 25
