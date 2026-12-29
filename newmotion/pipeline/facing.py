"""Which way the character faces, decided for a whole appearance at once.

A single picture hardly tells a body turned to its left from one turned to its
right: both look equally narrow.  Deciding frame by frame therefore loses full
turns: halfway round, the character seems to come back the way it went.  Here
every cue votes in every frame (signed widths of shoulders and hips, where the
nose, knees and toes point, the learned depth), and the most plausible *course*
through all votes is found, knowing that a turning body keeps turning.

Angles are in radians, about the body's upright axis and seen from above.  Zero
faces the camera; positive angles move the left side of the body away from it.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded

from ..core import models

BINS = 90  # possible directions, 4 degrees apart
STEP = 2 * np.pi / BINS
FASTEST = 16.0  # rad/s, about two and a half turns per second
JERK = 28.0  # rad/s², usual changes of the turning speed
MEMORY = 0.05  # seconds during which the detector repeats the same mistake
# How often left and right are mixed up.  A back is easily taken for a front, above all in dark or small pictures,
# and then every limb is labelled as if the character faced the camera.  The opposite hardly ever happens.
FRONT_AS_BACK, BACK_AS_FRONT = 0.002, (0.5, 0.1)  # the latter for doubtful and for clear pictures


def _axis(k):
    """Unit vectors across the body in the image, the length of the torso (px), and how upright it appears."""
    up = (k[:, 5, :2] + k[:, 6, :2] - k[:, 11, :2] - k[:, 12, :2]) / 2
    n = np.linalg.norm(up, axis=1)
    up = up / np.maximum(n, 1e-6)[:, None]
    return np.stack([-up[:, 1], up[:, 0]], 1), n


def votes(k, mpp, prop, torso, shoulders, hips):
    """Log-likelihood (T, BINS) of each direction from keypoints ``k`` (T, 133, 4) with depths in pixels.

    Also returns by how much the labels speak for left and right being mixed up, per frame and direction.
    """
    size = prop.height / 1.8
    th = np.arange(BINS) * STEP
    c, s = np.cos(th), np.sin(th)
    ex, length = _axis(k)
    x = np.einsum("tki,ti->tk", k[:, :23, :2], ex) * mpp[:, None]
    z = k[:, :23, 2] * mpp[:, None]
    t = models.trust(k[:, :23, 3])

    def cue(value, mean, sigma, trust, wrong):
        r = (value[:, None] - mean[None]) / sigma
        return trust[:, None] * np.log((1 - wrong) * np.exp(-0.5 * r * r) + wrong)

    low = lambda *ids: t[:, ids].min(1)  # noqa: E731
    sh, hp = x[:, 5] - x[:, 6], x[:, 11] - x[:, 12]
    zs, zh = z[:, 5] - z[:, 6], z[:, 11] - z[:, 12]
    ts, tp = low(5, 6), low(11, 12)

    def sides(sign):
        return (
            cue(sign * sh, shoulders * c, 0.075 * size, ts, 0.004)
            + cue(sign * hp, hips * c, 0.05 * size, tp, 0.004)
            + cue(sign * zs, 0.6 * shoulders * s, 0.07 * size, 0.7 * ts, 0.25)
            + cue(sign * zh, 0.8 * hips * s, 0.06 * size, 0.7 * tp, 0.25)
        )

    clear = np.minimum(ts, tp)[:, None]
    wrong = FRONT_AS_BACK + (BACK_AS_FRONT[0] + (BACK_AS_FRONT[1] - BACK_AS_FRONT[0]) * clear) * np.clip(0.5 - 2 * c, 0, 1)
    right, mixed = np.log(1 - wrong) + sides(1), np.log(wrong) + sides(-1)
    out = np.logaddexp(right, mixed)
    mid = lambda *ids: x[:, ids].mean(1)  # noqa: E731
    out += cue(x[:, 0] - mid(5, 6), 0.11 * size * s, 0.05 * size, np.minimum(t[:, 0], ts), 0.12)
    out += 0.6 * cue(x[:, 0] - mid(3, 4), 0.075 * size * s, 0.04 * size, low(0, 3, 4), 0.2)
    for side in (0, 1):
        out += 0.6 * cue(x[:, 13 + side] - (x[:, 11 + side] + x[:, 15 + side]) / 2, 0.12 * size * s, 0.06 * size, low(11 + side, 13 + side, 15 + side), 0.2)
        toe, heel = (17 + 3 * side, 18 + 3 * side), 19 + 3 * side
        out += 0.6 * cue(mid(*toe) - x[:, heel], 0.18 * size * s, 0.075 * size, low(*toe, heel), 0.2)
    # Seen from its end the torso says little about directions around it.
    flat = np.clip((length * mpp / torso - 0.35) / 0.35, 0, 1)
    return out * flat[:, None], mixed - right


def _shift(v, by):
    """``v[t](angle + by[t])`` for periodic rows sampled at the bins."""
    f = by / STEP
    lo = np.floor(f).astype(int)
    u = (f - lo)[:, None]
    i = np.arange(v.shape[1])[None] + lo[:, None]
    r = np.arange(len(v))[:, None]
    return (1 - u) * v[r, i % BINS] + u * v[r, (i + 1) % BINS]


def course(v, fps):
    """The most plausible unwrapped course of angles (T,) through the votes ``v`` (T, BINS), one row per frame."""
    n = len(v)
    v = v * min(1.0, 1 / (fps * MEMORY))
    stride = max(1, round(fps / 14))
    dt = stride / fps
    knots = np.arange(0, n + stride - 1, stride)
    m = len(knots)
    top = max(1, int(FASTEST * dt / STEP))
    top = min(top, BINS // 2 - 1)
    rates = np.arange(-top, top + 1)
    # Votes of the frames between two knots, for every start and every turning speed.
    bins = np.arange(BINS)
    turn = np.abs(rates[:, None] - rates[None]) * STEP / dt / (JERK * dt)
    change = -1.4 * np.log1p(0.5 * turn**2) - 0.05 * turn  # sudden changes are rare but do happen
    calm = -0.5 * (rates * STEP / dt / 12.0) ** 2 * dt
    best = np.zeros((BINS, len(rates)))
    back = np.zeros((m, BINS, len(rates)), np.int16)
    for j in range(1, m):
        gain = np.zeros((BINS, len(rates)))
        for f in range(knots[j - 1], min(knots[j], n)):
            u = (f - knots[j - 1]) / stride
            at = bins[:, None] + rates[None] * u
            lo = np.floor(at).astype(int)
            w = at - lo
            gain += (1 - w) * v[f, lo % BINS] + w * v[f, (lo + 1) % BINS]
        total = best[:, :, None] + change[None]  # start, earlier speed, speed now
        pick = total.argmax(1)
        score = np.take_along_axis(total, pick[:, None], 1)[:, 0] + gain + calm
        end = (bins[:, None] + rates[None]) % BINS
        best = np.empty_like(score)
        best[end, np.arange(len(rates))[None]] = score
        back[j][end, np.arange(len(rates))[None]] = pick
    if m > 1:
        s, r = np.unravel_index(best.argmax(), best.shape)
    else:
        return np.full(n, float(v.sum(0).argmax()) * STEP)
    speeds, start = np.zeros(m, int), s
    for j in range(m - 1, 0, -1):
        speeds[j] = rates[r]
        r2 = back[j][s, r]
        s = (s - rates[r]) % BINS
        r = r2
        start = s
    path = (start + np.cumsum(speeds)) * STEP
    path = np.interp(np.arange(n), knots, path)
    return _polish(v, path, fps)


def _polish(v, path, fps):
    """Move the course to the centre of the votes around it, as far as smooth turning allows."""
    n = len(path)
    if n < 4:
        return path
    off = np.arange(-8, 9) * STEP
    for _ in range(3):
        at = (path[:, None] + off[None]) / STEP
        lo = np.floor(at).astype(int)
        w = at - lo
        r = np.arange(n)[:, None]
        e = (1 - w) * v[r, lo % BINS] + w * v[r, (lo + 1) % BINS] - 0.5 * (off / 0.25) ** 2
        p = np.exp(e - e.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        mean = (p * off).sum(1)
        info = 1 / ((p * (off - mean[:, None]) ** 2).sum(1) + 1e-3) - 1 / 0.25**2
        info = info.clip(0) + 1e-3
        k = (fps**2 / JERK) ** 2
        band = np.zeros((3, n))  # upper form: second differences plus the votes
        d = np.array([1.0, -2.0, 1.0])
        for i in range(3):
            band[2, i : n - 2 + i] += k * d[i] ** 2
        band[1, 1 : n - 1] += k * d[0] * d[1]
        band[1, 2:n] += k * d[1] * d[2]
        band[0, 2:] += k * d[0] * d[2]
        band[2] += info
        path = solveh_banded(band, info * (path + mean))
    return path


def _between(p, prop_joints):
    return float(np.linalg.norm(p[prop_joints[0]] - p[prop_joints[1]]))


def find(k, seen, mpp, prop, cams, fps):
    """Facing angle for every frame, in world space about the vertical, and relative to the line of sight.

    ``k`` (T, 133, 4) keypoints, ``seen`` (T,) which of them are measured.  Returns (T,), (T,) and the mask (T,) of
    frames whose left and right are mixed up.
    """
    from ..core import skeleton as sk

    p = prop.rest_positions() + 0.0
    j = sk.INDEX
    shoulders = _between(p, (j["LeftArm"], j["RightArm"]))
    hips = _between(p, (j["LeftUpLeg"], j["RightUpLeg"]))
    torso = float(np.linalg.norm((p[j["LeftArm"]] + p[j["RightArm"]] - p[j["LeftUpLeg"]] - p[j["RightUpLeg"]]) / 2))
    v, mixed = votes(k, mpp, prop, torso, shoulders, hips)
    v[~seen] = 0
    # The line of sight turns with the camera and with the place of the character in the picture.
    x = np.interp(np.arange(len(k)), np.flatnonzero(seen), k[seen][:, [5, 6, 11, 12], 0].mean(1))
    ray = np.arctan2(x - cams.c[0], cams.f)
    right = cams.R[:, 0]  # world direction of the image's x axis
    offset = np.unwrap(np.arctan2(right[:, 2], right[:, 0]) + ray)
    world = course(_shift(v, offset), fps)
    rel = world + offset
    at = np.round(rel / STEP).astype(int) % BINS
    return world, rel, seen & (mixed[np.arange(len(k)), at] > 0.7)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def align_depth(k, rel, mpp, prop):
    """Make the depths of the body agree with the facing angles ``rel``; returns new keypoints.

    A turn that was mistaken for its mirror image has every depth reversed, so those are flipped back.  What is
    still wrong at the shoulders and hips is replaced; the limbs keep their depth relative to them.
    """
    from ..core import skeleton as sk

    p, j = prop.rest_positions(), sk.INDEX
    width = {(5, 6): _between(p, (j["LeftArm"], j["RightArm"])), (11, 12): _between(p, (j["LeftUpLeg"], j["RightUpLeg"]))}
    ex, _ = _axis(k)
    out = k.copy()

    def angle(q):
        d = q[:, 11, :3] - q[:, 12, :3] + 0.6 * (q[:, 5, :3] - q[:, 6, :3])
        return np.arctan2(d[:, 2], (d[:, :2] * ex).sum(1))

    centre = k[:, 11:13, 2].mean(1, keepdims=True)
    now = np.abs(_wrap(angle(k) - rel))
    mirrored = np.abs(_wrap(-angle(k) - rel))
    flip = mirrored + np.radians(20) < now
    out[flip, :, 2] = (2 * centre - k[..., 2])[flip]
    twist = lambda a, b, base: np.clip(_wrap(np.arctan2(out[:, a, 2] - out[:, b, 2], ((out[:, a, :2] - out[:, b, :2]) * ex).sum(1)) - base), -0.6, 0.6)  # noqa: E731
    base = angle(out)
    off = _wrap(base - rel)
    # Small differences are normal; beyond them the course through the whole clip knows better.
    aim = rel + np.clip(off, -0.35, 0.35)
    limbs = {5: (5, 7, 9), 6: (6, 8, 10), 11: (11, 13, 15, 17, 18, 19), 12: (12, 14, 16, 20, 21, 22)}
    hands = {5: range(91, 112), 6: range(112, 133)}
    for (a, b), w in width.items():
        want = w * np.sin(aim + twist(a, b, base)) / mpp
        change = (want - (out[:, a, 2] - out[:, b, 2])) * np.clip((np.abs(off) - 0.2) / 0.3, 0, 1)
        for q, sign in ((a, 0.5), (b, -0.5)):
            ids = [*limbs[q], *hands.get(q, ())]
            out[:, ids, 2] += sign * change[:, None]
    return out
