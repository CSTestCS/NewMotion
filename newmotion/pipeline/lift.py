"""Depth of the body joints from the way their 2D positions move over time.

A single image says little about whether an arm points towards or away from the
camera, especially for stylised characters.  Joint motion does not depend on
what the character looks like, so a temporal network (MotionBERT) that sees
only the moving 2D joints settles these ambiguities far more reliably.

All depths are expressed in pixels at the scale of the character.
"""
from __future__ import annotations

import numpy as np

from ..core import models

_FLIP = [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13]
_BODY = [11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]  # network joints for COCO 5..16
# Keypoints whose depth the whole-body detector measures well relative to a nearby joint.
_ATTACHED = [(9, range(91, 112)), (10, range(112, 133)), (15, range(17, 20)), (16, range(20, 23))]
CLIP = 243


def _to_network(k, width, height):
    """COCO keypoints to the 17-joint layout of the network: (T, 17, 3) with confidence."""
    x = k[..., [0, 1, 3]].astype(float)
    out = (x[..., 0] < 0) | (x[..., 1] < 0) | (x[..., 0] > width - 1) | (x[..., 1] > height - 1)
    x[..., 2] = np.where(out, 0, np.clip(x[..., 2] / 0.8, 0, 1))
    neck, hip = (x[:, 5] + x[:, 6]) / 2, (x[:, 11] + x[:, 12]) / 2
    top = x[:, 1:5].mean(1)
    top[:, :2] = x[:, 3:5, :2].mean(1) + 0.28 * (neck - hip)[:, :2]
    order = [hip, x[:, 12], x[:, 14], x[:, 16], x[:, 11], x[:, 13], x[:, 15], (neck + hip) / 2, neck, x[:, 0], top, x[:, 5], x[:, 7], x[:, 9], x[:, 6], x[:, 8], x[:, 10]]
    return np.stack(order, 1)


def _run(x):
    n = len(x)
    model = models.tuned("motionbert.onnx", "any") if n < CLIP else "motionbert.onnx"
    if n < CLIP and "@" not in model:
        x = np.concatenate([x, np.repeat(x[-1:], CLIP - n, 0)])
    f = x[:, _FLIP].copy()
    f[..., 0] *= -1
    a = models.run_model(model, {"input": x[None].astype(np.float32)})[0][0]
    b = models.run_model(model, {"input": f[None].astype(np.float32)})[0][0][:, _FLIP]
    return (a + b)[:n, :, 2] / 2


def lift(kps: np.ndarray, frames: np.ndarray, fps: float, width: int, height: int) -> np.ndarray:
    """Replace the depth channel of a keypoint sequence.  ``frames`` are the video frames of ``kps``."""
    kps = np.array(kps, float)
    if len(kps) < 3:
        return kps
    x = _to_network(kps, width, height)
    seen = x[..., 2] > 0.3
    if seen.sum() < 20:
        return kps
    pts = x[..., :2][seen]
    lo, hi = np.percentile(pts, [1, 99], axis=0)
    scale = max(hi - lo)
    x[..., :2] = (x[..., :2] - (lo + hi) / 2) / scale * 2
    x[..., :2] = np.where(x[..., 2:] > 0, x[..., :2].clip(-1.6, 1.6), 0)

    rate = min(fps, 30.0)
    t = np.asarray(frames, float) / fps
    grid = np.arange(t[0], t[-1] + 0.5 / rate, 1 / rate)
    flat = x.reshape(len(x), -1)
    g = np.stack([np.interp(grid, t, c) for c in flat.T], 1).reshape(len(grid), 17, 3)
    n = len(g)
    acc, wgt = np.zeros((n, 17)), np.zeros((n, 1))
    starts = [0] if n <= CLIP else sorted({*range(0, n - CLIP, CLIP * 2 // 3), n - CLIP})
    for s in starts:
        z = _run(g[s : s + CLIP])
        w = np.hanning(len(z) + 2)[1:-1, None] + 1e-3
        acc[s : s + CLIP] += z * w
        wgt[s : s + CLIP] += w
    z = acc / wgt
    z = np.stack([np.interp(t, grid, c) for c in z.T], 1) * scale / 2

    out = kps.copy()
    out[:, 5:17, 2] = z[:, _BODY]
    # Face depths keep their own relief, centred on the network's head.
    out[:, 0:5, 2] = kps[:, 0:5, 2] - kps[:, 3:5, 2].mean(1, keepdims=True) + (0.5 * z[:, 9] + 0.5 * z[:, 10])[:, None]
    for joint, ids in _ATTACHED:
        ids = list(ids)
        out[:, ids, 2] = kps[:, ids, 2] - kps[:, joint : joint + 1, 2] + out[:, joint : joint + 1, 2]
    return out
