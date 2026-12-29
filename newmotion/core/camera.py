"""Pinhole projection and the image-space terms used by the solvers.

World-to-camera convention: ``x_cam = R @ x_world + t`` with x right, y down, z forward.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEAR = 0.05


@dataclass
class Cameras:
    """Per-frame cameras: R (T,3,3), t (T,3), focal (T,), shared principal point."""

    R: np.ndarray
    t: np.ndarray
    f: np.ndarray
    c: np.ndarray

    def __getitem__(self, s):
        return Cameras(self.R[s], self.t[s], self.f[s], self.c)

    def __len__(self):
        return len(self.f)

    def to_camera(self, p):
        return np.einsum("tij,tmj->tmi", self.R, p) + self.t[:, None]

    def to_world(self, x):
        return np.einsum("tji,tmj->tmi", self.R, x - self.t[:, None])

    def project(self, p):
        x = self.to_camera(p)
        z = np.maximum(x[..., 2], NEAR)
        return x[..., :2] / z[..., None] * self.f[:, None, None] + self.c, x[..., 2]

    def linearise(self, p):
        """Pixels, depth and the (T, M, 2, 3) derivative of pixels by world position."""
        x = self.to_camera(p)
        z = np.maximum(x[..., 2], NEAR)
        fz = self.f[:, None] / z
        j = np.zeros(x.shape[:2] + (2, 3))
        j[..., 0, 0] = j[..., 1, 1] = fz
        j[..., 0, 2] = -fz * x[..., 0] / z
        j[..., 1, 2] = -fz * x[..., 1] / z
        uv = x[..., :2] * fz[..., None] + self.c
        return uv, x[..., 2], np.einsum("tmij,tjk->tmik", j, self.R)


def robust(e2, c):
    """Cauchy loss for squared residuals: (IRLS weight, loss)."""
    s = e2 / (c * c)
    return 1 / (1 + s), c * c * np.log1p(s)


def reprojection_term(normal, j, pos, cams: Cameras, uv, w, scale=20.0):
    """Points should project onto ``uv`` (T, M, 2); ``w`` (T, M) is 1/sigma^2 in pixels."""
    got, _, ju = cams.linearise(pos)
    r = got - uv
    k, rho = robust((r * r).sum(-1), scale)
    normal.cost += float((w * rho).sum())
    ww = w * k
    normal.unary(j, np.einsum("tmki,tmkl,tm->tmil", ju, ju, ww, optimize=True), np.einsum("tmki,tmk,tm->tmi", ju, r, ww, optimize=True))
    return r


def depth_term(normal, j, pos, cams: Cameras, z, w, scale=0.2):
    """Points should lie at camera depth ``z`` (T, M)."""
    r = np.einsum("tk,tmk->tm", cams.R[:, 2], pos) + cams.t[:, None, 2] - z
    k, rho = robust(r * r, scale)
    normal.cost += float((w * rho).sum())
    ww = w * k
    axis = cams.R[:, 2]
    outer = np.einsum("ti,tj->tij", axis, axis)
    normal.unary(j, ww[..., None, None] * outer[:, None], (ww * r)[..., None] * axis[:, None])


def relative_depth_term(normal, j, pos, cams: Cameras, a, b, dz, w, scale=0.2):
    """Depth differences between point ``a`` and point ``b`` (index arrays) should equal ``dz`` (T, K)."""
    d = pos[:, a] - pos[:, b]
    jd = j[:, a] - j[:, b]
    axis = cams.R[:, 2]
    r = np.einsum("tk,tmk->tm", axis, d) - dz
    k, rho = robust(r * r, scale)
    normal.cost += float((w * rho).sum())
    ww = w * k
    outer = np.einsum("ti,tj->tij", axis, axis)
    normal.unary(jd, ww[..., None, None] * outer[:, None], (ww * r)[..., None] * axis[:, None])
