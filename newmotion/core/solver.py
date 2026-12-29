"""Sequence solver: fits skeleton poses to image evidence over many frames at once.

Unknowns are joint rotations (and the hips position) of a skeleton whose bone
lengths are fixed.  Everything observed is a statement about 3D points riding on
the bones, so each term reduces to 3x3 weights between points of the same or of
neighbouring frames.  The resulting normal equations are block-banded in time
and are solved exactly with a banded Cholesky factorisation.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, solveh_banded

from . import rot
from . import skeleton as sk


class PointSet:
    """Points rigidly attached to joints."""

    def __init__(self, joints, offsets):
        self.joints = np.asarray(joints, int)
        self.offsets = np.asarray(offsets, float)

    def positions(self, g, p):
        return p[:, self.joints] + np.einsum("tmij,mj->tmi", g[:, self.joints], self.offsets)

    def jacobian(self, pos, p, active, root):
        """(T, M, 3, D) derivative w.r.t. world-space rotations of ``active`` joints, then the root."""
        t, m = pos.shape[:2]
        a = len(active)
        out = np.zeros((t, m, 3, 3 * a + (3 if root else 0)))
        for k, j in enumerate(active):
            sel = np.flatnonzero(sk.ANCESTORS[self.joints, j] | (self.joints == j))
            if len(sel):
                out[:, sel, :, 3 * k : 3 * k + 3] = -rot.skew(pos[:, sel] - p[:, j : j + 1])
        if root:
            out[..., 3 * a :] = np.eye(3)
        return out


class Pose:
    """A sequence of poses: local rotations (T, N, 3, 3) and hips positions (T, 3)."""

    def __init__(self, local, root):
        self.local, self.root = local, root

    @staticmethod
    def rest(t):
        return Pose(np.tile(np.eye(3), (t, sk.N, 1, 1)), np.zeros((t, 3)))

    def copy(self):
        return Pose(self.local.copy(), self.root.copy())

    def fk(self, offsets):
        return sk.forward(self.local, self.root, offsets)

    def slice(self, a, b):
        return Pose(self.local[a:b].copy(), self.root[a:b].copy())


class Normal:
    """Accumulates block-banded normal equations with time bandwidth two."""

    def __init__(self, t, d):
        self.h = [np.zeros((max(t - k, 0), d, d)) for k in range(3)]  # h[k][i] couples frame i with i + k
        self.g = np.zeros((t, d))
        self.cost = 0.0

    @staticmethod
    def _quad(ja, a, jb):
        """sum_m Ja_m^T A_m Jb_m for (T, M, 3, D), (T, M, 3, 3)."""
        t, m, _, d = ja.shape
        left = np.einsum("tmkd,tmkl->tmld", ja, a, optimize=True).reshape(t, m * 3, d)
        return np.swapaxes(left, 1, 2) @ jb.reshape(t, m * 3, d)

    def unary(self, j, a, b):
        """Point information ``a`` (T, M, 3, 3) and gradient ``b`` = A r (T, M, 3)."""
        self.h[0] += self._quad(j, a, j)
        self.g += np.einsum("tmkd,tmk->td", j, b, optimize=True)

    def linear(self, j, w, r):
        """Isotropic point residuals r with weights w (T, M)."""
        self.unary(j, w[..., None, None] * np.eye(3), w[..., None] * r)
        self.cost += float((w[..., None] * r * r).sum())

    def smooth(self, j, pos, w, order, target=None):
        """Penalise the finite difference of the given order (1 or 2) of points; w (T - order, M)."""
        c = (-1.0, 1.0) if order == 1 else (1.0, -2.0, 1.0)
        n = len(pos) - order
        if n <= 0:
            return
        r = sum(ck * pos[k : k + n] for k, ck in enumerate(c))
        if target is not None:
            r = r - target
        self.cost += float((w[..., None] * r * r).sum())
        t, m, _, d = j.shape
        wj = [(ck * j[k : k + n]).reshape(n, m * 3, d) for k, ck in enumerate(c)]
        ww = np.repeat(w, 3, axis=1)[:, :, None]
        for a in range(order + 1):
            left = np.swapaxes(wj[a] * ww, 1, 2)
            self.g[a : a + n] += (left @ (r.reshape(n, m * 3, 1)))[..., 0]
            for b in range(a, order + 1):
                self.h[b - a][a : a + n] += left @ wj[b]

    def pair(self, ja, jb, aa, ab, bb, ga, gb):
        """General coupling between frame t and t + 1 (inputs have T - 1 frames)."""
        self.h[0][:-1] += self._quad(ja, aa, ja)
        self.h[0][1:] += self._quad(jb, bb, jb)
        self.h[1] += self._quad(ja, ab, jb)
        self.g[:-1] += np.einsum("tmkd,tmk->td", ja, ga, optimize=True)
        self.g[1:] += np.einsum("tmkd,tmk->td", jb, gb, optimize=True)

    def solve(self, damping):
        t, d = self.g.shape
        n = t * d
        width = min(3, t) * d
        ab = np.zeros((width, n))  # lower banded form
        rows, cols = np.tril_indices(d)
        base = np.arange(t) * d
        h0 = self.h[0].copy()
        idx = np.arange(d)
        h0[:, idx, idx] = h0[:, idx, idx] * (1 + damping) + 1e-6
        ab[(rows - cols)[None].repeat(t, 0), base[:, None] + cols] = h0[:, rows, cols]
        r2, c2 = (x.ravel() for x in np.indices((d, d)))
        for k in (1, 2):
            if t > k:
                # block (i + k, i) is the transpose of h[k][i]
                ab[(k * d + r2 - c2)[None].repeat(t - k, 0), base[: t - k, None] + c2] = self.h[k][:, c2, r2]
        return -solveh_banded(ab, self.g.ravel(), lower=True, check_finite=False, overwrite_ab=True).reshape(t, d)


def _left_jac_inv(r):
    t = np.linalg.norm(r, axis=-1)[..., None, None]
    k = rot.skew(r)
    s = np.where(t < 1e-4, 1.0, t)
    c = np.where(t < 1e-4, 1 / 12, 1 / s**2 - (1 + np.cos(s)) / (2 * s * np.where(np.abs(np.sin(s)) < 1e-6, 1e-6, np.sin(s))))
    return np.eye(3) - 0.5 * k + c * (k @ k)


# Joint priors: preferred rotation, and standard deviations about local x, y, z (radians).
PRIOR_MEAN = np.zeros((sk.N, 3))
PRIOR_SIGMA = np.full((sk.N, 3), 0.5)
LIMITS = []  # (joint, axis, lower, upper), softly enforced


def _define_priors():
    ix = sk.INDEX
    for n, s in (("Hips", (30, 30, 30)), ("Spine", (0.30, 0.22, 0.22)), ("Spine1", (0.25, 0.22, 0.2)), ("Spine2", (0.25, 0.22, 0.2)), ("Neck", (0.35, 0.4, 0.3)), ("Head", (0.4, 0.5, 0.3))):
        PRIOR_SIGMA[ix[n]] = s
    for side, sg in (("Left", 1), ("Right", -1)):
        for n, s in (
            ("Shoulder", (0.10, 0.20, 0.20)), ("Arm", (0.9, 2.5, 2.5)), ("ForeArm", (0.9, 3.0, 0.12)), ("Hand", (0.15, 0.4, 0.6)),
            ("UpLeg", (2.0, 0.6, 0.8)), ("Leg", (3.0, 0.15, 0.08)), ("Foot", (0.5, 0.25, 0.25)), ("ToeBase", (0.35, 0.05, 0.05)),
        ):  # fmt: skip
            PRIOR_SIGMA[ix[side + n]] = s
        LIMITS.append((ix[side + "Leg"], 0, 0.0, 2.7))
        LIMITS.append((ix[side + "ForeArm"], 1, *((-2.6, 0.0) if sg > 0 else (0.0, 2.6))))
        LIMITS.append((ix[side + "ForeArm"], 0, -1.6, 1.6))
        for f in sk.FINGERS:
            for k in (1, 2, 3):
                j = ix[f"{side}Hand{f}{k}"]
                if f == "Thumb":
                    PRIOR_SIGMA[j] = (0.25, 0.35, 0.35) if k == 1 else (0.05, 0.4, 0.15)
                    PRIOR_MEAN[j] = (0, 0, 0)
                else:  # palm faces down in the T-pose, so curling is a rotation about z
                    PRIOR_SIGMA[j] = (0.05, 0.12 if k == 1 else 0.03, 0.8)
                    PRIOR_MEAN[j] = (0, 0, -0.25 * sg)
                    LIMITS.append((j, 2, *((-1.75, 0.2) if sg > 0 else (-0.2, 1.75))))


_define_priors()
LIMIT_SIGMA = 0.06


def add_priors(n: Normal, pose: Pose, g, active, weight=1.0, sigma=None):
    """Anatomical priors on local rotations.

    With ``sigma`` (radians) it is a plain pull towards the resting pose; ``weight`` may differ per frame and joint (T, J, 1).
    """
    active = np.asarray(active)
    r = rot.log(pose.local[:, active])
    parent = sk.PARENT[active]
    gp = np.where((parent >= 0)[None, :, None, None], g[:, np.maximum(parent, 0)], np.eye(3))
    j = _left_jac_inv(r) @ np.swapaxes(gp, -1, -2)
    w = weight / (PRIOR_SIGMA[active] if sigma is None else sigma) ** 2 * np.ones(r.shape)
    e = r - PRIOR_MEAN[active]
    where = {a: i for i, a in enumerate(active)}
    grad = w * e
    n.cost += float((grad * e).sum())
    for joint, ax, lo, hi in LIMITS if sigma is None else ():
        k = where.get(joint)
        if k is None:
            continue
        over = np.where(r[:, k, ax] < lo, r[:, k, ax] - lo, np.where(r[:, k, ax] > hi, r[:, k, ax] - hi, 0))
        lw = np.where(over != 0, 1 / LIMIT_SIGMA**2, 0)
        w[:, k, ax] += lw
        grad[:, k, ax] += lw * over
        n.cost += float((lw * over**2).sum())
    a = np.arange(len(active))
    blocks = np.einsum("tjki,tjk,tjkl->tjil", j, w, j)
    b = np.einsum("tjki,tjk->tji", j, grad)
    for u in range(3):
        n.g[:, 3 * a + u] += b[..., u]
        for v in range(3):
            n.h[0][:, 3 * a + u, 3 * a + v] += blocks[..., u, v]


def apply_step(pose: Pose, g, active, step, root):
    active = np.asarray(active)
    k = len(active)
    d = step[:, : 3 * k].reshape(-1, k, 3)
    parent = sk.PARENT[active]
    gp = np.where((parent >= 0)[None, :, None, None], g[:, np.maximum(parent, 0)], np.eye(3))
    new = pose.copy()
    new.local[:, active] = rot.exp(np.einsum("tjki,tjk->tji", gp, d)) @ pose.local[:, active]
    if root:
        new.root = pose.root + step[:, 3 * k :]
    return new


def minimise(pose: Pose, offsets, active, build, iterations=15, root=True, prior=1.0, damping=1e-3, tol=1e-4, on_iter=None):
    """Levenberg-Marquardt.  ``build(normal, pose, g, p, jac)`` adds the data terms.

    ``jac(points)`` returns (positions, jacobian) for a :class:`PointSet`.
    """
    dim = 3 * len(active) + (3 if root else 0)

    def assemble(ps, derivatives=True):
        g, p = ps.fk(offsets)
        n = Normal(len(ps.root), dim)

        def jac(points):
            pos = points.positions(g, p)
            return pos, points.jacobian(pos, p, active, root)

        build(n, ps, g, p, jac)
        add_priors(n, ps, g, active, prior)
        return n, g

    n, g = assemble(pose)
    for it in range(iterations):
        improved = False
        for _ in range(6):
            try:
                step = n.solve(damping)
            except (LinAlgError, ValueError):
                damping = max(damping * 10, 1e-4)
                continue
            k = 3 * len(active)
            big = np.abs(step[:, :k]).max(1, initial=0)
            step[:, :k] *= np.minimum(1, 0.8 / np.maximum(big, 1e-9))[:, None]
            cand = apply_step(pose, g, active, step, root)
            m, gm = assemble(cand)
            if np.isfinite(m.cost) and m.cost < n.cost:
                gain = (n.cost - m.cost) / max(n.cost, 1e-12)
                pose, n, g = cand, m, gm
                damping = max(damping * 0.3, 1e-7)
                improved = True
                break
            damping = max(damping * 6, 1e-6)
        if on_iter:
            on_iter(it + 1, n.cost)
        if not improved or gain < tol:
            break
    pose.local = rot.ortho(pose.local)
    return pose, n.cost
