"""Vectorised rotation helpers.  Matrices are (..., 3, 3) acting on column vectors."""
from __future__ import annotations

import numpy as np


def skew(v):
    v = np.asarray(v, float)
    z = np.zeros(v.shape[:-1])
    return np.stack([z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0], -v[..., 1], v[..., 0], z], -1).reshape(v.shape[:-1] + (3, 3))


def exp(v):
    """Rotation vector to matrix."""
    v = np.asarray(v, float)
    t = np.linalg.norm(v, axis=-1)[..., None, None]
    k = skew(v)
    small = t < 1e-6
    ts = np.where(small, 1.0, t)
    a = np.where(small, 1 - t**2 / 6, np.sin(ts) / ts)
    b = np.where(small, 0.5 - t**2 / 24, (1 - np.cos(ts)) / ts**2)
    return np.eye(3) + a * k + b * (k @ k)


def to_quat(m):
    """Matrix to quaternion (w, x, y, z)."""
    m = np.asarray(m, float)
    t = np.stack(
        [
            1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2],
            1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
            1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
            1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2],
        ],
        -1,
    )
    a, b, c = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    d, e, f = m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1]
    q = np.stack(
        [
            np.stack([t[..., 0], a, b, c], -1),
            np.stack([a, t[..., 1], d, e], -1),
            np.stack([b, d, t[..., 2], f], -1),
            np.stack([c, e, f, t[..., 3]], -1),
        ],
        -2,
    )
    i = t.argmax(-1)
    q = np.take_along_axis(q, i[..., None, None], -2)[..., 0, :]
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def from_quat(q):
    q = np.asarray(q, float)
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        -1,
    ).reshape(q.shape[:-1] + (3, 3))


def log(m):
    """Matrix to rotation vector."""
    q = to_quat(m)
    q = np.where(q[..., :1] < 0, -q, q)
    n = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    ang = 2 * np.arctan2(n, q[..., :1])
    return q[..., 1:] * np.where(n > 1e-9, ang / np.where(n > 1e-9, n, 1), 2.0)


def unit(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-12)


def between(a, b):
    """Smallest rotation taking direction ``a`` to direction ``b``."""
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float))
    c = np.cross(a, b)
    s = np.linalg.norm(c, axis=-1, keepdims=True)
    d = (a * b).sum(-1, keepdims=True)
    # Opposite directions: turn half a revolution about any perpendicular axis.
    helper = np.where(np.abs(a[..., :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    perp = unit(np.cross(a, helper))
    axis = np.where(s > 1e-9, c / np.where(s > 1e-9, s, 1), np.where(d > 0, 0.0, perp))
    return exp(axis * np.arctan2(s, d))


def ortho(m):
    """Closest rotation matrix."""
    u, _, vt = np.linalg.svd(m)
    d = np.sign(np.linalg.det(u @ vt))
    u = u.copy()
    u[..., :, 2] *= d[..., None]
    return u @ vt


_ORDERS = {0: (0, 1, 2), 1: (0, 2, 1), 2: (1, 2, 0), 3: (1, 0, 2), 4: (2, 0, 1), 5: (2, 1, 0)}


def _axis(i, a):
    c, s = np.cos(a), np.sin(a)
    m = np.zeros(np.shape(a) + (3, 3))
    j, k = (i + 1) % 3, (i + 2) % 3
    m[..., i, i] = 1
    m[..., j, j] = c
    m[..., k, k] = c
    m[..., j, k] = -s
    m[..., k, j] = s
    return m


def from_euler(deg, order=0):
    """FBX Euler angles (degrees, indexed x, y, z).  Order 0 = XYZ: X is applied first."""
    r = np.radians(np.asarray(deg, float))
    i, j, k = _ORDERS.get(int(order), (0, 1, 2))
    return _axis(k, r[..., k]) @ _axis(j, r[..., j]) @ _axis(i, r[..., i])


def to_euler(m, order=0):
    """Inverse of :func:`from_euler`; result in degrees."""
    i, j, k = _ORDERS.get(int(order), (0, 1, 2))
    sgn = 1.0 if (j - i) % 3 == 1 else -1.0
    out = np.empty(m.shape[:-2] + (3,))
    out[..., j] = np.arcsin(np.clip(-sgn * m[..., k, i], -1, 1))
    out[..., i] = np.arctan2(sgn * m[..., k, j], m[..., k, k])
    out[..., k] = np.arctan2(sgn * m[..., j, i], m[..., i, i])
    return np.degrees(out)


def unwrap_euler(e, order=0):
    """Choose, per frame, the equivalent Euler triple closest to the previous frame."""
    e = np.array(e, float)
    j = _ORDERS.get(int(order), (0, 1, 2))[1]
    for t in range(1, len(e)):
        alt = e[t] + 180.0
        alt[j] = 180.0 - e[t, j]
        cands = [c - 360 * np.round((c - e[t - 1]) / 360) for c in (e[t], alt)]
        e[t] = min(cands, key=lambda c: np.abs(c - e[t - 1]).sum())
    return e


def slerp(a, b, t):
    """Interpolate rotation matrices; ``t`` broadcasts over the leading axes."""
    return a @ exp(log(np.swapaxes(a, -1, -2) @ b) * np.asarray(t)[..., None])


def euler_keys(m, order=0, tolerance=0.5):
    """Euler angles that also hold *between* the frames: (times in frames, degrees).

    Programs blend the three angles separately.  While a body spins, or a joint nears the pole of its angles, that
    leaves the real path by many degrees between two frames, so keys are added there until it does not.
    """
    t = np.arange(len(m), dtype=float)
    for _ in range(4):
        e = unwrap_euler(to_euler(m, order), order)
        if len(m) < 2:
            break
        half = slerp(m[:-1], m[1:], np.full(len(m) - 1, 0.5))
        off = np.swapaxes(from_euler((e[1:] + e[:-1]) / 2, order), -1, -2) @ half
        bad = np.flatnonzero(np.degrees(np.linalg.norm(log(off), axis=-1)) > tolerance)
        if not len(bad):
            break
        m = np.insert(m, bad + 1, half[bad], axis=0)
        t = np.insert(t, bad + 1, (t[bad] + t[bad + 1]) / 2)
        e = unwrap_euler(to_euler(m, order), order)
    return t, e
