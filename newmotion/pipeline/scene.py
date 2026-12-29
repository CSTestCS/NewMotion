"""Stage 3: reconstruct every location and the exact path of the camera through it.

Each shot is tracked with classic optical-flow features on the background (all
people are masked out).  Keyframe cameras and feature positions are refined by
bundle adjustment.  Learned depth enters the adjustment as a weak prior, which
keeps the solution determined for shots a plain structure-from-motion solver
cannot handle: locked-off cameras, pure pans and very short shots.

Shots filmed in the same place are recognised by matching features between
them and are merged into a single location.  The locked size of the character
supplies the metric scale.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..core import models, rot
from ..core import skeleton as sk
from ..core.jobs import Progress
from ..core.project import Location, Project, Scene
from .calibrate import metres_per_pixel

WORK = 960  # longest image side used for feature tracking
MIN_POINTS = 12


# -- masking people -------------------------------------------------------------------------
class PeopleMask:
    """Approximate silhouettes of everyone on screen, interpolated between scan samples."""

    BONES = [(5, 6), (5, 11), (6, 12), (11, 12), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (16, 20), (9, 103), (10, 124)]

    def __init__(self, project: Project):
        self.d, self.step = project.detections, project.sample_step
        self.rows = {t: np.flatnonzero(self.d.track == t) for t in np.unique(self.d.track)}
        self.project = project

    def people(self, frame):
        """Yield (box, keypoints, character id) for each person at ``frame``."""
        shot = self.project.shots[self.project.shot_of(frame)]
        for idx in self.rows.values():
            fr = self.d.frame[idx]
            k = int(np.searchsorted(fr, frame))
            r = idx[k] if k < len(idx) else None
            l = idx[k] if r is not None and fr[k] == frame else (idx[k - 1] if k > 0 else None)
            near = [i for i in (l, r) if i is not None and shot[0] <= self.d.frame[i] < shot[1] and abs(int(self.d.frame[i]) - frame) <= 5 * self.step]
            if not near:
                continue
            if len(near) == 2 and near[0] != near[1]:
                f0, f1 = self.d.frame[near[0]], self.d.frame[near[1]]
                u = (frame - f0) / (f1 - f0)
                yield tuple((1 - u) * getattr(self.d, a)[near[0]] + u * getattr(self.d, a)[near[1]] for a in ("box", "kps")) + (int(self.d.char[near[0]]),)
            elif abs(int(self.d.frame[near[0]]) - frame) <= self.step:
                i = near[0]
                yield self.d.box[i], self.d.kps[i], int(self.d.char[i])

    def __call__(self, frame, shape, scale) -> np.ndarray:
        """uint8 mask, 255 on background."""
        m = np.full(shape, 255, np.uint8)
        for box, k, _ in self.people(frame):
            size = 0.32 * (box[3] - box[1])
            ok = k[:, 3] > 0.3
            if ok[[5, 6, 11, 12]].all():
                size = np.linalg.norm(k[5, :2] + k[6, :2] - k[11, :2] - k[12, :2]) / 2
            size = max(size, 0.2 * (box[2] - box[0])) * scale
            pts = k[:, :2] * scale
            r = max(3, int(size * 0.42))
            for a, b in self.BONES:
                if ok[a] and ok[b]:
                    cv2.line(m, tuple(map(int, pts[a])), tuple(map(int, pts[b])), 0, r)
            if ok[[5, 6, 11, 12]].all():
                cv2.fillConvexPoly(m, cv2.convexHull(pts[[5, 6, 11, 12]].astype(np.int32)), 0)
            head = pts[:5][ok[:5]]
            if len(head):
                c = head.mean(0)
                cv2.circle(m, (int(c[0]), int(c[1] - 0.05 * size)), max(4, int(0.42 * size)), 0, -1)
            if ok[:17].sum() < 6:
                x0, y0, x1, y1 = (box * scale).astype(int)
                m[max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)] = 0
        return m


# -- feature tracks ---------------------------------------------------------------------------
@dataclass
class Tracks:
    frame: np.ndarray  # (O,) index within the shot
    point: np.ndarray  # (O,)
    uv: np.ndarray  # (O, 2) pixels at working scale, relative to the image centre


def track_features(video, a, b, mask: PeopleMask, progress, max_points=700) -> Tracks:
    s = min(1.0, WORK / max(video.width, video.height))
    size = (round(video.width * s), round(video.height * s))
    centre = np.array(size) / 2
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(3, 30, 0.01))
    fr, pt, uv = [], [], []
    prev, pts, ids, nxt = None, np.zeros((0, 2), np.float32), np.zeros(0, int), 0
    for i, img in video.ahead(range(a, b)):
        gray = cv2.cvtColor(cv2.resize(img, size, interpolation=cv2.INTER_AREA) if s < 1 else img, cv2.COLOR_BGR2GRAY)
        m = mask(i, gray.shape, s)
        if prev is not None and len(pts):
            q, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts[:, None], None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, q, None, **lk)
            q, back = q[:, 0], back[:, 0]
            ok = (st[:, 0] > 0) & (st2[:, 0] > 0) & (np.linalg.norm(back - pts, axis=1) < 0.6)
            ok &= (q > 4).all(1) & (q < np.array(size) - 5).all(1)
            xy = q.round().astype(int).clip(0, np.array(size) - 1)
            ok &= m[xy[:, 1], xy[:, 0]] > 0
            pts, ids = q[ok], ids[ok]
        if len(pts) < 0.7 * max_points and (prev is None or (i - a) % 3 == 0 or len(pts) < 60):
            free = m.copy()
            for x, y in pts:
                cv2.circle(free, (int(x), int(y)), 11, 0, -1)
            new = cv2.goodFeaturesToTrack(gray, max_points - len(pts), 0.004, 11, mask=free, blockSize=5)
            if new is not None:
                new = new.reshape(-1, 2)
                pts = np.concatenate([pts, new]).astype(np.float32)
                ids = np.concatenate([ids, np.arange(nxt, nxt + len(new))])
                nxt += len(new)
        fr.append(np.full(len(pts), i - a))
        pt.append(ids.copy())
        uv.append(pts - centre)
        prev = gray
        if (i - a) % 5 == 0:
            progress((i - a) / max(b - a, 1))
    return Tracks(np.concatenate(fr), np.concatenate(pt), np.concatenate(uv).astype(float))


def is_static(tr: Tracks, n) -> bool:
    """True when most of the background never moves."""
    if not len(tr.frame):
        return True
    o = np.lexsort((tr.frame, tr.point))
    p, uv = tr.point[o], tr.uv[o]
    start = np.r_[True, p[1:] != p[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(p)), 0))
    move = np.linalg.norm(uv - uv[first], axis=1)
    f = tr.frame[o]
    med = np.array([np.median(move[f == k]) if (f == k).any() else 0 for k in range(0, n, max(1, n // 60))])
    return bool(np.percentile(med, 95) < 0.6)


def pick_keyframes(tr: Tracks, n, fps, limit=70) -> list[int]:
    by = [np.flatnonzero(tr.frame == k) for k in range(n)]
    step = 0.035 * WORK
    while True:
        keys = [0]
        for k in range(1, n):
            i, j = by[keys[-1]], by[k]
            _, x, y = np.intersect1d(tr.point[i], tr.point[j], return_indices=True)
            moved = np.median(np.linalg.norm(tr.uv[i][x] - tr.uv[j][y], axis=1)) if len(x) >= 8 else 1e9
            lost = len(x) < 0.45 * max(len(i), 1)
            if (moved > step or lost or k - keys[-1] >= 2 * fps) and k - keys[-1] >= 2:
                keys.append(k)
        if keys[-1] != n - 1:
            keys.append(n - 1)
        if len(keys) <= limit:
            return keys
        step *= 1.4
        fps *= 1.4


# -- bundle adjustment ---------------------------------------------------------------------------
@dataclass
class Bundle:
    R: np.ndarray
    t: np.ndarray
    logs: np.ndarray  # log scale of each keyframe's depth map
    logf: float
    X: np.ndarray  # (P, 3)


def _bundle_residuals(b: Bundle, k, p, uv, logd):
    x = np.einsum("oij,oj->oi", b.R[k], b.X[p]) + b.t[k]
    z = np.maximum(x[:, 2], 1e-3)
    f = np.exp(b.logf)
    r = np.empty((len(k), 3))
    r[:, :2] = f * x[:, :2] / z[:, None] - uv
    r[:, 2] = np.log(z) - b.logs[k] - logd
    return r, x, z, f


def adjust_bundle(b: Bundle, k, p, uv, logd, has_d, logf0, static=False, iterations=14, sig_px=0.7, sig_d=0.12, sig_f=0.10):
    """Levenberg-Marquardt with the points eliminated (Schur complement)."""
    nk, npts = len(b.R), len(b.X)
    dim = 7 * nk + 1

    def weigh(r):
        e2 = (r[:, :2] ** 2).sum(1)
        c2 = 2.0**2
        w = np.empty((len(r), 3))
        w[:, 0] = w[:, 1] = 1 / sig_px**2 / (1 + e2 / c2)
        d2 = r[:, 2] ** 2
        w[:, 2] = has_d / sig_d**2 / (1 + d2 / 0.25**2)
        cost = (c2 / sig_px**2 * np.log1p(e2 / c2)).sum() + (has_d * 0.25**2 / sig_d**2 * np.log1p(d2 / 0.25**2)).sum()
        return w, cost

    def prior(bb):
        return ((bb.logf - logf0) / sig_f) ** 2 + (bb.logs**2).sum() / 0.5**2 + (bb.logs.mean() / 0.01) ** 2

    lam = 1e-3
    r, x, z, f = _bundle_residuals(b, k, p, uv, logd)
    w, cost = weigh(r)
    cost += prior(b)
    for _ in range(iterations):
        n = len(k)
        dx = np.zeros((n, 3, 3))  # residual by camera-space point
        dx[:, 0, 0] = dx[:, 1, 1] = f / z
        dx[:, 0, 2], dx[:, 1, 2] = -f * x[:, 0] / z**2, -f * x[:, 1] / z**2
        dx[:, 2, 2] = 1 / z
        jp = np.einsum("oij,ojk->oik", dx, b.R[k])
        jc = np.zeros((n, 3, 7))
        jc[:, :, :3] = -np.einsum("oij,ojk->oik", dx, rot.skew(x - b.t[k]))
        jc[:, :, 3:6] = dx
        jc[:, 2, 6] = -1
        jf = np.zeros((n, 3))
        jf[:, :2] = f * x[:, :2] / z[:, None]
        wc = jc * w[:, :, None]
        hcc = np.zeros((nk, 7, 7))
        np.add.at(hcc, k, np.einsum("oia,oib->oab", wc, jc))
        gc = np.zeros((nk, 7))
        np.add.at(gc, k, np.einsum("oia,oi->oa", wc, r))
        hcf = np.zeros((nk, 7))
        np.add.at(hcf, k, np.einsum("oia,oi->oa", wc, jf))
        hpp = np.zeros((npts, 3, 3))
        np.add.at(hpp, p, np.einsum("oia,oi,oib->oab", jp, w, jp))
        gp = np.zeros((npts, 3))
        np.add.at(gp, p, np.einsum("oia,oi,oi->oa", jp, w, r))
        W = np.zeros((nk, 7, npts, 3))
        W[k, :, p, :] = np.einsum("oia,oib->oab", wc, jp)  # each (keyframe, point) pair occurs once
        W = W.reshape(7 * nk, npts, 3)
        wf = np.zeros((npts, 3))
        np.add.at(wf, p, np.einsum("oi,oi,oib->ob", jf, w, jp))
        W = np.concatenate([W, wf[None]], 0)
        H, G = np.zeros((dim, dim)), np.zeros(dim)
        for i in range(nk):
            s = slice(7 * i, 7 * i + 7)
            H[s, s] = hcc[i]
            H[s, -1] = H[-1, s] = hcf[i]
        G[:-1] = gc.ravel()
        H[-1, -1] = (w * jf * jf).sum() + 1 / sig_f**2
        G[-1] = (w * jf * r).sum() + (b.logf - logf0) / sig_f**2
        si = 7 * np.arange(nk) + 6
        H[si, si] += 1 / 0.5**2
        G[si] += b.logs / 0.5**2
        H[np.ix_(si, si)] += 1 / 0.01**2 / nk**2
        G[si] += b.logs.mean() / 0.01**2 / nk
        free = np.ones(dim, bool)
        free[:6] = False  # the first camera defines the frame of reference
        if static:
            free[: 7 * nk][np.arange(7 * nk) % 7 < 6] = False
        gained = False
        for _ in range(6):
            hp = hpp + np.eye(3) * (1e-9 + lam * np.trace(hpp, axis1=1, axis2=2)[:, None, None] / 3)
            inv = np.linalg.inv(hp)
            Wi = np.einsum("dpi,pij->dpj", W, inv)
            S = H + np.diag(np.diag(H) * lam + 1e-9) - Wi.reshape(dim, -1) @ W.reshape(dim, -1).T
            g = G - np.einsum("dpj,pj->d", Wi, gp)
            step = np.zeros(dim)
            try:
                step[free] = -np.linalg.solve(S[np.ix_(free, free)], g[free])
            except np.linalg.LinAlgError:
                lam = max(lam * 10, 1e-6)
                continue
            dp = -np.einsum("pij,pj->pi", inv, gp + np.einsum("dpi,d->pi", W, step))
            sc = step[:-1].reshape(nk, 7)
            c = Bundle(rot.exp(sc[:, :3]) @ b.R, b.t + sc[:, 3:6], b.logs + sc[:, 6], b.logf + step[-1], b.X + dp)
            r2, x2, z2, f2 = _bundle_residuals(c, k, p, uv, logd)
            w2, c2 = weigh(r2)
            c2 += prior(c)
            if np.isfinite(c2) and c2 < cost:
                gained = (cost - c2) / cost > 1e-4
                b, r, x, z, f, w, cost = c, r2, x2, z2, f2, w2, c2
                lam = max(lam * 0.2, 1e-8)
                break
            lam *= 8
        if not gained:
            break
    return b, r


# -- one shot -------------------------------------------------------------------------------------
@dataclass
class ShotSolve:
    a: int
    b: int
    static: bool
    focal: float  # full-resolution pixels
    R: np.ndarray
    t: np.ndarray
    error: np.ndarray
    keys: list
    depth: list = field(default_factory=list)  # aligned depth map per keyframe
    conf: list = field(default_factory=list)
    features: list = field(default_factory=list)


def _sample(depth, uv, wh):
    """Bilinear lookup of a depth map at centred full-frame coordinates."""
    h, w = depth.shape
    x = (uv[:, 0] / wh[0] + 0.5) * w - 0.5
    y = (uv[:, 1] / wh[1] + 0.5) * h - 0.5
    return cv2.remap(depth.astype(np.float32), x.astype(np.float32)[None], y.astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def solve_shot(video, a, b, mask: PeopleMask, progress: Progress) -> ShotSolve:
    n = b - a
    s = min(1.0, WORK / max(video.width, video.height))
    wh = np.array([round(video.width * s), round(video.height * s)], float)
    tr = track_features(video, a, b, mask, progress.sub(0, 0.6))
    static = is_static(tr, n)
    keys = sorted({0, n // 2, n - 1}) if static else pick_keyframes(tr, n, video.fps)
    depth, conf, focals = [], [], []
    for i, k in enumerate(keys):
        progress.sub(0.6, 0.85)(i / len(keys))
        d, c, f = models.estimate_depth(video[a + k])
        d = d / np.median(d)
        depth.append(np.maximum(d, 1e-3))
        conf.append(c)
        focals.append(f)
    logf0 = float(np.log(np.median(focals) * s))
    f0 = np.exp(logf0)
    nk = len(keys)

    # observations at keyframes
    kf_of = np.full(n, -1)
    kf_of[keys] = np.arange(nk)
    sel = kf_of[tr.frame] >= 0
    k, p, uv = kf_of[tr.frame[sel]], tr.point[sel], tr.uv[sel]
    seen = np.bincount(p, minlength=int(tr.point.max(initial=0)) + 1)
    good = seen[p] >= min(2, nk)
    k, p, uv = k[good], p[good], uv[good]
    R, t = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3))
    err = np.full(n, np.nan)
    if static or len(np.unique(p)) < MIN_POINTS:
        # Nothing moves (or nothing can be tracked): one fixed camera, aligned depth maps.
        logs = np.zeros(nk)
        for i in range(1, nk):
            bg = cv2.resize(mask(a + keys[i], (int(wh[1]), int(wh[0])), s), depth[0].shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            logs[i] = np.median(np.log(depth[0][bg] / depth[i][bg])) if bg.sum() > 100 else 0
        if static and len(tr.frame):
            err[:] = 0.3
        depth = [dd * np.exp(q) for dd, q in zip(depth, logs)]
        return ShotSolve(a, b, True, f0 / s, R, t, err, keys, depth, conf)

    upts, p = np.unique(p, return_inverse=True)
    logd = np.empty(len(k))
    hasd = np.empty(len(k))
    for i in range(nk):
        m = k == i
        logd[m] = np.log(_sample(depth[i], uv[m], wh))
        # Depth is unreliable across edges; compare a small neighbourhood.
        spread = np.log(_sample(cv2.dilate(depth[i], np.ones((3, 3))), uv[m], wh)) - np.log(_sample(cv2.erode(depth[i], np.ones((3, 3))), uv[m], wh))
        hasd[m] = np.clip(1.2 - spread / 0.1, 0.05, 1)
    bun = _initialise(nk, len(upts), k, p, uv, logd, hasd, logf0)
    bun, r = adjust_bundle(bun, k, p, uv, logd, hasd, logf0)
    # Discard outliers, then polish.
    ok = np.linalg.norm(r[:, :2], axis=1) < 3.0
    cnt = np.bincount(p[ok], minlength=len(upts))
    ok &= cnt[p] >= 2
    if ok.sum() > 40:
        used, p2 = np.unique(p[ok], return_inverse=True)
        bun.X = bun.X[used]
        k, uv, logd, hasd, upts, p = k[ok], uv[ok], logd[ok], hasd[ok], upts[used], p2
        bun, r = adjust_bundle(bun, k, p, uv, logd, hasd, logf0)
    f = np.exp(bun.logf)

    # every frame: resection against the refined points
    kr, kt = bun.R, bun.t
    centre = -np.einsum("kji,kj->ki", kr, kt)
    c_all = np.empty((n, 3))
    for i in range(nk - 1):
        x, y = keys[i], keys[i + 1]
        u = np.arange(x, y + 1) - x
        u = u / (y - x)
        R[x : y + 1] = rot.slerp(np.tile(kr[i], (len(u), 1, 1)), np.tile(kr[i + 1], (len(u), 1, 1)), u)
        c_all[x : y + 1] = centre[i] + u[:, None] * (centre[i + 1] - centre[i])
    t = -np.einsum("tij,tj->ti", R, c_all)
    lookup = np.full(int(tr.point.max()) + 1, -1)
    lookup[upts] = np.arange(len(upts))
    m = lookup[tr.point] >= 0
    R, t, err = resect(R, t, f, tr.frame[m], bun.X[lookup[tr.point[m]]], tr.uv[m])
    depth = [d * np.exp(q) for d, q in zip(depth, bun.logs)]
    progress(1.0)
    return ShotSolve(a, b, False, f / s, R, t, err, keys, depth, conf)


def _initialise(nk, npts, k, p, uv, logd, hasd, logf) -> Bundle:
    """Chain keyframes with PnP against depth-lifted points."""
    f = np.exp(logf)
    K = np.array([[f, 0, 0], [0, f, 0], [0, 0, 1.0]])
    R, t, logs = np.tile(np.eye(3), (nk, 1, 1)), np.zeros((nk, 3)), np.zeros(nk)
    X, known = np.zeros((npts, 3)), np.zeros(npts, bool)
    for i in range(nk):
        m = np.flatnonzero(k == i)
        q = p[m]
        if i:
            R[i], t[i], logs[i] = R[i - 1], t[i - 1], logs[i - 1]
            old = known[q]
            if old.sum() >= 6:
                rv, tv = cv2.Rodrigues(R[i])[0], t[i].reshape(3, 1).copy()
                try:
                    ok, rv, tv, inl = cv2.solvePnPRansac(X[q[old]], uv[m[old]], K, None, rv, tv, True, 200, 4.0, 0.999, flags=cv2.SOLVEPNP_ITERATIVE)
                except cv2.error:
                    ok, inl = False, None
                if ok and inl is not None and len(inl) >= 6:
                    R[i], t[i] = cv2.Rodrigues(rv)[0], tv.ravel()
                    z = (X[q[old]] @ R[i].T + t[i])[:, 2]
                    v = z > 1e-3
                    if v.any():
                        logs[i] = np.median(np.log(z[v]) - logd[m[old]][v])
        fresh = ~known[q]
        z = np.exp(logd[m[fresh]] + logs[i])
        cam = np.c_[uv[m[fresh]] / f * z[:, None], z]
        X[q[fresh]] = (cam - t[i]) @ R[i]
        known[q] = True
    logs -= logs.mean()
    # Re-express in units where the mean depth-map scale is one.
    return Bundle(R, t, logs, logf, X)


def resect(R, t, f, fr, X, uv, iterations=8):
    """Pose-only refinement of many frames at once."""
    n = len(R)
    count = np.bincount(fr, minlength=n)
    R0, t0 = R.copy(), t.copy()
    for it in range(iterations):
        x = np.einsum("oij,oj->oi", R[fr], X) + t[fr]
        z = np.maximum(x[:, 2], 1e-3)
        r = f * x[:, :2] / z[:, None] - uv
        w = 1 / (1 + (r**2).sum(1) / 1.5**2)
        j = np.zeros((len(fr), 2, 6))
        dx = np.zeros((len(fr), 2, 3))
        dx[:, 0, 0] = dx[:, 1, 1] = f / z
        dx[:, 0, 2], dx[:, 1, 2] = -f * x[:, 0] / z**2, -f * x[:, 1] / z**2
        j[:, :, :3] = -np.einsum("oij,ojk->oik", dx, rot.skew(x - t[fr]))
        j[:, :, 3:] = dx
        H, g = np.zeros((n, 6, 6)), np.zeros((n, 6))
        np.add.at(H, fr, np.einsum("oia,o,oib->oab", j, w, j))
        np.add.at(g, fr, np.einsum("oia,o,oi->oa", j, w, r))
        idx = np.arange(6)
        H[:, idx, idx] += 1e-2 + 1e-4 * H[:, idx, idx]
        step = -np.linalg.solve(H, g[..., None])[..., 0]
        step[count < 8] = 0
        R, t = rot.exp(step[:, :3]) @ R, t + step[:, 3:]
    x = np.einsum("oij,oj->oi", R[fr], X) + t[fr]
    e = np.linalg.norm(f * x[:, :2] / np.maximum(x[:, 2:], 1e-3) - uv, axis=1)
    err = np.array([np.median(e[fr == i]) if count[i] >= 8 else np.nan for i in range(n)])
    bad = ~(err < 6)
    R[bad], t[bad] = R0[bad], t0[bad]
    return R, t, err


# -- joining shots -----------------------------------------------------------------------------------
def _describe_keys(video, shot: ShotSolve, mask, sift):
    """SIFT features with 3D positions in the shot's frame, for a few spread keyframes."""
    s = min(1.0, WORK / max(video.width, video.height))
    size = (round(video.width * s), round(video.height * s))
    pick = np.unique(np.linspace(0, len(shot.keys) - 1, min(4, len(shot.keys))).round().astype(int))
    for i in pick:
        k = shot.keys[i]
        g = cv2.cvtColor(cv2.resize(video[shot.a + k], size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(g, mask(shot.a + k, g.shape, s))
        if des is None or len(kp) < 20:
            continue
        uv = np.array([q.pt for q in kp]) - np.array(size) / 2
        z = _sample(shot.depth[i], uv, np.array(size, float))
        cam = np.c_[uv / (shot.focal * s) * z[:, None], z]
        des = np.sqrt(des / np.maximum(des.sum(1, keepdims=True), 1e-6))  # RootSIFT
        shot.features.append((i, uv, (cam - shot.t[k]) @ shot.R[k], des.astype(np.float32)))


def _match_shots(A: ShotSolve, B: ShotSolve, s):
    """Similarity mapping coordinates of A into B, with its inlier count; or ``None``."""
    best = None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    for _, uva, Xa, da in A.features:
        for ib, uvb, Xb, db in B.features:
            fwd = bf.knnMatch(da, db, k=2)
            pairs = [(m[0].queryIdx, m[0].trainIdx) for m in fwd if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
            if len(pairs) < 15:
                continue
            i, j = np.array(pairs).T
            f = B.focal * s
            K = np.array([[f, 0, 0], [0, f, 0], [0, 0, 1.0]])
            try:
                ok, rv, tv, inl = cv2.solvePnPRansac(Xa[i], uvb[j], K, None, iterationsCount=500, reprojectionError=5.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
            except cv2.error:
                continue
            if not ok or inl is None or len(inl) < max(18, 0.25 * len(pairs)):
                continue
            inl = inl.ravel()
            spread = np.ptp(uvb[j[inl]], axis=0).min()
            if spread < 0.06 * WORK or (best is not None and len(inl) <= best[0]):
                continue
            ok, rv, tv = cv2.solvePnP(Xa[i[inl]], uvb[j[inl]], K, None, rv, tv, True, flags=cv2.SOLVEPNP_ITERATIVE)
            Rk, tk = cv2.Rodrigues(rv)[0], tv.ravel()
            k = B.keys[ib]
            za = (Xa[i[inl]] @ Rk.T + tk)[:, 2]
            zb = (Xb[j[inl]] @ B.R[k].T + B.t[k])[:, 2]
            if (za <= 0).mean() > 0.05:
                continue
            q = float(np.median(zb[za > 0] / za[za > 0]))
            if not 0.1 < q < 10:
                continue
            # x_cam(B) = q (Rk Xa + tk), and Xb = R_B^T (x_cam - t_B)
            best = (len(inl), q, B.R[k].T @ Rk, B.R[k].T @ (q * tk - B.t[k]))
    return best


# -- gravity and floor -----------------------------------------------------------------------------------
def _cloud(video, shot: ShotSolve, i, mask, stride=3):
    """Points, colours and normals (shot frame) from one keyframe depth map."""
    d, c = shot.depth[i], shot.conf[i]
    h, w = d.shape
    f = shot.focal * w / video.width
    k = shot.keys[i]
    img = cv2.resize(video[shot.a + k], (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.erode(mask(shot.a + k, (h, w), w / video.width), np.ones((5, 5), np.uint8)) > 0
    y, x = np.mgrid[0:h, 0:w]
    P = np.stack([(x + 0.5 - w / 2) / f * d, (y + 0.5 - h / 2) / f * d, d], -1)
    P = cv2.GaussianBlur(P, (5, 5), 0)
    dx, dy = np.zeros_like(P), np.zeros_like(P)
    dx[:, 2:-2] = P[:, 4:] - P[:, :-4]
    dy[2:-2] = P[4:] - P[:-4]
    nrm = np.cross(dy, dx)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-9)  # towards the camera
    g = np.abs(cv2.Laplacian(np.log(d).astype(np.float32), cv2.CV_32F, ksize=3))
    ok = m & (g < 0.03) & (c > max(1.05, np.percentile(c, 12))) & (d < np.percentile(d, 97) * 1.3)
    ok[:3] = ok[-3:] = False
    ok[:, :3] = ok[:, -3:] = False
    grid = np.zeros_like(ok)
    grid[::stride, ::stride] = True
    ok &= grid
    R, t = shot.R[k], shot.t[k]
    return (P[ok] - t) @ R, img[ok][:, ::-1], nrm[ok] @ R


def find_up(normals, rights, ups):
    """World up from surface directions, camera roll and the average upright camera."""
    ups = np.asarray(ups)
    u0 = rot.unit(ups.mean(0))
    # Cameras are normally level: up is perpendicular to every camera's right axis.
    A = np.asarray(rights)
    M = A.T @ A / len(A) + 0.02 * (np.eye(3) - np.outer(u0, u0))
    _, v = np.linalg.eigh(M)
    level = v[:, 0] * np.sign(v[:, 0] @ u0)
    if level @ u0 < 0.7:
        level = u0
    if len(normals) < 200:
        return level
    n = normals
    cands = [level] + [c for c in n[:: max(1, len(n) // 600)] if c @ level > 0.80]
    c6, s6 = np.cos(np.radians(6)), np.sin(np.radians(5))

    def score(u):
        d = n @ u
        return ((d > c6).mean() + 0.4 * (np.abs(d) < s6).mean()) * np.exp(-((np.degrees(np.arccos(np.clip(u @ level, -1, 1))) / 14) ** 2))

    u = max(cands, key=score)
    for _ in range(6):  # refine: agree with floors, stand perpendicular to walls
        d = n @ u
        fl, wl = d > np.cos(np.radians(8)), np.abs(d) < np.sin(np.radians(7))
        if fl.sum() < 50:
            break
        B = 0.6 * (n[wl].T @ n[wl]) + 1e-9 * np.eye(3) - n[fl].T @ n[fl]
        _, v = np.linalg.eigh(B)
        w = v[:, 0] * np.sign(v[:, 0] @ u)
        if w @ u < 0.97:
            break
        u = w
    return u


def find_floor(points, normals, up):
    """Height of the dominant lowest horizontal surface, or ``None``."""
    d = normals @ up
    h = points @ up
    flat = d > np.cos(np.radians(15))
    if flat.sum() < 150 or flat.mean() < 0.02:
        return None
    hh = h[flat]
    span = np.ptp(np.percentile(h, [2, 98]))
    bins = np.linspace(hh.min(), hh.max() + 1e-6, max(10, int(np.ptp(hh) / max(0.02 * span, 1e-6)) + 1))
    c, e = np.histogram(hh, bins)
    c = np.convolve(c, [0.5, 1, 0.5], "same")
    strong = np.flatnonzero(c > 0.35 * c.max())
    k = strong[0]
    near = np.abs(hh - (e[k] + e[k + 1]) / 2) < 0.03 * span
    return float(np.median(hh[near])) if near.any() else None


# -- metric scale -------------------------------------------------------------------------------------------
def _scale_votes(project: Project, shot: ShotSolve, mask: PeopleMask, rigs):
    """Ratios of true to reconstructed distance, from people of known size."""
    votes = []
    wh = np.array([project.width, project.height], float)
    std = sk.Proportions()
    default = std.rescaled(1.70)
    for i, k in enumerate(shot.keys):
        for _, kp, cid in mask.people(shot.a + k):
            rig = rigs.get(cid)
            known = rig is not None and rig.proportions is not None
            prop = rig.proportions if known else default
            core = kp[[5, 6, 11, 12], 3]
            if core.min() < 0.45:
                continue
            z = metres_per_pixel(kp[None].astype(float), prop)[0] * shot.focal
            uv = np.array([(1 - u) * (kp[a, :2] + kp[b, :2]) / 2 + u * (kp[c, :2] + kp[d, :2]) / 2 for a, b, c, d in ((5, 6, 11, 12),) for u in (0.2, 0.4, 0.6, 0.8)])
            ds = np.median(_sample(shot.depth[i], uv - wh / 2, wh))
            votes.append((np.log((z - 0.11) / ds), 12.0 if known else 1.0))
    return votes


# -- everything ------------------------------------------------------------------------------------------------
def solve_scene(project: Project, video, progress: Progress | None = None) -> Scene:
    progress = progress or Progress()
    models.make_room(keep=("da3",))
    mask = PeopleMask(project)
    shots: list[ShotSolve] = []
    total = sum(b - a for a, b in project.shots)
    done = 0
    for i, (a, b) in enumerate(project.shots):
        sub = progress.sub(0.88 * done / total, 0.88 * (done + b - a) / total)
        sub(0, f"Tracking camera: shot {i + 1} of {len(project.shots)}")
        shots.append(solve_shot(video, a, b, mask, sub))
        done += b - a

    models.make_room()
    progress(0.88, "Recognising shared locations")
    s = min(1.0, WORK / max(video.width, video.height))
    sift = cv2.SIFT_create(2500, contrastThreshold=0.02)
    n = len(shots)
    for sh in shots:
        _describe_keys(video, sh, mask, sift)
    looks = [cv2.resize(video[(sh.a + sh.b) // 2], (16, 9), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for sh in shots]
    looks = [x / max(np.linalg.norm(x), 1e-6) for x in looks]
    edges = []
    for i in range(n):
        others = sorted(range(i + 1, n), key=lambda j: -float(looks[i] @ looks[j]))[:14]
        for j in others:
            progress(0.88 + 0.06 * i / n)
            m = _match_shots(shots[i], shots[j], s)
            if m:
                edges.append((m[0], i, j, m[1:]))
    # Strongest links first: a maximum spanning forest.
    place = {i: (i, 1.0, np.eye(3), np.zeros(3)) for i in range(n)}  # x_root = q R x + t
    for _, i, j, (q, R, t) in sorted(edges, key=lambda e: -e[0]):
        ri, rj = place[i][0], place[j][0]
        if ri == rj:
            continue
        # x_j = q R x_i + t.  Bring the whole group of i into the frame of j's root.
        _, qi, Ri, ti = place[i]
        _, qj, Rj, tj = place[j]
        g_q, g_R = qj * q / qi, Rj @ R @ Ri.T
        g_t = qj * Rj @ t + tj - g_q * g_R @ ti
        for m, (root, q0, R0, t0) in list(place.items()):
            if root == ri:
                place[m] = (rj, g_q * q0, g_R @ R0, g_q * g_R @ t0 + g_t)

    T = project.count
    rotation, trans = np.tile(np.eye(3), (T, 1, 1)), np.zeros((T, 3))
    focal, error = np.full(T, float(max(project.width, project.height))), np.full(T, np.nan)
    locations, shot_location = [], [0] * n
    for li, root in enumerate(sorted({p[0] for p in place.values()})):
        members = [i for i in range(n) if place[i][0] == root]
        progress(0.94 + 0.05 * li / max(n, 1), "Building 3D scans")
        P, C, N, rights, ups, votes, parts = [], [], [], [], [], [], []
        for i in members:
            sh = shots[i]
            _, q, Rg, tg = place[i]
            # camera from root frame: x_cam' = q x_cam = R Rg^T (x - tg) + q t
            sh_R = sh.R @ Rg.T
            sh_t = q * sh.t - np.einsum("tij,j->ti", sh_R, tg)
            parts.append((i, sh_R, sh_t))
            for v, w in _scale_votes(project, sh, mask, project.rigs):
                votes.append((v - np.log(q), w))
            ks = np.unique(np.linspace(0, len(sh.keys) - 1, min(10, len(sh.keys))).round().astype(int))
            for k in ks:
                p, c, nn = _cloud(video, sh, k, mask)
                P.append(q * p @ Rg.T + tg)
                C.append(c)
                N.append(nn @ Rg.T)
            rights += list(sh_R[:: max(1, len(sh_R) // 20), 0])
            ups += list(-sh_R[:: max(1, len(sh_R) // 20), 1])
        P, C, N = np.concatenate(P), np.concatenate(C), np.concatenate(N)
        scale = float(np.exp(_weighted_median(votes))) if votes else 2.5  # unknown size: assume a room
        up = find_up(N, rights, ups)
        back = rot.unit(np.cross(rights[0], up))
        G = np.stack([rot.unit(np.cross(up, back)), up, back])  # rows: world axes in the root frame
        W = scale * P @ G.T
        floor = find_floor(W, N @ G.T, np.array([0, 1.0, 0]))
        cams = np.concatenate([-np.einsum("tji,tj->ti", r, t) for _, r, t in parts]) * scale @ G.T
        has = floor is not None and floor < np.median(cams[:, 1]) - 0.3
        origin = np.array([np.median(cams[:, 0]), floor if has else np.median(cams[:, 1]) - 1.5, np.median(cams[:, 2])])
        W -= origin
        keep = _thin(W, 0.03 * max(1.0, np.ptp(np.percentile(W, [5, 95], axis=0), axis=0).max() / 12))
        locations.append(Location(W[keep].astype(np.float32), C[keep].astype(np.uint8), members, bool(has)))
        for i, r, t in parts:
            sh = shots[i]
            rotation[sh.a : sh.b] = r @ G.T
            trans[sh.a : sh.b] = scale * t + np.einsum("tij,j->ti", r @ G.T, origin)
            focal[sh.a : sh.b] = sh.focal
            error[sh.a : sh.b] = sh.error / s
            shot_location[i] = li
    progress(1.0, "Scene reconstructed")
    return Scene(rot.ortho(rotation), trans, focal, error, shot_location, locations, [sh.static for sh in shots])


def _weighted_median(votes):
    v, w = np.array(votes).T
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return v[o][np.searchsorted(c, c[-1] / 2)]


def _thin(p, cell, limit=220_000):
    while True:
        key = np.floor(p / cell).astype(np.int64)
        key -= key.min(0)
        dims = key.max(0) + 1
        _, i = np.unique(key[:, 0] * dims[1] * dims[2] + key[:, 1] * dims[2] + key[:, 2], return_index=True)
        if len(i) <= limit:
            return i
        cell *= 1.3
