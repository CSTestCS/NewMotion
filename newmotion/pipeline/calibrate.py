"""Stage 2: measure a character from three full-body stills.

The three views are solved together for one set of bone lengths.  A bone looks
short in an image either because it is short or because it points towards the
camera; seeing it from three directions separates the two.  The result is
locked and every later stage treats it as fact.
"""
from __future__ import annotations

import numpy as np

from ..core import models, rot, solver
from ..core import skeleton as sk
from ..core.camera import Cameras, depth_term, relative_depth_term, reprojection_term, robust
from ..core.jobs import Progress
from ..core.project import Project, Rig, RigView
from ..core.solver import PointSet, Pose
from .lift import lift

BODY_KP = list(range(0, 5)) + list(range(5, 23))
_FULL = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20]
FLIP = np.diag([1.0, -1.0, -1.0])  # upright world axes (Y up, Z towards viewer) → camera axes


# -- choosing the stills --------------------------------------------------------------------
def facing_angle(k) -> float:
    """Yaw of the torso in radians: 0 faces the camera, ±pi faces away."""
    across = (k[5] - k[6] + k[11] - k[12])[[0, 2]]
    # A person facing the camera has their left side at +x in the image.
    return float(np.arctan2(across[1], across[0]))


def view_quality(k, box, w, h, others=()) -> float:
    """How suitable a sighting is for calibration: complete, large, sharp and unobstructed."""
    conf = k[_FULL, 3]
    margin = min(box[0], box[1], w - box[2], h - box[3])
    whole = np.clip(conf / 0.6, 0, 1.2).mean() * (0.35 + 0.65 * np.clip(conf.min() / 0.45, 0, 1))
    if min(k[15, 3], k[16, 3]) < 0.3 or box[3] >= h - 2:
        whole *= 0.35
    size = np.clip((box[3] - box[1]) / (0.45 * h), 0.2, 1.0) ** 0.5
    overlap = 0.0
    for o in others:
        iw = max(0, min(box[2], o[2]) - max(box[0], o[0])) * max(0, min(box[3], o[3]) - max(box[1], o[1]))
        overlap = max(overlap, iw / max((box[2] - box[0]) * (box[3] - box[1]), 1))
    # Limbs stretched across the image plane measure best.
    hip = (k[11, :2] + k[12, :2]) / 2
    reach = np.linalg.norm(k[[9, 10, 15, 16], :2] - hip, axis=1).mean() / max(box[3] - box[1], 1)
    return float(whole * size * (1 - 0.7 * overlap) * (0.8 + 0.4 * min(reach, 0.6)) * (1.0 if margin > 3 else 0.8))


def rank_views(project: Project, cid: int):
    """All sightings of a character with (index, quality, yaw), best first."""
    d = project.detections
    out = []
    for i in np.flatnonzero(d.char == cid):
        near = d.at(d.frame[i])
        q = view_quality(d.kps[i], d.box[i], project.width, project.height, [d.box[j] for j in near if j != i])
        out.append((int(i), q, facing_angle(d.kps[i])))
    return sorted(out, key=lambda r: -r[1])


def choose_views(project: Project, cid: int, count=3) -> list[int]:
    """Pick good sightings whose viewing directions differ as much as possible."""
    ranked = rank_views(project, cid)
    if not ranked:
        return []
    d = project.detections
    floor = 0.55 * ranked[0][1]
    pool = [r for r in ranked if r[1] >= floor][:400]
    picked = [pool[0]]
    while len(picked) < count:
        best, best_score = None, -1.0
        for r in pool:
            if any(d.frame[r[0]] == d.frame[p[0]] for p in picked):
                continue
            # Opposite views (front/back) carry the same silhouette, so 90 degrees apart is ideal.
            sep = min(abs(np.sin(r[2] - p[2])) + 0.25 * abs(np.sin((r[2] - p[2]) / 2)) for p in picked)
            apart = min(abs(int(d.frame[r[0]]) - int(d.frame[p[0]])) for p in picked) / max(project.fps, 1)
            s = r[1] * (0.25 + sep + 0.10 * min(apart, 2))
            if s > best_score:
                best, best_score = r, s
        if best is None:
            break
        picked.append(best)
    return [p[0] for p in sorted(picked, key=lambda r: d.frame[r[0]])]


# -- initial pose ------------------------------------------------------------------------------
def _torso_frame(p):
    """Rotation whose columns are the character's left, up and front, from 3D keypoints (Y up)."""
    up = rot.unit((p[..., 5, :] + p[..., 6, :] - p[..., 11, :] - p[..., 12, :]) / 2)
    left = p[..., 11, :] - p[..., 12, :] + 0.6 * (p[..., 5, :] - p[..., 6, :])
    left = rot.unit(left - (left * up).sum(-1, keepdims=True) * up)
    return np.stack([left, up, np.cross(left, up)], -1)


def metres_per_pixel(kps, prop: sk.Proportions):
    """Scale at the character for each frame, by comparing known bone lengths with their size in the image."""
    rest = prop.rest_positions()
    kj = {i: j for i, j in zip(sk.KP_ID, sk.KP_JOINT)}
    pairs = [(5, 6), (11, 12), (5, 11), (6, 12), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]
    est, wgt = [], []
    for a, b in pairs:
        true = np.linalg.norm(rest[kj[a]] - rest[kj[b]])
        d = kps[:, a, :3] - kps[:, b, :3]
        px = np.linalg.norm(d, axis=1)
        flat = np.linalg.norm(d[:, :2], axis=1) / np.maximum(px, 1e-6)
        est.append(true / np.maximum(px, 1e-3))
        # Long bones lying in the image plane measure best; hips and shoulders are vaguer points.
        vague = 0.4 if (a, b) in ((5, 6), (11, 12)) else 1.0
        wgt.append(np.minimum(kps[:, a, 3], kps[:, b, 3]) ** 2 * true * (0.1 + flat**2) * vague)
    est, wgt = np.array(est).T, np.maximum(np.array(wgt).T, 1e-9)
    o = np.argsort(est, 1)
    e, w = np.take_along_axis(est, o, 1), np.take_along_axis(wgt, o, 1)
    c = np.cumsum(w, 1) / w.sum(1, keepdims=True)
    # Depth is usually underestimated, which makes bones look short, never long: favour the smaller scales.
    return np.take_along_axis(e, (c >= 0.35).argmax(1)[:, None], 1)[:, 0]


def initial_pose(kps, focal, centre, prop: sk.Proportions) -> Pose:
    """Camera-space starting pose for each frame from the learned 3D lift.

    The pose is expressed in upright view axes (camera axes flipped to Y up).
    """
    t = len(kps)
    focal = np.broadcast_to(np.asarray(focal, float), (t,))
    mpp = metres_per_pixel(kps, prop)
    cam = kps[..., :3] * mpp[:, None, None]
    z = mpp * focal
    cam[..., :2] -= np.asarray(centre)[None, None] * mpp[:, None, None]
    # Undo perspective: a point nearer to the camera is magnified.
    depth = z[:, None] + cam[..., 2] - (cam[:, 11:13, 2].mean(1))[:, None]
    cam[..., :2] *= (depth / z[:, None])[..., None]
    cam[..., 2] = depth
    p = cam @ FLIP
    pose = Pose.rest(t)
    pose.local[:, 0] = _torso_frame(p)
    offs = prop.offsets()
    hips_mid = (offs[sk.INDEX["LeftUpLeg"]] + offs[sk.INDEX["RightUpLeg"]]) / 2
    pose.root = (p[:, 11] + p[:, 12]) / 2 - np.einsum("tij,j->ti", pose.local[:, 0], hips_mid)
    # First fit directly to the lifted 3D points: well-behaved from any starting pose.
    use = np.flatnonzero(~sk.KP_IS_FINGER)
    pts = PointSet(sk.KP_JOINT[use], prop.kp_offsets[use])
    goal, conf = p[:, sk.KP_ID[use]], models.trust(kps[:, sk.KP_ID[use], 3])

    def build(n, ps, g, pp, jac):
        pos, j = jac(pts)
        r = pos - goal
        w, rho = robust((r * r).sum(2), 0.15)
        info = conf**2 / 0.05**2
        n.linear(j, info * w, r)
        n.cost += float((info * (rho - w * (r * r).sum(2))).sum())

    pose, _ = solver.minimise(pose, offs, sk.BODY, build, iterations=12, tol=1e-3)
    return pose


# -- fingers -------------------------------------------------------------------------------------
def fit_fingers(pose: Pose, offsets, cams: Cameras, kps, smooth=0.0, iterations=12) -> Pose:
    """Solve finger rotations with the body held fixed."""
    for side, base in (("Left", 91), ("Right", 112)):
        ids = np.arange(base + 1, base + 21)
        rows = np.searchsorted(sk.KP_ID, ids)
        wrist = PointSet([sk.INDEX[side + "Hand"]], np.zeros((1, 3)))
        pts = PointSet(sk.KP_JOINT[rows], np.zeros((20, 3)))
        conf = models.trust(kps[:, ids, 3])
        # The hand detector is trusted only when most of the hand is seen.
        seen = np.clip((conf.mean(1) - 0.25) / 0.25, 0, 1)[:, None]
        g, p = pose.fk(offsets)
        w3 = wrist.positions(g, p)
        wuv, wz = cams.project(w3)
        size = wz / cams.f[:, None]
        # Align the detected hand to the solved wrist so body error does not bend the fingers.
        uv = kps[:, ids, :2] - kps[:, base : base + 1, :2] + wuv
        dz = (kps[:, ids, 2] - kps[:, base : base + 1, 2]) * size + wz
        wt = conf * seen / (np.maximum(0.008 / size, 1.5)) ** 2

        def build(n, ps, g, p, jac, pts=pts, uv=uv, dz=dz, wt=wt, conf=conf, seen=seen):
            pos, j = jac(pts)
            reprojection_term(n, j, pos, cams, uv, wt, 25.0)
            depth_term(n, j, pos, cams, dz, conf * seen / 0.03**2, 0.06)
            if smooth and len(pos) > 2:
                n.smooth(j, pos, np.full((len(pos) - 2, pos.shape[1]), smooth), 2)

        pose, _ = solver.minimise(pose, offsets, sk.FINGER[side], build, iterations=iterations, root=False, tol=1e-3)
    return pose


# -- shared solve ---------------------------------------------------------------------------------
_PINS = [j for j in range(sk.N) if sk.PARENT[j] < 0 or sk.PARENT[j] in sk.BODY]  # joints moved by body bones
_PINS = [j for j in _PINS if not sk.IS_FINGER[j] or sk.BONES[j].endswith(("Index1", "Middle1", "Pinky1", "Ring1"))]
GROUP_SIGMA = 0.10  # how far proportions may stray from average without evidence


def _scale_jacobian(g, joints, own_offsets, offs):
    """(M, 3, G): derivative of point positions with respect to log proportions, one view."""
    chain = np.zeros((sk.N, 3, len(sk.GROUPS)))
    for j in range(1, sk.N):
        chain[j] = chain[sk.PARENT[j]]
        chain[j, :, sk.GROUP_OF[j]] += g[sk.PARENT[j]] @ offs[j]
    return chain[joints]


def solve_shared(poses: Pose, cams: Cameras, logs, points, uv, w_uv, z, w_z, fronts=None, w_front=None, logs0=None, iterations=25):
    """Fit three poses and one log-scale vector.

    ``points`` = (joints, offsets); ``uv`` (V, M, 2); ``z`` (V, M) depth relative to the hips.
    ``fronts`` (V, N, 3): desired world front direction per bone with weights ``w_front`` (V, N).
    """
    joints, own = points
    pts = PointSet(joints, own)
    active = sk.BODY
    v, d, ng = len(poses.root), 3 * len(active) + 3, len(sk.GROUPS)
    n_all = v * d + ng
    fpts = PointSet(np.arange(sk.N), sk.FRONT * 0.15)
    origin = PointSet(np.arange(sk.N), np.zeros((sk.N, 3)))

    def assemble(ps, lg):
        offs = sk.Proportions(np.exp(lg)).offsets()
        g, p = ps.fk(offs)
        nm = solver.Normal(v, d)
        pos = pts.positions(g, p)
        j = pts.jacobian(pos, p, active, True)
        js = np.stack([_scale_jacobian(g[i], joints, own, offs) for i in range(v)])
        h, b = np.zeros((n_all, n_all)), np.zeros(n_all)
        full = np.concatenate([j, js], axis=3)  # extend every Jacobian with the shared proportions
        ext = solver.Normal(v, d + ng)
        reprojection_term(ext, full, pos, cams, uv, w_uv, 25.0)
        hip = np.zeros(len(joints), int)
        root_pos = p[:, :1]
        jr = np.zeros((v, 1, 3, d + ng))
        jr[:, 0, :, d - 3 : d] = np.eye(3)
        both, jb = np.concatenate([pos, root_pos], 1), np.concatenate([full, jr], 1)
        relative_depth_term(ext, jb, both, cams, np.arange(len(joints)), hip + len(joints), z, w_z, 0.15)
        if fronts is not None:
            fp, op = fpts.positions(g, p), origin.positions(g, p)
            jf = fpts.jacobian(fp, p, active, True) - origin.jacobian(op, p, active, True)
            jf = np.concatenate([jf, np.zeros((v, sk.N, 3, ng))], 3)
            ext.linear(jf, w_front, (fp - op) - 0.15 * fronts)
        solver.add_priors(nm, ps, g, active, 1.0)
        for i in range(v):
            s = slice(i * d, i * d + d)
            h[s, s] += nm.h[0][i] + ext.h[0][i][:d, :d]
            h[s, v * d :] += ext.h[0][i][:d, d:]
            h[v * d :, s] += ext.h[0][i][d:, :d]
            h[v * d :, v * d :] += ext.h[0][i][d:, d:]
            b[s] += nm.g[i] + ext.g[i][:d]
            b[v * d :] += ext.g[i][d:]
        dl = lg - logs0
        mean = dl.mean()
        # Individual proportions are free to vary; the overall size is only weakly observable.
        w1, w2 = 1 / GROUP_SIGMA**2, 1 / 0.05**2
        dev = dl - mean
        h[v * d :, v * d :] += w1 * (np.eye(ng) - 1 / ng) + w2 / ng**2
        b[v * d :] += w1 * dev + w2 * mean / ng
        cost = nm.cost + ext.cost + w1 * float(dev @ dev) + w2 * mean * mean
        return h, b, cost, g

    lam = 1e-3
    h, b, cost, g = assemble(poses, logs)
    for _ in range(iterations):
        done = True
        for _ in range(7):
            a = h + np.diag(np.diag(h) * lam + 1e-6)
            step = -np.linalg.solve(a, b)
            step[: v * d] = np.clip(step[: v * d], -0.6, 0.6)
            cand = solver.apply_step(poses, g, active, step[: v * d].reshape(v, d), True)
            lg = logs + np.clip(step[v * d :], -0.15, 0.15)
            h2, b2, c2, g2 = assemble(cand, lg)
            if c2 < cost:
                done = (cost - c2) / max(cost, 1e-9) < 1e-5
                poses, logs, h, b, cost, g, lam = cand, lg, h2, b2, c2, g2, max(lam * 0.3, 1e-8)
                break
            lam *= 6
        if done:
            break
    poses.local = rot.ortho(poses.local)
    return poses, logs, cost


def _view_cameras(views, centre) -> Cameras:
    n = len(views)
    return Cameras(np.tile(FLIP, (n, 1, 1)), np.zeros((n, 3)), np.array([v.focal for v in views], float), np.asarray(centre, float))


def _pose_to_view(pose: Pose, offs, views):
    g, p = pose.fk(offs)
    for i, v in enumerate(views):
        v.joints = p[i] @ FLIP
        v.rotations = FLIP @ g[i]


def view_pose(v: RigView, prop=None) -> Pose:
    """The pose stored in a view (upright view axes)."""
    g = FLIP @ v.rotations
    return Pose(sk.to_local(g)[None], (v.joints[0] @ FLIP)[None])


def auto_rig(project: Project, video, cid: int, det_indices, height=1.75, progress: Progress | None = None) -> Rig:
    """Propose a full skeleton on each still."""
    progress = progress or Progress()
    d = project.detections
    n, frames = len(det_indices), [int(d.frame[k]) for k in det_indices]
    # One network after the other, so that small computers need not hold them all.
    models.make_room(keep=("rtmw3d",))
    poses = []
    for i, k in enumerate(det_indices):
        progress(0.5 * i / n, f"Reading still {i + 1} of {n}")
        # Averaging with the mirrored image removes most of the detector's own bias.
        poses.append(estimate_pose_tta(video[frames[i]], d.box[k]))
    models.make_room(keep=("da3",))
    focals = []
    for i, f in enumerate(frames):
        progress(0.5 + 0.25 * i / n, "Reading the lens")
        focals.append(models.estimate_depth(video[f])[2])
    models.make_room(keep=("motionbert",))
    progress(0.75, "Reading the depth of the joints")
    lifted = _lift_stills(project, det_indices, poses)
    views = [
        RigView(f, focal, kps, np.zeros((sk.N, 3)), np.tile(np.eye(3), (sk.N, 1, 1)), np.zeros(sk.N, bool), np.zeros(sk.N, bool), d.box[k].astype(float))
        for k, f, focal, kps in zip(det_indices, frames, focals, lifted)
    ]
    progress(0.9, "Placing the skeleton")
    rig = Rig(views, height)
    place_skeleton(rig, (project.width / 2, project.height / 2))
    progress(1.0, "Skeleton placed")
    return rig


def _lift_stills(project, picks, stills):
    """Take the joint depths of stills from the motion around them."""
    d = project.detections
    reach = 4 * project.fps
    out = list(stills)
    todo = sorted(range(len(picks)), key=lambda i: int(d.frame[picks[i]]))
    while todo:
        # Stills from one stretch of video share one look at its motion.
        group = [todo.pop(0)]
        while todo and d.track[picks[todo[0]]] == d.track[picks[group[0]]] and d.frame[picks[todo[0]]] - d.frame[picks[group[-1]]] <= reach:
            group.append(todo.pop(0))
        lo, hi = d.frame[picks[group[0]]] - reach, d.frame[picks[group[-1]]] + reach
        near = np.flatnonzero((d.track == d.track[picks[group[0]]]) & (d.frame >= lo) & (d.frame <= hi))
        seq = d.kps[near].astype(float)
        at = [int(np.flatnonzero(near == picks[i])[0]) for i in group]
        for i, k in zip(group, at):
            seq[k] = stills[i]
        seq = lift(seq, d.frame[near], project.fps, project.width, project.height)
        for i, k in zip(group, at):
            out[i] = seq[k]
    return out


MIRRORED = np.arange(133)
MIRRORED[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]] = [2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
MIRRORED[17:23] = [20, 21, 22, 17, 18, 19]
MIRRORED[91:112], MIRRORED[112:133] = np.arange(112, 133), np.arange(91, 112)
MIRRORED[23:40] = np.arange(39, 22, -1)
MIRRORED[40:50] = np.arange(49, 39, -1)
MIRRORED[50:91] = np.arange(50, 91)  # inner face points are not used by the solver


def estimate_pose_tta(img, box):
    """Pose averaged over the image and its mirror image."""
    w = img.shape[1]
    a = models.estimate_pose(img, box)
    b = models.estimate_pose(np.ascontiguousarray(img[:, ::-1]), (w - 1 - box[2], box[1], w - 1 - box[0], box[3]))
    b[:, 0] = w - 1 - b[:, 0]
    b = b[MIRRORED]
    size = max(box[2] - box[0], box[3] - box[1])
    # One may see the front and the other the back.  Mixing the two would tie the limbs into a knot, so one has to
    # give way; the course of the whole clip decides later whether that was right.
    trunk = [5, 6, 11, 12]
    w = np.minimum(a[trunk, 3], b[trunk, 3])
    apart = lambda x: float((w * np.linalg.norm(a[trunk, :2] - x[trunk, :2], axis=1)).sum())  # noqa: E731
    turned = b[MIRRORED]
    if apart(turned) < 0.5 * apart(b) and apart(b) > 0.03 * size * w.sum():
        if b[5:17, 3].sum() > a[5:17, 3].sum():
            a, b = b, a[MIRRORED]
        else:
            b = turned
        b[:, 2] = a[:, 2]
    gap = np.linalg.norm(a[:, :2] - b[:, :2], axis=1) / max(size, 1)
    out = a.copy()
    wa, wb = a[:, 3:] ** 2 + 1e-6, b[:, 3:] ** 2 + 1e-6
    agree = gap < 0.05
    out[agree, :3] = ((a * wa + b * wb) / (wa + wb))[agree, :3]
    use_b = ~agree & (b[:, 3] > a[:, 3] * 1.15)
    out[use_b] = b[use_b]
    out[~agree, 3] *= 0.6  # the two disagree: be less sure
    return out


def place_skeleton(rig: Rig, centre):
    """Fit all views to the detected keypoints (the automatic proposal)."""
    prop = sk.Proportions().rescaled(rig.height)
    views = rig.views
    cams = _view_cameras(views, centre)
    kps = np.stack([v.keypoints for v in views])
    pose = initial_pose(kps, cams.f, centre, prop)
    use = np.flatnonzero(~sk.KP_IS_FINGER | np.isin(sk.KP_ID, [96, 100, 104, 108, 117, 121, 125, 129]))
    ids = sk.KP_ID[use]
    conf = models.trust(kps[:, ids, 3]) ** 2
    scale_px = np.array([max(v.box[3] - v.box[1], 50) for v in views])[:, None]
    hips = kps[:, [11, 12], 2].mean(1, keepdims=True)
    # Depth is measured from the hips joint, which sits just above the hip-socket midpoint.
    z = (kps[:, ids, 2] - hips) * metres_per_pixel(kps, prop)[:, None]
    logs = np.log(prop.scales)
    own = prop.kp_offsets[use].copy()
    pose, logs, _ = solve_shared(pose, cams, logs, (sk.KP_JOINT[use], own), kps[:, ids, :2], conf / (0.012 * scale_px) ** 2, z, conf / 0.07**2, logs0=logs.copy())
    prop = sk.Proportions(np.exp(logs), prop.kp_offsets)
    pose = fit_fingers(pose, prop.offsets(), cams, kps)
    _pose_to_view(pose, prop.offsets(), views)
    for v in views:
        v.edited[:] = False
        v.turned[:] = False
    rig.proportions, rig.locked = prop, False


def _rig_error(pose, offs, cams, target):
    _, p = pose.fk(offs)
    uv, _ = cams.project(p)
    return float(np.sqrt(((uv - target) ** 2).sum(-1))[:, sk.BODY].mean())


def solve_proportions(rig: Rig, centre) -> sk.Proportions:
    """Compare the (corrected) views and derive the character's fixed build."""
    views = rig.views
    cams = _view_cameras(views, centre)
    joints = np.array(_PINS)
    pos = np.stack([v.joints for v in views])
    target = pos[..., :2] / np.maximum(pos[..., 2:], 1e-3) * cams.f[:, None, None] + cams.c
    scale_px = np.array([max(v.box[3] - v.box[1], 50) for v in views])[:, None]
    edited = np.stack([v.edited for v in views])
    turned = np.stack([v.turned for v in views])
    sig = np.where(edited[:, joints], 0.003, 0.010) * scale_px
    dz = pos[..., 2] - pos[:, :1, 2]
    g = np.stack([v.rotations for v in views])
    pose = Pose(sk.to_local(FLIP @ g), pos[:, 0] @ FLIP)
    base = sk.Proportions().rescaled(rig.height)
    start = rig.proportions.rescaled(rig.height) if rig.proportions else base
    fronts = np.einsum("ij,vnjk,nk->vni", FLIP, g, sk.FRONT)
    body = np.isin(np.arange(sk.N), sk.BODY)
    w_front = np.where(turned, 1 / 0.012**2, 1 / 0.08**2) * body
    pose, logs, _ = solve_shared(
        pose, cams, np.log(start.scales), (joints, np.zeros((len(joints), 3))), target[:, joints], 1 / sig**2, dz[:, joints],
        np.where(edited[:, joints], 1 / 0.05**2, 1 / 0.09**2), fronts, w_front, logs0=np.log(base.scales),
    )  # fmt: skip
    prop = sk.Proportions(np.exp(logs), sk.KP_OFFSET * rig.height / sk.Proportions().height)
    # Fix the absolute size, which images alone cannot reveal, to the stated height.
    k = rig.height / prop.height
    prop.scales = prop.scales * k
    pose.root = pose.root * k
    prop.kp_offsets = _keypoint_offsets(views, pose, prop, cams)
    kps = np.stack([v.keypoints for v in views])
    hands = ~edited[:, sk.IS_FINGER].any(1)
    fitted = fit_fingers(pose, prop.offsets(), cams, kps)
    for i in range(len(views)):
        if hands[i]:
            pose.local[i, sk.IS_FINGER] = fitted.local[i, sk.IS_FINGER]
    rig.error_px = _rig_error(pose, prop.offsets(), cams, target)
    _pose_to_view(pose, prop.offsets(), views)
    rig.proportions = prop
    return prop


def _keypoint_offsets(views, pose, prop, cams):
    """Learn where the detector's keypoints sit on this character's bones.

    This carries the user's corrections over to every other frame: if the
    detector places a hip too low on this character, the bias is measured here
    and removed during tracking.
    """
    g, p = pose.fk(prop.offsets())
    base = prop.kp_offsets
    out = base.copy()
    kps = np.stack([v.keypoints for v in views])
    for m in np.flatnonzero(~sk.KP_IS_FINGER):
        j, k = sk.KP_JOINT[m], sk.KP_ID[m]
        a, b = np.eye(3) / 0.02**2, np.zeros(3)
        for i in range(len(views)):
            c = kps[i, k, 3]
            if c < 0.4:
                continue
            x = FLIP @ (p[i, j] + g[i, j] @ base[m])
            e = (kps[i, k, :2] - (x[:2] / x[2] * cams.f[i] + cams.c)) * x[2] / cams.f[i]
            if np.linalg.norm(e) > 0.12:
                continue
            h = (FLIP @ g[i, j])[:2]  # image-plane part of a bone-local displacement
            w = min(c, 1.0) ** 2 / 0.02**2
            a += w * h.T @ h
            b += w * h.T @ e
        out[m] = base[m] + np.linalg.solve(a, b)
    # Keep the two sides mirror images of each other.
    where = {(int(i)): n for n, i in enumerate(sk.KP_ID)}
    for m, k in enumerate(sk.KP_ID):
        q = where.get(int(MIRRORED[k]))
        if k < 23 and q is not None and q > m:
            avg = (out[m] + out[q] * [-1, 1, 1]) / 2
            out[m], out[q] = avg, avg * [-1, 1, 1]
        elif q == m:
            out[m, 0] = 0
    return out
