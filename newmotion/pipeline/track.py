"""Stage 4: recover the character's motion in world space.

The skeleton is fixed (its proportions were locked during calibration) and so
is the camera, so each image measurement constrains where the body can be:
a limb of known length that looks short must point towards or away from the
lens, and the figure's apparent size gives its distance.

Evidence comes from detected joints, from three markers on every bone that are
followed through the pixels from frame to frame, and from contact with the
ground.  When a joint is hidden, the visible markers
of the same bone and its neighbours still determine it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from ..core import models, rot, solver
from ..core import skeleton as sk
from ..core.camera import Cameras, relative_depth_term, reprojection_term, robust
from ..core.jobs import Progress, total_memory
from ..core.project import Motion, Project
from ..core.solver import PointSet, Pose
from .calibrate import FLIP, MIRRORED, estimate_pose_tta, fit_fingers, initial_pose, metres_per_pixel
from . import facing
from .lift import lift

WINDOW, OVERLAP = 260, 30


@dataclass
class Options:
    accurate_pose: bool = True  # average each frame with its mirror image
    outline: bool = False  # segment the character in every frame, to keep overlapping characters apart
    markers: bool = True  # follow the bone markers through the pixels
    contacts: bool = True  # keep planted feet still
    smoothing: float = 1.0


@dataclass
class Evidence:
    """Everything measured for one uninterrupted appearance of the character."""

    a: int  # first frame
    kps: np.ndarray  # (T, 133, 4)
    seen: np.ndarray  # (T,) detected in this frame
    outline: list  # per frame: (distance outside the outline in px, scale, x0, y0) or None
    size: np.ndarray  # (T,) height of the figure in pixels
    close: "CloseUps | None" = None
    looks: int = 0  # frames measured by the network; the others were carried over from their neighbours


# -- gathering ----------------------------------------------------------------------------------
def appearances(project: Project, cid: int):
    """Runs of frames in which the character is on screen; short gaps are bridged."""
    out = []
    bridge = max(project.sample_step * 3, round(project.fps * 0.6))
    for a, b in project.shots:
        on = [f for f in range(a, b) if project.box_at(cid, f) is not None]
        if not on:
            continue
        run = [on[0], on[0]]
        for f in on[1:]:
            if f - run[1] > bridge:
                out.append((run[0], run[1] + 1))
                run = [f, f]
            run[1] = f
        out.append((run[0], run[1] + 1))
    return [r for r in out if r[1] - r[0] >= 3]


def _keypoint_box(k, w, h):
    ok = k[:23, 3] > 0.4
    if ok.sum() < 5:
        return None
    p = k[:23][ok, :2]
    lo, hi = p.min(0), p.max(0)
    pad = 0.09 * max(hi - lo)
    # The head extends above the highest facial keypoint.
    top = 0.10 * max(hi - lo) if ok[:5].any() else 0
    return np.array([max(lo[0] - pad, 0), max(lo[1] - pad - top, 0), min(hi[0] + pad, w), min(hi[1] + pad, h)])


def _joint_boxes(ev: "Evidence"):
    out = np.full((len(ev.kps), 4), np.nan)
    for i in np.flatnonzero(ev.seen):
        k = ev.kps[i]
        p = k[k[:, 3] > 0.3, :2]
        p = p if len(p) > 3 else k[5:17, :2]
        out[i] = np.r_[p.min(0), p.max(0)]
    return out


class CloseUps:
    """Grey pictures of the character's surroundings, kept so that no frame is decoded again."""

    def __init__(self, video, a: int, boxes: np.ndarray, budget: int | None = None):
        """``boxes`` (T, 4): where the character is, NaN for frames that are never needed."""
        self.video, self.a, self.boxes = video, a, boxes
        self.shape = (video.height, video.width)
        size = np.nanmax(boxes[:, 2:] - boxes[:, :2])
        self.k = max(1, int(size // 720))  # huge figures are reduced by whole pixels
        self.budget = budget or min(512 << 20, total_memory() // 20)
        self.kept, self.used = {}, 0
        self.recent = {}  # the latest ones are at hand even when the store is full

    def add(self, i, img):
        """Store frame ``i`` and return (picture, x, y) with the offset in reduced pixels."""
        if i in self.kept or i in self.recent:
            return self.kept.get(i) or self.recent[i]
        k = self.k
        x0, y0, x1, y1 = self.boxes[i]
        pad = 0.5 * max(x1 - x0, y1 - y0) + 40
        h, w = self.shape
        x0, y0 = int(max(x0 - pad, 0)) // k, int(max(y0 - pad, 0)) // k
        x1, y1 = int(min(x1 + pad, w)) // k, int(min(y1 + pad, h)) // k
        g = cv2.cvtColor(img[y0 * k : y1 * k, x0 * k : x1 * k], cv2.COLOR_BGR2GRAY)
        if k > 1:
            g = cv2.resize(g, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        out = (g, x0, y0)
        if self.used + g.nbytes <= self.budget:
            self.kept[i] = out
            self.used += g.nbytes
        else:
            self.recent[i] = out
            while len(self.recent) > 16:
                del self.recent[next(iter(self.recent))]
        return out

    def get(self, i):
        return self.kept.get(i) or self.recent.get(i) or self.add(i, self.video[self.a + i])

    def follow(self, i, j, points, window, check=False):
        """Follow ``points`` (M, 2), in full-size pixels, from frame ``i`` to ``j``.

        Returns the new positions, which of them were found, and the round-trip error if ``check``.
        """
        (A, ax, ay), (B, bx, by) = self.get(i), self.get(j)
        x0, y0 = max(ax, bx), max(ay, by)
        x1, y1 = min(ax + A.shape[1], bx + B.shape[1]), min(ay + A.shape[0], by + B.shape[0])
        k = self.k
        win = int(np.clip(window / k, 11, 41)) | 1
        n = len(points)
        if x1 - x0 <= 2 * win or y1 - y0 <= 2 * win:
            return points.copy(), np.zeros(n, bool), np.full(n, 1e3)
        A, B = A[y0 - ay : y1 - ay, x0 - ax : x1 - ax], B[y0 - by : y1 - by, x0 - bx : x1 - bx]
        half = (k - 1) / 2
        p = ((points - half) / k - [x0, y0]).astype(np.float32)[:, None]
        lk = dict(winSize=(win, win), maxLevel=3, criteria=(3, 25, 0.02), minEigThreshold=5e-4)
        q, st, _ = cv2.calcOpticalFlowPyrLK(A, B, p, None, **lk)
        ok, err = st[:, 0] > 0, np.zeros(n)
        if check:
            back, s2, _ = cv2.calcOpticalFlowPyrLK(B, A, q, None, **lk)
            err = np.linalg.norm(back - p, axis=2)[:, 0] * k
            ok &= s2[:, 0] > 0
        return (q[:, 0].astype(float) + [x0, y0]) * k + half, ok, err


def _in_between(close: CloseUps, i, j, ki, kj, size, rule):
    """Joints of the frames between ``i`` and ``j``, carried there by the moving pixels from both sides.

    Returns ``None`` when the two sides do not lead to the same place: the network has to look itself.
    """
    jump, close_enough, misses = rule
    if (np.abs(ki[_CORE, 3] - kj[_CORE, 3]) > jump).any():
        return None  # something appears or disappears
    n = j - i
    sure = np.minimum(ki[:, 3], kj[:, 3]) > 0.3
    still = np.linalg.norm(ki[:, :2] - kj[:, :2], axis=1) < 0.012 * size
    ahead, back = [ki[:, :2]], [kj[:, :2]]
    found_a, found_b = [np.ones(len(ki), bool)], [np.ones(len(ki), bool)]
    for m in range(1, n):
        p, ok, _ = close.follow(i + m - 1, i + m, ahead[-1], 0.06 * size)
        ahead.append(p)
        found_a.append(ok & found_a[-1])
        p, ok, _ = close.follow(j - m + 1, j - m, back[-1], 0.06 * size)
        back.append(p)
        found_b.append(ok & found_b[-1])
    out = np.empty((n - 1, *ki.shape))
    for m in range(1, n):
        u = m / n
        a, b = ahead[m], back[n - m]
        agree = found_a[m] & found_b[n - m] & (np.linalg.norm(a - b, axis=1) < close_enough * size)
        if (sure & ~agree & ~still)[_CORE].sum() > misses:
            return None
        k = (1 - u) * ki + u * kj  # depth changes slowly
        k[:, 3] = np.minimum(ki[:, 3], kj[:, 3])  # a guess on either side is no evidence
        k[agree, :2] = ((1 - u) * a + u * b)[agree]
        k[~agree & ~still, 3] *= 0.5
        out[m - 1] = k
    return out


# When frames may be carried over from their neighbours: largest change of a joint's confidence, how closely the
# two directions must agree (share of the figure's height), and how many joints may fail.
EASY = (0.5, 0.04, 1)
STRICT = (0.35, 0.015, 0)  # part of the body is outside the picture, so what is left matters more
_CORE = np.arange(5, 17)  # shoulders to ankles
LOOKS_PER_SECOND = 12.5  # how often the network looks at least; in between it does so when needed


def gather(project: Project, video, cid, a, b, opt: Options, progress: Progress) -> Evidence:
    from .scene import PeopleMask

    people = PeopleMask(project)
    n = b - a
    kps, seen, outline, size = np.zeros((n, 133, 4)), np.zeros(n, bool), [None] * n, np.zeros(n)
    boxes = np.full((n, 4), np.nan)
    for i in range(n):
        box = project.box_at(cid, a + i)
        if box is not None:
            boxes[i] = box
            size[i] = box[3] - box[1]
    present = np.isfinite(boxes[:, 0])
    close = CloseUps(video, a, boxes)
    step = max(1, round(project.fps / LOOKS_PER_SECOND))
    looks = 0

    def look(i, img, near=None):
        """Measure the joints of frame ``i``; ``near`` is a frame that was measured already."""
        nonlocal looks
        box = boxes[i]
        if near is not None:
            q = _keypoint_box(kps[near], video.width, video.height)
            if q is not None:  # join the scan box with where the body was a moment ago
                iw = np.minimum(q[2:], box[2:]) - np.maximum(q[:2], box[:2])
                if (iw > 0).all() and np.prod(iw) > 0.4 * min(np.prod(q[2:] - q[:2]), np.prod(box[2:] - box[:2])):
                    box = np.r_[np.minimum(box[:2], q[:2]), np.maximum(box[2:], q[2:])] * 0.5 + box * 0.5
        kps[i] = estimate_pose_tta(img, box) if opt.accurate_pose else models.estimate_pose(img, box)
        size[i] = box[3] - box[1]
        looks += 1
        if opt.outline:
            others = [k for _, k, c in people.people(a + i) if c != cid]
            m, info = _outline(img, box, kps[i], others)
            if m is not None:
                outline[i] = info
                _discount_outside(kps[i], info)

    def fill(i, j, imgs):
        if j - i < 2:
            return
        edge = np.array([video.width, video.height]) - 2
        cut = any((boxes[t, :2] < 2).any() or (boxes[t, 2:] > edge).any() for t in (i, j))
        k = _in_between(close, i, j, kps[i], kps[j], max(size[i], size[j], 40.0), STRICT if cut else EASY)
        if k is not None:
            kps[i + 1 : j] = k
            size[i + 1 : j] = np.interp(np.arange(i + 1, j), [i, j], [size[i], size[j]])
            return
        m = (i + j) // 2
        look(m, imgs[m], i)
        fill(i, m, imgs)
        fill(m, j, imgs)

    last, imgs = None, {}  # the last measured frame and the pictures since
    for f, img in video.ahead(a + np.flatnonzero(present)):
        i = int(f - a)
        progress(i / n, f"Tracking frame {f + 1}")
        close.add(i, img)
        imgs[i] = img
        seen[i] = True
        broken = i and not present[i - 1]
        ends = i == n - 1 or not present[i + 1]
        if last is None or broken:
            look(i, img)
        elif i - last >= step or ends:
            look(i, img, last)
            fill(last, i, imgs)
        else:
            continue
        last, imgs = i, {}
    idx = np.flatnonzero(seen)
    kps[idx] = lift(kps[idx], a + idx, project.fps, project.width, project.height)
    ev = Evidence(a, kps, seen, outline, size, close)
    ev.looks = looks
    return ev


def _outline(img, box, k, others):
    h, w = img.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    side = max(bw, bh) * 1.25
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    region = [max(0, cx - side / 2), max(0, cy - side / 2), min(w, cx + side / 2), min(h, cy + side / 2)]
    seg = models.Segmenter(img, region)
    core = [i for i in (5, 6, 11, 12, 13, 14, 7, 8) if k[i, 3] > 0.55][:6]
    pos = [k[i, :2] for i in core]
    if min(k[5, 3], k[6, 3], k[11, 3], k[12, 3]) > 0.5:
        pos.append(k[[5, 6, 11, 12], :2].mean(0))
    neg = []
    for o in others:
        if o[[5, 6], 3].min() > 0.5:
            c = o[[5, 6], :2].mean(0)
            if region[0] < c[0] < region[2] and region[1] < c[1] < region[3] and all(np.linalg.norm(c - p) > 0.12 * bh for p in pos):
                neg.append(c)
    if not pos:
        return None, None
    m = seg.mask(box, pos, neg)
    if m.sum() < 0.05 * bw * bh:
        return None, None
    x0, y0 = int(region[0]), int(region[1])
    crop = m[y0 : int(region[3]) + 1, x0 : int(region[2]) + 1].astype(np.uint8)
    s = min(1.0, 256 / max(crop.shape))
    small = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    dist = cv2.distanceTransform((small == 0).astype(np.uint8), cv2.DIST_L2, 5) / s
    return m, (dist.astype(np.float32), crop.shape[1] / small.shape[1], x0, y0, small.astype(bool))


def _lookup(info, uv):
    """Distance outside the outline, in pixels, at positions ``uv`` (M, 2)."""
    dist, s, x0, y0, _ = info
    x, y = ((uv[:, 0] - x0) / s).astype(np.float32), ((uv[:, 1] - y0) / s).astype(np.float32)
    h, w = dist.shape
    d = cv2.remap(dist, x[None], y[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
    return np.where((x > 0) & (y > 0) & (x < w - 1) & (y < h - 1), d, 0)


def _discount_outside(k, info):
    """Trust joints outside the visible outline less: they are hidden, or belong to someone else."""
    size = info[0].shape[0] * info[1]
    k[:, 3] *= np.clip(1.15 - _lookup(info, k[:, :2]) / (0.04 * size), 0.35, 1.0)


# -- pixels under the markers -----------------------------------------------------------------------
@dataclass
class Flow:
    move: np.ndarray  # (T - 1, M, 2) displacement in pixels
    weight: np.ndarray  # (T - 1, M)


def visible_markers(pose, offs, cams, joints, own, seg, radius):
    """Markers not hidden behind another part of the body, by testing the limb capsules."""
    g, p = pose.fk(offs)
    pts = PointSet(joints, own).positions(g, p)
    uv, z = cams.project(pts)
    puv, pz = cams.project(p)
    vis = np.ones(uv.shape[:2], bool)
    for s, (a, b) in enumerate(sk.SEGMENTS):
        if sk.IS_FINGER[a]:
            continue
        ab = puv[:, b] - puv[:, a]
        u = np.einsum("tmk,tk->tm", uv - puv[:, a][:, None], ab) / np.maximum((ab**2).sum(1), 1e-6)[:, None]
        u = u.clip(0, 1)
        d = np.linalg.norm(uv - (puv[:, a][:, None] + u[..., None] * ab[:, None]), axis=2)
        zz = pz[:, a][:, None] + u * (pz[:, b] - pz[:, a])[:, None]
        r = sk.RADIUS[a] * radius
        cover = (d < 0.8 * r * cams.f[:, None] / np.maximum(zz, 0.1)) & (zz < z - r * 1.3 - 0.03)
        near = np.array([{a, b} & set(sk.SEGMENTS[q]) != set() for q in seg])  # neighbours always touch
        vis &= ~(cover & ~near[None])
    return vis, uv, z


def follow_markers(close: CloseUps, ev: Evidence, uv, vis, progress: Progress, first=0) -> Flow:
    """Optical flow measured exactly at the projected markers, checked forwards and backwards.

    ``first`` is the position of the evidence's first frame within ``close``.
    """
    t, m = uv.shape[:2]
    move, weight = np.zeros((max(t - 1, 0), m, 2)), np.zeros((max(t - 1, 0), m))
    for i in range(1, t):
        if i % 8 == 0:
            progress(i / t, "Following bone markers")
        if not (ev.seen[i - 1] and ev.seen[i]):
            continue
        p0 = uv[i - 1]
        near = np.isfinite(p0).all(1) & (np.abs(p0) < 1e5).all(1)
        q, ok, err = close.follow(first + i - 1, first + i, np.where(near[:, None], p0, 0), 0.055 * ev.size[i - 1], True)
        tol = max(1.0, 0.006 * ev.size[i - 1])
        ok &= near & (err < tol) & vis[i - 1] & vis[i]
        if ev.outline[i - 1] is not None:
            ok &= _lookup(ev.outline[i - 1], p0) < 1
        move[i - 1] = np.where(ok[:, None], q - p0, 0)
        weight[i - 1] = ok * np.exp(-err / tol)
    return Flow(move, weight)


# -- the fit ------------------------------------------------------------------------------------------
def to_world_pose(view: Pose, cams: Cameras) -> Pose:
    """Convert a pose in upright view axes to world space."""
    out = view.copy()
    out.local[:, 0] = np.swapaxes(cams.R, 1, 2) @ FLIP @ view.local[:, 0]
    out.root = np.einsum("tji,tj->ti", cams.R, view.root @ FLIP - cams.t)
    return out


def _fill_gaps(pose: Pose, seen):
    """Interpolate frames without a detection from their neighbours."""
    idx = np.flatnonzero(seen)
    t = np.arange(len(seen))
    hi = np.clip(np.searchsorted(idx, t), 0, len(idx) - 1)
    lo = np.clip(np.where(idx[hi] == t, hi, hi - 1), 0, len(idx) - 1)
    a, b = idx[lo], idx[hi]
    u = np.where(b > a, (t - a) / np.maximum(b - a, 1), 0.0)
    pose.local = rot.slerp(pose.local[a], pose.local[b], np.broadcast_to(u[:, None], pose.local.shape[:2]))
    pose.root = pose.root[a] + u[:, None] * (pose.root[b] - pose.root[a])
    return pose


_ACCEL = np.full(sk.N, 14.0)  # typical accelerations in m/s², which set the smoothing per joint
for _n, _v in (("Hips", 4), ("Spine", 4), ("Spine1", 5), ("Spine2", 5), ("Neck", 6), ("Head", 7), ("HeadTop_End", 9)):
    _ACCEL[sk.INDEX[_n]] = _v
for _s in ("Left", "Right"):
    for _n, _v in (("Shoulder", 6), ("Arm", 7), ("ForeArm", 13), ("Hand", 20), ("UpLeg", 5), ("Leg", 11), ("Foot", 14), ("ToeBase", 14)):
        _ACCEL[sk.INDEX[_s + _n]] = _v


def detect_contacts(sole, fps, conf, height):
    """Planted-foot weights (T, F) from world-space sole positions (T, F, 3)."""
    t = len(sole)
    if t < 4:
        return np.zeros(sole.shape[:2])
    v = np.zeros(sole.shape[:2])
    d = np.linalg.norm(sole[2:] - sole[:-2], axis=2) * fps / 2
    v[1:-1], v[0], v[-1] = d, d[0], d[-1]
    k = max(1, round(fps * 0.06))
    v = np.stack([np.convolve(np.pad(v[:, i], k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid") for i in range(v.shape[1])], 1)
    slow = np.clip(1.5 - v / (0.28 * height), 0, 1)
    # A planted foot is also the lower part of the body at that moment.
    low = sole[..., 1] - sole[..., 1].min(1, keepdims=True)
    return slow * np.clip(1.6 - low / (0.06 * height), 0, 1) * np.clip((conf - 0.2) / 0.3, 0, 1)


LEG_SIGMA = 0.3  # radians a leg that is never seen may stray from hanging down


class Fit:
    """All data terms for one window of frames."""

    def __init__(self, prop: sk.Proportions, cams: Cameras, kps, size, fps, opt: Options):
        self.prop, self.offs, self.cams, self.kps, self.fps, self.opt = prop, prop.offsets(), cams, kps, fps, opt
        self.size = np.maximum(size, 40.0)
        self.mpp = metres_per_pixel(kps, prop)  # converts keypoint depths to metres
        use = np.flatnonzero(~sk.KP_IS_FINGER | np.isin(sk.KP_ID, [92, 96, 100, 104, 108, 113, 117, 121, 125, 129]))
        self.ids = sk.KP_ID[use]
        self.obs = PointSet(sk.KP_JOINT[use], prop.kp_offsets[use])
        conf = np.clip(kps[:, self.ids, 3], 0, 1)
        # Scores this low are guesses: they must not steer a limb that nothing else holds.
        self.conf = np.where(conf < 0.2, 0, np.clip((conf - 0.12) / 0.6, 0, 1.2) ** 2)
        # A leg not seen for half a second, mostly because the picture ends above it, hangs naturally.
        reach = 2 * round(0.5 * fps) + 1
        seen = maximum_filter1d(models.trust(kps[:, [13, 14], 3]), reach, axis=0, mode="nearest")
        unseen = 1 - gaussian_filter1d(seen, max(0.15 * fps, 0.5), axis=0, mode="nearest").clip(0, 1)
        self.hang = np.zeros((len(kps), len(sk.BODY), 1))
        for s, side in enumerate(("Left", "Right")):
            for bone in ("UpLeg", "Leg"):
                self.hang[:, list(sk.BODY).index(sk.INDEX[side + bone]), 0] = unseen[:, s]
        # Finger knuckles only help to orient the hand.
        self.conf[:, self.ids >= 91] *= 0.35
        rel = np.where(self.ids < 5, 0.8, 1.0)
        rel[(self.ids >= 17) & (self.ids < 23)] = 1.3
        rel[np.isin(self.ids, [11, 12])] = 1.6  # hips are the least precisely defined joints
        self.sig = 0.0075 * self.size[:, None] * rel
        # Virtual points ahead of each bone make smoothing act on twist as well as direction.
        body = np.array(sk.BODY)
        self.smooth_pts = PointSet(np.r_[body, body], np.r_[np.zeros((len(body), 3)), sk.FRONT[body] * 0.12])
        self.accel = np.r_[_ACCEL[body], _ACCEL[body] * 1.1]
        seg = [s for s in range(len(sk.SEGMENTS)) if not sk.IS_FINGER[sk.SEGMENTS[s][0]]]
        self.mj, self.mo, s, self.frac = sk.marker_points(self.offs, [sk.SEGMENTS[q] for q in seg])
        self.mseg = np.array(seg)[s]
        self.markers = PointSet(self.mj, self.mo)
        feet = [(sk.INDEX[s + "Foot"], prop.kp_offsets[np.searchsorted(sk.KP_ID, 19 + 3 * i)]) for i, s in enumerate(("Left", "Right"))]
        feet += [(sk.INDEX[s + "ToeBase"], self.offs[sk.INDEX[s + "Toe_End"]] * 0.6) for s in ("Left", "Right")]
        self.soles = PointSet([f[0] for f in feet], np.array([f[1] for f in feet]))
        self.sole_drop = np.array([0.0, 0.0, 0.0, 0.0])
        self.contact = None
        self.floor = None
        self.flow: Flow | None = None
        self.bones = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16), (5, 6), (11, 12), (5, 11), (6, 12)]
        self.pre = 0
        self.turning = None  # (T,) facing angle about the vertical
        self.swing = None

    def build(self, n, ps, g, p, jac):
        pos, j = jac(self.obs)
        uv = self.kps[:, self.ids, :2]
        reprojection_term(n, j, pos, self.cams, uv, self.conf / self.sig**2, float(np.median(self.size)) * 0.03)
        z = self.kps[:, self.ids, 2] * self.mpp[:, None]
        col = {int(k): i for i, k in enumerate(self.ids)}
        # Depth relative to the pelvis, and along each limb.
        hip = np.array([col[11], col[12]])
        a = np.arange(len(self.ids))
        for h in hip:
            w = np.minimum(self.conf, self.conf[:, h : h + 1] + 0.05) * 0.5 / 0.12**2
            w = np.where(self.ids[None] >= 91, 0, w)
            relative_depth_term(n, j, pos, self.cams, a, np.full(len(a), h), z - z[:, h : h + 1], w, 0.15)
        pa, pb = np.array([col[a] for a, _ in self.bones]), np.array([col[b] for _, b in self.bones])
        relative_depth_term(n, j, pos, self.cams, pb, pa, z[:, pb] - z[:, pa], np.minimum(self.conf[:, pa], self.conf[:, pb]) / 0.08**2, 0.12)
        for s in (0, 1):  # hand orientation relative to its wrist
            w0, k = col[9 + s], np.array([col[91 + 21 * s + q] for q in (1, 5, 9, 13, 17)])
            zz = self.kps[:, 91 + 21 * s + np.array([1, 5, 9, 13, 17]), 2] - self.kps[:, 91 + 21 * s, 2][:, None]
            relative_depth_term(n, j, pos, self.cams, k, np.full(5, w0), zz * self.mpp[:, None], self.conf[:, k] / 0.03**2, 0.05)

        if self.hang.any():
            solver.add_priors(n, ps, g, sk.BODY, self.hang, LEG_SIGMA)

        sp, sj = jac(self.smooth_pts)
        k = self.fps**2 * self.opt.smoothing
        if len(sp) > 2:
            n.smooth(sj, sp, np.tile((k / self.accel) ** 2, (len(sp) - 2, 1)), 2, self.swing)

        if self.contact is not None and len(sp) > 1:
            cp, cj = jac(self.soles)
            both = np.minimum(self.contact[1:], self.contact[:-1])
            n.smooth(cj, cp, both / 0.0035**2, 1)
            if self.floor is not None:
                r = np.zeros_like(cp)
                r[..., 1] = cp[..., 1] - self.floor
                on = self.contact * (np.abs(r[..., 1]) < 0.12)
                a = np.zeros(cp.shape + (3,))
                a[..., 1, 1] = on / 0.012**2
                n.unary(cj, a, on[..., None] / 0.012**2 * r)
                n.cost += float((on / 0.012**2 * np.minimum(r[..., 1] ** 2, 0.12**2)).sum() + ((self.contact - on) / 0.012**2 * 0.12**2).sum())

        if self.flow is not None and len(pos) > 1:
            mp, mj = jac(self.markers)
            muv, _, ju = self.cams.linearise(mp)
            r = (muv[1:] - muv[:-1]) - self.flow.move
            c = 0.010 * self.size[:-1, None]
            wk, rho = robust((r * r).sum(2) / c**2, 1.0)
            w = self.flow.weight / np.maximum(0.0035 * self.size[:-1, None], 0.6) ** 2 / 3
            n.cost += float((w * rho * c**2).sum())
            w = w * wk
            ja, jb = ju[:-1], ju[1:]
            q = lambda x, y: np.einsum("tmki,tmkl,tm->tmil", x, y, w, optimize=True)  # noqa: E731
            v = lambda x: np.einsum("tmki,tmk,tm->tmi", x, r, w, optimize=True)  # noqa: E731
            n.pair(mj[:-1], mj[1:], q(ja, ja), -q(ja, jb), q(jb, jb), -v(ja), v(jb))

    def run(self, pose, iterations, tol=1e-4):
        if self.pre:  # the distance to the camera is known better after a first fit
            _, p = pose.fk(self.offs)
            _, z = self.cams.project(p[:, :1])
            self.mpp = np.maximum(z[:, 0], 0.2) / self.cams.f
        self.pre += 1
        self.swing = self._swing(pose)
        pose, cost = solver.minimise(pose, self.offs, sk.BODY, self.build, iterations=iterations, tol=tol)
        return pose

    def _swing(self, pose):
        """The acceleration that comes from turning on the spot, which is not to be smoothed away."""
        if self.turning is None or len(pose.root) < 3:
            return None
        g, p = pose.fk(self.offs)
        arm = self.smooth_pts.positions(g, p) - p[:, :1]
        c, s = np.cos(self.turning), np.sin(self.turning)

        def turned(k):  # the arms of the middle frames, turned along by k frames
            i = slice(1, len(c) - 1)
            j = slice(1 + k, len(c) - 1 + k)
            cc, ss = (c[j] * c[i] + s[j] * s[i])[:, None], (s[j] * c[i] - c[j] * s[i])[:, None]
            x, y, z = np.moveaxis(arm[i], 2, 0)
            return np.stack([cc * x + ss * z, y, -ss * x + cc * z], 2)

        return turned(-1) - 2 * arm[1:-1] + turned(1)

    def find_contacts(self, pose):
        g, p = pose.fk(self.offs)
        s = self.soles.positions(g, p)
        conf = np.clip(self.kps[:, [15, 16, 15, 16], 3], 0, 1)
        c = detect_contacts(s, self.fps, conf, self.prop.height)
        self.contact = c if self.contact is None else 0.5 * (c + self.contact)
        firm = c > 0.6
        self.floor = float(np.median(s[..., 1][firm])) if firm.sum() >= 4 else None
        return s

    def error(self, pose):
        g, p = pose.fk(self.offs)
        uv, _ = self.cams.project(self.obs.positions(g, p))
        e = np.linalg.norm(uv - self.kps[:, self.ids, :2], axis=2)
        m = (self.kps[:, self.ids, 3] > 0.5) & (self.ids < 23)
        return float(np.median(e[m])) if m.any() else float("nan")


def windows(n):
    if n <= WINDOW + OVERLAP:
        return [(0, n)]
    out, a = [], 0
    while a < n:
        b = min(a + WINDOW + OVERLAP, n)
        if n - b < OVERLAP * 2:
            b = n
        out.append((a, b))
        if b == n:
            break
        a = b - OVERLAP
    return out


def blend(parts, n) -> Pose:
    """Cross-fade overlapping windows."""
    out = Pose.rest(n)
    end = 0
    for a, b, ps in parts:
        k = max(end - a, 0)
        if k:
            u = (np.arange(k) + 1) / (k + 1)
            u = u * u * (3 - 2 * u)
            out.local[a:end] = rot.slerp(out.local[a:end], ps.local[:k], np.broadcast_to(u[:, None], (k, sk.N)))
            out.root[a:end] += u[:, None] * (ps.root[:k] - out.root[a:end])
        out.local[a + k : b], out.root[a + k : b] = ps.local[k:], ps.root[k:]
        end = b
    return out


def fit_appearance(project, video, ev: Evidence, prop, cams, opt: Options, progress: Progress) -> tuple[Pose, float]:
    n = len(ev.kps)
    idx = np.flatnonzero(ev.seen)
    centre = cams.c
    progress(0.0, "Estimating starting pose")
    k = ev.kps[idx]
    for attempt in range(3):
        mpp = metres_per_pixel(k, prop)
        course, rel, mixed = facing.find(k, ev.seen[idx], mpp, prop, cams[idx], project.fps)
        if attempt == 2 or not mixed.any():
            break
        # Depth is read from the way the limbs move, so it has to be read again once they are told apart.
        k[mixed] = k[mixed][:, MIRRORED]
        k = lift(k, ev.a + idx, project.fps, project.width, project.height)
    ev = replace(ev, kps=ev.kps.copy())
    ev.kps[idx] = facing.align_depth(k, rel, mpp, prop)
    course = np.interp(np.arange(n), idx, course)
    view = initial_pose(ev.kps[idx], cams.f[idx], centre, prop)
    start = Pose.rest(n)
    w = to_world_pose(view, cams[idx])
    start.local[idx], start.root[idx] = w.local, w.root
    start = _fill_gaps(start, ev.seen)
    size = np.interp(np.arange(n), idx, ev.size[idx])
    spans = windows(n)
    if opt.markers and ev.close is None:
        ev.close = CloseUps(video, ev.a, _joint_boxes(ev))
    parts, errs = [], []
    for k, (a, b) in enumerate(spans):
        sub = progress.sub(k / len(spans), (k + 1) / len(spans))
        sub(0.05, "Solving body motion")
        e = Evidence(ev.a + a, ev.kps[a:b], ev.seen[a:b], ev.outline[a:b], size[a:b])
        fit = Fit(prop, cams[slice(a, b)], e.kps, e.size, project.fps, opt)
        fit.turning = course[a:b]
        pose = fit.run(start.slice(a, b), 18, 1e-3)
        sub(0.35, "Solving body motion")
        for _ in range(2 if opt.markers else 1):
            if opt.markers:
                vis, uv, _ = visible_markers(pose, fit.offs, fit.cams, fit.mj, fit.mo, fit.mseg, prop.height / 1.8)
                fit.flow = follow_markers(ev.close, e, uv, vis, sub.sub(0.35, 0.6), a)
            if opt.contacts:
                fit.find_contacts(pose)
            pose = fit.run(pose, 10, 1e-3)
            sub(0.8, "Refining with bone markers")
        if opt.contacts:
            fit.find_contacts(pose)
            pose = fit.run(pose, 8, 1e-4)
        sub(0.9, "Solving fingers")
        pose = fit_fingers(pose, fit.offs, fit.cams, e.kps, smooth=(project.fps**2 / 45.0) ** 2 * opt.smoothing)
        errs.append((fit.error(pose), b - a))
        parts.append((a, b, pose))
    err = np.array(errs)
    ok = np.isfinite(err[:, 0])
    return blend(parts, n), float(np.average(err[ok, 0], weights=err[ok, 1])) if ok.any() else 0.0


def settle_floor(project: Project, li: int, height: float):
    """Move a location vertically so that ``height`` becomes y = 0 (cameras, scan and motions together)."""
    s = project.scene
    d = np.array([0, height, 0])
    s.locations[li].points = (s.locations[li].points - d).astype(np.float32)
    for i, (a, b) in enumerate(project.shots):
        if s.shot_location[i] == li:
            s.translation[a:b] += np.einsum("tij,j->ti", s.rotation[a:b], d)
            for m in project.motions.values():
                m.root[a:b] -= d


def track_character(project: Project, video, cid: int, opt: Options | None = None, progress: Progress | None = None) -> Motion:
    opt, progress = opt or Options(), progress or Progress()
    prop = project.rigs[cid].proportions
    scene = project.scene
    T = project.count
    centre = np.array([project.width / 2, project.height / 2])
    runs = appearances(project, cid)
    if not runs:
        raise RuntimeError("This character does not appear long enough in the video to be tracked.")
    first_here = cid not in project.motions and not project.motions
    project.motions.pop(cid, None)
    total = sum(b - a for a, b in runs)
    motion = Motion(np.tile(np.eye(3), (T, sk.N, 1, 1)), np.zeros((T, 3)), np.zeros(T, bool), np.zeros(T))
    done, errs = 0, []
    models.make_room(keep=("rtmw3d", "motionbert", "sam/") if opt.outline else ("rtmw3d", "motionbert"))
    for a, b in runs:
        sub = progress.sub(done / total * 0.98, (done + b - a) / total * 0.98)
        ev = gather(project, video, cid, a, b, opt, sub.sub(0, 0.75))
        cams = Cameras(scene.rotation[a:b], scene.translation[a:b], scene.focal[a:b], centre)
        pose, e = fit_appearance(project, video, ev, prop, cams, opt, sub.sub(0.75, 1))
        motion.local[a:b], motion.root[a:b] = pose.local, pose.root
        motion.valid[a:b] = True
        motion.confidence[a:b] = np.clip(ev.kps[:, :17, 3].mean(1) / 0.75, 0, 1)
        errs.append((e, b - a))
        done += b - a
    models.make_room()
    motion.error_px = float(np.average([e for e, _ in errs], weights=[n for _, n in errs]))
    project.motions[cid] = motion
    progress(0.985, "Settling onto the floor")
    if first_here:
        _settle(project, cid, prop)
    _bridge(project, motion)
    progress(1.0, "Motion captured")
    return motion


def _settle(project, cid, prop):
    """Use the standing character to define the exact floor height of each location."""
    m, offs = project.motions[cid], prop.offsets()
    g, p = Pose(m.local, m.root).fk(offs)
    toes = p[:, [sk.INDEX["LeftToeBase"], sk.INDEX["RightToeBase"]], 1]
    for li, loc in enumerate(project.scene.locations):
        frames = np.concatenate([np.arange(*project.shots[i]) for i in loc.shots])
        frames = frames[m.valid[frames] & (m.confidence[frames] > 0.4)]
        if len(frames) >= 5:
            settle_floor(project, li, float(np.percentile(toes[frames].min(1), 20)))


def _bridge(project, m: Motion):
    """Give off-screen frames a sensible pose: glide between appearances inside a shot, hold otherwise."""
    on = np.flatnonzero(m.valid)
    if not len(on):
        return
    for f in np.flatnonzero(~m.valid):
        k = np.searchsorted(on, f)
        lo, hi = on[max(k - 1, 0)], on[min(k, len(on) - 1)]
        a, b = project.shots[project.shot_of(f)]
        if a <= lo < f < hi < b:
            u = (f - lo) / (hi - lo)
            m.local[f] = rot.slerp(m.local[lo], m.local[hi], np.full(sk.N, u))
            m.root[f] = m.root[lo] * (1 - u) + m.root[hi] * u
        else:
            s = lo if a <= lo < f else hi
            m.local[f], m.root[f] = m.local[s], m.root[s]
