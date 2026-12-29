"""Stage 1: find every character in the video and work out who is who.

People are detected on a dense sample of frames and linked into tracks inside
each shot.  Every sighting is described by several independent cues: a learned
appearance code, a face code, colour histograms measured separately on each
visible body part, and skeletal build.  Tracks are then grouped into characters
by comparing only what both tracks actually show, so a close-up can match a wide
shot.  Two people seen in the same frame can never be merged automatically.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core import models
from ..core.jobs import Progress
from ..core.project import IGNORED, UNASSIGNED, Character, Detections, PALETTE, Project
from ..core.video import VideoReader
from .lift import lift

# Body regions as capsules between keypoints: (name, [(kp a, kp b, radius as a fraction of torso length)])
PARTS = [
    ("hair", [(1, 2, 0.16)]),
    ("face", [(0, 0, 0.12)]),
    ("torso", [(5, 12, 0.13), (6, 11, 0.13)]),
    ("upper arms", [(5, 7, 0.08), (6, 8, 0.08)]),
    ("forearms", [(7, 9, 0.06), (8, 10, 0.06)]),
    ("thighs", [(11, 13, 0.10), (12, 14, 0.10)]),
    ("shins", [(13, 15, 0.07), (14, 16, 0.07)]),
    ("feet", [(15, 17, 0.06), (16, 20, 0.06)]),
]
_L_BINS, _AB = 5, 9
COLOUR_DIM = _L_BINS + _AB * _AB
KP_OK = 0.45


# -- shots ---------------------------------------------------------------------------
def find_shots(video: VideoReader, progress: Progress) -> list[tuple[int, int]]:
    """Locate cuts: abrupt changes across which the image content cannot be followed."""
    prev, diffs = None, np.zeros(len(video))
    prev_h, corr = None, np.ones(len(video))
    for i, img in video.ahead(range(len(video)), 6):
        small = cv2.resize(img, (96, 54), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        h = cv2.calcHist([small], [0, 1, 2], None, [6, 6, 6], [0, 256] * 3).ravel()
        h = np.sqrt(h / h.sum())
        if prev is not None:
            diffs[i] = np.abs(lab - prev).mean()
            corr[i] = float(h @ prev_h)
        prev, prev_h = lab, h
        if i % 10 == 0:
            progress(i / len(video), "Finding cuts")

    def is_cut(i, limit):
        # After a flash of light the previous picture returns; after a cut it does not.
        pairs = ((i - 1, i), (i - 1, min(i + 1, len(video) - 1)), (max(i - 2, 0), i))
        return all(_continuity(video[a], video[b]) < limit for a, b in pairs)

    return shots_from_scores(diffs, corr, is_cut)


def _continuity(a, b) -> float:
    """Share of image features that can be followed from frame ``a`` to frame ``b``."""
    s = 480 / max(a.shape[:2])
    ga, gb = (cv2.cvtColor(cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for x in (a, b))
    p = cv2.goodFeaturesToTrack(ga, 300, 0.01, 8)
    if p is None or len(p) < 20:
        return 0.0
    q, s1, err = cv2.calcOpticalFlowPyrLK(ga, gb, p, None, winSize=(15, 15), maxLevel=4)
    r, s2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, q, None, winSize=(15, 15), maxLevel=4)
    ok = (s1 > 0) & (s2 > 0) & (np.linalg.norm(r - p, axis=2) < 0.7) & (err < 22)
    return float(ok.mean())


def shots_from_scores(diffs, corr, confirm=None, min_length=6):
    """``confirm(i, limit)`` settles whether a change at frame ``i`` that is not obvious is a cut."""
    cuts = [0]
    n = len(diffs)
    for i in range(1, n):
        around = np.r_[diffs[max(1, i - 6) : i], diffs[i + 1 : i + 7]]
        base = np.median(around) if len(around) else 0
        sharp = diffs[i] > 3 and diffs[i] > 2.2 * base + 1.5 and diffs[i] >= around.max(initial=0) * 0.999
        # Fast camera moves hide cuts, so with a way to confirm, look at every distinct peak.
        near = np.r_[diffs[max(1, i - 3) : i], diffs[i + 1 : i + 4]].max(initial=0)
        peak = confirm is not None and diffs[i] > 3 and diffs[i] > 1.12 * near
        if not (sharp or peak) or i - cuts[-1] < min_length or n - i < min_length:
            continue
        obvious = sharp and corr[i] < 0.6 and diffs[i] > 12
        if confirm(i, 0.6 if obvious else 0.35 if sharp else 0.12) if confirm else obvious or corr[i] < 0.93 or diffs[i] > 18:
            cuts.append(i)
    return list(zip(cuts, cuts[1:] + [n]))


# -- description of one sighting ---------------------------------------------------------
def _torso_length(k):
    if min(k[5, 3], k[6, 3], k[11, 3], k[12, 3]) > 0.3:
        return np.linalg.norm((k[5, :2] + k[6, :2] - k[11, :2] - k[12, :2]) / 2)
    if min(k[5, 3], k[6, 3]) > 0.3 and k[0, 3] > 0.3:
        return 1.9 * np.linalg.norm((k[5, :2] + k[6, :2]) / 2 - k[0, :2])
    return 0.0


def describe_colour(img, k, box):
    """Lab histogram of each visible body part: (parts, COLOUR_DIM) and visibility (parts,)."""
    h, w = img.shape[:2]
    out, vis = np.zeros((len(PARTS), COLOUR_DIM), np.float32), np.zeros(len(PARTS), np.float32)
    size = _torso_length(k) or 0.35 * (box[3] - box[1])
    x0, y0, x1, y1 = max(0, int(box[0]) - 4), max(0, int(box[1]) - 4), min(w, int(box[2]) + 4), min(h, int(box[3]) + 4)
    if x1 - x0 < 8 or y1 - y0 < 8 or size < 6:
        return out, vis
    s = min(1.0, 160 / max(x1 - x0, y1 - y0))
    crop = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    pts = (k[:, :2] - [x0, y0]) * s
    for i, (name, caps) in enumerate(PARTS):
        m = np.zeros(lab.shape[:2], np.uint8)
        used = 0
        for a, b, r in caps:
            if min(k[a, 3], k[b, 3]) < KP_OK:
                continue
            pa, pb = pts[a], pts[b]
            if name == "hair":  # directly above the eyes
                up = pts[0] - (pts[1] + pts[2]) / 2
                pa, pb = pa - 2.6 * up, pb - 2.6 * up
            cv2.line(m, tuple(int(v) for v in np.round(pa)), tuple(int(v) for v in np.round(pb)), 255, max(1, int(2 * r * size * s)))
            used += 1
        px = lab[m > 0]
        if used and len(px) >= 12:
            out[i] = _histogram(px)
            vis[i] = used / len(caps)
    return out, vis


def _histogram(px):
    """Soft-binned lightness and chroma histogram (square-rooted for Bhattacharyya comparison)."""
    px = px.astype(np.float32)
    hl = np.bincount(np.clip((px[:, 0] * _L_BINS / 256).astype(int), 0, _L_BINS - 1), minlength=_L_BINS).astype(np.float32)
    # Chroma is concentrated near neutral, so bins widen away from it.
    ab = np.sign(px[:, 1:] - 128) * np.sqrt(np.abs(px[:, 1:] - 128) / 64).clip(0, 1)
    q = (ab + 1) / 2 * (_AB - 1)
    f = np.floor(q).astype(int).clip(0, _AB - 2)
    u = q - f
    hab = np.zeros(_AB * _AB, np.float32)
    for da in (0, 1):
        for db in (0, 1):
            wgt = (u[:, 0] if da else 1 - u[:, 0]) * (u[:, 1] if db else 1 - u[:, 1])
            hab += np.bincount((f[:, 0] + da) * _AB + f[:, 1] + db, wgt, minlength=_AB * _AB).astype(np.float32)
    return np.concatenate([np.sqrt(hl / hl.sum()) * np.sqrt(0.3), np.sqrt(hab / hab.sum()) * np.sqrt(0.7)])


def describe_build(k):
    """Log bone lengths relative to shoulder width, from the 3D lift; NaN where not visible."""
    s = np.linalg.norm(k[5, :2] - k[6, :2])
    out = np.full(6, np.nan, np.float32)
    if _torso_length(k) < 8 or s < 4:
        return out
    p = k[:, :3]

    def seg(a, b):
        return np.linalg.norm(p[a] - p[b]) if min(k[a, 3], k[b, 3]) > KP_OK else np.nan

    sh = seg(5, 6)
    pairs = [((5, 7), (6, 8)), ((7, 9), (8, 10)), ((11, 13), (12, 14)), ((13, 15), (14, 16))]
    with np.errstate(all="ignore"):
        vals = [np.nanmean([seg(*a), seg(*b)]) if not all(np.isnan([seg(*a), seg(*b)])) else np.nan for a, b in pairs]
        vals += [seg(11, 12), seg(3, 4)]
        out[:] = np.log(np.array(vals) / sh)
    return out


def _same_body(a, b, box_a, box_b) -> bool:
    """Two boxes describe one person when their skeletons coincide (e.g. a head inside a full figure)."""
    ok = (a[:17, 3] > 0.4) & (b[:17, 3] > 0.4)
    inter = np.minimum(box_a[2:4], box_b[2:4]) - np.maximum(box_a[:2], box_b[:2])
    if (inter <= 0).any():
        return False
    area = min(np.prod(box_a[2:4] - box_a[:2]), np.prod(box_b[2:4] - box_b[:2]))
    inside = np.prod(inter) / max(area, 1)
    if ok.sum() < 3:
        return inside > 0.92
    size = min(np.linalg.norm(box_a[2:4] - box_a[:2]), np.linalg.norm(box_b[2:4] - box_b[:2]))
    return inside > 0.6 and np.median(np.linalg.norm(a[:17][ok, :2] - b[:17][ok, :2], axis=1)) < 0.07 * size


def describe(img, frame, boxes, faces: models.FaceEmbedder) -> Detections:
    boxes = np.asarray(boxes, float).reshape(len(boxes), -1)
    if len(boxes):
        # Strongest and largest first, so fragments are dropped in favour of the whole figure.
        boxes = boxes[np.argsort(-boxes[:, 4] * np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))]
    found = []
    for b in boxes:
        k = models.estimate_pose(img, b)
        if not any(_same_body(k, q, b[:4], c[:4]) for q, c in found):
            found.append((k, b))
    boxes = np.array([b for _, b in found]).reshape(len(found), -1)
    n = len(boxes)
    kps = np.array([k for k, _ in found], np.float32).reshape(n, 133, 4)
    emb = np.zeros((n, 768), np.float32)
    face, face_size = np.zeros((n, 128), np.float32), np.zeros(n, np.float32)
    colour, parts = np.zeros((n, len(PARTS), COLOUR_DIM), np.float32), np.zeros((n, len(PARTS)), np.float32)
    build = np.full((n, 6), np.nan, np.float32)
    h, w = img.shape[:2]
    for i, b in enumerate(boxes):
        colour[i], parts[i] = describe_colour(img, kps[i], b)
        build[i] = describe_build(kps[i])
        x0, y0, x1, y1 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2]) + 1), min(h, int(b[3]) + 1)
        emb[i] = models.embed_person([img[y0:y1, x0:x1]])[0]
        f = faces(img, b)
        if f is not None:
            face[i], face_size[i] = f
    return Detections(
        frame=np.full(n, frame, np.int32), box=np.asarray(boxes, np.float32).reshape(n, -1)[:, :4], score=np.asarray(boxes, np.float32).reshape(n, -1)[:, 4],
        track=np.full(n, -1, np.int32), char=np.full(n, UNASSIGNED, np.int32), kps=kps, emb=emb, face=face, face_size=face_size, colour=colour, parts=parts, build=build,
    )  # fmt: skip


# -- tracks inside a shot ----------------------------------------------------------------
def _iou(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-6)


def link_tracks(d: Detections, shots, step):
    """Assign ``d.track``; cautious, because later grouping can join tracks but not split them."""
    nxt = 0
    for a, b in shots:
        live = {}  # track -> [last index, velocity, mean embedding]
        for f in np.unique(d.frame[(d.frame >= a) & (d.frame < b)]):
            idx = d.at(f)
            ids = [t for t, v in live.items() if f - d.frame[v[0]] <= step * 5]
            pairs = []
            if ids:
                gaps = np.array([(f - d.frame[live[t][0]]) for t in ids], float)
                pred = np.array([d.box[live[t][0]] + live[t][1] * g for t, g in zip(ids, gaps)])
                iou = _iou(pred, d.box[idx].astype(float))
                iou = np.maximum(iou, _iou(np.array([d.box[live[t][0]] for t in ids], float), d.box[idx].astype(float)))
                app = np.array([live[t][2] for t in ids]) @ d.emb[idx].T
                # Colour on shared parts guards against swaps when people cross.
                col = np.array([[colour_similarity(d.colour[live[t][0]], d.parts[live[t][0]], d.colour[i], d.parts[i])[0] for i in idx] for t in ids])
                col = np.nan_to_num(col, nan=0.7)
                score = 0.55 * iou + 0.25 * app + 0.20 * col - 0.02 * (gaps[:, None] / step - 1)
                allowed = ((iou > 0.25) & (app > 0.35)) | ((iou > 0.05) & (app > 0.72)) | (iou > 0.7)
                cost = np.where(allowed, 1 - score, 10)
                pairs = [(r, c) for r, c in zip(*linear_sum_assignment(cost)) if cost[r, c] < 5]
            taken = set()
            for r, c in pairs:
                t, i = ids[r], idx[c]
                last, vel, mean = live[t]
                v = (d.box[i] - d.box[last]) / max(f - d.frame[last], 1)
                m = 0.8 * mean + 0.2 * d.emb[i]
                live[t] = [i, 0.5 * vel + 0.5 * v, m / np.linalg.norm(m)]
                d.track[i] = t
                taken.add(c)
            for c, i in enumerate(idx):
                if c not in taken:
                    live[nxt] = [i, np.zeros(4), d.emb[i].copy()]
                    d.track[i] = nxt
                    nxt += 1
    return nxt


# -- identity ------------------------------------------------------------------------------
_PART_WEIGHT = np.array([1.3, 0.5, 1.6, 1.0, 0.7, 1.2, 0.8, 0.5], np.float32)


def colour_similarity(ca, va, cb, vb):
    """Mean Bhattacharyya coefficient over parts visible in both, and how much was comparable."""
    w = np.minimum(va, vb) * _PART_WEIGHT
    if w.sum() < 0.4:
        return np.nan, 0.0
    return float(((ca * cb).sum(1) * w).sum() / w.sum()), float(w.sum() / _PART_WEIGHT.sum())


class TrackSummary:
    def __init__(self, d: Detections, idx):
        self.idx = idx
        self.frames = d.frame[idx]
        w = d.score[idx] * (0.3 + d.parts[idx].mean(1))
        # A few mutually different reference views describe a track better than one average.
        order = [int(np.argmax(w))]
        e = d.emb[idx]
        while len(order) < min(6, len(idx)):
            dist = 1 - (e @ e[order].T).max(1)
            k = int(np.argmax(dist * w))
            if dist[k] < 0.08:
                break
            order.append(k)
        self.emb = e[order]
        pv = d.parts[idx]
        s = (pv * d.score[idx][:, None]).sum(0)
        col = (d.colour[idx] ** 2 * (pv * d.score[idx][:, None])[:, :, None]).sum(0) / np.maximum(s, 1e-6)[:, None]
        self.colour, self.parts = np.sqrt(col), pv.max(0)
        f = d.face_size[idx] > 0
        fo = np.argsort(-d.face_size[idx] * f)[: min(5, int(f.sum()))]
        self.face = d.face[idx][fo]
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.build = np.nanmedian(d.build[idx], 0)
        self.weight = len(idx)


def similarity(a: TrackSummary, b: TrackSummary) -> float:
    """Evidence that two tracks show the same character; positive means 'same'."""
    shared = float(np.minimum(a.parts, b.parts).sum() / max(np.maximum(a.parts, b.parts).sum(), 1e-6))
    app = float(np.sort((a.emb @ b.emb.T).ravel())[-2:].mean())
    # The appearance code is only comparable when similar parts of the body are visible.
    ev, wt = (0.2 + 0.8 * shared) * (app - 0.62) / 0.10, 0.2 + 0.8 * shared
    c, cover = colour_similarity(a.colour, a.parts, b.colour, b.parts)
    if cover:
        k = 0.5 + 0.9 * cover
        ev += k * (c - 0.80) / 0.07
        wt += k
    if len(a.face) and len(b.face):
        s = float((a.face @ b.face.T).max())
        k = 1.6 if s > 0.36 else 1.0
        ev += k * np.clip((s - 0.33) / 0.09, -2.0, 4)
        wt += k
    both = ~(np.isnan(a.build) | np.isnan(b.build))
    if both.sum() >= 3:
        gap = float(np.median(np.abs(a.build - b.build)[both]))
        ev += 0.35 * np.clip((0.16 - gap) / 0.10, -2, 1)
        wt += 0.35
    return ev / max(wt, 0.6)


def group_tracks(d: Detections, strictness=0.0) -> np.ndarray:
    """Cluster tracks; returns a label for each track id (IGNORED for noise)."""
    tracks = np.unique(d.track)
    labels = np.full(tracks.max() + 1 if len(tracks) else 0, IGNORED)
    tr = {}
    for t in tracks:
        idx = np.flatnonzero(d.track == t)
        if len(idx) == 1 and d.score[idx].max() < 0.55:
            continue
        tr[t] = TrackSummary(d, idx)
    ids = list(tr)
    n = len(ids)
    if not n:
        return labels
    sim = np.full((n, n), -9.0)
    clash = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = tr[ids[i]], tr[ids[j]]
            if len(np.intersect1d(a.frames, b.frames)):
                clash[i, j] = clash[j, i] = True
            else:
                sim[i, j] = sim[j, i] = similarity(a, b)
    groups = [[i] for i in range(n)]
    weight = np.array([min(tr[i].weight, 12) for i in ids], float)
    while len(groups) > 1:
        best, pick = strictness, None
        for x in range(len(groups)):
            for y in range(x + 1, len(groups)):
                gx, gy = groups[x], groups[y]
                if clash[np.ix_(gx, gy)].any():
                    continue
                s = sim[np.ix_(gx, gy)]
                w = np.outer(weight[gx], weight[gy])
                # Mostly average linkage, with credit for the best supporting pair (e.g. one clear face match).
                v = 0.65 * (s * w).sum() / w.sum() + 0.35 * s.max()
                if v > best:
                    best, pick = v, (x, y)
        if pick is None:
            break
        x, y = pick
        groups[x] += groups.pop(y)
    groups.sort(key=lambda g: -sum(tr[ids[i]].weight for i in g))
    for k, g in enumerate(groups):
        for i in g:
            labels[ids[i]] = k
    return labels


def assign_characters(project: Project, strictness=0.0):
    """(Re)build the character list from the tracks."""
    d = project.detections
    labels = group_tracks(d, strictness)
    d.char[:] = labels[d.track] if len(labels) else IGNORED
    project.characters = [Character(int(k), f"Character {k + 1}", PALETTE[k % len(PALETTE)]) for k in range(labels.max() + 1 if len(labels) else 0)]
    project.confirmed = False
    project.drop_results()


# -- entry points ------------------------------------------------------------------------------
def sample_frames(shots, step):
    out = []
    for a, b in shots:
        f = set(range(a, b, step)) | {b - 1}
        out += sorted(f)
    return out


def scan(video: VideoReader, progress: Progress | None = None, samples_per_second=6.0) -> Project:
    progress = progress or Progress()
    p = Project()
    p.video, p.fps, p.count, p.width, p.height = video.path, video.fps, len(video), video.width, video.height
    p.sample_step = max(1, round(video.fps / samples_per_second))
    p.shots = find_shots(video, progress.sub(0, 0.08))
    faces = models.FaceEmbedder()
    frames = sample_frames(p.shots, p.sample_step)
    rows, people = None, 0
    sub = progress.sub(0.08, 0.98)
    models.make_room(keep=("yolox", "rtmw3d", "reid"))
    for i, (f, img) in enumerate(video.ahead(frames)):
        sub(i / len(frames), f"Looking for characters ({people} sightings, frame {f + 1} of {len(video)})")
        boxes = models.detect_people(img)
        if len(boxes):
            r = describe(img, f, boxes, faces)
            people += len(r)
            if rows is None:
                rows = [r]
            else:
                rows.append(r)
    if rows is None:
        rows = [describe(video[0], 0, np.zeros((0, 5)), faces)]
    p.detections = Detections(**{f: np.concatenate([getattr(r, f) for r in rows]) for f in Detections.FIELDS})
    progress(0.98, "Matching characters across shots")
    models.make_room(keep=("motionbert",))
    link_tracks(p.detections, p.shots, p.sample_step)
    lift_tracks(p)
    assign_characters(p)
    progress(1.0, "Scan complete")
    return p


def lift_tracks(p: Project):
    """Improve joint depths with the motion along each track, then measure build again."""
    d = p.detections
    for t in np.unique(d.track):
        idx = np.flatnonzero(d.track == t)
        if len(idx) >= 4:
            d.kps[idx] = lift(d.kps[idx], d.frame[idx], p.fps, p.width, p.height)
            for i in idx:
                d.build[i] = describe_build(d.kps[i])


def find_missed(project: Project, video: VideoReader, frame: int, box, progress: Progress | None = None) -> list[Detections]:
    """Look at someone the scan missed, and follow them to neighbouring samples until they are lost.

    Leaves the project alone, because this runs in the background; see ``add_found``.
    """
    progress = progress or Progress()
    progress(0, "Looking at the new character")
    models.make_room(keep=("rtmw3d", "reid"))
    d = project.detections
    faces = models.FaceEmbedder()
    row = describe(video[frame], frame, np.array([[*box, 1.0]]), faces)
    new = [row]
    a, b = project.shots[project.shot_of(frame)]
    for direction in (1, -1):
        last = row
        f = frame + direction * project.sample_step
        while a <= f < b:
            # The way forward is the first part of the bar, the way back the rest.
            progress(((f - frame) if direction > 0 else (b - frame) + (frame - f)) / max(b - a, 1), f"Following the new character ({len(new)} sightings, frame {f + 1})")
            k = last.kps[0]
            good = k[:23, 3] > 0.35
            if good.sum() < 4:
                break
            # The pose from the previous sample predicts where to look next.
            lo, hi = k[:23][good, :2].min(0), k[:23][good, :2].max(0)
            pad = 0.12 * (hi - lo).max()
            guess = np.array([lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad, 0.9])
            r = describe(video[f], f, guess[None], faces)
            sim = float(r.emb[0] @ row.emb[0])
            seen = _iou(guess[None, :4], d.box[d.at(f)].astype(float)) if len(d.at(f)) else np.zeros((1, 0))
            if (r.kps[0, :17, 3] > KP_OK).sum() < 4 or sim < 0.5 or seen.max(initial=0) > 0.5:
                break
            new.append(r)
            last = r
            f += direction * project.sample_step
    return new


def add_found(project: Project, found: list[Detections], char: int):
    d = project.detections
    track = int(d.track.max(initial=-1)) + 1
    for r in found:
        r.track[:], r.char[:] = track, char
        d.append(r)
    project.drop_results(char)


def reassign(project: Project, chosen, to_char: int) -> int:
    """Give the sightings ``chosen`` (indices) to another character, cutting their tracks where needed."""
    d = project.detections
    sel = np.zeros(len(d), bool)
    sel[chosen] = True
    for c in set(d.char[sel].tolist()) | {to_char}:
        project.drop_results(c)
    for t in np.unique(d.track[sel]):
        idx = np.flatnonzero(d.track == t)
        on = sel[idx]
        if on.all():
            continue
        for run in np.split(np.arange(len(idx)), np.flatnonzero(np.diff(on)) + 1):
            if on[run[0]]:
                d.track[idx[run]] = d.track.max() + 1
    d.char[sel] = to_char
    return int(sel.sum())


def split_track(project: Project, det_index: int, to_char: int, scope: str):
    """Reassign a sighting: ``scope`` is 'one', 'after', 'before' or 'track'."""
    d = project.detections
    f = d.frame[det_index]
    # Parts of the same track that belong to someone else already are not touched.
    same = (d.track == d.track[det_index]) & (d.char == d.char[det_index])
    sel = {"one": np.arange(len(d)) == det_index, "after": same & (d.frame >= f), "before": same & (d.frame <= f), "track": same}[scope]
    return reassign(project, np.flatnonzero(sel), to_char)


def overlapping(project: Project, frame: int, box):
    """The sighting nearest in time that a box drawn at ``frame`` covers, or ``None``."""
    d = project.detections
    best, found = 0.45, None
    for c in {int(x) for x in np.unique(d.char)}:
        b = project.box_at(c, frame)
        if b is None:
            continue
        a, e = project.shots[project.shot_of(frame)]
        idx = np.flatnonzero((d.char == c) & (d.frame >= a) & (d.frame < e))
        now = idx[d.frame[idx] == frame]
        # Several people can share one label at this very moment: that is what is being corrected.
        for i, q in [(int(i), d.box[i].astype(float)) for i in now] or [(int(idx[np.argmin(np.abs(d.frame[idx] - frame))]), b)]:
            v = float(_iou(np.asarray(box, float)[None, :4], q[None, :4])[0, 0])
            if v > best:
                best, found = v, i
    return found


def suggest_split(project: Project, cid: int) -> np.ndarray:
    """Which sightings of a character most likely show a second person (a mask over all sightings)."""
    d = project.detections
    out = np.zeros(len(d), bool)
    mine = d.char == cid
    tracks = np.unique(d.track[mine])
    if len(tracks) > 1:
        tr = [TrackSummary(d, np.flatnonzero(mine & (d.track == t))) for t in tracks]
        n = len(tr)
        sim, clash = np.zeros((n, n)), np.zeros((n, n), bool)
        for i in range(n):
            for j in range(i + 1, n):
                clash[i, j] = clash[j, i] = len(np.intersect1d(tr[i].frames, tr[j].frames)) > 0
                sim[i, j] = sim[j, i] = similarity(tr[i], tr[j])
        weight = np.array([min(t.weight, 12) for t in tr], float)
        groups = [[i] for i in range(n)]
        while len(groups) > 2:
            pairs = [(x, y) for x in range(len(groups)) for y in range(x + 1, len(groups)) if not clash[np.ix_(groups[x], groups[y])].any()]
            if not pairs:
                break
            x, y = max(pairs, key=lambda q: float(np.average(sim[np.ix_(groups[q[0]], groups[q[1]])], weights=np.outer(weight[groups[q[0]]], weight[groups[q[1]]]))))
            groups[x] += groups.pop(y)
        groups.sort(key=lambda g: -sum(tr[i].weight for i in g))
        for i in groups[1]:
            out[tr[i].idx] = True
        return out
    idx = np.flatnonzero(mine)
    cut, change = best_cut(d.emb[idx])
    if change > 0.25:
        part = idx[cut:] if len(idx) - cut <= cut else idx[:cut]
        out[part] = True
    return out


def best_cut(emb) -> tuple[int, float]:
    """Where a sequence of appearance codes changes most, and by how much (1 - cosine)."""
    n = len(emb)
    if n < 2:
        return n, 0.0
    total = np.cumsum(emb, 0)
    left, right = total[:-1], total[-1] - total[:-1]
    cos = (left * right).sum(1) / np.maximum(np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1), 1e-9)
    # One odd picture at either end says little.
    edge = np.minimum(np.arange(1, n), np.arange(n - 1, 0, -1))
    change = (1 - cos) * np.minimum(edge / 2, 1)
    k = int(np.argmax(change))
    return k + 1, float(change[k])
