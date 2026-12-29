"""The 65-joint Mixamo skeleton, its markers, and a character's fixed proportions.

Canonical space: metres, Y up, the character faces +Z and its left side is +X.
A pose stores, for every joint, the rotation relative to the T-pose.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import rot

# name, parent, offset from parent in the T-pose (left side; the right side is mirrored)
_CENTRE = [
    ("Hips", None, (0, 1.0427, 0)),
    ("Spine", "Hips", (0, 0.1018, 0.0013)),
    ("Spine1", "Spine", (0, 0.0989, -0.0147)),
    ("Spine2", "Spine1", (0, 0.0922, -0.0137)),
    ("Neck", "Spine2", (0, 0.1674, -0.0205)),
    ("Head", "Neck", (0, 0.0962, 0.0169)),
    ("HeadTop_End", "Head", (0, 0.2204, 0.0500)),
]
_ARM = [
    ("Shoulder", "Spine2", (0.0457, 0.1101, -0.0216)),
    ("Arm", "Shoulder", (0.1059, -0.0052, -0.0223)),
    ("ForeArm", "Arm", (0.2784, 0, 0)),
    ("Hand", "ForeArm", (0.2833, 0, 0)),
    ("HandThumb1", "Hand", (0.0246, -0.0157, 0.0268)),
    ("HandThumb2", "HandThumb1", (0.0322, -0.0187, 0.0192)),
    ("HandThumb3", "HandThumb2", (0.0265, -0.0153, 0.0151)),
    ("HandThumb4", "HandThumb3", (0.0202, -0.0115, 0.0111)),
    ("HandIndex1", "Hand", (0.0911, -0.0052, 0.0226)),
    ("HandIndex2", "HandIndex1", (0.0370, 0, 0)),
    ("HandIndex3", "HandIndex2", (0.0285, 0, 0)),
    ("HandIndex4", "HandIndex3", (0.0277, 0, 0)),
    ("HandMiddle1", "Hand", (0.0953, 0, 0)),
    ("HandMiddle2", "HandMiddle1", (0.0370, 0, 0)),
    ("HandMiddle3", "HandMiddle2", (0.0295, 0, 0)),
    ("HandMiddle4", "HandMiddle3", (0.0295, 0, 0)),
    ("HandRing1", "Hand", (0.0910, -0.0004, -0.0187)),
    ("HandRing2", "HandRing1", (0.0338, 0, 0)),
    ("HandRing3", "HandRing2", (0.0289, 0, 0)),
    ("HandRing4", "HandRing3", (0.0264, 0, 0)),
    ("HandPinky1", "Hand", (0.0808, -0.0049, -0.0381)),
    ("HandPinky2", "HandPinky1", (0.0360, 0, 0)),
    ("HandPinky3", "HandPinky2", (0.0210, 0, 0)),
    ("HandPinky4", "HandPinky3", (0.0212, 0, 0)),
]
_LEG = [
    ("UpLeg", "Hips", (0.0821, -0.0675, 0)),
    ("Leg", "UpLeg", (0, -0.4437, 0.0035)),
    ("Foot", "Leg", (0, -0.4442, -0.0304)),
    ("ToeBase", "Foot", (0, -0.0873, 0.1071)),
    ("Toe_End", "ToeBase", (0, 0, 0.0928)),
]


def _build():
    rows = list(_CENTRE)
    for part in (_ARM, _LEG):
        for side, sx in (("Left", 1), ("Right", -1)):
            for n, p, o in part:
                parent = p if p in ("Spine2", "Hips") else side + p
                rows.append((side + n, parent, (o[0] * sx, o[1], o[2])))
    names = [r[0] for r in rows]
    return names, np.array([names.index(r[1]) if r[1] else -1 for r in rows]), np.array([r[2] for r in rows], float)


BONES, PARENT, OFFSETS = _build()
INDEX = {n: i for i, n in enumerate(BONES)}
N = len(BONES)
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
IS_FINGER = np.array(["Hand" in n and not n.endswith("Hand") for n in BONES])
IS_END = np.array([n.endswith("End") or n.endswith("4") for n in BONES])
BODY = [i for i in range(N) if not IS_FINGER[i] and not IS_END[i]]
FINGER = {s: [i for i in range(N) if IS_FINGER[i] and not IS_END[i] and BONES[i].startswith(s)] for s in ("Left", "Right")}

# The child each bone points at.  A bone runs from its joint to this child.
AIM_CHILD = {"Hips": "Spine", "Spine": "Spine1", "Spine1": "Spine2", "Spine2": "Neck", "Neck": "Head", "Head": "HeadTop_End"}
for _s in ("Left", "Right"):
    AIM_CHILD.update({_s + a: _s + b for a, b in (("Shoulder", "Arm"), ("Arm", "ForeArm"), ("ForeArm", "Hand"), ("Hand", "HandMiddle1"), ("UpLeg", "Leg"), ("Leg", "Foot"), ("Foot", "ToeBase"), ("ToeBase", "Toe_End"))})
    AIM_CHILD.update({f"{_s}Hand{f}{k}": f"{_s}Hand{f}{k + 1}" for f in FINGERS for k in (1, 2, 3)})
SEGMENTS = [(INDEX[a], INDEX[b]) for a, b in AIM_CHILD.items()]
SEGMENTS.sort()

# Bones whose rest direction differs legitimately between characters: keep it when retargeting.
KEEP_REST = {"Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"} | {s + b for s in ("Left", "Right") for b in ("Shoulder", "Foot", "ToeBase")}

MARKER_FRACTIONS = (0.25, 0.5, 0.75)

ANCESTORS = np.zeros((N, N), bool)  # ANCESTORS[j, a]: rotating joint a moves joint j (a strictly above j)
for _j in range(N):
    _a = PARENT[_j]
    while _a >= 0:
        ANCESTORS[_j, _a] = True
        _a = PARENT[_a]

# Direction of each bone's "front" in the T-pose: forward for body and legs, and for arms/hands
# as well (thumb side), so one convention covers the whole rig.  Feet point up, being themselves forward.
FRONT = np.tile(np.array([0.0, 0.0, 1.0]), (N, 1))
for _n, _i in INDEX.items():
    if _n.endswith(("Foot", "ToeBase", "Toe_End")):
        FRONT[_i] = (0, 1, 0)
    elif "HandThumb" in _n:
        FRONT[_i] = (0, 1, 0)
_dirs = np.zeros((N, 3))
for _a, _b in SEGMENTS:
    _dirs[_a] = rot.unit(OFFSETS[_b])
FRONT = rot.unit(FRONT - (FRONT * _dirs).sum(1, keepdims=True) * _dirs)

# Independent proportions.  Left and right always share a value.
GROUPS = ("pelvis", "spine", "neck", "head", "shoulders", "upper_arm", "forearm", "hand", "thigh", "shin", "foot", "toes")


def _group(name):
    for s in ("Left", "Right"):
        name = name.removeprefix(s)
    if name.startswith("Hand") and name != "Hand":
        return "hand"
    return {
        "Hips": None, "Spine": "spine", "Spine1": "spine", "Spine2": "spine", "Neck": "spine", "Head": "neck", "HeadTop_End": "head", "Shoulder": "shoulders",
        "Arm": "shoulders", "ForeArm": "upper_arm", "Hand": "forearm", "UpLeg": "pelvis", "Leg": "thigh", "Foot": "shin", "ToeBase": "foot", "Toe_End": "toes",
    }[name]  # fmt: skip


GROUP_OF = np.array([GROUPS.index(_group(n)) if _group(n) else -1 for n in BONES])


# ---------------------------------------------------------------------------------------
# Detector keypoints (COCO-WholeBody, 133 points) expressed as points fixed to a bone.
def _keypoints():
    k = {0: ("Head", (0, 0.055, 0.135)), 1: ("Head", (0.032, 0.090, 0.110)), 2: ("Head", (-0.032, 0.090, 0.110)), 3: ("Head", (0.075, 0.070, 0.015)), 4: ("Head", (-0.075, 0.070, 0.015))}
    for side, sx, d in (("Left", 1, 0), ("Right", -1, 1)):
        for i, n in ((5, "Arm"), (7, "ForeArm"), (9, "Hand"), (11, "UpLeg"), (13, "Leg"), (15, "Foot")):
            k[i + d] = (side + n, (0, 0, 0))
        k[17 + 3 * d] = (side + "ToeBase", (-0.012 * sx, 0.0, 0.080))
        k[18 + 3 * d] = (side + "ToeBase", (0.045 * sx, 0.0, 0.045))
        k[19 + 3 * d] = (side + "Foot", (0, -0.065, -0.050))
        base = 91 + 21 * d
        for f, fn in enumerate(FINGERS):
            for j in range(4):
                k[base + 1 + 4 * f + j] = (f"{side}Hand{fn}{j + 1}", (0, 0, 0))
    ids = sorted(k)
    return np.array(ids), np.array([INDEX[k[i][0]] for i in ids]), np.array([k[i][1] for i in ids], float)


KP_ID, KP_JOINT, KP_OFFSET = _keypoints()
KP_IS_FINGER = KP_ID >= 91


def _fk_positions(offsets):
    p = np.zeros((N, 3))
    for i in range(N):
        p[i] = offsets[i] + (p[PARENT[i]] if PARENT[i] >= 0 else 0)
    return p


def default_rest_positions():
    return _fk_positions(OFFSETS)


@dataclass
class Proportions:
    """The measured build of one character.  Once locked it never changes during tracking."""

    scales: np.ndarray = field(default_factory=lambda: np.ones(len(GROUPS)))
    kp_offsets: np.ndarray = field(default_factory=lambda: KP_OFFSET.copy())  # keypoint positions on their bones

    def offsets(self) -> np.ndarray:
        s = np.where(GROUP_OF >= 0, self.scales[GROUP_OF], 1.0)
        o = OFFSETS * s[:, None]
        o[0] = 0
        o[0, 1] = -(_fk_positions(o)[INDEX["LeftToeBase"], 1])  # soles on the floor
        return o

    def rest_positions(self):
        return _fk_positions(self.offsets())

    @property
    def hip_height(self) -> float:
        return float(self.offsets()[0, 1])

    @property
    def height(self) -> float:
        return float(self.rest_positions()[INDEX["HeadTop_End"], 1])

    def rescaled(self, height: float) -> "Proportions":
        k = height / self.height
        return Proportions(self.scales * k, self.kp_offsets * k)

    def length(self, bone: str) -> float:
        return float(np.linalg.norm(self.offsets()[INDEX[AIM_CHILD[bone]]]))

    def to_dict(self):
        return {"scales": self.scales.tolist(), "kp_offsets": self.kp_offsets.tolist()}

    @staticmethod
    def from_dict(d):
        return Proportions(np.array(d["scales"], float), np.array(d["kp_offsets"], float))


def forward(local: np.ndarray, root: np.ndarray, offsets: np.ndarray):
    """Forward kinematics.  ``local`` (…, N, 3, 3), ``root`` (…, 3) → world rotations, positions."""
    g = np.empty_like(local)
    p = np.empty(local.shape[:-2] + (3,))
    for j in range(N):
        a = PARENT[j]
        if a < 0:
            g[..., j, :, :] = local[..., j, :, :]
            p[..., j, :] = root
        else:
            g[..., j, :, :] = g[..., a, :, :] @ local[..., j, :, :]
            p[..., j, :] = p[..., a, :] + g[..., a, :, :] @ offsets[j]
    return g, p


def to_local(g: np.ndarray) -> np.ndarray:
    out = g.copy()
    for j in range(1, N):
        out[..., j, :, :] = np.swapaxes(g[..., PARENT[j], :, :], -1, -2) @ g[..., j, :, :]
    return out


def marker_points(offsets, segments=SEGMENTS):
    """Three evenly spaced markers per bone, as (joint, offset, segment index, fraction)."""
    j, o, s, f = [], [], [], []
    for k, (a, b) in enumerate(segments):
        for t in MARKER_FRACTIONS:
            j.append(a)
            o.append(offsets[b] * t)
            s.append(k)
            f.append(t)
    return np.array(j), np.array(o), np.array(s), np.array(f)


# Approximate limb radii (metres, for a 1.8 m figure), used to go from skin depth to bone depth.
RADIUS = np.full(N, 0.05)
for _n, _i in INDEX.items():
    _b = _n.removeprefix("Left").removeprefix("Right")
    RADIUS[_i] = {"Hips": 0.11, "Spine": 0.11, "Spine1": 0.115, "Spine2": 0.115, "Neck": 0.055, "Head": 0.085, "Shoulder": 0.07, "Arm": 0.045, "ForeArm": 0.036,
                  "Hand": 0.018, "UpLeg": 0.075, "Leg": 0.05, "Foot": 0.035, "ToeBase": 0.022}.get(_b, 0.009)  # fmt: skip
