"""Project state and the single-file ``.nmproj`` format (a zip of JSON and NumPy arrays)."""
from __future__ import annotations

import io
import json
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT = 1
UNASSIGNED, IGNORED = -1, -2  # special values of ``Detections.char``
PALETTE = ["#4cc9f0", "#f72585", "#ffd166", "#06d6a0", "#b388ff", "#ff8c42", "#8ac926", "#ff595e", "#48bfe3", "#e0aaff"]


class ProjectError(RuntimeError):
    pass


@dataclass
class Character:
    id: int
    name: str
    color: str
    status: str = "pending"  # pending | confirmed | rejected


class Detections:
    """Struct-of-arrays table of every person found, sorted by frame."""

    FIELDS = ("frame", "box", "score", "track", "char", "kps", "emb", "face", "face_size", "colour", "parts", "build")

    def __init__(self, **arrays):
        for f in self.FIELDS:
            setattr(self, f, arrays[f])

    def __len__(self):
        return len(self.frame)

    def at(self, frame: int) -> np.ndarray:
        a, b = np.searchsorted(self.frame, [frame, frame + 1])
        return np.arange(a, b)

    def sort(self):
        o = np.argsort(self.frame, kind="stable")
        for f in self.FIELDS:
            setattr(self, f, getattr(self, f)[o])

    def append(self, rows: "Detections"):
        for f in self.FIELDS:
            a, b = getattr(self, f), getattr(rows, f)
            setattr(self, f, np.concatenate([a, b.astype(a.dtype)]) if len(a) else b)
        self.sort()


@dataclass
class RigView:
    """One calibration still.  Joints are in camera space (metres; x right, y down, z forward)."""

    frame: int
    focal: float
    keypoints: np.ndarray  # (133, 4) as detected
    joints: np.ndarray  # (65, 3)
    rotations: np.ndarray  # (65, 3, 3) camera-space rotation of each bone relative to the T-pose
    edited: np.ndarray  # (65,) bool: position corrected by the user
    turned: np.ndarray  # (65,) bool: rotation corrected by the user
    box: np.ndarray = field(default_factory=lambda: np.zeros(4))


@dataclass
class Rig:
    views: list
    height: float = 1.75
    proportions: object = None  # skeleton.Proportions once solved
    locked: bool = False
    error_px: float = 0.0


@dataclass
class Location:
    """A reconstructed place.  World space: metres, Y up, floor at y = 0."""

    points: np.ndarray
    colors: np.ndarray
    shots: list
    has_floor: bool = False


@dataclass
class Scene:
    rotation: np.ndarray  # (T, 3, 3) world → camera
    translation: np.ndarray  # (T, 3)
    focal: np.ndarray  # (T,) pixels
    error: np.ndarray  # (T,) reprojection error in pixels, NaN when unsolved
    shot_location: list  # location index per shot
    locations: list
    static: list  # per shot: locked-off camera

    def camera_centers(self):
        return -np.einsum("tji,tj->ti", self.rotation, self.translation)


@dataclass
class Motion:
    """World-space animation of one character over the whole video."""

    local: np.ndarray  # (T, 65, 3, 3)
    root: np.ndarray  # (T, 3)
    valid: np.ndarray  # (T,) the character is on screen
    confidence: np.ndarray  # (T,) 0..1
    error_px: float = 0.0


class Project:
    def __init__(self):
        self.video = ""
        self.fps, self.count, self.width, self.height = 25.0, 0, 0, 0
        self.shots: list[tuple[int, int]] = []
        self.sample_step = 4
        self.detections: Detections | None = None
        self.characters: list[Character] = []
        self.confirmed = False
        self.rigs: dict[int, Rig] = {}
        self.scene: Scene | None = None
        self.motions: dict[int, Motion] = {}
        self.path: str | None = None
        self.model_path = ""

    # -- lookups -------------------------------------------------------------
    def shot_of(self, frame: int) -> int:
        for i, (a, b) in enumerate(self.shots):
            if a <= frame < b:
                return i
        return max(len(self.shots) - 1, 0)

    def character(self, cid) -> Character | None:
        return next((c for c in self.characters if c.id == cid), None)

    def new_character(self, name=None) -> Character:
        cid = max([c.id for c in self.characters], default=-1) + 1
        c = Character(cid, name or f"Character {cid + 1}", PALETTE[cid % len(PALETTE)])
        self.characters.append(c)
        return c

    def active_characters(self):
        return [c for c in self.characters if c.status != "rejected"]

    def merge(self, keep: int, other: int):
        d = self.detections
        d.char[d.char == other] = keep
        self.characters = [c for c in self.characters if c.id != other]
        self.drop_results(keep)
        self.drop_results(other)

    def drop_results(self, cid=None):
        """Forget results that depend on identities that just changed."""
        for table in (self.rigs, self.motions):
            if cid is None:
                table.clear()
            else:
                table.pop(cid, None)

    def box_at(self, cid: int, frame: int):
        """Box of a character at any frame, interpolated between samples of the same shot; or ``None``."""
        d = self.detections
        a, b = self.shots[self.shot_of(frame)]
        idx = np.flatnonzero((d.char == cid) & (d.frame >= a) & (d.frame < b))
        if not len(idx):
            return None
        fr = d.frame[idx]
        gap = self.sample_step * 4
        k = np.searchsorted(fr, frame)
        if k < len(fr) and fr[k] == frame:
            return d.box[idx[k]].astype(float)
        left = k - 1 if k > 0 else None
        right = k if k < len(fr) else None
        if left is not None and right is not None and fr[right] - fr[left] <= gap:
            u = (frame - fr[left]) / (fr[right] - fr[left])
            return (1 - u) * d.box[idx[left]].astype(float) + u * d.box[idx[right]]
        near = [(abs(int(fr[i]) - frame), i) for i in (left, right) if i is not None]
        dist, i = min(near)
        return d.box[idx[i]].astype(float) if dist <= self.sample_step else None

    # -- persistence -------------------------------------------------------------
    def save(self, path=None):
        path = str(path or self.path)
        arrays: dict[str, np.ndarray] = {}
        meta = {
            "format": FORMAT, "video": self.video, "fps": self.fps, "count": self.count, "width": self.width, "height": self.height,
            "shots": [list(map(int, s)) for s in self.shots], "sample_step": self.sample_step, "confirmed": self.confirmed,
            "characters": [vars(c) for c in self.characters], "model_path": self.model_path, "rigs": {}, "motions": [], "scene": None,
        }  # fmt: skip
        try:
            meta["video_relative"] = os.path.relpath(self.video, os.path.dirname(os.path.abspath(path)))
        except ValueError:  # different drives
            meta["video_relative"] = ""
        if self.detections is not None:
            for f in Detections.FIELDS:
                arrays[f"det/{f}"] = getattr(self.detections, f)
        for cid, r in self.rigs.items():
            meta["rigs"][str(cid)] = {
                "height": r.height, "locked": r.locked, "error_px": r.error_px, "proportions": r.proportions.to_dict() if r.proportions else None,
                "views": [{"frame": int(v.frame), "focal": float(v.focal)} for v in r.views],
            }  # fmt: skip
            for i, v in enumerate(r.views):
                for f in ("keypoints", "joints", "rotations", "edited", "turned", "box"):
                    arrays[f"rig/{cid}/{i}/{f}"] = getattr(v, f)
        for cid, m in self.motions.items():
            meta["motions"].append({"id": cid, "error_px": m.error_px})
            for f in ("local", "root", "valid", "confidence"):
                arrays[f"motion/{cid}/{f}"] = getattr(m, f)
        if self.scene:
            s = self.scene
            meta["scene"] = {"shot_location": s.shot_location, "static": s.static, "locations": [{"shots": x.shots, "has_floor": x.has_floor} for x in s.locations]}
            for f in ("rotation", "translation", "focal", "error"):
                arrays[f"scene/{f}"] = getattr(s, f)
            for i, x in enumerate(s.locations):
                arrays[f"scene/points/{i}"], arrays[f"scene/colors/{i}"] = x.points, x.colors
        tmp = path + ".tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            z.writestr("project.json", json.dumps(meta, indent=1))
            for k, a in arrays.items():
                buf = io.BytesIO()
                np.lib.format.write_array(buf, np.asarray(a), allow_pickle=False)
                z.writestr(f"arrays/{k}.npy", buf.getvalue())
        os.replace(tmp, path)
        self.path = path

    @staticmethod
    def load(path) -> "Project":
        from .skeleton import Proportions

        p = Project()
        try:
            with zipfile.ZipFile(path) as z:
                meta = json.loads(z.read("project.json"))
                if meta.get("format", 0) > FORMAT:
                    raise ProjectError("This project was made with a newer version of NewMotion.")
                arrays = {n[7:-4]: np.lib.format.read_array(io.BytesIO(z.read(n)), allow_pickle=False) for n in z.namelist() if n.startswith("arrays/")}
        except (zipfile.BadZipFile, KeyError, ValueError) as exc:
            raise ProjectError(f"This is not a readable NewMotion project: {exc}") from exc
        for k in ("video", "fps", "count", "width", "height", "sample_step", "confirmed", "model_path"):
            setattr(p, k, meta[k])
        if not Path(p.video).is_file() and meta.get("video_relative"):
            alt = (Path(path).resolve().parent / meta["video_relative"].replace("\\", "/")).resolve()
            if alt.is_file():
                p.video = str(alt)
        p.shots = [tuple(s) for s in meta["shots"]]
        p.characters = [Character(**c) for c in meta["characters"]]
        if "det/frame" in arrays:
            p.detections = Detections(**{f: arrays[f"det/{f}"] for f in Detections.FIELDS})
        for cid, r in meta["rigs"].items():
            views = [
                RigView(v["frame"], v["focal"], *(arrays[f"rig/{cid}/{i}/{f}"] for f in ("keypoints", "joints", "rotations", "edited", "turned", "box")))
                for i, v in enumerate(r["views"])
            ]
            p.rigs[int(cid)] = Rig(views, r["height"], Proportions.from_dict(r["proportions"]) if r["proportions"] else None, r["locked"], r["error_px"])
        for m in meta["motions"]:
            p.motions[m["id"]] = Motion(*(arrays[f"motion/{m['id']}/{f}"] for f in ("local", "root", "valid", "confidence")), m["error_px"])
        if meta["scene"]:
            s = meta["scene"]
            locs = [Location(arrays[f"scene/points/{i}"], arrays[f"scene/colors/{i}"], x["shots"], x["has_floor"]) for i, x in enumerate(s["locations"])]
            p.scene = Scene(*(arrays[f"scene/{f}"] for f in ("rotation", "translation", "focal", "error")), s["shot_location"], locs, s["static"])
        p.path = str(path)
        return p
