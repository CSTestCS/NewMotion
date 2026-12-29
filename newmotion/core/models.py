"""Neural network wrappers.

Every network is a plain ONNX file executed by ONNX Runtime, using DirectML on
Windows (any DirectX 12 GPU) and falling back to the CPU.  All of the weights
used here are published under permissive licences (Apache-2.0 or MIT).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from . import tune
from .jobs import Progress, total_memory
from .model_manifest import MANIFEST, ModelFile

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def models_dir() -> Path:
    env = os.environ.get("NEWMOTION_MODELS")
    if env:
        return Path(env)
    # A "models" folder beside the executable makes a fully offline install possible.
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
    if (base / "models").is_dir():
        return base / "models"
    root = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share")
    return Path(root) / "NewMotion" / "models"


def missing_models() -> list[ModelFile]:
    d = models_dir()
    return [m for m in MANIFEST if not (d / m.name).is_file() or (d / m.name).stat().st_size != m.size]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_models(progress: Progress | None = None):
    """Fetch whatever is missing, resuming partial downloads and verifying each digest."""
    progress = progress or Progress()
    todo = missing_models()
    total = sum(m.size for m in todo) or 1
    done = 0
    for m in todo:
        dest = models_dir() / m.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        for attempt in range(3):
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(m.url, headers={"User-Agent": "NewMotion"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    if have and r.status != 206:
                        have = 0
                    with open(part, "ab" if have else "wb") as f:
                        while chunk := r.read(1 << 18):
                            f.write(chunk)
                            have += len(chunk)
                            progress(min(done + have, total) / total, f"Downloading {m.label} model")
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 416:  # already complete
                    break
                if attempt == 2:
                    raise RuntimeError(f"Could not download {m.label}: {exc}") from exc
            except OSError as exc:
                if attempt == 2:
                    raise RuntimeError(f"Could not download {m.label}: {exc}") from exc
        if m.member:
            import zipfile

            tmp = dest.with_name(dest.name + ".tmp")
            with zipfile.ZipFile(part) as z, z.open(m.member) as src, open(tmp, "wb") as out:
                while chunk := src.read(1 << 20):
                    out.write(chunk)
            part.unlink()
            part = tmp
        if _sha256(part) != m.sha256:
            part.unlink()
            raise RuntimeError(f"The {m.label} model was corrupted in transit. Please try the download again.")
        os.replace(part, dest)
        done += m.size
    progress(1.0, "Models ready")


# ---------------------------------------------------------------------------
_sessions: dict[str, object] = {}
_lock = threading.RLock()
_force = "cpu" if os.environ.get("NEWMOTION_CPU") == "1" else "gpu" if os.environ.get("NEWMOTION_GPU") == "1" else None
_choice: dict | None = None
_untunable: set[str] = set()
_BENCH = "rtmw3d_x.onnx"  # by far the most used network


def _gpu_provider():
    import onnxruntime as ort

    avail = ort.get_available_providers()
    return next((p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in avail), None)


def device_name() -> str:
    gpu = _gpu_provider()
    if gpu is None or _force == "cpu":
        return "CPU"
    label = "GPU (DirectML)" if gpu.startswith("Dml") else "GPU (CUDA)"
    c = _choice or (_saved_choice() if _force is None else None)
    if c and c["device"] == "cpu":
        return "CPU (faster here than the GPU)"
    return label


def device_report() -> str:
    c = _choice or {}
    return f"{device_name()}, pose network: " + (", ".join(f"{k} {c[k]:.0f} ms" for k in ("gpu", "cpu") if c.get(k)) or "not timed")


def _hardware_key() -> str:
    """Changes when the processor, graphics cards or runtime change, so that the choice is made again."""
    import platform

    import onnxruntime as ort

    parts = [ort.__version__, platform.processor(), str(os.cpu_count())]
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Device(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("name", wintypes.WCHAR * 32), ("text", wintypes.WCHAR * 128), ("flags", wintypes.DWORD), ("id", wintypes.WCHAR * 128), ("key", wintypes.WCHAR * 128)]

        names, i = set(), 0
        d = Device(cb=ctypes.sizeof(Device))
        while i < 64 and ctypes.windll.user32.EnumDisplayDevicesW(None, i, ctypes.byref(d), 0):
            names.add(d.text)
            i += 1
        parts += sorted(names)
    return "|".join(parts)


def _saved_choice():
    try:
        c = json.loads((models_dir() / "device.json").read_text("utf-8"))
        return c if c["key"] == _hardware_key() and c["device"] in ("gpu", "cpu") else None
    except (OSError, ValueError, KeyError):
        return None


def _time_model(s, runs=2) -> float:
    i = s.get_inputs()[0]
    x = {i.name: np.zeros(i.shape, np.float32)}
    s.run(None, x)  # the first run prepares kernels
    best = 1e9
    for _ in range(runs):
        t = time.perf_counter()
        s.run(None, x)
        best = min(best, time.perf_counter() - t)
    return best * 1000


def _device() -> str:
    """Weak integrated graphics can be slower than the processor: time both once and remember the winner."""
    global _choice
    if _force:
        return _force
    if _gpu_provider() is None:
        return "cpu"
    if _choice is None:
        _choice = _saved_choice()
    if _choice is None:
        if not (models_dir() / _BENCH).is_file():
            return "gpu"
        c = {"key": _hardware_key(), "device": "gpu"}
        try:
            c["gpu"] = _time_model(_make_session(_BENCH, "gpu"))
        except Exception:
            c["device"] = "cpu"
        else:
            if c["gpu"] > 60:  # no processor gets near a proper graphics card
                c["cpu"] = _time_model(_make_session(_BENCH, "cpu"))
                if c["cpu"] < 0.9 * c["gpu"]:
                    c["device"] = "cpu"
        _choice = c
        try:
            (models_dir() / "device.json").write_text(json.dumps(c), "utf-8")
        except OSError:
            pass
    return _choice["device"]


def tuned(name: str, variant: str) -> str:
    """Name under which a leaner version of a model runs, or ``name`` if it cannot be made."""
    full = f"{name}@{variant}"
    if full in _sessions:
        return full
    if full in _untunable or not (models_dir() / name).is_file():
        return name
    try:
        with _lock:
            tune.build(models_dir() / name, variant)
        return full
    except Exception:  # such as a full disk: the original works too
        _untunable.add(full)
        return name


def _make_session(name: str, device: str):
    import onnxruntime as ort

    base, _, variant = name.partition("@")
    path = models_dir() / base
    if not path.is_file():
        raise MissingModel(f"Model file is missing: {base}. Use 'Download models' on the start page.")
    if variant:
        path = tune.build(path, variant)

    def options():
        so = ort.SessionOptions()
        so.log_severity_level = 3
        return so

    gpu = _gpu_provider() if device == "gpu" else None
    if gpu == "DmlExecutionProvider":
        so = options()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            # On laptops with two graphics cards the default would be the weaker one.
            strong = {"performance_preference": "high_performance", "device_filter": "gpu"}
            s = ort.InferenceSession(str(path), so, providers=[(gpu, strong), "CPUExecutionProvider"])
            if s.get_providers()[0] == gpu:
                return s
        except Exception:
            pass
        return ort.InferenceSession(str(path), so, providers=[gpu, "CPUExecutionProvider"])
    return ort.InferenceSession(str(path), options(), providers=[gpu, "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"])


class MissingModel(RuntimeError):
    pass


def run_model(name: str, feeds: dict) -> list[np.ndarray]:
    """Run a model, permanently moving it to the CPU if the GPU driver rejects it."""
    with _lock:
        s = _sessions.get(name)
        if s is None:
            try:
                s = _make_session(name, _device())
            except MissingModel:
                raise
            except Exception:
                s = _make_session(name, "cpu")
            _sessions[name] = s
        try:
            return s.run(None, feeds)
        except Exception:
            if s.get_providers()[0] == "CPUExecutionProvider":
                raise
            s = _sessions[name] = _make_session(name, "cpu")
            return s.run(None, feeds)


def make_room(keep=()):
    """On computers with little memory, drop the networks that the coming stage does not use."""
    if total_memory() < 12 << 30:
        release_models(keep)


def release_models(keep=()):
    """Free the memory of all networks except those whose file name starts with one of ``keep``."""
    with _lock:
        for n in [n for n in _sessions if not n.startswith(tuple(keep) or ("\0",))]:
            del _sessions[n]


# ---------------------------------------------------------------------------
def detect_people(img: np.ndarray, threshold=0.35) -> np.ndarray:
    """Return an (N, 5) array of ``x0, y0, x1, y1, score``."""
    h, w = img.shape[:2]
    s = 640 / max(h, w)
    size = (640, 640)
    if h * s <= 384:
        size = (640, 384)
    elif w * s <= 384:
        size = (384, 640)
    model = "yolox_humanart.onnx"
    if size != (640, 640):
        model = tuned(model, f"{size[0]}x{size[1]}")
        if "@" not in model:
            size = (640, 640)
    rs = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    pad = np.full((size[1], size[0], 3), 114, np.uint8)
    pad[: rs.shape[0], : rs.shape[1]] = rs
    dets, labels = run_model(model, {"input": pad.transpose(2, 0, 1)[None].astype(np.float32)})
    d = dets[0][(labels[0] == 0) & (dets[0][:, 4] >= threshold)].astype(np.float64)
    d[:, :4] /= s
    d[:, [0, 2]] = d[:, [0, 2]].clip(0, w)
    d[:, [1, 3]] = d[:, [1, 3]].clip(0, h)
    d = d[(d[:, 2] - d[:, 0] > 4) & (d[:, 3] - d[:, 1] > 4)]
    return _drop_nested(d)


def _drop_nested(d: np.ndarray) -> np.ndarray:
    """Remove weaker boxes that merely cover a part of an already accepted person."""
    keep = []
    for i in np.argsort(-d[:, 4]):
        ok = True
        for j in keep:
            iw = min(d[i, 2], d[j, 2]) - max(d[i, 0], d[j, 0])
            ih = min(d[i, 3], d[j, 3]) - max(d[i, 1], d[j, 1])
            if iw <= 0 or ih <= 0:
                continue
            ai = (d[i, 2] - d[i, 0]) * (d[i, 3] - d[i, 1])
            aj = (d[j, 2] - d[j, 0]) * (d[j, 3] - d[j, 1])
            inter = iw * ih
            if inter / (ai + aj - inter) > 0.6 or (inter / min(ai, aj) > 0.9 and d[i, 4] < 0.6 * d[j, 4]):
                ok = False
                break
        if ok:
            keep.append(i)
    return d[keep]


POSE_W, POSE_H = 288, 384
_Z_RANGE = 2.1744869


def _crop_transform(box, pad=1.25):
    x0, y0, x1, y1 = box[:4]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    if w / h > POSE_W / POSE_H:
        h = w * POSE_H / POSE_W
    s = h * pad / POSE_H  # source pixels per crop pixel
    m = np.array([[1 / s, 0, POSE_W / 2 - cx / s], [0, 1 / s, POSE_H / 2 - cy / s]], np.float64)
    return m, s


def trust(score):
    """0..1 weight of a joint from its detection score; guesses count for nothing."""
    return np.clip((np.asarray(score) - 0.2) / 0.6, 0, 1)


def guessed_joints(k, shape, box) -> np.ndarray:
    """Mask of joints (of ``k`` with raw scores) that cannot have been seen because the picture cuts the figure off."""
    h, w = shape[:2]
    size = max(box[2] - box[0], box[3] - box[1])
    m = max(2.0, 0.02 * size)
    # Joints beyond the edge are often squeezed against the edge itself.
    out = (k[:, 0] < m) | (k[:, 1] < m) | (k[:, 0] > w - 1 - m) | (k[:, 1] > h - 1 - m)
    if box[3] >= h - 1 - m:
        feet = [15, 16, *range(17, 23)]
        torso = np.linalg.norm((k[5, :2] + k[6, :2] - k[11, :2] - k[12, :2]) / 2)
        # The body leaves the picture at the bottom, yet the feet are supposedly inside: they were invented.
        invented = k[feet, 1].max() < h - 1 - 0.06 * size
        for hip, knee, below in ((11, 13, [15, 17, 18, 19]), (12, 14, [16, 20, 21, 22])):
            # A whole leg squeezed in above the edge.
            squeezed = np.linalg.norm(k[below[0], :2] - k[hip, :2]) < 0.9 * torso
            # Clearly seen joints are left alone: someone may sit, or something else may reach the edge.
            doubtful = (invented or squeezed) and k[below[0], 3] < 0.65
            if doubtful or out[knee]:
                out[below] = True
            # A knee squeezed towards the hip is invented too, however sure the network is of it.
            if doubtful and np.linalg.norm(k[knee, :2] - k[hip, :2]) < 0.6 * torso:
                out[knee] = True
    return out


def _exposed(crop, m, box):
    """Stretch the contrast of a dark or flat picture; others stay as they are.

    In the dark the network takes nearly every back for a front.
    """
    x0, x1 = (int(np.clip(m[0, 0] * v + m[0, 2], 0, POSE_W)) for v in (box[0], box[2]))
    y0, y1 = (int(np.clip(m[1, 1] * v + m[1, 2], 0, POSE_H)) for v in (box[1], box[3]))
    part = crop[y0:y1:2, x0:x1:2]
    if part.size < 300:
        return crop
    lo, hi = np.percentile(part.min(2), 1), np.percentile(part.max(2), 98)
    gain = 227 / max(hi - lo, 30.0)
    u = float(np.clip((gain - 1.25) / 0.35, 0, 1))
    if u == 0:
        return crop
    gain, shift = 1 + u * (gain - 1), u * (8 - gain * lo)
    return cv2.convertScaleAbs(np.maximum(crop.astype(np.float32) * gain + shift, 0))


def estimate_pose(img: np.ndarray, box) -> np.ndarray:
    """Whole-body pose: (133, 4) of ``x``, ``y``, ``z`` in pixels and ``score``.

    ``z`` is relative, grows away from the camera, and uses the image scale at the character.
    """
    m, s = _crop_transform(box)
    if s > 1.6:  # avoid aliasing when shrinking a large figure
        k = int(s) | 1
        # Only the part that ends up in the crop, plus what the blur reaches.
        x0, y0 = (max(int(-m[i, 2] * s) - 2 * k, 0) for i in (0, 1))
        x1, y1 = (int((n - m[i, 2]) * s) + 2 * k + 2 for i, n in ((0, POSE_W), (1, POSE_H)))
        part = cv2.GaussianBlur(img[y0:y1, x0:x1], (k, k), 0)
        shift = m.copy()
        shift[:, 2] += np.array([x0, y0]) / s
        crop = cv2.warpAffine(part, shift, (POSE_W, POSE_H), flags=cv2.INTER_LINEAR)
    else:
        crop = cv2.warpAffine(img, m, (POSE_W, POSE_H), flags=cv2.INTER_LINEAR)
    crop = _exposed(crop, m, box)
    x = ((crop[:, :, ::-1].astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
    sx, sy, sz = run_model("rtmw3d_x.onnx", {"input": x})
    sx, sy, sz = sx[0], sy[0], sz[0]

    def peak(a):
        i = a.argmax(1)
        v = a[np.arange(len(a)), i]
        lo, hi = np.maximum(i - 1, 0), np.minimum(i + 1, a.shape[1] - 1)
        r = np.arange(len(a))
        l, c, u = a[r, lo], v, a[r, hi]
        den = l - 2 * c + u
        off = np.where(np.abs(den) > 1e-9, 0.5 * (l - u) / np.where(np.abs(den) > 1e-9, den, 1), 0).clip(-0.5, 0.5)
        return i + off, v

    px, vx = peak(sx)
    py, vy = peak(sy)
    pz, _ = peak(sz)
    out = np.empty((sx.shape[0], 4))
    out[:, 0] = (px / 2 - m[0, 2]) * s
    out[:, 1] = (py / 2 - m[1, 2]) * s
    out[:, 2] = (pz / 2 / (POSE_W / 2) - 1) * _Z_RANGE
    out[:, 3] = np.minimum(vx, vy)
    # The network's depth is in metres of an average adult; express it at image scale.
    torso = (out[5, :3] + out[6, :3] - out[11, :3] - out[12, :3]) / 2
    if out[[5, 6, 11, 12], 3].min() > 0.4 and np.linalg.norm(torso[:2]) > 0.12 * (box[3] - box[1]):
        mpp = np.sqrt(max(0.5**2 - torso[2] ** 2, 0.3**2)) / np.linalg.norm(torso[:2])
    else:
        mpp = 1.7 / max(box[3] - box[1], 1.0)
    out[:, 2] /= mpp
    out[guessed_joints(out, img.shape, box), 3] *= 0.15
    return out


# ---------------------------------------------------------------------------
class Segmenter:
    """Promptable instance masks.  The image embedding is computed once per frame (or crop)."""

    SIZE = 1024

    def __init__(self, img: np.ndarray, region=None):
        h, w = img.shape[:2]
        if region is None:
            region = (0, 0, w, h)
        x0, y0, x1, y1 = (int(round(v)) for v in region)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(max(x1, x0 + 8), w), min(max(y1, y0 + 8), h)
        self.region, self.shape = (x0, y0, x1, y1), (h, w)
        crop = cv2.resize(img[y0:y1, x0:x1], (self.SIZE, self.SIZE), interpolation=cv2.INTER_LINEAR)
        x = ((crop[:, :, ::-1].astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
        self.emb = run_model("sam/vision_encoder.onnx", {"pixel_values": x})
        self.scale = np.array([self.SIZE / (x1 - x0), self.SIZE / (y1 - y0)])

    def mask(self, box=None, positive=(), negative=()) -> np.ndarray:
        """Return a full-frame boolean mask for the prompted object."""
        x0, y0, x1, y1 = self.region
        off = np.array([x0, y0])
        pts = [(np.asarray(p, float)[:2] - off) * self.scale for p in positive] + [
            (np.asarray(p, float)[:2] - off) * self.scale for p in negative
        ]
        labels = [1] * len(positive) + [0] * len(negative)
        if not pts:
            c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            pts, labels = [(np.array(c) - off) * self.scale], [-1]
        boxes = np.zeros((1, 0, 4), np.float32)
        if box is not None:
            b = (np.asarray(box[:4], float).reshape(2, 2) - off) * self.scale
            boxes = b.reshape(1, 1, 4).clip(0, self.SIZE).astype(np.float32)
        iou, masks, _ = run_model(
            "sam/prompt_encoder_mask_decoder.onnx",
            {
                "input_points": np.asarray(pts, np.float32)[None, None],
                "input_labels": np.asarray(labels, np.int64)[None, None],
                "input_boxes": boxes,
                "image_embeddings.0": self.emb[0],
                "image_embeddings.1": self.emb[1],
                "image_embeddings.2": self.emb[2],
            },
        )
        best = masks[0, 0, int(iou[0, 0].argmax())]
        small = cv2.resize(best, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > 0
        out = np.zeros(self.shape, bool)
        out[y0:y1, x0:x1] = small
        return out


def estimate_depth(img: np.ndarray, long_side=504):
    """Relative depth, its confidence, and the predicted focal length in source pixels."""
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    W, H = max(14, round(w * s / 14) * 14), max(14, round(h * s / 14) * 14)
    x = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    x = ((x[:, :, ::-1].astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None, None]
    depth, conf, _, K = run_model("da3/model.onnx", {"pixel_values": x})
    K = K.reshape(3, 3)
    focal = 0.5 * (K[0, 0] * w / W + K[1, 1] * h / H)
    return depth.reshape(H, W), conf.reshape(H, W), float(focal)


def embed_person(crops: list[np.ndarray]) -> np.ndarray:
    """L2-normalised re-identification descriptors for person crops."""
    x = np.stack([cv2.resize(c, (128, 256), interpolation=cv2.INTER_AREA)[:, :, ::-1] for c in crops]).astype(np.float32) / 255
    x = ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(0, 3, 1, 2)
    f = run_model("reid.onnx", {"input": x})[0].reshape(len(crops), -1)
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)


class FaceEmbedder:
    """Face descriptor used to link close-ups with wide shots."""

    def __init__(self):
        d = models_dir()
        # Read through numpy so that non-ASCII Windows paths work.
        self.det = cv2.FaceDetectorYN.create(str(d / "yunet.onnx"), "", (320, 320), 0.75, 0.3, 50)
        self.rec = cv2.FaceRecognizerSF.create(str(d / "sface.onnx"), "")

    def __call__(self, img, box):
        """Return (embedding, face height in px) for the most prominent face in ``box`` or ``None``."""
        x0, y0, x1, y1 = (int(v) for v in box[:4])
        head = img[max(0, y0 - 8) : y0 + max(32, int((y1 - y0) * 0.75)), max(0, x0 - 8) : x1 + 8]
        if min(head.shape[:2]) < 24:
            return None
        s = min(1.0, 480 / max(head.shape[:2]))
        if s < 1:
            head = cv2.resize(head, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        head = np.ascontiguousarray(head)
        self.det.setInputSize((head.shape[1], head.shape[0]))
        _, faces = self.det.detect(head)
        if faces is None or not len(faces):
            return None
        f = faces[np.argmax(faces[:, 2] * faces[:, 3])]
        if f[3] < 28:
            return None
        emb = self.rec.feature(self.rec.alignCrop(head, f)).reshape(-1)
        return emb / max(np.linalg.norm(emb), 1e-9), float(f[3] / s)
