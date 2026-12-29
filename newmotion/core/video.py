"""Frame-accurate video access.

Frames are addressed by index, not by time.  An index of presentation
timestamps is built once by demuxing, so seeking is exact even for
variable-frame-rate files or streams with B-frames.
"""
from __future__ import annotations

import queue
import threading
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import av
import cv2
import numpy as np

from .jobs import total_memory


class VideoError(RuntimeError):
    pass


def _rotation_of(frame) -> int:
    try:
        return int(round(frame.rotation)) % 360
    except Exception:
        return 0


class VideoReader:
    """Random and sequential access to the frames of a video as BGR uint8 arrays."""

    def __init__(self, path, cache_bytes: int | None = None):
        cache_bytes = cache_bytes or int(min(384 << 20, max(96 << 20, total_memory() / 24)))
        self.path = str(path)
        if not Path(self.path).is_file():
            raise VideoError(f"Video not found: {self.path}")
        self._lock = threading.RLock()
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_bytes = cache_bytes
        self._used = 0
        try:
            self._container = av.open(self.path)
            self._stream = self._container.streams.video[0]
        except Exception as exc:
            raise VideoError(f"This file has no readable video stream: {exc}") from exc
        self._stream.codec_context.thread_type = "AUTO"
        self._build_index()
        self._iter = None
        self._next = -1
        first = self[0]
        self.height, self.width = first.shape[:2]

    # -- index -----------------------------------------------------------
    def _build_index(self):
        pts, keys = [], []
        for pkt in self._container.demux(self._stream):
            if pkt.pts is None or pkt.size == 0:
                continue
            if getattr(pkt, "is_discard", False):
                continue
            pts.append(pkt.pts)
            if pkt.is_keyframe:
                keys.append(pkt.pts)
        if not pts:
            raise VideoError("The video contains no frames.")
        self._pts = sorted(set(pts))
        self._index = {p: i for i, p in enumerate(self._pts)}
        self._keys = sorted(keys) or [self._pts[0]]
        tb = float(self._stream.time_base)
        n = len(self._pts)
        rate = self._stream.average_rate or self._stream.guessed_rate
        if n > 1:
            span = (self._pts[-1] - self._pts[0]) * tb
            measured = (n - 1) / span if span > 0 else 0.0
        else:
            measured = 0.0
        self.fps = float(rate) if rate else (measured or 25.0)
        # Trust the container unless it clearly contradicts the timestamps.
        if measured and abs(self.fps - measured) / measured > 0.02:
            self.fps = measured
        self.count = n
        self._t0 = self._pts[0]
        self._tb = tb

    def __len__(self):
        return self.count

    def time_of(self, index: int) -> float:
        return (self._pts[index] - self._t0) * self._tb

    # -- decoding ----------------------------------------------------------
    def _seek(self, index: int):
        target = self._pts[index]
        k = bisect_right(self._keys, target) - 1
        self._container.seek(self._keys[max(k, 0)], stream=self._stream, backward=True, any_frame=False)
        self._iter = self._container.decode(self._stream)
        self._next = -1

    def _to_bgr(self, frame) -> np.ndarray:
        img = frame.to_ndarray(format="bgr24")
        rot = _rotation_of(frame)
        if rot == 90:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif rot == 180:
            img = cv2.rotate(img, cv2.ROTATE_180)
        elif rot == 270:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        return img

    def _store(self, i, img):
        if i in self._cache:
            self._cache.move_to_end(i)
            return
        self._cache[i] = img
        self._used += img.nbytes
        while self._used > self._cache_bytes and len(self._cache) > 1:
            _, old = self._cache.popitem(last=False)
            self._used -= old.nbytes

    def __getitem__(self, index: int) -> np.ndarray:
        """Return frame ``index``.  The array is shared with the cache: copy before drawing on it."""
        index = int(index)
        if not 0 <= index < self.count:
            raise IndexError(index)
        with self._lock:
            if index in self._cache:
                self._cache.move_to_end(index)
                return self._cache[index]
            sequential = self._iter is not None and self._next >= 0 and 0 <= index - self._next <= 24
            for attempt in range(2):
                if not sequential or attempt:
                    self._seek(index)
                img = self._advance_to(index)
                if img is not None:
                    self._store(index, img)
                    return img
            # Damaged streams can lack a decodable frame: use the nearest one before it.
            for back in range(index - 1, max(-1, index - 60), -1):
                if back in self._cache:
                    return self._cache[back]
            raise VideoError(f"Frame {index} could not be decoded.")

    def ahead(self, frames, depth=3):
        """Yield ``(index, frame)`` for increasing ``frames`` while the next ones are decoded in the background."""
        frames = list(frames)
        depth = int(np.clip((96 << 20) // (self.width * self.height * 3), 1, depth))
        if len(frames) < 3:
            for f in frames:
                yield f, self[f]
            return
        q: queue.Queue = queue.Queue(depth)
        stop = threading.Event()

        def put(x):
            while not stop.is_set():
                try:
                    q.put(x, timeout=0.2)
                    return
                except queue.Full:
                    pass

        def work():
            try:
                for f in frames:
                    if stop.is_set():
                        return
                    put((f, self[f]))
            except Exception as exc:
                put(exc)

        t = threading.Thread(target=work, daemon=True, name="decode")
        t.start()
        try:
            for _ in frames:
                x = q.get()
                if isinstance(x, Exception):
                    raise x
                yield x
        finally:
            stop.set()
            t.join()

    def _advance_to(self, index):
        last = None
        try:
            for frame in self._iter:
                if frame.pts is None:
                    continue
                i = self._index.get(frame.pts)
                if i is None:
                    i = max(0, bisect_right(self._pts, frame.pts) - 1)
                self._next = i + 1
                if i == index:
                    return self._to_bgr(frame)
                if i > index:
                    return self._to_bgr(last if last is not None else frame)
                last = frame
        except (av.error.FFmpegError, StopIteration):
            pass
        self._iter = None
        if last is not None and index == self.count - 1:
            return self._to_bgr(last)
        return None

    def close(self):
        with self._lock:
            self._iter = None
            self._cache.clear()
            self._container.close()
