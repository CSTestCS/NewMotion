"""Progress reporting and cancellation shared by every long-running stage."""
from __future__ import annotations

import os
import sys


def total_memory() -> int:
    """Physical memory of this computer in bytes (NEWMOTION_MEMORY_GB pretends another size, for tests)."""
    if os.environ.get("NEWMOTION_MEMORY_GB"):
        return int(float(os.environ["NEWMOTION_MEMORY_GB"]) * (1 << 30))
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "avail", "page", "page_avail", "virt", "virt_avail", "ext")]

            s = Status(length=ctypes.sizeof(Status))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
                return int(s.total)
        else:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        pass
    return 8 << 30


class Cancelled(Exception):
    pass


class Progress:
    """Passed to pipeline stages.  ``emit(fraction, message)`` is called by ``__call__``."""

    def __init__(self, emit=None, is_cancelled=None, lo=0.0, hi=1.0):
        self._emit = emit or (lambda f, m: None)
        self._cancelled = is_cancelled or (lambda: False)
        self._lo, self._hi = lo, hi
        self._msg = ""

    def __call__(self, fraction: float, message: str | None = None):
        if self._cancelled():
            raise Cancelled()
        if message is not None:
            self._msg = message
        f = min(max(fraction, 0.0), 1.0)
        self._emit(self._lo + (self._hi - self._lo) * f, self._msg)

    def sub(self, lo: float, hi: float) -> "Progress":
        span = self._hi - self._lo
        return Progress(self._emit, self._cancelled, self._lo + span * lo, self._lo + span * hi)
