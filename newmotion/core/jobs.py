"""Progress reporting and cancellation shared by every long-running stage."""
from __future__ import annotations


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
