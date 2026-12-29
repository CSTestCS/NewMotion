"""Background work with progress and cancellation."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QThread, Signal

from ..core.jobs import Cancelled, Progress


class _Worker(QThread):
    progressed = Signal(float, str)
    succeeded = Signal(object)
    failed = Signal(str, str)
    cancelled = Signal()

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self):
        try:
            result = self._fn(Progress(self.progressed.emit, self.isInterruptionRequested))
        except Cancelled:
            self.cancelled.emit()
        except Exception as exc:  # reported to the user
            self.failed.emit(str(exc) or type(exc).__name__, traceback.format_exc())
        else:
            self.succeeded.emit(result)


class TaskRunner(QObject):
    """Runs one job at a time."""

    started = Signal(str)
    progressed = Signal(float, str)
    finished = Signal()
    failed = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker: _Worker | None = None

    @property
    def busy(self):
        return self._worker is not None

    def run(self, title, fn, done=None):
        if self.busy:
            return False
        w = _Worker(fn, self)
        self._worker = w
        outcome = {}
        w.progressed.connect(self.progressed)
        w.succeeded.connect(lambda r: outcome.update(ok=r))
        w.failed.connect(lambda m, t: outcome.update(error=(m, t)))

        def closed():
            # Runs after the thread has fully stopped, so results may start new jobs.
            self._worker = None
            w.deleteLater()
            self.finished.emit()
            if "error" in outcome:
                self.failed.emit(*outcome["error"])
            elif "ok" in outcome and done:
                done(outcome["ok"])

        w.finished.connect(closed)
        self.started.emit(title)
        w.start()
        return True

    def cancel(self):
        if self._worker:
            self._worker.requestInterruption()

    def shutdown(self):
        if self._worker:
            self._worker.requestInterruption()
            self._worker.wait(15000)
