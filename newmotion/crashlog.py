"""Nothing may fail silently: unexpected errors are written to a log and shown."""
from __future__ import annotations

import faulthandler
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path

_file = None
_showing = False


def path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(base) / "NewMotion" / "newmotion.log"


def install(target: Path | None = None, show=None):
    """Record errors in ``target``; ``show(text)`` is called for those in the interface."""
    global _file
    p = Path(target or path())
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.is_file() and p.stat().st_size > 1_000_000:
            os.replace(p, p.with_suffix(".old.log"))
        _file = open(p, "a", encoding="utf-8", buffering=1)
    except OSError:
        return
    from . import __version__

    print(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  NewMotion {__version__}  {platform.platform()}", file=_file)
    faulthandler.enable(_file)  # also records crashes inside native libraries

    def hook(kind, exc, tb):
        global _showing
        text = "".join(traceback.format_exception(kind, exc, tb))
        print(text, file=_file)
        if sys.stderr:
            sys.stderr.write(text)
        if show and not _showing and threading.current_thread() is threading.main_thread():
            _showing = True
            try:
                show(text)
            finally:
                _showing = False

    sys.excepthook = hook
    threading.excepthook = lambda a: hook(a.exc_type, a.exc_value, a.exc_traceback)
