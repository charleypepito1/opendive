"""Lightweight per-launch daemon diagnostic log (with faulthandler) for live troubleshooting."""

from __future__ import annotations

import contextlib
import faulthandler
import sys
import threading
import time
from pathlib import Path
from typing import IO

_LOCK = threading.Lock()
_LOG_FH: IO[str] | None = None
_LOG_PATH: Path | None = None


def default_daemon_log_path() -> Path:
    """Return ``~/.config/opendive/daemon.log`` alongside ``config.toml``."""
    return Path.home() / ".config" / "opendive" / "daemon.log"


def init_daemon_log(path: Path | None = None) -> Path | None:
    """Open/truncate the per-launch daemon log and enable ``faulthandler``."""
    global _LOG_FH, _LOG_PATH
    target = path or default_daemon_log_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fh = target.open("w", encoding="utf-8", buffering=1)
    except OSError:
        return None
    with _LOCK:
        old = _LOG_FH
        _LOG_FH = fh
        _LOG_PATH = target
    if old is not None:
        with contextlib.suppress(Exception):
            old.close()
    with contextlib.suppress(Exception):
        faulthandler.enable(file=fh, all_threads=True)
    log_diag(f"daemon_start exe={sys.executable} platform={sys.platform}")
    return target


def log_diag(message: str) -> None:
    """Append a single timestamped line to the active daemon log (never raises)."""
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {message}\n"
    with _LOCK:
        fh = _LOG_FH
        if fh is None:
            return
        with contextlib.suppress(Exception):
            fh.write(line)
            fh.flush()


def close_daemon_log() -> None:
    """Flush and close the active daemon log cleanly."""
    global _LOG_FH
    with _LOCK:
        fh = _LOG_FH
        _LOG_FH = None
    if fh is not None:
        with contextlib.suppress(Exception):
            fh.flush()
            fh.close()


__all__ = ["close_daemon_log", "default_daemon_log_path", "init_daemon_log", "log_diag"]
