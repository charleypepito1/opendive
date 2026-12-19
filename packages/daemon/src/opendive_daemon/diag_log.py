"""Lightweight per-launch daemon diagnostic log (with faulthandler) for live troubleshooting."""

from __future__ import annotations

import contextlib
import faulthandler
import re
import sys
import threading
import time
from pathlib import Path
from typing import IO

_LOCK = threading.Lock()
_LOG_FH: IO[str] | None = None
_LOG_PATH: Path | None = None

# Only these event names and typed fields may cross the disk boundary. Message
# bodies, event payloads, paths and exception strings are untrusted free text.
_EVENTS = frozenset({
    "daemon_start", "daemon_shutdown", "audio", "audio_started", "audio_start_failed",
    "audio_pump_error", "browser_bridge_auth_failed", "browser_bridge_connected",
    "browser_bridge_disconnected", "browser_bridge_rejected", "browser_bridge_started",
    "command_form", "command_form_fallthrough", "command_form_reject_ungrounded_dom",
    "command_form_skip_blind_ask", "command_form_skip_foreign_app", "direct_hit",
    "direct_hit_stencil_veto", "discourse_dismiss_question", "discourse_pick", "dispatch_done",
    "dispatch_error", "event_in", "event_out", "hud_focus_changed", "stt_whisper_server",
    "visual_open_url", "visual_step", "win_native_rpc_invalid_env",
})
_NUMERIC = frozenset({
    "ms", "obs_ms", "inf_ms", "stt_ms", "exec_ms", "router_ms", "total_ms", "observation_ms",
    "inference_ms", "dispatch_ms", "cold_open_ms", "latency_ms", "elapsed_ms", "duration_ms",
    "step", "idx", "kb", "score", "drift", "count",
})
_BOOLEAN = frozenset({"ok", "focused", "mic_open", "gpu", "cuda_dll", "direct_hit"})
_CODES = {
    "platform": "darwin win32 linux",
    "provider": "gemini gemini_paid gemini-helium openai anthropic openrouter codex chatgpt ollama lmstudio llama.cpp llama_cpp local system1 mock",
    "tier": "tier0 tier1 tier1.5 tier2 tier3a tier3b qa dictation system1 0 1 1.5 2 3 3a 3b",
    "status": "ok success failed error executed rejected escalated aborted dictated noop awaiting_confirm needs_confirmation blocked cancelled held dry_run ask_user max_steps_exhausted",
    "method": "uia_invoke uia_click ocr_click dom_click ax_click",
    "act": "click double_click right_click type press scroll hover drag navigate done ask_user wait",
    "mode": "standby always_on push_to_talk hotkey background drive dry_run guide",
}
_VALUES = {key: frozenset(codes.split()) for key, codes in _CODES.items()}
_NUMBER = re.compile(r"[0-9]{1,9}(?:\.[0-9]{1,6})?")
_FIELD = re.compile(r"(?<!\S)([a-z_]{1,24})=([a-zA-Z0-9_.-]{1,32})(?=\s|$)")
_QUOTED = re.compile(r"""'(?:[^'\\]|\\.)*(?:'|$)|"(?:[^"\\]|\\.)*(?:"|$)""")


def redact_diag_line(line: str) -> str:
    """Rebuild a bounded diagnostic from safe metadata, dropping all raw content."""
    line = line[:8192].partition("\n")[0].partition("\r")[0].strip()
    event = line.partition(" ")[0]
    parts = [event] if event.removesuffix(":") in _EVENTS else []
    seen: set[str] = set()
    for key, value in _FIELD.findall(_QUOTED.sub(" ", line)):
        if key in seen:
            continue
        if (
            (key in _NUMERIC and _NUMBER.fullmatch(value))
            or (key in _BOOLEAN and value.lower() in {"true", "false", "0", "1"})
            or (key in _VALUES and value.lower() in _VALUES[key])
        ):
            parts.append(f"{key}={value}")
            seen.add(key)
    return " ".join(parts)[:512] or "[redacted]"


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
    # Native tracebacks bypass redaction. Leave them on stderr, never daemon.log.
    if not faulthandler.is_enabled():
        with contextlib.suppress(Exception):
            faulthandler.enable(all_threads=True)
    log_diag(f"daemon_start platform={sys.platform}")
    return target


def log_diag(message: str) -> None:
    """Append a single timestamped line to the active daemon log (never raises)."""
    ts = time.strftime("%H:%M:%S")
    with _LOCK:
        fh = _LOG_FH
        if fh is None:
            return
        with contextlib.suppress(Exception):
            fh.write(f"[{ts}] {redact_diag_line(message)}\n")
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


__all__ = ["close_daemon_log", "default_daemon_log_path", "init_daemon_log", "log_diag", "redact_diag_line"]
