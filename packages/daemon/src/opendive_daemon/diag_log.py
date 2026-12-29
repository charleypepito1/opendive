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
_EVENTS = frozenset({"daemon_start", "daemon_shutdown", "audio", "audio_started", "audio_start_failed", "audio_pump_error", "browser_bridge_auth_failed", "browser_bridge_connected", "browser_bridge_disconnected", "browser_bridge_rejected", "browser_bridge_started", "command_form", "command_form_fallthrough", "command_form_reject_ungrounded_dom", "command_form_skip_blind_ask", "command_form_skip_foreign_app", "direct_hit", "direct_hit_stencil_veto", "discourse_dismiss_question", "discourse_pick", "dispatch_done", "dispatch_error", "event_in", "event_out", "hud_focus_changed", "local_track_burst", "local_track_init", "local_track_miss", "stt_whisper_server", "visual_open_url", "visual_step", "win_native_rpc_invalid_env", "workflow_compiled", "workflow_replayed"})
_NUMERIC = frozenset({"ms", "obs_ms", "inf_ms", "ttfa_ms", "wait_ms", "stt_ms", "exec_ms", "router_ms", "total_ms", "observation_ms", "inference_ms", "dispatch_ms", "cold_open_ms", "latency_ms", "elapsed_ms", "duration_ms", "step", "steps", "idx", "kb", "score", "margin", "drift", "count", "hits"})
_BOOLEAN = frozenset({"ok", "focused", "mic_open", "gpu", "cuda_dll", "direct_hit"})
_CODES = {
    "platform": "darwin win32 linux",
    "provider": "gemini gemini_paid gemini-helium openai anthropic openrouter codex chatgpt ollama lmstudio llama.cpp llama_cpp local system1 mock",
    "tier": "tier0 tier1 tier1.5 tier2 tier3a tier3b qa dictation system1 0 1 1.5 2 3 3a 3b",
    "status": "ok success failed error executed rejected escalated aborted dictated noop awaiting_confirm needs_confirmation blocked cancelled held dry_run ask_user max_steps_exhausted ready paused_game paused_battery blindfold_purged disabled",
    "phase": "listening transcribing thinking seeing acting verifying routing live idle error ready",
    "state": "idle armed routing awaiting_confirm executing held dictating",
    "method": "uia_invoke uia_click ocr_click dom_click ax_click",
    "act": "click double_click right_click type press scroll slow_scroll hover move drag navigate open_url open_app focus_app focus_tab window_manage zoom remember done ask_user wait",
    "mode": "standby always_on push_to_talk hotkey background drive dry_run guide",
    "obs_mode": "text text_only roi full",
}
_WS_EVENT_TYPES = frozenset({"state_changed", "audio_level", "transcript_update", "tier0_flash", "overlay_highlight", "overlay_clear", "confirm_request", "qa_answer", "blindfold_status", "action_result", "mode_changed", "status_update", "hold_state", "plan_card", "surface_card", "runtime_settings", "macro_suggestion", "undo_result", "skill_proposal", "visual_memory_status", "typed_command", "confirm_decision", "abort_request", "hud_focus_changed", "set_mode", "voice_trigger", "resume_hold", "revise_plan", "update_runtime_settings", "macro_decision", "skill_decision", "browser_state_trigger"})
_EVENT_DICT_KEYS = frozenset({"phase", "state", "status", "tier", "reason", "latency_ms"})
_VALUES = {key: frozenset(codes.split()) for key, codes in _CODES.items()}
_NUMBER = re.compile(r"[0-9]{1,9}(?:\.[0-9]{1,6})?")
_FIELD = re.compile(r"(?<!\S)([a-z_]{1,24})=([a-zA-Z0-9_.-]{1,32})(?=\s|$)")
_QUOTED = re.compile(r"""'(?:[^'\\]|\\.)*(?:'|$)|"(?:[^"\\]|\\.)*(?:"|$)""")
_SNAKE_CODE = re.compile(r"[a-z][a-z0-9_]{1,31}")
_DICT_TOK = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|<[A-Za-z_][A-Za-z0-9_.]*:\s*['"]([^'"]{1,32})['"]>|[{}\[\]():,]|[^\s,{}\[\]():'"]+|['"]""")


def _iter_event_dict_fields(payload: str) -> list[tuple[str, str]]:
    out, depth, expect, key = [], 0, "open", ""
    for m in _DICT_TOK.finditer(payload):
        tok = m.group(0)
        if tok in {"'", '"'}:
            break
        if tok in "{[(":
            depth, expect = depth + 1, ("key" if depth == 0 and expect == "open" else expect)
        elif tok in "}])":
            if (depth := depth - 1) <= 0:
                break
            expect = "comma" if depth == 1 and expect == "val" else expect
        elif depth == 1:
            if expect == "key" and tok[0] in "'\"":
                key, expect = tok[1:-1], "colon"
            elif expect == "colon" and tok == ":":
                expect = "val"
            elif expect == "val":
                val = m.group(1) if m.group(1) is not None else (tok[1:-1] if tok[0] in "'\"" else tok)
                if key in _EVENT_DICT_KEYS:
                    out.append((key, val))
                expect = "comma"
            elif expect == "comma" and tok == ",":
                expect = "key"
    return out


def _is_safe_field(key: str, value: str, *, allow_reason: bool = False) -> bool:
    low = value.lower()
    return (
        (key in _NUMERIC and bool(_NUMBER.fullmatch(value))) or (key in _BOOLEAN and low in {"true", "false", "0", "1"})
        or (key in _VALUES and low in _VALUES[key])
        or (allow_reason and key == "reason" and bool(_SNAKE_CODE.fullmatch(value)) and not value.startswith(("sk_", "pk_", "ghp_", "gho_", "xox")))
    )


def redact_diag_line(line: str) -> str:
    """Rebuild a bounded diagnostic from safe metadata, dropping all raw content."""
    line = line[:8192].partition("\n")[0].partition("\r")[0].strip()
    event, _, rest = line.partition(" ")
    event_name = event.removesuffix(":")
    parts = [event] if event_name in _EVENTS else []
    seen: set[str] = set()
    scan_text, dict_payload, is_ws = line, "", event_name in {"event_in", "event_out"}
    if is_ws and rest:
        tail = rest.lstrip()
        sub, _, after_sub = tail.partition(" ")
        if sub in _WS_EVENT_TYPES:
            parts.append(sub)
            tail = after_sub.lstrip()
        brace = tail.find("{")
        scan_text, dict_payload = (tail[:brace], tail[brace:]) if brace != -1 else (tail, "")
    pairs = (*_FIELD.findall(_QUOTED.sub(" ", scan_text)), *(_iter_event_dict_fields(dict_payload) if dict_payload else ()))
    for key, value in pairs:
        if key not in seen and _is_safe_field(key, value, allow_reason=is_ws):
            parts.append(f"{key}={value}")
            seen.add(key)
    return " ".join(parts)[:512] or "[redacted]"


def default_daemon_log_path() -> Path:
    """Return isolated daemon log path respecting ``OPENDIVE_CACHE_DIR`` / ``XDG_CONFIG_HOME``."""
    import os

    if cache := os.environ.get("OPENDIVE_CACHE_DIR", "").strip():
        return Path(cache).expanduser() / "daemon.log"
    if xdg := os.environ.get("XDG_CONFIG_HOME", "").strip():
        return Path(xdg).expanduser() / "opendive" / "daemon.log"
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
        old, _LOG_FH, _LOG_PATH = _LOG_FH, fh, target
    if old is not None:
        with contextlib.suppress(Exception):
            old.close()
    if not faulthandler.is_enabled():  # Native tracebacks stay on stderr, never daemon.log.
        with contextlib.suppress(Exception):
            faulthandler.enable(all_threads=True)
    log_diag(f"daemon_start platform={sys.platform}")
    return target


def log_diag(message: str) -> None:
    """Append a single timestamped line to the active daemon log (never raises)."""
    ts = time.strftime("%H:%M:%S")
    with _LOCK:
        if (fh := _LOG_FH) is None:
            return
        with contextlib.suppress(Exception):
            fh.write(f"[{ts}] {redact_diag_line(message)}\n")
            fh.flush()


def close_daemon_log() -> None:
    """Flush and close the active daemon log cleanly."""
    global _LOG_FH
    with _LOCK:
        fh, _LOG_FH = _LOG_FH, None
    if fh is not None:
        with contextlib.suppress(Exception):
            fh.flush()
            fh.close()


__all__ = ["close_daemon_log", "default_daemon_log_path", "init_daemon_log", "log_diag", "redact_diag_line"]
