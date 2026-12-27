"""Calm, concise human status & error formatting for OpenDive HUD presence."""

from __future__ import annotations

import re
from typing import Any

from opendive_audio.feedback import LazyKokoroTts
from opendive_audio.micro_acks import MicroAckPlayer
from opendive_protocol.config import OpenDiveConfig

_APP_DISPLAY_MAP: dict[str, str] = {
    "geforcenow": "GeForce NOW",
    "obs64": "OBS",
    "obs32": "OBS",
    "obs": "OBS",
    "brave": "Brave",
    "chrome": "Chrome",
    "msedge": "Edge",
    "firefox": "Firefox",
    "safari": "Safari",
    "code": "VS Code",
    "cursor": "Cursor",
    "powershell": "PowerShell",
    "pwsh": "PowerShell",
    "windowsterminal": "Terminal",
    "iterm2": "iTerm",
    "explorer": "Explorer",
    "finder": "Finder",
    "discord": "Discord",
    "slack": "Slack",
    "spotify": "Spotify",
    "notion": "Notion",
    "steam": "Steam",
    "mspaint": "Paint",
    "paint": "Paint",
    "notepad": "Notepad",
    "calc": "Calculator",
    "calculatorapp": "Calculator",
    "snippingtool": "Snipping Tool",
    "taskmgr": "Task Manager",
}

_WORKING_PREFIXES: tuple[str, ...] = ("On it", "Got it", "Checking")
_EXT_RE = re.compile(r"\.(?:exe|app|bin)$", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_POLITE_LEAD_RE = re.compile(
    r"^(?:hey\s+opendive|opendive|please|can\s+you|could\s+you|would\s+you|just|go\s+ahead\s+and)\s+",
    re.IGNORECASE,
)
_OPEN_APP_GOAL_RE = re.compile(
    r"^(?:open|launch|start|ouvre|lance)\s+(?:up\s+)?([a-z0-9][a-z0-9 .+\-]{1,28}?)"
    r"(?:\s+(?:and|then|to|for|please)\b|[?.!]|$)",
    re.IGNORECASE,
)
_SWITCH_APP_GOAL_RE = re.compile(
    r"^(?:switch\s+to|focus|bring\s+up|go\s+to)\s+(?:the\s+)?([a-z0-9][a-z0-9 .+\-]{1,28}?)"
    r"(?:\s+(?:and|then|to|for|please|window|app)\b|[?.!]|$)",
    re.IGNORECASE,
)
_IN_APP_GOAL_RE = re.compile(
    r"\b(?:in|on)\s+([a-z0-9][a-z0-9 .+\-]{1,24}?)(?:\s+(?:please|now)\b|[?.!]|$)",
    re.IGNORECASE,
)
_NON_APP_OPEN_PREFIXES: tuple[str, ...] = (
    "the ", "a ", "an ", "this ", "that ", "my ", "it", "video", "link", "tab", "page",
    "window", "menu", "folder", "file", "history", "watch later", "home", "comments",
)
_KNOWN_TARGET_APPS: frozenset[str] = frozenset(_APP_DISPLAY_MAP.keys()) | frozenset(
    v.lower().replace(" ", "") for v in _APP_DISPLAY_MAP.values()
)


def _clean_utterance_for_hud(utterance: str) -> str:
    text = (utterance or "").strip()
    if text.startswith("[RETRY:"):
        _, _, rest = text.partition("\nGoal:")
        text = rest.strip() or text
    prev = ""
    while text != prev:
        prev = text
        text = _POLITE_LEAD_RE.sub("", text).strip()
    return text


def _format_target_app_label(raw_target: str) -> str:
    cleaned = _SPACE_RE.sub(" ", raw_target.strip(" .?!"))
    key = re.sub(r"[\s_-]+", "", cleaned.lower())
    if key in _APP_DISPLAY_MAP:
        return _APP_DISPLAY_MAP[key]
    return cleaned.title() if cleaned.islower() else cleaned[:28]


def extract_hud_intent_label(utterance: str | None) -> tuple[str, str] | None:
    """Detect app-opening / app-switching goals so the HUD says 'Opening Paint' instead of 'Looking at PowerShell'."""
    text = _clean_utterance_for_hud(utterance or "")
    if not text:
        return None
    if m := _OPEN_APP_GOAL_RE.match(text):
        raw = m.group(1).strip()
        low = raw.lower()
        if not any(low == p.strip() or low.startswith(p) for p in _NON_APP_OPEN_PREFIXES):
            return ("Opening", _format_target_app_label(raw))
    if m := _SWITCH_APP_GOAL_RE.match(text):
        raw = m.group(1).strip()
        low = raw.lower()
        if not any(low == p.strip() or low.startswith(p) for p in _NON_APP_OPEN_PREFIXES):
            return ("Switching to", _format_target_app_label(raw))
    if m := _IN_APP_GOAL_RE.search(text):
        raw = m.group(1).strip()
        key = re.sub(r"[\s_-]+", "", raw.lower())
        if key in _KNOWN_TARGET_APPS:
            return ("target", _format_target_app_label(raw))
    return None


def friendly_app_name(raw_app: str | None) -> str:
    """Turn raw process names like ``GeForceNOW.exe`` or ``obs64.exe`` into clean labels."""
    cleaned = _EXT_RE.sub("", (raw_app or "").strip())
    if not cleaned:
        return "screen"
    key = re.sub(r"[\s_-]+", "", cleaned.lower())
    if key.startswith("opendive"):
        return "screen"
    if key in _APP_DISPLAY_MAP:
        return _APP_DISPLAY_MAP[key]
    return _SPACE_RE.sub(" ", cleaned)[:32]


def format_thinking_status(
    active_app: str | None, *, turn_index: int = 0, utterance: str | None = None,
) -> str:
    """Format a calm, intent-aware thinking line like ``Opening Paint`` or ``On it · GeForce NOW``."""
    intent = extract_hud_intent_label(utterance)
    if intent is not None:
        verb, target = intent
        if verb in {"Opening", "Switching to"}:
            return f"{verb} {target}"
        prefix = _WORKING_PREFIXES[turn_index % len(_WORKING_PREFIXES)]
        return f"{prefix} · {target}"
    app = friendly_app_name(active_app)
    prefix = _WORKING_PREFIXES[turn_index % len(_WORKING_PREFIXES)]
    return f"{prefix} · {app}"


def format_seeing_status(
    active_app: str | None, *, utterance: str | None = None, step_index: int = 1,
) -> str:
    """Format a live, intent-aware seeing line so opening Paint never claims 'Looking at PowerShell'."""
    if step_index <= 1 and (intent := extract_hud_intent_label(utterance)) is not None:
        verb, target = intent
        if verb in {"Opening", "Switching to"}:
            return f"{verb} {target}"
    app = friendly_app_name(active_app)
    return "Looking at screen" if app == "screen" else f"Looking at {app}"


def format_friendly_error(raw_message: str) -> str:
    """Rewrite noisy planner/HTTP traces into crisp human feedback while keeping key causes."""
    msg = (raw_message or "").strip()
    if not msg:
        return "Couldn't complete that"
    lower = msg.lower()
    if "api key not valid" in lower or "invalid_argument" in lower or "http 401" in lower or "http 403" in lower:
        return "Vision API key rejected - open Setup -> AI Brain to update it"
    if "rate limit" in lower or "http 429" in lower or "quota" in lower:
        return "AI provider hit rate limit - try again in a moment"
    if "capture_permission_denied" in lower or "screen recording" in lower:
        return "Screen capture permission needed - check Setup & Doctor"
    if "did not contain json" in lower:
        return "Vision model returned an unclear reply - try rephrasing"
    if "timed out" in lower or "timeout" in lower:
        return "Vision model timed out - try again"
    if msg.startswith("Visual planner failed:"):
        tail = msg.split(":", 1)[1].strip()
        return f"Couldn't finish on screen: {tail[:90]}"
    return msg


def create_runtime_micro_acks(
    config: OpenDiveConfig,
    *,
    dry_run: bool,
    no_audio: bool,
    audio_runner_ref: list[Any] | None = None,
) -> MicroAckPlayer:
    """Create & lazily warm a ``MicroAckPlayer`` (routing 16 kHz PCM into AEC3 when mic is open)."""
    tts = None if (dry_run or no_audio) else LazyKokoroTts(config.audio)
    duplex_play = None
    duplex_stop = None
    if audio_runner_ref is not None and tts is not None:
        def _duplex_play(pcm_16k: Any) -> bool:
            ar = audio_runner_ref[0] if audio_runner_ref else None
            stream = getattr(ar, "stream", None) if ar is not None else None
            if stream is not None and getattr(stream, "is_running", False):
                return int(stream.enqueue_playback(pcm_16k)) > 0
            return False

        def _duplex_stop() -> None:
            ar = audio_runner_ref[0] if audio_runner_ref else None
            stream = getattr(ar, "stream", None) if ar is not None else None
            if stream is not None and hasattr(stream, "clear_playback"):
                stream.clear_playback()

        duplex_play, duplex_stop = _duplex_play, _duplex_stop

    player = MicroAckPlayer(
        tts=tts,
        mode=config.overlay.prefs.voice_acks,
        duplex_playback_fn=duplex_play,
        duplex_stop_fn=duplex_stop,
    )
    if tts is not None and config.overlay.prefs.voice_acks == "brief":
        player.warm_cache_async(unload_after=True)
    return player


def handle_micro_ack_event(player: MicroAckPlayer, event: Any) -> None:
    """Trigger or halt pre-cached micro-acks from daemon WS events (0 ms overhead)."""
    et = getattr(event, "type", "")
    if et == "runtime_settings":
        prefs = getattr(event, "overlay_prefs", None)
        if prefs is not None and getattr(prefs, "voice_acks", None) in {"brief", "text_only", "off"}:
            player.set_mode(prefs.voice_acks)
    elif et == "blindfold_status":
        player.set_blindfold(bool(getattr(event, "active", False)))
    elif et == "status_update" and getattr(event, "phase", "") == "thinking":
        player.play("working")
    elif et == "confirm_request" and getattr(event, "risk", "") == "red":
        player.play("confirm")
    elif et == "qa_answer" and getattr(event, "speaking_tts", False):
        ans = str(getattr(event, "answer", "") or "").strip()
        if ans:
            player.speak_text_async(ans)
    elif et == "hold_state" and getattr(event, "held", False):
        player.stop()


__all__ = [
    "create_runtime_micro_acks",
    "extract_hud_intent_label",
    "format_friendly_error",
    "format_seeing_status",
    "format_thinking_status",
    "friendly_app_name",
    "handle_micro_ack_event",
]
