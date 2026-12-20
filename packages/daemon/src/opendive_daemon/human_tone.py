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
}

_WORKING_PREFIXES: tuple[str, ...] = ("On it", "Got it", "Checking")
_EXT_RE = re.compile(r"\.(?:exe|app|bin)$", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


def friendly_app_name(raw_app: str | None) -> str:
    """Turn raw process names like ``GeForceNOW.exe`` or ``obs64.exe`` into clean labels."""
    cleaned = _EXT_RE.sub("", (raw_app or "").strip())
    if not cleaned:
        return "screen"
    key = re.sub(r"[\s_-]+", "", cleaned.lower())
    if key in _APP_DISPLAY_MAP:
        return _APP_DISPLAY_MAP[key]
    return _SPACE_RE.sub(" ", cleaned)[:32]


def format_thinking_status(active_app: str | None, *, turn_index: int = 0) -> str:
    """Format a calm, alive thinking line like ``On it · GeForce NOW``."""
    app = friendly_app_name(active_app)
    prefix = _WORKING_PREFIXES[turn_index % len(_WORKING_PREFIXES)]
    return f"{prefix} · {app}"


def format_seeing_status(active_app: str | None) -> str:
    """Format a concise screen-inspection status like ``Looking at GeForce NOW``."""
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


def create_runtime_micro_acks(config: OpenDiveConfig, *, dry_run: bool, no_audio: bool) -> MicroAckPlayer:
    """Create & lazily warm a ``MicroAckPlayer`` (no-op in dry-run/no-audio mode)."""
    tts = None if (dry_run or no_audio) else LazyKokoroTts(config.audio)
    player = MicroAckPlayer(tts=tts, mode=config.overlay.prefs.voice_acks)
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
    elif et == "status_update" and getattr(event, "phase", "") == "thinking":
        player.play("working")
    elif et == "confirm_request" and getattr(event, "risk", "") == "red":
        player.play("confirm")
    elif et in {"blindfold_status", "hold_state"} and (getattr(event, "active", False) or getattr(event, "held", False)):
        player.stop()


__all__ = [
    "create_runtime_micro_acks",
    "format_friendly_error",
    "format_seeing_status",
    "format_thinking_status",
    "friendly_app_name",
    "handle_micro_ack_event",
]
