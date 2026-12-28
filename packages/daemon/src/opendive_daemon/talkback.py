"""Opt-in local Talk-Back voice mode backed by Apache-2.0 Kokoro-82M ONNX + WebRTC AEC3.

Speaks concise answers (Screen Q&A, Circle-to-Ask, Screen Watch alerts, Reminders) and
terminal task summaries without any cloud TTS cost or GPL dependencies. Strictly honors
Blindfold privacy and cuts off immediately on barge-in, HOLD, or abort.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from opendive_audio.micro_acks import MicroAckPlayer
from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_protocol import events as ev
from opendive_protocol.events import DaemonState, ExecutionTier

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

_MAX_SPOKEN_CHARS = 260
_MARKDOWN_RE = re.compile(r"[`*_#>\[\]]+")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")

_TALKBACK_ON_RE = re.compile(
    r"^(?:please\s+)?(?:turn\s+on|enable|activate|start)\s+(?:talk[- ]?back|voice\s+repl(?:y|ies)|spoken\s+repl(?:y|ies)|talking\s+back)[.!?\s]*$"
    r"|^(?:talk[- ]?back\s+on|talk\s+back\s+to\s+me|speak\s+your\s+answers)[.!?\s]*$",
    re.IGNORECASE,
)
_TALKBACK_OFF_RE = re.compile(
    r"^(?:please\s+)?(?:turn\s+off|disable|mute|stop)\s+(?:talk[- ]?back|voice\s+repl(?:y|ies)|spoken\s+repl(?:y|ies)|talking(?:\s+back)?)[.!?\s]*$"
    r"|^(?:talk[- ]?back\s+off|be\s+quiet|silent\s+mode)[.!?\s]*$",
    re.IGNORECASE,
)
_SKIP_RESULT_PREFIXES: tuple[str, ...] = (
    "cancelled",
    "aborted",
    "held_by_user",
    "heard \"",
    "noop",
)


def sanitize_for_speech(text: str, *, max_chars: int = _MAX_SPOKEN_CHARS) -> str:
    """Clean markdown, URLs, and excess length so Kokoro speaks crisp natural sentences."""
    cleaned = _URL_RE.sub("a link", (text or "").strip())
    cleaned = _MARKDOWN_RE.sub("", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{cut}." if cut and cut[-1] not in ".!?" else cut


class TalkBackController:
    """Coordinates opt-in Kokoro spoken answers and results over ``MicroAckPlayer``."""

    def __init__(self, player: MicroAckPlayer, *, enabled: bool = False) -> None:
        self._player = player
        self._enabled = bool(enabled)
        self._blindfold_active = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self._player.stop()

    def set_blindfold(self, active: bool) -> None:
        self._blindfold_active = bool(active)
        if self._blindfold_active:
            self._player.stop()

    def stop(self) -> None:
        self._player.stop()

    def speak_if_enabled(self, text: str) -> bool:
        """Speak ``text`` asynchronously when Talk-Back is enabled and Blindfold is clear."""
        if not self._enabled or self._blindfold_active:
            return False
        spoken = sanitize_for_speech(text)
        if not spoken:
            return False
        self._player.speak_text_async(spoken, blindfold_active=self._blindfold_active)
        return True

    def handle_event(self, event: Any) -> bool:
        """Inspect a daemon ServerEvent and speak answers/results when Talk-Back is active."""
        et = getattr(event, "type", "")
        if et == "runtime_settings":
            tb = getattr(event, "talkback_enabled", None)
            if isinstance(tb, bool):
                self.set_enabled(tb)
            return False
        if et == "blindfold_status":
            self.set_blindfold(bool(getattr(event, "active", False)))
            return False
        if et == "hold_state" and getattr(event, "held", False):
            self.stop()
            return False
        if et == "qa_answer":
            # Avoid double-speaking when handle_micro_ack_event already speaks explicit speaking_tts=True.
            if getattr(event, "speaking_tts", False):
                return False
            return self.speak_if_enabled(str(getattr(event, "answer", "") or ""))
        if et == "action_result":
            status = str(getattr(event, "status", "") or "")
            if status not in {"ok", "error"}:
                return False
            msg = str(getattr(event, "message", "") or "").strip()
            low = msg.lower()
            if not msg or any(low.startswith(p) for p in _SKIP_RESULT_PREFIXES):
                return False
            return self.speak_if_enabled(msg)
        return False


def parse_talkback_toggle(text: str) -> bool | None:
    """Return True/False if ``text`` explicitly toggles Talk-Back voice mode, else None."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    if _TALKBACK_ON_RE.match(cleaned):
        return True
    if _TALKBACK_OFF_RE.match(cleaned):
        return False
    return None


def try_handle_talkback_command(
    daemon: HeadlessDaemon, text: str, *, stt_ms: float = 0.0
) -> DispatchOutcome | None:
    """Handle instant offline voice/typed commands to toggle Talk-Back mode."""
    target = parse_talkback_toggle(text)
    if target is None:
        return None
    daemon.config = daemon.config.model_copy(
        update={"audio": daemon.config.audio.model_copy(update={"talkback_enabled": target})}
    )
    if daemon.fsm.state == DaemonState.ARMED:
        daemon._emit(daemon.fsm.complete("talkback_toggled"))
    msg = "Talk-Back voice enabled" if target else "Talk-Back voice muted"
    cb = getattr(daemon, "_on_runtime_settings_changed", None)
    if callable(cb):
        cb()
    daemon._emit(
        ev.ActionResultEvent(
            action_id=f"tb-{uuid4().hex[:8]}",
            status="ok",
            message=msg,
            tier=ExecutionTier.TIER0,
            latency_ms=max(0.0, stt_ms),
            model_calls=0,
        )
    )
    daemon.latency_logger.log(
        stage="talkback_toggle",
        utterance=text,
        tier=ExecutionTier.TIER0.value,
        total_ms=max(0.0, stt_ms),
        stt_ms=stt_ms,
    )
    return DispatchOutcome(
        status="executed",
        state=daemon.fsm.state,
        tier=ExecutionTier.TIER0.value,
        message=msg,
        total_ms=max(0.0, stt_ms),
    )


__all__ = [
    "TalkBackController",
    "parse_talkback_toggle",
    "sanitize_for_speech",
    "try_handle_talkback_command",
]
