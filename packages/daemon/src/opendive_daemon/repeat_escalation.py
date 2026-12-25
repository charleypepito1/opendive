"""Smart repeat-command escalation and intent-verb inference for LearningRuntime."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

_DEFAULT_REPEAT_WINDOW_S: float = 25.0

_POLITE_STRIP_RE = re.compile(
    r"^(?:hey\s+opendive|opendive|please|can\s+you|could\s+you|would\s+you|will\s+you|"
    r"try\s+to|try\s+again\s+to|go\s+ahead\s+and|just)\s+",
    flags=re.IGNORECASE,
)
_TRAILING_REPEAT_RE = re.compile(
    r"(?:\s+(?:again|please|now|for\s+me|one\s+more\s+time|try\s+again))+$",
    flags=re.IGNORECASE,
)
_PUNCT_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")

_REPEATABLE_RE = re.compile(
    r"\b(?:scroll(?:ing)?|page\s+(?:up|down)|volume\s+(?:up|down)|louder|quieter|"
    r"next\s+tab|prev(?:ious)?\s+tab|new\s+tab|close\s+tab|zoom\s+(?:in|out)|"
    r"undo|redo|go\s+back|go\s+forward|keep\s+going|dictate)\b"
    r"|^(?:again|do\s+that\s+again|repeat|one\s+more\s+time|some\s+more|a\s+(?:little|bit)\s+more|more)$",
    flags=re.IGNORECASE,
)

_INTENT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:full\s*screen|exit\s+full\s*screen|theater\s+mode)\b", re.I), "fullscreen"),
    (re.compile(r"\b(?:scroll|page\s+(?:up|down)|descends|monte|remonte)\b", re.I), "scroll"),
    (re.compile(r"\b(?:volume|louder|quieter|sound)\b", re.I), "volume"),
    (re.compile(r"\b(?:minimize|maximize|snap|tile|close\s+window|move\s+window)\b", re.I), "window"),
    (re.compile(r"\b(?:tab|reload|refresh|go\s+back|go\s+forward)\b", re.I), "tab"),
    (re.compile(r"\b(?:open|launch|start|ouvre|lance)\b", re.I), "open_app"),
    (re.compile(r"\b(?:focus|switch\s+to|bring\s+up|go\s+to)\b", re.I), "focus"),
    (re.compile(r"\b(?:type|write|enter|search|dictate)\b", re.I), "type"),
    (re.compile(r"\b(?:click|tap|hit|select)\b", re.I), "click"),
    (re.compile(r"\b(?:play|pause|resume|mute|unmute|skip|rewind|forward)\b", re.I), "media"),
    (re.compile(r"\b(?:press|hotkey|shortcut|escape|ctrl|alt|cmd)\b", re.I), "hotkey"),
)


def infer_intent_verb(utterance: str) -> str:
    """Classify an utterance into a stable LearningRuntime bandit intent bucket."""
    cleaned = utterance.strip()
    for pat, verb in _INTENT_RULES:
        if pat.search(cleaned):
            return verb
    return "click"


def normalize_repeat_key(utterance: str) -> str:
    """Normalize polite phrasing and trailing 'again' so repeated intents match reliably."""
    text = _WS_RE.sub(" ", _PUNCT_RE.sub(" ", utterance.strip().lower())).strip()
    prev = ""
    while text != prev:
        prev = text
        text = _POLITE_STRIP_RE.sub("", text).strip()
        text = _TRAILING_REPEAT_RE.sub("", text).strip()
    return text.replace("full screen", "fullscreen")


def is_naturally_repeatable(utterance: str) -> bool:
    """Return True for commands users intentionally repeat (scroll, volume, next tab, undo)."""
    return bool(_REPEATABLE_RE.search(utterance.strip()))


@dataclass(frozen=True, slots=True)
class RepeatEscalationSignal:
    """Emitted when a user repeats a non-repeatable command because the first try silently failed."""

    previous_utterance: str
    previous_message: str
    previous_tier: str
    previous_turn: Any
    retry_prompt_note: str


@dataclass(slots=True)
class _LastAttempt:
    norm_key: str
    utterance: str
    app_id: str
    tier: str
    message: str
    timestamp_s: float
    prepared_turn: Any


class RepeatEscalationTracker:
    """Detect back-to-back repeated non-repeatable commands and escalate to verified Vision."""

    def __init__(self, window_s: float = _DEFAULT_REPEAT_WINDOW_S) -> None:
        self.window_s = max(2.0, float(window_s))
        self._last: _LastAttempt | None = None

    def clear(self) -> None:
        self._last = None

    def record(
        self,
        utterance: str,
        *,
        app_id: str,
        tier: str,
        message: str,
        prepared_turn: Any = None,
        now_s: float | None = None,
    ) -> None:
        norm = normalize_repeat_key(utterance)
        if not norm or is_naturally_repeatable(utterance):
            self._last = None
            return
        self._last = _LastAttempt(
            norm_key=norm,
            utterance=utterance.strip(),
            app_id=(app_id or "").strip().lower(),
            tier=(tier or "tier1.5").strip(),
            message=(message or "previous attempt").strip()[:120],
            timestamp_s=time.monotonic() if now_s is None else float(now_s),
            prepared_turn=prepared_turn,
        )

    def check_repeat(
        self,
        utterance: str,
        *,
        app_id: str,
        now_s: float | None = None,
    ) -> RepeatEscalationSignal | None:
        last = self._last
        if last is None:
            return None
        now = time.monotonic() if now_s is None else float(now_s)
        if (now - last.timestamp_s) > self.window_s:
            self._last = None
            return None
        if is_naturally_repeatable(utterance):
            return None
        cur_app = (app_id or "").strip().lower()
        if last.app_id and cur_app and last.app_id != cur_app:
            return None
        norm = normalize_repeat_key(utterance)
        if not norm:
            return None
        if norm != last.norm_key:
            toks_a, toks_b = set(last.norm_key.split()), set(norm.split())
            if not toks_a or not toks_b:
                return None
            overlap = len(toks_a & toks_b) / float(max(len(toks_a), len(toks_b)))
            if overlap < 0.75:
                return None
        # Consume so a third run starts fresh unless it fails again.
        self._last = None
        note = (
            f"[RETRY: Previous {last.tier} attempt ('{last.message}') for '{last.utterance}' "
            f"did NOT take effect. Do NOT repeat the same blind shortcut. Inspect the live screen, "
            f"focus the target window/video or click the actual UI button directly, and verify visually "
            f"that the screen changed before finishing.]"
        )
        return RepeatEscalationSignal(
            previous_utterance=last.utterance,
            previous_message=last.message,
            previous_tier=last.tier,
            previous_turn=last.prepared_turn,
            retry_prompt_note=note,
        )


def is_retry_vision_goal(text: str) -> bool:
    """Return True when ``text`` carries a repeat-escalation Vision retry header."""
    return text.lstrip().startswith("[RETRY:")


def strip_retry_header(text: str) -> str:
    """Return the clean user utterance without any internal ``[RETRY: ...]`` prefix."""
    raw = (text or "").strip()
    if raw.startswith("[RETRY:"):
        _, sep, rest = raw.partition("\nGoal:")
        if sep and rest.strip():
            return rest.strip()
        _, sep2, rest2 = raw.partition("] ")
        if sep2 and rest2.strip():
            return rest2.strip()
    return raw


def _record_repeat_failure(
    learning_runtime: Any,
    previous_turn: Any,
    *,
    previous_tier: str,
    probe: Any,
    emit: Any | None,
    config: Any | None,
) -> None:
    from opendive_daemon import v36_runtime_wiring as _v36
    from opendive_daemon.learning_runtime import TurnOutcome
    from opendive_daemon.triage_gate import normalize_etld_plus_1
    from opendive_protocol.config import SafetyConfig
    from opendive_router.safety_gate import blindfold_config_from_safety, check_blindfold

    bf_cfg = blindfold_config_from_safety(config.safety if config is not None else SafetyConfig())
    outcome = TurnOutcome(
        app_id=(getattr(probe, "active_app", "") or getattr(previous_turn, "app_id", "") or "desktop").strip(),
        etld_plus_1=normalize_etld_plus_1(
            getattr(probe, "active_url", "") or getattr(previous_turn, "etld_plus_1", "")
        ),
        window_title=str(getattr(probe, "active_window_title", "") or ""),
        intent_verb=getattr(previous_turn, "intent_verb", "click") or "click",
        tier_used=_v36._skill_tier_from_label(previous_tier),
        verified=False,
        reason_code="repeat_escalation",
        outcome="failed_silent",
        user_override_or_undo=True,
        blindfold_active=check_blindfold(probe, bf_cfg).blocked,
    )
    _v36.record_turn_outcome_v36(learning_runtime, previous_turn, outcome, emit)


def apply_repeat_precheck(
    tracker: RepeatEscalationTracker,
    utterance: str,
    probe: Any,
    *,
    skip_fastpath: bool,
    has_agent_loop: bool = True,
    learning_runtime: Any | None = None,
    emit: Any | None = None,
    config: Any | None = None,
) -> tuple[str, bool]:
    """Escalate repeated non-repeatable commands directly to verified Vision and penalize failed tier."""
    from opendive_daemon.substrate import is_whyline_query

    if skip_fastpath or not has_agent_loop or is_whyline_query(utterance):
        return (utterance, skip_fastpath)
    sig = tracker.check_repeat(utterance, app_id=getattr(probe, "active_app", "") or "")
    if sig is None:
        return (utterance, False)
    if learning_runtime is not None and sig.previous_turn is not None:
        _record_repeat_failure(
            learning_runtime,
            sig.previous_turn,
            previous_tier=sig.previous_tier,
            probe=probe,
            emit=emit,
            config=config,
        )
    return (f"{sig.retry_prompt_note}\nGoal: {utterance}", True)


__all__ = [
    "RepeatEscalationSignal",
    "RepeatEscalationTracker",
    "apply_repeat_precheck",
    "infer_intent_verb",
    "is_naturally_repeatable",
    "is_retry_vision_goal",
    "normalize_repeat_key",
    "strip_retry_header",
]
