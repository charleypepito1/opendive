"""Zero-bloat OpenDive v3.6 runtime wiring helpers connecting Sprint 1 & Sprint 2 modules."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any, Literal

from PIL import Image

from opendive_daemon.keyframe_ring import KeyframeEntry, KeyframeRingBuffer
from opendive_daemon.learning_runtime import PreparedTurn, TurnOutcome
from opendive_daemon.mog_grounder import render_mog_som_overlay
from opendive_daemon.triage_gate import normalize_etld_plus_1
from opendive_mcp.temporal_vision import needs_temporal_frames
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    BrowserStateTriggerEvent,
    SkillDecisionEvent,
    VisualMemoryStatusEvent,
)
from opendive_router.skill_schema import SkillTier

MemoryStatus = Literal["ready", "paused_game", "paused_battery", "blindfold_purged", "disabled"]


def _emit_envelopes(envelopes: Any, emit: Callable[[Any], None] | None) -> list[Any]:
    events: list[Any] = []
    for env in envelopes:
        ev = getattr(env, "event", env)
        events.append(ev)
        if emit is not None:
            emit(ev)
    return events


def make_default_ring_v36(config: OpenDiveConfig) -> KeyframeRingBuffer | None:
    """Create a RAM-only ``KeyframeRingBuffer`` from config when keyframe memory is enabled."""
    km = config.keyframe_memory
    return KeyframeRingBuffer(capacity=km.ring_size, max_dim=km.max_dim, jpeg_quality=km.jpeg_quality) if km.enabled else None


def make_memory_status_event(
    ring: Any | None, *, status: MemoryStatus = "ready", reason: str = "",
) -> VisualMemoryStatusEvent:
    """Build a ``VisualMemoryStatusEvent`` summarizing current RAM keyframe ring usage."""
    frame_count = len(ring.entries()) if ring is not None else 0
    ram_bytes = int(ring.ram_bytes()) if ring is not None else 0
    return VisualMemoryStatusEvent(status=status, frame_count=max(0, frame_count), ram_bytes=max(0, ram_bytes), reason=reason)


def sync_agent_loop_v36(
    agent_loop: Any | None, keyframe_ring: Any | None,
    keyframe_watcher: Any | None = None, learning_runtime: Any | None = None,
) -> None:
    """Ensure ``agent_loop`` and its speculative buffer share daemon-level v3.6 components."""
    if agent_loop is None:
        return
    spec = getattr(agent_loop, "speculative_capture", None)
    if keyframe_ring is not None and getattr(agent_loop, "keyframe_ring", None) is None:
        agent_loop.keyframe_ring = keyframe_ring
        if spec is not None and getattr(spec, "keyframe_ring", None) is None:
            spec.keyframe_ring = keyframe_ring
    if keyframe_watcher is not None and getattr(agent_loop, "keyframe_watcher", None) is None:
        agent_loop.keyframe_watcher = keyframe_watcher
        if spec is not None and getattr(spec, "keyframe_watcher", None) is None:
            spec.keyframe_watcher = keyframe_watcher
    if learning_runtime is not None and getattr(agent_loop, "learning_runtime", None) is None:
        agent_loop.learning_runtime = learning_runtime


def prepare_turn_v36(
    learning_runtime: Any | None, utterance: str, probe: ContextProbe, *, intent_verb: str = "click",
) -> PreparedTurn | None:
    """Run pre-turn phonetic alias resolution, temporal detection, and bandit tier selection."""
    if learning_runtime is None:
        return None
    return learning_runtime.prepare_turn(
        utterance,
        app_id=probe.active_app or "",
        etld_plus_1=normalize_etld_plus_1(probe.active_url or ""),
        intent_verb=intent_verb,
    )


def _skill_tier_from_label(tier_label: str) -> SkillTier:
    low = (tier_label or "").strip().lower()
    if "tier0" in low or "hotkey" in low:
        return SkillTier.HOTKEY
    if "webmcp" in low:
        return SkillTier.WEBMCP
    if "tier3" in low or "vision" in low:
        return SkillTier.VISION
    return SkillTier.NATIVE_AX if "ax" in low else SkillTier.DOM_MAP


def build_turn_outcome_from_dispatch(
    outcome: Any, probe: ContextProbe, turn: PreparedTurn | None = None,
) -> TurnOutcome:
    """Convert a ``DispatchOutcome`` + ``ContextProbe`` into a triageable ``TurnOutcome``."""
    status = str(getattr(outcome, "status", "ok") or "ok")
    msg = str(getattr(outcome, "message", "") or "")
    verified = status in {"executed", "dictated"}
    return TurnOutcome(
        app_id=(probe.active_app or (turn.app_id if turn is not None else "") or "desktop").strip(),
        etld_plus_1=normalize_etld_plus_1(probe.active_url or (turn.etld_plus_1 if turn is not None else "")),
        intent_verb=turn.intent_verb if turn is not None else "click",
        tier_used=_skill_tier_from_label(str(getattr(outcome, "tier", "") or "")),
        verified=verified, latency_ms=float(getattr(outcome, "total_ms", 0.0) or 0.0),
        outcome="ok" if verified else status, user_override_or_undo=(status == "aborted"),
        blindfold_active="blindfold" in msg.lower(),
    )


def record_turn_outcome_v36(
    learning_runtime: Any | None, turn: PreparedTurn | None,
    outcome: TurnOutcome, emit: Callable[[Any], None] | None = None,
) -> list[Any]:
    """Record a completed turn outcome and forward any emitted HUD events."""
    if learning_runtime is None or turn is None:
        return []
    return _emit_envelopes(learning_runtime.record_turn_outcome(turn, outcome), emit)


def handle_override_v36(
    learning_runtime: Any | None, reason: str, chord: str, turn: PreparedTurn | None,
    emit: Callable[[Any], None] | None = None, *, blindfold_active: bool = False,
    after_aria_role: str = "", is_private_window: bool = False,
    is_password_field: bool = False, now: int | None = None,
) -> list[Any]:
    """Compile a user override chord into a #skill-toast proposal and emit resulting events."""
    if learning_runtime is None or turn is None:
        return []
    envelopes = learning_runtime.handle_user_override(
        reason, chord, turn, after_aria_role=after_aria_role, blindfold_active=blindfold_active,
        is_private_window=is_private_window, is_password_field=is_password_field, now=now,
    )
    return _emit_envelopes(envelopes, emit)


def handle_client_v36_event(
    event: Any, *, keyframe_watcher: Any | None = None, learning_runtime: Any | None = None,
    keyframe_ring: Any | None = None, emit: Callable[[Any], None] | None = None,
) -> bool:
    """Route v3.6 client WS events (``BrowserStateTriggerEvent``, ``SkillDecisionEvent``)."""
    if isinstance(event, BrowserStateTriggerEvent):
        if keyframe_watcher is not None:
            keyframe_watcher.on_browser_state_trigger(event.model_dump())
        eff_ring = keyframe_ring if keyframe_ring is not None else getattr(keyframe_watcher, "_ring", None)
        if (event.is_incognito or event.has_password_field) and eff_ring is not None:
            eff_ring.purge_blindfold()
            if emit is not None:
                reason = "incognito" if event.is_incognito else "password_field"
                emit(make_memory_status_event(eff_ring, status="blindfold_purged", reason=reason))
        return True
    if isinstance(event, SkillDecisionEvent):
        if learning_runtime is not None and (env := learning_runtime.handle_skill_decision(event)) is not None and emit is not None:
            emit(getattr(env, "event", env))
        return True
    return False


def select_temporal_frames_v36(
    ring: KeyframeRingBuffer | None, goal: str, *,
    max_frames: int = 3, max_lookback_s: float = 30.0, now_ts: float | None = None,
) -> list[KeyframeEntry]:
    """Select chronological ``[T-2, T-1, NOW]`` frames only when ``goal`` has a temporal cue."""
    if ring is None or not needs_temporal_frames(goal):
        return []
    return ring.select_temporal_window(max_frames=max_frames, max_lookback_s=max_lookback_s, now_ts=now_ts)


def ground_and_overlay_v36(
    base_img: Image.Image, mog_grounder: Any | None,
) -> tuple[Image.Image, tuple[Any, ...]]:
    """Run optional MoG grounding and render Bone Plate SoM overlay without mutating ``base_img``."""
    if mog_grounder is None or not getattr(mog_grounder, "ready", False):
        return (base_img, ())
    with contextlib.suppress(Exception):
        marks = tuple(mog_grounder.ground(base_img))
        if marks:
            return (render_mog_som_overlay(base_img, marks), marks)
    return (base_img, ())


def run_idle_housekeeping_v36(
    learning_runtime: Any | None, *, idle_seconds: float, battery_guard: Any | None = None,
    emit: Callable[[Any], None] | None = None, reflector_fn: Any | None = None,
    ram_gb: float = 8.0, is_windows: bool = False, online: bool = True, now: int | None = None,
) -> Any:
    """Run battery-gated idle skill housekeeping and optional reflection, emitting HUD proposals."""
    if learning_runtime is None:
        return None
    battery_paused = False
    if battery_guard is not None:
        verdict = battery_guard.should_pause()
        battery_paused = bool(getattr(verdict, "paused", False) and getattr(verdict, "reason", "") == "paused_battery")
    summary = learning_runtime.maybe_run_idle_reflection(
        idle_seconds, battery_paused=battery_paused, reflector_fn=reflector_fn,
        ram_gb=ram_gb, is_windows=is_windows, online=online, now=now,
    )
    if emit is not None and summary is not None:
        _emit_envelopes(getattr(summary, "envelopes", ()), emit)
    return summary


__all__ = [
    "build_turn_outcome_from_dispatch", "ground_and_overlay_v36", "handle_client_v36_event",
    "handle_override_v36", "make_default_ring_v36", "make_memory_status_event", "prepare_turn_v36",
    "record_turn_outcome_v36", "run_idle_housekeeping_v36", "select_temporal_frames_v36",
    "sync_agent_loop_v36",
]
