"""Zero-bloat OpenDive v3.6 runtime wiring helpers connecting Sprint 1 & Sprint 2 modules."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from opendive_daemon.keyframe_ring import KeyframeEntry, KeyframeRingBuffer
from opendive_daemon.keyframe_watcher import CaptureSample, KeyframeWatcher
from opendive_daemon.learning_runtime import LearningRuntime, PreparedTurn, TurnOutcome
from opendive_daemon.mog_grounder import MogGrounder, render_mog_som_overlay
from opendive_daemon.speculative_capture import capture_via_win_rpc
from opendive_daemon.triage_gate import normalize_etld_plus_1
from opendive_mcp.live_frame_gate import LiveFrameGate
from opendive_mcp.temporal_vision import needs_temporal_frames
from opendive_mcp.vision_tier3 import capture_active_window_ram
from opendive_os.game_battery_guard import GameAndBatteryGuard
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig, SafetyConfig
from opendive_protocol.events import (
    BrowserStateTriggerEvent,
    SkillDecisionEvent,
    VisualMemoryStatusEvent,
)
from opendive_router.safety_gate import blindfold_config_from_safety, check_blindfold
from opendive_router.skill_schema import SkillTier

MemoryStatus = Literal["ready", "paused_game", "paused_battery", "blindfold_purged", "disabled"]
_VALID_MEMORY_STATUSES: frozenset[str] = frozenset({"ready", "paused_game", "paused_battery", "blindfold_purged", "disabled"})
_PRIVATE_WINDOW_RE = re.compile(r"(?i)\b(?:incognito|private\s+browsing|inprivate|private\s+window)\b")
_PASSWORD_TITLE_RE = re.compile(r"(?i)\b(?:password|passkey|sign\s+in|log\s+in|keychain|1password|bitwarden|keepass)\b")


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
    gbuffer = getattr(agent_loop, "desktop_gbuffer", None)
    if keyframe_ring is not None and gbuffer is not None and not getattr(agent_loop, "_v37_gbuffer_attached", False):
        from opendive_daemon.v37_runtime_wiring import attach_gbuffer_to_ring

        attach_gbuffer_to_ring(
            keyframe_ring, gbuffer, config=agent_loop.config,
            adapter=getattr(agent_loop, "_adapter", None),
            win_native_rpc=getattr(agent_loop, "win_native_rpc", None),
        )
        agent_loop._v37_gbuffer_attached = True


def prepare_turn_v36(
    learning_runtime: Any | None, utterance: str, probe: ContextProbe, *, intent_verb: str = "",
) -> PreparedTurn | None:
    """Run pre-turn phonetic alias resolution, temporal detection, and bandit tier selection."""
    if learning_runtime is None:
        return None
    from opendive_daemon.repeat_escalation import infer_intent_verb

    eff_verb = intent_verb.strip() or infer_intent_verb(utterance)
    try:
        return learning_runtime.prepare_turn(
            utterance,
            app_id=probe.active_app or "",
            etld_plus_1=normalize_etld_plus_1(probe.active_url or ""),
            intent_verb=eff_verb,
        )
    except Exception:
        return None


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
    outcome: Any, probe: ContextProbe, turn: PreparedTurn | None = None, *, config: OpenDiveConfig | None = None,
) -> TurnOutcome:
    """Convert a ``DispatchOutcome`` + ``ContextProbe`` into a triageable ``TurnOutcome``."""
    status = str(getattr(outcome, "status", "ok") or "ok")
    msg = str(getattr(outcome, "message", "") or "")
    verified = status in {"executed", "dictated"}
    title = str(getattr(probe, "active_window_title", "") or "")
    bf_cfg = blindfold_config_from_safety(config.safety if config is not None else SafetyConfig())
    bf_blocked = check_blindfold(probe, bf_cfg).blocked
    return TurnOutcome(
        app_id=(probe.active_app or (turn.app_id if turn is not None else "") or "desktop").strip(),
        etld_plus_1=normalize_etld_plus_1(probe.active_url or (turn.etld_plus_1 if turn is not None else "")),
        window_title=title,
        intent_verb=turn.intent_verb if turn is not None else "click",
        tier_used=_skill_tier_from_label(str(getattr(outcome, "tier", "") or "")),
        verified=verified, latency_ms=float(getattr(outcome, "total_ms", 0.0) or 0.0),
        outcome="ok" if verified else status, user_override_or_undo=(status == "aborted"),
        blindfold_active=bool("blindfold" in msg.lower() or bf_blocked),
        is_private_window=bool(_PRIVATE_WINDOW_RE.search(title)),
        is_password_field=bool(_PASSWORD_TITLE_RE.search(title)),
    )


def record_turn_outcome_v36(
    learning_runtime: Any | None, turn: PreparedTurn | None,
    outcome: TurnOutcome, emit: Callable[[Any], None] | None = None,
) -> list[Any]:
    """Record a completed turn outcome and forward any emitted HUD events."""
    if learning_runtime is None or turn is None:
        return []
    try:
        return _emit_envelopes(learning_runtime.record_turn_outcome(turn, outcome), emit)
    except Exception:
        return []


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


@dataclass
class V36LiveBundle:
    """Bundled live-boot v3.6 visual-memory, grounding, and learning components."""

    ring: KeyframeRingBuffer | None = None
    watcher: KeyframeWatcher | None = None
    learning_runtime: LearningRuntime | None = None
    mog_grounder: MogGrounder | None = None
    battery_guard: GameAndBatteryGuard | None = None

    def stop(self) -> None:
        if self.watcher is not None:
            with contextlib.suppress(Exception):
                self.watcher.stop()
        if self.learning_runtime is not None:
            with contextlib.suppress(Exception):
                self.learning_runtime.close()


def resolve_default_skills_dir(skills_dir: Path | str | None = None) -> Path | None:
    """Resolve skills dir via explicit arg, ``OPENDIVE_CACHE_DIR``, or user config (never real HOME in tests)."""
    if skills_dir is not None:
        return Path(skills_dir).expanduser()
    if cache_dir := os.environ.get("OPENDIVE_CACHE_DIR", "").strip():
        return Path(cache_dir).expanduser() / "skills"
    if os.environ.get("OPENDIVE_TEST_MODE") == "1":
        return None
    return Path.home() / ".config" / "opendive" / "skills"


def make_live_capture_sample_fn(
    config: OpenDiveConfig, adapter: Any | None = None, win_native_rpc: Any | None = None,
) -> Callable[[], CaptureSample | None]:
    """Build a RAM-only foreground capture callback returning ``None`` cleanly on errors or test mode."""
    def _capture() -> CaptureSample | None:
        if os.environ.get("OPENDIVE_TEST_MODE") == "1":
            return None
        try:
            cap = capture_via_win_rpc(win_native_rpc, config) or capture_active_window_ram(None)
        except Exception:
            return None
        if cap is None:
            return None
        app_id = window_title = url = ""
        if adapter is not None:
            with contextlib.suppress(Exception):
                win = adapter.get_active_window()
                app_id = str(getattr(win, "app_name", "") or "")
                window_title = str(getattr(win, "window_title", "") or "")
                url = str(getattr(win, "url", "") or "")
        b = cap.window_bounds
        bounds = (float(b.x), float(b.y), float(b.width), float(b.height)) if b is not None else (0.0, 0.0, float(cap.image.width), float(cap.image.height))
        return CaptureSample(
            image=cap.image, app_id=app_id, window_title=window_title,
            etld_plus_1=normalize_etld_plus_1(url), url=url, logical_bounds=bounds,
        )
    return _capture


def make_initial_memory_status_v36(ring: Any | None, *, enabled: bool = True) -> VisualMemoryStatusEvent:
    """Build startup/connect ``VisualMemoryStatusEvent`` so HUD immediately reflects ring readiness."""
    return make_memory_status_event(ring, status="ready" if (enabled and ring is not None) else "disabled", reason="startup")


def attach_live_frame_gate_v36(
    ring: Any | None, live_client: Any | None, *,
    loop: asyncio.AbstractEventLoop | None = None,
    blindfold_fn: Callable[[Any], bool] | None = None,
    redactor_fn: Callable[[Image.Image], Image.Image | None] | None = None,
) -> tuple[LiveFrameGate, Callable[[], None]] | None:
    """Attach a ``LiveFrameGate`` ring observer feeding settled keyframes to ``live_client.send_video_jpeg``."""
    if ring is None or live_client is None:
        return None
    gate = LiveFrameGate(live_client.send_video_jpeg, enabled=True, blindfold_fn=blindfold_fn, redactor_fn=redactor_fn)
    obs = gate.make_ring_observer(loop=loop)
    ring.add_observer(obs)

    def _detach() -> None:
        gate.enabled = False
        with contextlib.suppress(Exception):
            ring.remove_observer(obs)

    return (gate, _detach)


def make_live_frame_blindfold_fn(config: OpenDiveConfig) -> Callable[[Any], bool]:
    """Build a ``LiveFrameGate`` blindfold predicate checking each keyframe's app/title/URL."""
    check = _make_watcher_blindfold_fn(config)
    return lambda item: check(str(getattr(item, "app_id", "") or ""), str(getattr(item, "window_title", "") or ""), str(getattr(item, "url", "") or ""), bool(getattr(item, "is_incognito", False)), bool(getattr(item, "has_password_field", False)))


def _make_watcher_blindfold_fn(config: OpenDiveConfig) -> Callable[[str, str, str, bool, bool], bool]:
    bf_cfg = blindfold_config_from_safety(config.safety)

    def _check(app_id: str, title: str, url: str, is_incog: bool, has_pw: bool) -> bool:
        if is_incog or has_pw:
            return True
        return bf_cfg.enabled and check_blindfold(ContextProbe(utterance="", active_app=app_id, active_window_title=title, active_url=url or None), bf_cfg).blocked

    return _check


def bootstrap_v36_live(
    config: OpenDiveConfig, *, adapter: Any | None = None, win_native_rpc: Any | None = None,
    emit: Callable[[Any], None] | None = None, keyframe_ring: Any | None = None,
    keyframe_watcher: Any | None = None, learning_runtime: Any | None = None,
    mog_grounder: Any | None = None, battery_guard: Any | None = None,
    skills_dir: Path | str | None = None, dry_run: bool = False,
) -> V36LiveBundle:
    """Auto-bootstrap v3.6 ring, watcher, learning runtime, MoG grounder, and battery guard."""
    ring = keyframe_ring if keyframe_ring is not None else make_default_ring_v36(config)
    km = config.keyframe_memory
    guard = battery_guard if battery_guard is not None else GameAndBatteryGuard(pause_in_games=km.pause_in_games, low_battery_pct=km.low_battery_pct)
    test_mode = os.environ.get("OPENDIVE_TEST_MODE") == "1"

    mog = mog_grounder
    if mog is None and not dry_run and not test_mode:
        with contextlib.suppress(Exception):
            mog = MogGrounder()

    lr = learning_runtime
    if lr is None and not dry_run and (sdir := resolve_default_skills_dir(skills_dir)) is not None:
        with contextlib.suppress(Exception):
            lr = LearningRuntime(skills_dir=sdir)

    watcher = keyframe_watcher
    if watcher is None and ring is not None and not dry_run:
        def _status_cb(status: str, reason: str) -> None:
            if emit is not None:
                st: MemoryStatus = status if status in _VALID_MEMORY_STATUSES else "ready"  # type: ignore[assignment]
                emit(make_memory_status_event(ring, status=st, reason=reason))

        watcher = KeyframeWatcher(
            ring=ring, capture_fn=make_live_capture_sample_fn(config, adapter, win_native_rpc),
            guard=guard, blindfold_fn=_make_watcher_blindfold_fn(config), status_cb=_status_cb,
            settle_ms=km.settle_ms, second_beat_ms=km.second_beat_ms,
            min_capture_interval_ms=km.min_capture_interval_ms,
            typing_cadence_veto_ms=km.typing_cadence_veto_ms, enabled=km.enabled,
        )

    if ring is not None and emit is not None and hasattr(ring, "add_observer"):
        ring.add_observer(lambda entry: emit(make_memory_status_event(ring, status="ready", reason=str(getattr(entry, "trigger_event", "") or ""))))

    return V36LiveBundle(ring=ring, watcher=watcher, learning_runtime=lr, mog_grounder=mog, battery_guard=guard)


def format_open_windows_context(adapter: Any | None) -> str:
    """Format visible desktop windows with the frontmost focused app clearly marked."""
    fn = getattr(adapter, "list_open_windows", None) if adapter is not None else None
    if not callable(fn):
        return ""
    front = ""
    with contextlib.suppress(Exception):
        front = str(getattr(adapter.get_active_window(), "app_name", "") or "").strip() if adapter is not None else ""
    with contextlib.suppress(Exception):
        if isinstance((wins := fn()), list) and wins:
            lines = [f"- {w} [FRONTMOST - ALREADY FOCUSED]" if (front and str(w).lower() == front.lower()) else f"- {w}" for w in wins[:12]]
            return "Visible desktop windows:\n" + "\n".join(lines)
    return ""


def _norm_app_token(raw: str) -> str:
    s = " ".join((raw or "").strip().lower().removesuffix(".app").split())
    for suffix in (" browser", " desktop", " app"):
        if s.endswith(suffix) and len(s) > len(suffix) + 1:
            s = s[: -len(suffix)].strip()
    return s.removeprefix("google ").strip() or s


def execute_app_switch_action(action: str, target: str, adapter: Any | None) -> tuple[bool, str]:
    """Execute ``focus_app`` (short-circuiting when already focused) or ``open_app`` via ``OSAdapter``."""
    cleaned = target.strip()
    if adapter is None or not cleaned:
        return (False, "Missing app target or OSAdapter")
    if action == "focus_app":
        with contextlib.suppress(Exception):
            cur = str(getattr(adapter.get_active_window(), "app_name", "") or "").strip()
            if cur and _norm_app_token(cur) == _norm_app_token(cleaned):
                return (True, f"{cur} is already focused (no app switch needed)")
    res = adapter.focus_app(cleaned) if action == "focus_app" else adapter.open_app(cleaned)
    return (bool(res.ok), str(res.message)) if (res.ok or action != "focus_app") else ((r2 := adapter.open_app(cleaned)).ok, str(r2.message))


def execute_window_manage_action(command_name: str, target: str, adapter: Any | None) -> tuple[bool, str]:
    """Execute OS ``window_manage`` (minimize/maximize/close/tile_left/tile_right/focus) via ``OSAdapter``."""
    from opendive_os.base import WindowCommand

    if adapter is None:
        return (False, "No OSAdapter available for window_manage")
    raw = command_name.strip().lower().replace("-", "_").replace(" ", "_")
    alias = {"min": "minimize", "max": "maximize", "left": "tile_left", "right": "tile_right", "snap_left": "tile_left", "snap_right": "tile_right"}
    try:
        cmd = WindowCommand(alias.get(raw, raw))
    except ValueError:
        return (False, f"Unsupported window_manage command: {command_name!r}")
    res = adapter.window_manage(cmd, target.strip() or None)
    return (bool(res.ok), str(res.message))


__all__ = ["V36LiveBundle", "attach_live_frame_gate_v36", "bootstrap_v36_live", "build_turn_outcome_from_dispatch", "execute_app_switch_action", "execute_window_manage_action", "format_open_windows_context", "ground_and_overlay_v36", "handle_client_v36_event", "handle_override_v36", "make_default_ring_v36", "make_initial_memory_status_v36", "make_live_capture_sample_fn", "make_memory_status_event", "prepare_turn_v36", "record_turn_outcome_v36", "resolve_default_skills_dir", "run_idle_housekeeping_v36", "select_temporal_frames_v36", "sync_agent_loop_v36"]
