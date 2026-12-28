"""Headless OpenDive daemon orchestrator (FSM, control plane, context binding, safety gate)."""

from __future__ import annotations

import concurrent.futures
import contextlib
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import opendive_router as _rtr
from opendive_daemon import context_binding as _cb
from opendive_daemon import fastpath_guards as _fg
from opendive_daemon import form_executor as _fe
from opendive_daemon import headless_dispatch as _hd
from opendive_daemon import overlay_prefs_voice as _opv
from opendive_daemon import red_binding as _rb
from opendive_daemon import repeat_escalation as _re
from opendive_daemon import self_ui_and_teach as _st
from opendive_daemon import session_triggers as _st_tr
from opendive_daemon import task_queue as _tq
from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon import vision_pause as _vp
from opendive_daemon import writing_style as _ws
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.control_plane import ControlPlane, PlanRevisionResult, RevisionSlot
from opendive_daemon.dispatch_helpers import DispatchOutcome, KeytermTarget, PendingConfirmation
from opendive_daemon.telemetry import LatencyLogger, LatencyRecord, current_rss_mb
from opendive_mcp.mouse_guard import PhysicalOverrideGuard
from opendive_mcp.mouse_hook import release_all_modifiers
from opendive_os import AdapterResult, AppEntry, OSAdapter
from opendive_protocol import events as ev
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe, MacrosFile
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    DaemonState,
    ExecutionMode,
    ExecutionTier,
    RiskTier,
    ScreenRect,
    TriggerSource,
)

_DICTATION_STOP_PHRASES: frozenset[str] = frozenset({"stop dictating", "stop dictation", "exit dictation", "end dictation"})


@dataclass(frozen=True, slots=True)
class PendingQuestion:
    """One-use clarifying question awaiting a short follow-up answer from the user."""

    original_goal: str
    question: str
    options: tuple[str, ...] = ()
    asked_at: float = 0.0
    mode: str = "clarify"
    pause: _vp.VisionPause | None = None


class HeadlessDaemon:
    """Headless orchestrator wiring FSM, control plane, context binding, safety gate, and telemetry."""

    def __init__(
        self, config: OpenDiveConfig | None = None, *, macros: MacrosFile | None = None,
        adapter: OSAdapter | None = None, systemone_client: _rtr.SystemOneClient | _rtr.StructuredChatRouter | None = None,
        speech_branch: KeytermTarget | None = None, latency_logger: LatencyLogger | None = None,
        dry_run: bool = False, apps: Sequence[AppEntry] = (), on_event: Callable[[Any], None] | None = None,
        agent_loop: LiveAgentLoop | None = None, execution_mode: ExecutionMode | None = None,
        input_guard: PhysicalOverrideGuard | None = None, control_plane: ControlPlane | None = None,
        context_binder: _cb.ContextBinder | None = None, keyframe_ring: Any | None = None,
        keyframe_watcher: Any | None = None, learning_runtime: Any | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.config, self.macros, self.adapter, self.config_path = config or OpenDiveConfig(), macros or MacrosFile(), adapter, config_path
        self._on_overlay_prefs_changed: Callable[[Any], Any] | None = None
        self.systemone_client, self.speech_branch = systemone_client, speech_branch
        self.latency_logger = latency_logger or LatencyLogger(None)
        self.execution_mode = execution_mode if execution_mode is not None else (ExecutionMode.DRY_RUN if dry_run else self.config.safety.execution_mode)
        self.dry_run, self.apps, self.on_event = dry_run or self.execution_mode == ExecutionMode.DRY_RUN, list(apps), on_event
        self.agent_loop, self.input_guard = agent_loop, input_guard
        self.keyframe_ring, self.keyframe_watcher, self.learning_runtime, self._last_prepared_turn = keyframe_ring, keyframe_watcher, learning_runtime, None
        self.repeat_tracker, self.taught_memory = _re.RepeatEscalationTracker(), _st.TaughtMemoryStore(_st.resolve_taught_store_path(self))
        if self.agent_loop is not None:
            self.agent_loop.taught_memory = self.taught_memory
        _v36.sync_agent_loop_v36(self.agent_loop, keyframe_ring, keyframe_watcher, learning_runtime)
        self.control_plane, self.context_binder = control_plane or ControlPlane(), context_binder or _cb.ContextBinder()
        self.fsm, self.action_memory = _rtr.DaemonStateMachine(), _rtr.RecentActionMemory()
        self.pending_confirmation: PendingConfirmation | None = None
        self._pending_question: PendingQuestion | None = None
        self._pending_gated_step: Any | None = None
        self._pending_direct_action: Any | None = None
        self._pending_approval_id = self._active_task_id = self._suppress_abort_task_id = None
        self._active_future: concurrent.futures.Future[Any] | None = None
        self._remaining_steps: list[Any] = []
        self.recent_actions: list[str] = []
        self._last_trigger_ref: _cb.TriggerContextRef | None = None
        self._last_deictic: _cb.DeicticResolution | None = None
        self._armed_trigger: TriggerSource | None = None
        self.task_queue = _tq.TaskQueue()
        self._draining_queue = False
        self.watch_rules = _st_tr.WatchRuleRegistry()
        self.active_cowork: _st_tr.CoWorkPlan | None = None

    def set_mode(
        self, mode: ExecutionMode, *, scoped_app: str | None = None, reason: str = "user_request"
    ) -> ev.ModeChangedEvent:
        """Switch Four-Mode Trust Ladder mode & optional Single-App scope while idle."""
        if self.fsm.state != DaemonState.IDLE:
            raise RuntimeError(f"Cannot switch execution mode while {self.fsm.state.value}")
        if mode == ExecutionMode.DRIVE and not self.config.safety.allow_drive_mode:
            raise PermissionError("Drive mode requires opt-in (allow_drive_mode=true in Settings)")
        self.execution_mode = mode
        self.dry_run = mode == ExecutionMode.DRY_RUN
        new_safety = self.config.safety.model_copy(
            update={"execution_mode": mode, "scoped_app": scoped_app if scoped_app is not None else self.config.safety.scoped_app}
        )
        self.config = self.config.model_copy(update={"safety": new_safety})
        if self.agent_loop is not None:
            self.agent_loop.config = self.config
        evt = ev.ModeChangedEvent(
            mode=self.execution_mode, scoped_app=self.config.safety.scoped_app,
            allow_drive_mode=self.config.safety.allow_drive_mode, reason=reason,
        )
        self._emit(evt)
        return evt

    def _emit(self, event: Any) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def capture_trigger_context(
        self, source: TriggerSource, pointer: tuple[float, float] | None = None
    ) -> _cb.TriggerContextRef:
        """Capture target app/window/URL & optional pointer coordinates at trigger onset."""
        ref = self.context_binder.capture_at_trigger(self.adapter, source, pointer=pointer)
        if not self.dry_run and self.agent_loop is not None and source in {TriggerSource.HOTKEY, TriggerSource.CLAP, TriggerSource.VOICE}:
            _v36.sync_agent_loop_v36(self.agent_loop, self.keyframe_ring, self.keyframe_watcher, self.learning_runtime)
            with contextlib.suppress(Exception):
                probe = ContextProbe(
                    utterance="", trigger_source=source, os=ref.os_name, session_type=ref.session_type,
                    active_app=ref.app_name, active_window_title=ref.window_title, active_url=ref.active_url,
                )
                self.agent_loop.start_speculative_capture(probe)
        return ref

    def _build_probe(self, utterance: str, trigger_source: TriggerSource) -> ContextProbe:
        ref = self.context_binder.consume_for_probe(utterance)
        self._last_trigger_ref = ref
        self._last_deictic = _cb.resolve_deictic_reference(utterance, ref)
        recent, apps_sample = self.recent_actions[-5:], [app.name for app in self.apps[:20]]
        if ref is not None and (ref.app_name or ref.window_title or ref.active_url):
            return ContextProbe(
                utterance=utterance, trigger_source=trigger_source, os=ref.os_name, session_type=ref.session_type,
                active_app=ref.app_name, active_window_title=ref.window_title, active_url=ref.active_url,
                recent_actions=recent, installed_apps_sample=apps_sample,
            )
        if self.adapter is not None:
            win = self.adapter.get_active_window()
            return ContextProbe(
                utterance=utterance, trigger_source=trigger_source, os=win.os_name, session_type=win.session_type,
                active_app=win.app_name, active_window_title=win.window_title, active_url=win.url,
                recent_actions=recent, installed_apps_sample=apps_sample,
            )
        return ContextProbe(utterance=utterance, trigger_source=trigger_source, recent_actions=recent, installed_apps_sample=apps_sample)

    def refresh_keyterms(
        self, apps: Sequence[AppEntry] | None = None, macros: MacrosFile | None = None
    ) -> list[str]:
        """Push installed app names/aliases and macro triggers into the speech branch."""
        if apps is not None:
            self.apps = list(apps)
        elif not self.apps and self.adapter is not None:
            self.apps = self.adapter.list_installed_apps()
        if macros is not None:
            self.macros = macros
        terms: list[str] = []
        if self.adapter is not None and callable(list_wins := getattr(self.adapter, "list_open_windows", None)):
            with contextlib.suppress(Exception):
                if isinstance((wins := list_wins()), list):
                    terms.extend(str(w) for w in wins[:20])
        for app in self.apps:
            terms.extend((app.name, *app.aliases))
        for macro in self.macros.macros:
            terms.extend((macro.name, *macro.triggers))
        for rule in self.watch_rules.list_rules():
            terms.append(rule.trigger_phrase)
        if self.speech_branch is not None:
            self.speech_branch.set_keyterms(terms)
        return terms

    def start_dictating(self, trigger: TriggerSource = TriggerSource.HOTKEY) -> ev.StateChangedEvent:
        event = self.fsm.start_dictating(trigger, reason=f"dictate:{trigger}")
        self._emit(event)
        return event

    def stop_dictating(self) -> ev.StateChangedEvent | None:
        if self.fsm.state != DaemonState.DICTATING:
            return None
        event = self.fsm.complete("dictation_stopped")
        self._emit(event)
        return event

    def on_double_clap(self) -> ev.StateChangedEvent | None:
        """Arm in ``IDLE`` (capturing trigger-time context); instant abort in active states."""
        if self.fsm.state == DaemonState.IDLE:
            self._armed_trigger = TriggerSource.CLAP
            self.capture_trigger_context(TriggerSource.CLAP)
            event = self.fsm.arm(TriggerSource.CLAP, reason="double_clap")
            self._emit(event)
            self.latency_logger.log(stage="armed_clap", tier="clap")
            return event
        if self.fsm.state == DaemonState.ARMED:
            return None
        return self.on_abort("double_clap")

    def on_abort(self, reason: str = "abort") -> ev.StateChangedEvent | None:
        """Abort any active non-IDLE state immediately back to ``IDLE``."""
        self._pending_question = None
        self.task_queue.clear()
        if self.agent_loop is not None and hasattr(self.agent_loop, "speculative_capture"):
            self.agent_loop.speculative_capture.clear()
        if self.fsm.state == DaemonState.IDLE:
            return None
        if self.active_cowork is not None:
            _st_tr.clear_cowork(self, emit_end=True)
        self.pending_confirmation = None
        self._pending_gated_step = self._pending_direct_action = None
        self._pending_approval_id = None
        self._remaining_steps.clear()
        self._suppress_abort_task_id = self._active_task_id if reason == "hotkey_barge_in" else None
        self.control_plane.cancel_task(self._active_task_id, reason=reason)
        event = self.fsm.abort(reason)
        if self.agent_loop is not None:
            self.agent_loop.steerer.cancelled_event.set()
        fut, self._active_future = self._active_future, None
        if fut is not None:
            with contextlib.suppress(Exception):
                fut.cancel()
        if self.input_guard is not None:
            self.input_guard.deactivate()
        release_all_modifiers()
        if hasattr(self.speech_branch, "reset"):
            self.speech_branch.reset()  # type: ignore[union-attr]
        self._emit(event)
        self.latency_logger.log(stage="aborted", utterance=reason, tier="abort")
        return event

    def handle_mouse_takeover(
        self, reason: str = "mouse_override", *, observation: Mapping[str, Any] | None = None
    ) -> ev.HoldStateEvent | None:
        """Latch ``HOLD`` on user mouse takeover without wiping completed steps or task context."""
        if self.fsm.state == DaemonState.HELD:
            snap = self.control_plane.hold_snapshot
            return snap.to_hold_state_event() if snap is not None else None
        if self.fsm.state not in {DaemonState.EXECUTING, DaemonState.AWAITING_CONFIRM}:
            return None
        if self.input_guard is not None:
            self.input_guard.deactivate()
        release_all_modifiers()
        if self.agent_loop is not None:
            self.agent_loop.steerer.cancelled_event.set()
        tid = self._active_task_id or self.fsm.active_action_id or self.control_plane.active_task_id or "task-held"
        self._active_task_id = tid
        completed = self.control_plane.completed_steps(tid)
        remaining = list(self._remaining_steps)
        if not remaining and self.pending_confirmation is not None:
            remaining = [self.pending_confirmation.plan.summary]
        obs: dict[str, Any] = dict(observation or {})
        if not obs and self.adapter is not None:
            win = self.adapter.get_active_window()
            obs = {"active_app": win.app_name, "window_title": win.window_title, "active_url": win.url}
        self._emit(self.fsm.enter_hold(reason))
        snap = self.control_plane.latch_hold(
            reason, completed_steps=completed, remaining_steps=remaining, last_observation=obs, task_id=tid
        )
        hold_evt = snap.to_hold_state_event()
        self._emit(hold_evt)
        self.latency_logger.log(stage="held", utterance=reason, tier="hold")
        return hold_evt

    def resume_from_hold(
        self, task_id: str, epoch: int, action: Literal["resume", "cancel"] = "resume", *,
        current_observation: Mapping[str, Any] | None = None,
        step_satisfied_fn: Callable[[Any, Mapping[str, Any]], bool] | None = None,
    ) -> DispatchOutcome:
        """Explicitly resume (with soft-takeover re-observe diff) or cancel a latched ``HOLD``."""
        if self.fsm.state != DaemonState.HELD or not self.control_plane.is_held():
            return DispatchOutcome(status="rejected", state=self.fsm.state, action_id=task_id, message="not_held")
        snap = self.control_plane.hold_snapshot
        if snap is None or snap.task_id != task_id:
            return DispatchOutcome(status="rejected", state=self.fsm.state, action_id=task_id, message="task_id_mismatch")
        if snap.epoch != epoch:
            return DispatchOutcome(status="rejected", state=self.fsm.state, action_id=task_id, message="epoch_stale")
        if action == "cancel":
            released = self.control_plane.cancel_hold(task_id=task_id, expected_epoch=epoch)
            if self.active_cowork is not None:
                _st_tr.clear_cowork(self, emit_end=True)
            self.pending_confirmation = None
            self._pending_gated_step = self._pending_direct_action = None
            self._pending_approval_id = None
            self._remaining_steps.clear()
            self._emit(self.fsm.abort(f"hold_cancelled:{task_id}"))
            self._emit(ev.HoldStateEvent(held=False, reason="cancelled", task_id=task_id, epoch=self.control_plane.current_epoch(task_id), completed_steps=len(released.completed_steps) if released else 0, next_step=""))
            return DispatchOutcome(status="aborted", state=self.fsm.state, action_id=task_id, message="hold_cancelled")

        obs: dict[str, Any] = dict(current_observation or {})
        if not obs and self.adapter is not None:
            win = self.adapter.get_active_window()
            obs = {"active_app": win.app_name, "window_title": win.window_title, "active_url": win.url}
        satisfied = step_satisfied_fn or (lambda _step, _obs: False)
        soft = self.control_plane.compute_soft_takeover_resume(obs, satisfied, task_id=task_id, expected_epoch=epoch)
        self._emit(ev.HoldStateEvent(held=False, reason="resumed", task_id=task_id, epoch=soft.epoch, completed_steps=len(snap.completed_steps) + len(soft.skipped_steps), next_step=str(soft.next_steps[0])[:160] if soft.next_steps else ""))
        pending_risk = self.fsm.pending_risk
        if self.pending_confirmation is not None and pending_risk in {RiskTier.RED, RiskTier.YELLOW}:
            assert pending_risk is not None
            pending = self.pending_confirmation
            new_app = self.control_plane.issue_approval(task_id=task_id, op="confirm_red", target=pending.plan.utterance, risk=pending_risk, scope=pending.probe.active_app or "desktop", pending_change=pending.plan.summary, precondition=pending.decision.reason)
            new_plan = pending.plan.model_copy(update={"action_id": new_app.approval_id})
            self.pending_confirmation = _rb.rebind_confirmation(pending, new_app, plan=new_plan, probe=pending.probe, step=self._pending_gated_step, pending_action=self._pending_direct_action)
            self._pending_approval_id = new_app.approval_id
            self._emit(self.fsm.resume_from_hold(explicit_user_resume=True, action_id=new_app.approval_id, risk=pending_risk, reason="user_resume_gated"))
            self._emit(new_app.to_plan_card_event())
            return DispatchOutcome(status="awaiting_confirm", state=self.fsm.state, action_id=new_app.approval_id, message="resumed_to_confirm")
        self._remaining_steps = list(soft.next_steps)
        self._emit(self.fsm.resume_from_hold(explicit_user_resume=True, action_id=task_id, reason="user_resume"))
        if not soft.next_steps:
            self._emit(self.fsm.complete("soft_takeover_complete"))
            return DispatchOutcome(status="executed", state=self.fsm.state, action_id=task_id, message="soft_takeover_all_steps_satisfied")
        # No active worker owns _remaining_steps after a hold resume; return to IDLE so FSM never wedges in EXECUTING.
        self._emit(self.fsm.complete("soft_takeover_resumed"))
        return DispatchOutcome(
            status="executed", state=self.fsm.state, action_id=task_id,
            message=f"resumed:{len(soft.next_steps)}_remaining:{len(soft.skipped_steps)}_skipped",
        )

    def revise_pending_plan(
        self, task_id: str, epoch: int, slot: RevisionSlot, value: str, *, now_ms: int | None = None
    ) -> PlanRevisionResult:
        """Edit one slot of a pending approval in-place, bumping epoch and emitting updated ``PlanCardEvent``."""
        if slot == "target" and self._pending_direct_action is not None:
            raise ValueError("Cannot revise target on a coordinate-bound direct action; cancel and re-issue instead")
        if slot == "pending_change" and _rtr.is_denied_shell_text(value):
            raise ValueError("Blocked by DENY_TEXT safety rule")
        rev = self.control_plane.revise_plan(task_id, epoch, slot, value, now_ms=now_ms)
        if self._pending_gated_step is not None and slot == "target" and hasattr(self._pending_gated_step, "target_ref"):
            self._pending_gated_step.target_ref = value
        if self.pending_confirmation is not None:
            pending = self.pending_confirmation
            if slot == "pending_change" and self._pending_direct_action is not None:
                self._pending_direct_action = _ws.apply_revised_visual_text(self._pending_direct_action, value)
                _ws.learn_from_reply_edit(value, original_draft=pending.plan.summary, active_app=pending.probe.active_app, goal=pending.plan.utterance, blindfolded=pending.decision.blocked_by_blindfold)
            new_probe = pending.probe.model_copy(update={"active_app": value}) if slot == "scope" else pending.probe
            new_plan = pending.plan.model_copy(update={"action_id": rev.approval.approval_id, "summary": value if slot == "pending_change" else pending.plan.summary})
            self.pending_confirmation = _rb.rebind_confirmation(pending, rev.approval, plan=new_plan, probe=new_probe, step=self._pending_gated_step, pending_action=self._pending_direct_action)
        self._pending_approval_id = rev.approval.approval_id
        if self.fsm.state == DaemonState.AWAITING_CONFIRM:
            self.fsm.active_action_id = rev.approval.approval_id
        self._emit(rev.plan_card)
        return rev

    def handle_dictation(self, text: str, *, stt_ms: float = 0.0) -> DispatchOutcome:
        """Inject dictated text cleanly through ``OSAdapter.inject_text``."""
        cleaned = text.strip()
        if not cleaned:
            return DispatchOutcome(status="noop", state=self.fsm.state, tier="dictation")
        started = time.perf_counter()
        if self.dry_run:
            res = AdapterResult(ok=True, code="dry_run", message=f"[dry-run] dictate: {cleaned}")
        elif self.adapter is None:
            res = AdapterResult(ok=False, code="missing_adapter", message="No OSAdapter configured")
        else:
            res = self.adapter.inject_text(cleaned)
        exec_ms = (time.perf_counter() - started) * 1000.0
        total_ms = stt_ms + exec_ms
        self.latency_logger.log(stage="dictation", utterance=cleaned, tier=ExecutionTier.DICTATION.value, total_ms=total_ms, stt_ms=stt_ms, exec_ms=exec_ms)
        return DispatchOutcome(status="dictated" if res.ok else "rejected", state=self.fsm.state, tier=ExecutionTier.DICTATION.value, message=res.message, result=res, total_ms=total_ms)

    def _pause_for_confirmation(self, plan: ActionPlan, decision: _rtr.SafetyDecision, probe: ContextProbe, *, trigger_source: TriggerSource, stt_ms: float, router_ms: float, started: float, target_bounds: ScreenRect | None = None) -> DispatchOutcome:
        return _hd.pause_for_confirmation(self, plan, decision, probe, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started, target_bounds=target_bounds)

    def _run_live_agent(self, utterance: str, probe: ContextProbe, *, tier: ExecutionTier, trigger_source: TriggerSource, stt_ms: float, router_ms: float, started: float, human_approved: bool = False, action_id: str | None = None) -> DispatchOutcome:
        return _hd.run_live_agent_controlled(self, utterance, probe, tier=tier, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started, human_approved=human_approved, action_id=action_id)

    def _execute_verified_plan(self, plan: ActionPlan, *, risk: RiskTier, human_approved: bool, stt_ms: float, router_ms: float, started: float, stage: str, probe: ContextProbe | None = None) -> DispatchOutcome:
        return _hd.execute_verified_plan(self, plan, risk=risk, human_approved=human_approved, stt_ms=stt_ms, router_ms=router_ms, started=started, stage=stage, probe=probe)

    def _finish_routing(self, *, status: Literal["rejected", "escalated", "aborted"], reason: str, utterance: str, tier: str, stt_ms: float, router_ms: float, started: float, stage: str, decision: _rtr.SafetyDecision | None = None, plan: ActionPlan | None = None) -> DispatchOutcome:
        return _hd.finish_routing(self, status=status, reason=reason, utterance=utterance, tier=tier, stt_ms=stt_ms, router_ms=router_ms, started=started, stage=stage, decision=decision, plan=plan)

    def _dispatch_fastpath(self, plan: ActionPlan, probe: ContextProbe, cleaned: str, trigger_source: TriggerSource, stt_ms: float, t_route: float, started: float) -> DispatchOutcome:
        return _hd.dispatch_fastpath(self, plan, probe, cleaned, trigger_source, stt_ms, t_route, started)

    def _dispatch_systemone(self, probe: ContextProbe, cleaned: str, trigger_source: TriggerSource, stt_ms: float, t_route: float, started: float) -> DispatchOutcome:
        return _hd.dispatch_systemone(self, probe, cleaned, trigger_source, stt_ms, t_route, started)

    def on_utterance(
        self, text: str, trigger_source: TriggerSource = TriggerSource.VOICE, *, stt_ms: float = 0.0
    ) -> DispatchOutcome:
        """Route and execute (or pause for confirmation) a finalized utterance."""
        if (watch_out := _st_tr.handle_watch_rule_precheck(self, text, trigger_source, stt_ms=stt_ms)) is not None:
            return watch_out
        pre_out, pre_text, skip_fastpath = _fe.handle_discourse_precheck(self, text, trigger_source, stt_ms=stt_ms)
        if pre_out is not None:
            return pre_out
        cleaned, _had_goodbye = (pre_text.strip(), False) if skip_fastpath else _hd.normalize_utterance_text(pre_text, trigger_source)
        if not cleaned:
            if _had_goodbye and self.fsm.state == DaemonState.EXECUTING:
                self.on_abort("user_done")
                return DispatchOutcome(status="aborted", state=self.fsm.state, message="Stopped")
            if self.fsm.state == DaemonState.ARMED:
                self._emit(self.fsm.complete("empty_utterance"))
            return DispatchOutcome(status="noop", state=self.fsm.state)
        if self.fsm.state == DaemonState.DICTATING:
            if cleaned.lower() in _DICTATION_STOP_PHRASES:
                self.stop_dictating()
                return DispatchOutcome(status="aborted", state=self.fsm.state, tier="dictation")
            return self.handle_dictation(cleaned, stt_ms=stt_ms)
        if self.fsm.state == DaemonState.AWAITING_CONFIRM:
            if self.pending_confirmation is not None:
                conf_match = _rtr.evaluate_discourse(cleaned, state=DaemonState.AWAITING_CONFIRM, trigger_source=trigger_source)
                if conf_match.intent == _rtr.DiscourseIntent.CONFIRM_YES:
                    return self.confirm_red(self.pending_confirmation.action_id, approved=True)
                if conf_match.intent == _rtr.DiscourseIntent.CONFIRM_NO:
                    return self.confirm_red(self.pending_confirmation.action_id, approved=False)
            return DispatchOutcome(status="awaiting_confirm", state=self.fsm.state, action_id=self.fsm.active_action_id, message="Explicit confirmation required before accepting new utterances")
        if self.fsm.state == DaemonState.HELD:
            return DispatchOutcome(status="rejected", state=self.fsm.state, action_id=self.fsm.active_action_id, message="held_by_user")

        started = time.perf_counter()
        effective_source = trigger_source
        lock = getattr(self, "_state_lock", None)
        if lock is None:
            lock = self._state_lock = threading.RLock()
        with lock:
            if self.fsm.state == DaemonState.ROUTING:
                pos = self.task_queue.enqueue(cleaned, effective_source)
                self._emit(ev.StatusUpdateEvent(phase="thinking", detail=f"Queued (#{pos}): {cleaned[:52]}"))
                return DispatchOutcome(status="executed", state=self.fsm.state, tier="queue", message=f"Queued (#{pos}): {cleaned}")
            if self.fsm.state == DaemonState.ARMED and trigger_source == TriggerSource.VOICE and self._armed_trigger is not None:
                effective_source = self._armed_trigger
            if self.fsm.state == DaemonState.IDLE:
                self._emit(self.fsm.arm(effective_source, reason=f"utterance:{effective_source}"))
            if self.fsm.state == DaemonState.ARMED:
                self._armed_trigger = None
                self._emit(self.fsm.begin_routing("utterance_received"))
            elif self.fsm.state == DaemonState.EXECUTING:
                if (queued_body := _tq.extract_queue_prefix(cleaned)) is not None:
                    pos = self.task_queue.enqueue(queued_body, effective_source)
                    self._emit(ev.StatusUpdateEvent(phase="acting", detail=f"Queued (#{pos}): {queued_body[:52]}"))
                    return DispatchOutcome(status="executed", state=self.fsm.state, tier="queue", message=f"Queued (#{pos}): {queued_body}")
                if self.agent_loop is not None:
                    self.agent_loop.steerer.steering_history.append(cleaned)
                    self.agent_loop.steerer.cancelled_event.set()
                self._emit(self.fsm.steer_mid_task("spoken_steer"))

        if not self._draining_queue and self._pending_question is None and not skip_fastpath:
            cleaned, cowork = _st_tr.extract_and_register_cowork(self, cleaned)
            if cowork is not None and (cowork.user_region is not None or cowork.draft_only):
                skip_fastpath = True
            split_items = _tq.split_queued_tasks(cleaned) if cowork is None else [cleaned]
            if len(split_items) >= 2:
                cleaned = split_items[0]
                queued_n = self.task_queue.start_batch(split_items[1:], effective_source)
                self._emit(ev.StatusUpdateEvent(phase="thinking", detail=f"Queue 1/{queued_n + 1} · {cleaned[:52]}"))

        probe = self._build_probe(cleaned, effective_source)
        if self._pending_question is not None and self._pending_question.pause is not None:
            resumed = _vp.answer(self, self._pending_question, cleaned, probe, started=started, stt_ms=stt_ms)
            if resumed is not None:
                if resumed.status == "executed" and self._pending_question is None and len(self.task_queue):
                    return self._drain_task_queue(resumed)
                return resumed
        t_route = time.perf_counter()
        if not skip_fastpath and getattr(self._pending_question, "mode", None) != "teach":
            if (pref_out := _opv.try_dispatch_overlay_pref(self, cleaned, stt_ms=stt_ms, t_route=t_route, started=started)) is not None:
                return pref_out
            if (style_msg := _ws.try_apply_voice_style_rule(cleaned)) is not None:
                self._emit(self.fsm.complete("style_rule_saved"))
                self._emit(ev.ActionResultEvent(action_id=f"style-{int(time.time() * 1000)}", status="ok", message=style_msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, (time.perf_counter() - started) * 1000.0)))
                return DispatchOutcome(status="executed", state=self.fsm.state, tier="tier0", message=style_msg, total_ms=(time.perf_counter() - started) * 1000.0)
        if (pq := self._pending_question) is not None:
            self._pending_question = None
            if (time.monotonic() - pq.asked_at) <= 90.0:
                cancel_plan = _rtr.match_tier0(cleaned, trigger_source=effective_source)
                if not (cancel_plan is not None and cancel_plan.steps and all(s.kind == ActionKind.CANCEL for s in cancel_plan.steps)):
                    pq_out, cleaned, skip_fastpath = _st.resolve_pending_question_reply(self, pq, cleaned, probe, stt_ms=stt_ms, started=started)
                    if pq_out is not None:
                        return pq_out
        orig_cleaned = cleaned
        cleaned, skip_fastpath = _re.apply_repeat_precheck(self.repeat_tracker, cleaned, probe, skip_fastpath=skip_fastpath, has_agent_loop=self.agent_loop is not None, learning_runtime=self.learning_runtime, emit=self._emit, config=self.config)
        self._last_prepared_turn = _v36.prepare_turn_v36(self.learning_runtime, orig_cleaned, probe)
        t_route = time.perf_counter()
        out: DispatchOutcome
        if not skip_fastpath and (why_out := _hd.dispatch_whyline_query(self, cleaned, stt_ms=stt_ms, t_route=t_route, started=started)) is not None:
            out = why_out
        elif not skip_fastpath and (ui_out := _st.try_dispatch_self_ui_or_teach(self, cleaned, probe, stt_ms=stt_ms, t_route=t_route, started=started)) is not None:
            out = ui_out
        elif not skip_fastpath and (plan := _fg.match_fastpath_for_probe(self.action_memory, cleaned, probe, macros=self.macros, apps=self.apps, trigger_source=effective_source, min_score=float(self.config.router.tier0_rapidfuzz_min))) is not None:
            out = self._dispatch_fastpath(plan, probe, cleaned, effective_source, stt_ms, t_route, started)
        else:
            out = self._dispatch_systemone(probe, cleaned, effective_source, stt_ms, t_route, started)
        if out.status in {"executed", "rejected"}:
            self.repeat_tracker.record(orig_cleaned, app_id=probe.active_app, tier=out.tier, message=out.message, prepared_turn=self._last_prepared_turn)
        if self.learning_runtime is not None and self._last_prepared_turn is not None:
            _v36.record_turn_outcome_v36(self.learning_runtime, self._last_prepared_turn, _v36.build_turn_outcome_from_dispatch(out, probe, self._last_prepared_turn, config=self.config), self._emit)
        if not self._draining_queue and out.status == "executed" and self.fsm.state == DaemonState.IDLE and self._pending_question is None and len(self.task_queue) > 0:
            return self._drain_task_queue(out)
        self.task_queue.reset_if_empty()
        return out

    def enqueue_tasks(self, texts: Sequence[str], trigger_source: TriggerSource = TriggerSource.TYPED) -> int:
        """Queue one or more tasks to run sequentially after any active task completes."""
        return self.task_queue.enqueue_many(texts, trigger_source)

    def _drain_task_queue(self, last_out: DispatchOutcome) -> DispatchOutcome:
        self._draining_queue = True
        final_out = last_out
        try:
            while self._pending_question is None and self.fsm.state == DaemonState.IDLE and (nxt := self.task_queue.pop_next()) is not None:
                item, idx, total = nxt
                self._emit(ev.StatusUpdateEvent(phase="thinking", detail=f"Queue {idx}/{total} · {item.text[:52]}"))
                final_out = self.on_utterance(item.text, item.trigger_source)
                if final_out.status in {"aborted", "awaiting_confirm"} or self.fsm.state != DaemonState.IDLE:
                    break
        finally:
            self._draining_queue = False
            self.task_queue.reset_if_empty()
        return final_out

    def record_v36_override(self, reason: str, chord: str, *, blindfold_active: bool = False) -> list[Any]:
        return _v36.handle_override_v36(self.learning_runtime, reason, chord, self._last_prepared_turn, self._emit, blindfold_active=blindfold_active)
    def confirm_red(self, action_id: str, *, approved: bool, epoch: int | None = None, now_ms: int | None = None) -> DispatchOutcome:
        out = _hd.handle_confirm_red(self, action_id, approved=approved, epoch=epoch, now_ms=now_ms)
        if approved and out.status == "executed" and self.fsm.state == DaemonState.IDLE and self._pending_question is None and len(self.task_queue) > 0 and not self._draining_queue:
            return self._drain_task_queue(out)
        return out


__all__ = ["DispatchOutcome", "HeadlessDaemon", "KeytermTarget", "LatencyLogger", "LatencyRecord", "PendingConfirmation", "PendingQuestion", "current_rss_mb"]
