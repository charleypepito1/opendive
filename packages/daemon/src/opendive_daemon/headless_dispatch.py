"""Routing, confirmation, control-plane approval, and plan execution helpers for ``HeadlessDaemon``."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import re
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import opendive_router as _rtr
from opendive_daemon import dispatch_helpers as _dh
from opendive_daemon import fastpath_guards as _fg
from opendive_daemon import red_binding as _rb
from opendive_daemon import task_continuation as _tc
from opendive_daemon.agent_backends import AgentRunResult, dispatch_mcp_step
from opendive_daemon.cli import execute_plan
from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_daemon.form_executor import try_execute_fastpath_via_bridge
from opendive_daemon.human_tone import format_thinking_status
from opendive_daemon.red_binding import BoundConfirmation as _BoundConfirmation
from opendive_daemon.red_binding import PendingDirectAction
from opendive_daemon.red_binding import approval_param_hash as _approval_param_hash
from opendive_daemon.repeat_escalation import strip_retry_header
from opendive_daemon.self_ui_and_teach import ensure_teach_option
from opendive_daemon.speculative_capture import CapturePermissionError
from opendive_daemon.substrate import build_whyline_response, is_whyline_query
from opendive_daemon.verification import OutcomeCode
from opendive_mcp.planner_llm import PlannerStep
from opendive_os import AdapterResult
from opendive_protocol import events as ev
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe
from opendive_protocol.events import DaemonState, ExecutionTier, RiskTier, TriggerSource
from opendive_router import safety_gate as _sg
from opendive_router.tier0_fastpath import find_fuzzy_launch_ties

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

_MCP_KINDS = frozenset({ActionKind.MCP_DESKTOP, ActionKind.MCP_BROWSER, ActionKind.VISION_GROUND})
VOICE_TRIGGER_SOURCES = frozenset({TriggerSource.VOICE, TriggerSource.CLAP, TriggerSource.HOTKEY, TriggerSource.WAKEWORD})
_EXPLICIT_TRIGGERS = frozenset({TriggerSource.HOTKEY, TriggerSource.CLAP, TriggerSource.TYPED, TriggerSource.CLI})
_STANDALONE_GOODBYE_RE = re.compile(r"^(?:thank\s+you(?:\s+(?:very\s+much|so\s+much))?|thanks(?:\s+a\s+lot)?|merci(?:\s+(?:beaucoup|bien))?)[.!?\s]*$", flags=re.IGNORECASE)

def _clear_pending(daemon: HeadlessDaemon) -> None:
    daemon.pending_confirmation = daemon._pending_gated_step = daemon._pending_direct_action = daemon._pending_approval_id = None

def normalize_utterance_text(text: str, trigger_source: TriggerSource) -> tuple[str, bool]:
    """Strip trailing EN/FR goodbye cues ONLY for voice triggers, preserving typed/CLI literals."""
    if trigger_source in VOICE_TRIGGER_SOURCES:
        if _STANDALONE_GOODBYE_RE.match(text.strip()):
            return ("", True)
        from opendive_audio.speech_branch import strip_goodbye_word
        from opendive_router.tier0_bilingual import strip_bilingual_goodbye

        cleaned, stripped = strip_goodbye_word(text)
        return (cleaned, True) if stripped else strip_bilingual_goodbye(text, trigger_source=trigger_source)
    return (text.strip(), False)

def pause_for_confirmation(
    daemon: HeadlessDaemon, plan: ActionPlan, decision: _rtr.SafetyDecision, probe: ContextProbe, *,
    trigger_source: TriggerSource, stt_ms: float, router_ms: float, started: float,
    target_bounds: ev.ScreenRect | None = None, pending_step: PlannerStep | None = None,
    pending_action: PendingDirectAction | None = None, verified_evidence: str = "", from_agent: bool = False,
    continuation: Any | None = None,
) -> DispatchOutcome:
    """Pause FSM in ``AWAITING_CONFIRM``, issue a one-use approval, and emit HUD confirm/plan cards."""
    risk = RiskTier.RED if decision.risk == RiskTier.RED else RiskTier.YELLOW
    daemon._emit(daemon.fsm.request_confirmation(plan.action_id, risk, reason=decision.reason))
    first_step = plan.steps[0] if plan.steps else None
    target_bounds = target_bounds or (first_step.target_bounds if first_step else None)
    op = getattr(pending_step, "action", None) or (pending_action.kind if pending_action else None) or (first_step.kind.value if first_step else "execute")
    target = getattr(pending_step, "target_ref", None) or (pending_action.label if pending_action and pending_action.label else None) or (first_step.target if first_step else plan.utterance)
    ttl_ms = _tc.MULTI_STEP_APPROVAL_TTL_MS if (risk == RiskTier.RED and isinstance(continuation, _tc.VisualContinuationState) and (continuation.batch_goal or len(continuation.plan_steps) >= 2)) else None
    approval = daemon.control_plane.issue_approval(task_id=plan.action_id, op=str(op), target=str(target), risk=risk, precondition=decision.reason, ttl_ms=ttl_ms, scope=probe.active_app or "desktop", pending_change=plan.summary, verified_evidence=verified_evidence, approval_id=plan.action_id)
    action_json = pending_action.model_dump_json() if pending_action is not None else None
    # ControlPlane's default hash is truncated. Bind the full digest before publishing the card.
    approval.params_hash = _approval_param_hash(plan.summary, target_bounds, probe, action_json)
    daemon.pending_confirmation = _BoundConfirmation(
        plan.action_id, plan, decision, probe, trigger_source, stt_ms, router_ms, target_bounds,
        approval.params_hash, plan.model_dump_json(), (approval.op, approval.target, approval.scope, approval.pending_change),
        approval.epoch, pending_step.model_dump_json() if pending_step else None, from_agent, action_json, approval.task_id, continuation,
    )
    daemon._pending_gated_step, daemon._pending_direct_action = pending_step, pending_action
    daemon._active_task_id, daemon._pending_approval_id = plan.action_id, approval.approval_id
    daemon._emit(ev.ConfirmRequestEvent(action_id=plan.action_id, risk="red" if risk == RiskTier.RED else "yellow", title=f"Confirm {risk.value} action", summary=plan.summary, details=decision.reason, countdown_ms=decision.veto_countdown_ms, target_bounds=target_bounds))
    if risk == RiskTier.RED:
        daemon._emit(approval.to_plan_card_event())
    total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
    daemon.latency_logger.log(stage="awaiting_confirm", utterance=plan.utterance, tier=plan.tier.value, total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms)
    return DispatchOutcome(status="awaiting_confirm", state=daemon.fsm.state, action_id=plan.action_id, tier=plan.tier.value, message=decision.reason, decision=decision, plan=plan, total_ms=total_ms)

def execute_gated_step_direct(daemon: HeadlessDaemon, pending: _BoundConfirmation, gated_step: PlannerStep, *, started: float, task_id: str | None = None) -> DispatchOutcome:
    """Execute one approved RED ``PlannerStep`` directly without restarting ``run_task()`` from step 1."""
    assert daemon.agent_loop is not None
    loop, eff_task_id = daemon.agent_loop, task_id or pending.task_id or pending.action_id
    daemon._emit(daemon.fsm.begin_executing(pending.action_id, risk=RiskTier.RED, human_approved=True))
    if daemon.input_guard is not None:
        daemon.input_guard.activate(grace_ms=900.0)
    t_exec = time.perf_counter()
    try:
        if daemon.execution_mode == ev.ExecutionMode.DRY_RUN:
            ok, msg, step_tier = True, f"[dry-run] Would {gated_step.action} {gated_step.target_ref}", pending.plan.tier
        else:
            async def _dispatch_once() -> tuple[bool, str, ExecutionTier]:
                obs = await loop.observe(pending.probe)
                if gated_step.target_ref:
                    elem = obs.snapshot.resolve_target(gated_step.target_ref)
                    if not elem or not elem.enabled or (elem.bounds and pending.target_bounds and elem.bounds != pending.target_bounds):
                        return False, "approval_target_changed", pending.plan.tier
                    label = (elem.label or gated_step.target_ref)[:48]
                    if pending.plan.summary != f"Confirm irreversible action: {gated_step.action} {label}":
                        return False, "approval_target_changed", pending.plan.tier
                pw = await loop._ensure_playwright() if (obs.source == "dom" or gated_step.action == "navigate") else None
                ocu = await loop._ensure_ocu()
                if daemon.fsm.state != DaemonState.EXECUTING or not daemon.control_plane.is_epoch_current(eff_task_id, pending.epoch) or (obs.owner_app and obs.owner_app != pending.probe.active_app):
                    return False, "approval_target_changed", pending.plan.tier
                return await dispatch_mcp_step(gated_step, pending.probe, obs, daemon.execution_mode, ocu=ocu, playwright=pw)
            ok, msg, step_tier = _dh.run_coro_sync(_dispatch_once())
    finally:
        if daemon.input_guard is not None:
            daemon.input_guard.deactivate()

    exec_ms, total_ms = (time.perf_counter() - t_exec) * 1000.0, pending.stt_ms + (time.perf_counter() - started) * 1000.0
    if daemon.fsm.state != DaemonState.EXECUTING:
        return DispatchOutcome(status="aborted", state=daemon.fsm.state, action_id=pending.action_id, tier=step_tier.value, message="paused_or_aborted_during_execution", plan=pending.plan, total_ms=total_ms)
    daemon.recent_actions.append(msg)
    if ok:
        daemon.control_plane.record_completed_step(eff_task_id, msg)
    daemon._emit(daemon.fsm.complete("executed_red_step"))
    daemon._emit(ev.ActionResultEvent(action_id=pending.action_id, status="ok" if ok else "error", message=msg, tier=step_tier, latency_ms=max(0.0, total_ms)))
    daemon.latency_logger.log(stage="executed_red_approved", utterance=pending.plan.utterance, tier=step_tier.value, total_ms=total_ms, stt_ms=pending.stt_ms, router_ms=pending.router_ms, exec_ms=exec_ms)
    return DispatchOutcome(status="executed" if ok else "rejected", state=daemon.fsm.state, action_id=pending.action_id, tier=step_tier.value, message=msg, plan=pending.plan, total_ms=total_ms)

def handle_confirm_red(daemon: HeadlessDaemon, action_id: str, *, approved: bool, epoch: int | None = None, now_ms: int | None = None) -> DispatchOutcome:
    """Redeem one-use epoch-bound RED approval via ``ActuatorGate`` and execute the gated step directly."""
    started, cp = time.perf_counter(), daemon.control_plane
    approval, pending = cp.get_approval(action_id), daemon.pending_confirmation
    if approval and (approval.redeemed or (daemon._pending_approval_id != action_id and not cp.is_epoch_current(approval.task_id, approval.epoch))):
        cp.gate.authorize(approval.task_id, approval.epoch, approval.op, approval.target, approval_id=action_id, requires_approval=True, now_ms=now_ms, redeem=False)
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=action_id, message="approval_already_redeemed" if approval.redeemed else "epoch_stale")
    if daemon.fsm.state != DaemonState.AWAITING_CONFIRM or not isinstance(pending, _BoundConfirmation) or pending.action_id != action_id:
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=action_id, message="No matching pending confirmation for action_id")

    if not approved:
        _clear_pending(daemon)
        cp.cancel_task(approval.task_id if approval else pending.action_id, reason="red_rejected")
        daemon._emit(daemon.fsm.abort(f"red_rejected:{action_id}"))
        daemon.latency_logger.log(stage="red_rejected", utterance=pending.plan.utterance, tier=pending.plan.tier.value, total_ms=(time.perf_counter() - started) * 1000.0)
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=action_id, tier=pending.plan.tier.value, message="red_rejected_by_user", plan=pending.plan)

    def reject(reason: str) -> DispatchOutcome:
        if reason != "held_by_user":
            _clear_pending(daemon)
            cp.cancel_task(approval.task_id if approval else action_id, reason=reason)
            daemon._emit(daemon.fsm.abort(reason))
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=action_id, message=reason)

    plan, step, p_act = pending.plan.model_copy(deep=True), daemon._pending_gated_step, daemon._pending_direct_action
    if not approval or not approval.params_hash or approval.epoch != pending.epoch or plan.model_dump_json() != pending.plan_json:
        return reject("approval_required")
    if pending.card != (approval.op, approval.target, approval.scope, approval.pending_change):
        return reject("approval_required")
    if (step is not None and not isinstance(step, PlannerStep)) or (step.model_dump_json() if step else None) != pending.step_json:
        return reject("approval_required")
    if (p_act is not None and not isinstance(p_act, PendingDirectAction)) or (p_act.model_dump_json() if p_act else None) != pending.pending_action_json:
        return reject("approval_required")
    if pending.from_agent and ((step is None and p_act is None) or daemon.agent_loop is None or (step is not None and step.action == "vision_fallback")):
        return reject("missing_pending_step")
    try:
        probe = pending.probe.model_copy(deep=True)
        if daemon.adapter is not None:
            win = daemon.adapter.get_active_window()
            if "opendive" in (win.app_name or "").lower():
                from opendive_os.native_actions import restore_non_hud_focus

                if restore_non_hud_focus(preferred_app=pending.probe.active_app):
                    win = daemon.adapter.get_active_window()
            win_title = (
                pending.probe.active_window_title
                if (
                    win.os_name == "darwin"
                    and win.app_name == pending.probe.active_app
                    and not win.window_title
                    and pending.probe.active_window_title
                    and pending.probe.active_url is None
                )
                else win.window_title
            )
            probe.active_app, probe.active_window_title, probe.active_url = win.app_name, win_title, win.url
    except Exception:
        return reject("approval_target_unavailable")
    redactor_ready = bool(getattr(daemon.agent_loop, "visual_redactor_ready", False))
    bf_cfg = _sg.blindfold_config_from_config(daemon.config, redactor_ready=redactor_ready)
    decision = _rtr.check_plan_safety(plan, probe, daemon.config.safety, blindfold_cfg=bf_cfg, human_approved=True)
    digest = _approval_param_hash(plan.summary, pending.target_bounds, probe, pending.pending_action_json)
    if digest != pending.approval_param_hash or probe != pending.probe:
        return reject("approval_target_changed")
    gate_dec = cp.gate.authorize(approval.task_id, approval.epoch if epoch is None else epoch, op=approval.op, target=approval.target, params_hash=digest, blindfold_blocked=decision.blocked_by_blindfold, approval_id=action_id, requires_approval=True, risk=RiskTier.RED, now_ms=now_ms, redeem=True)
    if not gate_dec.allowed or not decision.accepted:
        return reject(gate_dec.reason_code if not gate_dec.allowed else decision.reason)
    _clear_pending(daemon)
    if pending.step_json:
        return execute_gated_step_direct(daemon, replace(pending, plan=plan, probe=probe), PlannerStep.model_validate_json(pending.step_json), started=started, task_id=approval.task_id)
    if pending.pending_action_json:
        return _rb.execute_pending_direct_action(daemon, replace(pending, plan=plan, probe=probe), PendingDirectAction.model_validate_json(pending.pending_action_json), started=started, task_id=approval.task_id)
    return daemon._execute_verified_plan(plan, risk=RiskTier.RED, human_approved=True, stt_ms=pending.stt_ms, router_ms=pending.router_ms, started=started, stage="executed_red_approved", probe=probe)
def run_live_agent_controlled(
    daemon: HeadlessDaemon, utterance: str, probe: ContextProbe, *, tier: ExecutionTier,
    trigger_source: TriggerSource, stt_ms: float, router_ms: float, started: float,
    human_approved: bool = False, action_id: str | None = None, continuation: Any | None = None,
) -> DispatchOutcome:
    """Run ``daemon.agent_loop`` under ``ControlPlane`` epochs, capturing gated steps & HOLD cleanly."""
    assert daemon.agent_loop is not None
    resolved_id = action_id or daemon.fsm.active_action_id or f"agt-{uuid4().hex[:12]}"
    daemon._active_task_id = resolved_id
    ep = daemon.control_plane.begin_task(resolved_id)
    if daemon.fsm.state in {DaemonState.ROUTING, DaemonState.AWAITING_CONFIRM}:
        daemon._emit(daemon.fsm.begin_executing(resolved_id, risk=RiskTier.RED if human_approved else RiskTier.GREEN, human_approved=human_approved))
    if daemon.input_guard is not None:
        daemon.input_guard.activate(grace_ms=900.0 if human_approved else 350.0)
    active_fut: concurrent.futures.Future[Any] | None = None

    def _register_future(fut: concurrent.futures.Future[Any]) -> None:
        nonlocal active_fut
        active_fut = daemon._active_future = fut
        if not daemon.control_plane.is_epoch_current(resolved_id, ep.epoch):
            fut.cancel()

    try:
        run_kw: dict[str, Any] = {"mode": daemon.execution_mode, "abort_check": lambda: daemon.fsm.state != DaemonState.EXECUTING or not daemon.control_plane.is_epoch_current(resolved_id, ep.epoch), "human_approved": human_approved}
        if continuation is not None:
            run_kw["continuation"] = continuation
        coro = (
            daemon.agent_loop.run_qa(utterance, probe, guide_highlight=(daemon.execution_mode == ev.ExecutionMode.GUIDE))
            if tier == ExecutionTier.QA
            else daemon.agent_loop.run_task(utterance, probe, **run_kw)
        )
        res: AgentRunResult = _dh.run_coro_sync(coro, on_future=_register_future)
    except CapturePermissionError:
        res = AgentRunResult(status="blocked", message="capture_permission_denied", tier=tier)
    except (asyncio.CancelledError, concurrent.futures.CancelledError):
        res = AgentRunResult(status="aborted", message="Aborted by user", tier=tier, steps_taken=0, history=[])
    finally:
        if active_fut is not None and daemon._active_future is active_fut:
            daemon._active_future = None
        if daemon.input_guard is not None and daemon._active_task_id in {None, resolved_id}:
            daemon.input_guard.deactivate()

    for hist in res.history:
        daemon.control_plane.record_completed_step(resolved_id, hist)
    total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
    if res.status == "needs_confirmation" and daemon._active_task_id in {None, resolved_id}:
        if daemon.fsm.state == DaemonState.EXECUTING:
            daemon._emit(daemon.fsm.steer_mid_task("needs_red_confirm"))
        live_probe = probe.model_copy(deep=True)
        if daemon.adapter is not None:
            with contextlib.suppress(Exception):
                win = daemon.adapter.get_active_window()
                if win.app_name and "opendive" not in win.app_name.lower():
                    live_probe.active_app, live_probe.active_window_title, live_probe.active_url = win.app_name, win.window_title, win.url
        red_plan = _dh.build_escalated_plan(utterance, tier=res.tier, risk=RiskTier.RED, trigger_source=trigger_source, summary=res.message, requires_confirmation=True)
        dec = _rtr.SafetyDecision(accepted=False, risk=RiskTier.RED, requires_confirmation=True, veto_countdown_ms=None, reason=res.message, escalation_tier=res.tier, forced_red_override=True)
        return pause_for_confirmation(daemon, red_plan, dec, live_probe, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started, target_bounds=res.target_bounds, pending_step=res.pending_step, pending_action=res.pending_action, verified_evidence="; ".join(res.history[-3:]), from_agent=True, continuation=res.continuation)
    if daemon.fsm.state == DaemonState.HELD:
        return DispatchOutcome(status="aborted", state=daemon.fsm.state, action_id=resolved_id, tier=res.tier.value, message="held_by_user", total_ms=total_ms)
    if daemon.fsm.state == DaemonState.EXECUTING and daemon._active_task_id in {None, resolved_id}:
        daemon._emit(daemon.fsm.complete(res.status))
    if (res.status == "max_steps_exhausted" and isinstance(res.continuation, _tc.VisualContinuationState)
            and res.continuation.wall_clock_limit_s <= 0 and daemon.fsm.state == DaemonState.IDLE
            and daemon._active_task_id == resolved_id and daemon._suppress_abort_task_id != resolved_id):
        from opendive_daemon.vision_pause import offer
        message = offer(daemon, utterance, probe, res.continuation)
        return DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=resolved_id, tier=res.tier.value, message=message, total_ms=total_ms)
    if res.status == "ask_user" and daemon._active_task_id in {None, resolved_id}:
        from opendive_daemon.headless import PendingQuestion
        opts, clean_q = ensure_teach_option(res.question_options), strip_retry_header(utterance)
        daemon._pending_question = PendingQuestion(original_goal=clean_q, question=res.message, options=opts, asked_at=time.monotonic())
        daemon._emit(ev.QaAnswerEvent(query=f"Question · {clean_q}", answer=res.message, citations=list(opts), source="general", speaking_tts=False))
        daemon.recent_actions.append(res.message)
        return DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=resolved_id, tier=res.tier.value, message=res.message, total_ms=total_ms)
    superseded = daemon.fsm.state != DaemonState.IDLE or daemon._active_task_id not in {None, resolved_id} or daemon._suppress_abort_task_id == resolved_id
    if not (res.status == "aborted" and superseded):
        evt_status: Literal["ok", "cancelled", "rejected", "error"] = "ok" if res.status in {"ok", "dry_run"} else ("cancelled" if res.status == "aborted" else ("rejected" if res.status == "blocked" else "error"))
        cowork = getattr(daemon, "active_cowork", None)
        if cowork is not None:
            from opendive_daemon import session_triggers as _st_tr

            if (cowork.user_region is not None or cowork.draft_only) and evt_status == "ok":
                verified_detail = "Draft saved" if cowork.draft_only else "Done"
                daemon._emit(ev.StatusUpdateEvent(phase="cowork_verified", detail=verified_detail))
                _st_tr.clear_cowork(daemon, emit_end=False)
            else:
                _st_tr.clear_cowork(daemon, emit_end=(cowork.user_region is not None or cowork.draft_only))
        daemon._emit(ev.ActionResultEvent(action_id=resolved_id, status=evt_status, message=res.message, tier=res.tier, latency_ms=max(0.0, total_ms), model_calls=res.model_calls))
        daemon.recent_actions.append(res.message)
    out_status: Literal["executed", "rejected", "aborted"] = "executed" if res.status in {"ok", "dry_run"} else ("aborted" if res.status == "aborted" else "rejected")
    return DispatchOutcome(status=out_status, state=daemon.fsm.state, action_id=resolved_id, tier=res.tier.value, message=res.message, total_ms=total_ms)

def execute_verified_plan(
    daemon: HeadlessDaemon, plan: ActionPlan, *, risk: RiskTier, human_approved: bool,
    stt_ms: float, router_ms: float, started: float, stage: str, probe: ContextProbe | None = None,
) -> DispatchOutcome:
    """Execute a safety-verified Tier-0/1.5 plan or hand off MCP steps to ``LiveAgentLoop``."""
    if all(step.kind in _MCP_KINDS for step in plan.steps) and daemon.agent_loop is not None:
        return daemon._run_live_agent(plan.utterance, probe or daemon._build_probe(plan.utterance, plan.trigger_source), tier=plan.tier, trigger_source=plan.trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started, human_approved=human_approved, action_id=plan.action_id)
    daemon._active_task_id = plan.action_id
    daemon._emit(daemon.fsm.begin_executing(plan.action_id, risk=risk, human_approved=human_approved))
    t_exec = time.perf_counter()
    res = AdapterResult(ok=True, code="dry_run" if daemon.dry_run else "approved_handoff", message=f"Approved execution: {plan.summary}") if all(step.kind in _MCP_KINDS for step in plan.steps) else (try_execute_fastpath_via_bridge(daemon, plan, probe) or execute_plan(plan, daemon.adapter, dry_run=daemon.dry_run, on_event=daemon._emit))
    exec_ms, total_ms = (time.perf_counter() - t_exec) * 1000.0, stt_ms + (time.perf_counter() - started) * 1000.0
    if daemon.fsm.state != DaemonState.EXECUTING or (daemon._active_task_id is not None and daemon._active_task_id != plan.action_id):
        return DispatchOutcome(status="aborted", state=daemon.fsm.state, action_id=plan.action_id, tier=plan.tier.value, message="aborted_during_execution", result=res, plan=plan, total_ms=total_ms)
    daemon.recent_actions.append(plan.summary)
    if res.ok:
        daemon.action_memory.record(plan)
        daemon.control_plane.record_completed_step(plan.action_id, plan.summary)
    daemon._emit(daemon.fsm.complete("executed"))
    daemon._emit(ev.ActionResultEvent(action_id=plan.action_id, status="ok" if res.ok else "error", message=res.message, tier=plan.tier, latency_ms=total_ms, model_calls=0))
    daemon.latency_logger.log(stage=stage, utterance=plan.utterance, tier=plan.tier.value, total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms, exec_ms=exec_ms)
    return DispatchOutcome(status="executed" if res.ok else "rejected", state=daemon.fsm.state, action_id=plan.action_id, tier=plan.tier.value, message=res.message, result=res, plan=plan, total_ms=total_ms)

def finish_routing(
    daemon: HeadlessDaemon, *, status: Literal["rejected", "escalated", "aborted"], reason: str,
    utterance: str, tier: str, stt_ms: float, router_ms: float, started: float, stage: str,
    decision: _rtr.SafetyDecision | None = None, plan: ActionPlan | None = None,
) -> DispatchOutcome:
    """Complete a non-executing routing outcome, emit HUD result, and record telemetry."""
    daemon._emit(daemon.fsm.complete(reason))
    total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
    try:
        evt_tier = ExecutionTier(tier)
    except ValueError:
        evt_tier = ExecutionTier.TIER1
    if reason == "ESCALATE_SYSTEM1":
        from opendive_daemon.local_llm_manager import diagnose_router_readiness

        readiness = diagnose_router_readiness(daemon.config)
        hud_msg = f'Heard "{utterance}" - {readiness.title}. {readiness.action_hint}'.strip() if not readiness.ready else f'Heard "{utterance}" - add an AI router in Tray -> Setup, or try "open notepad" / "volume up"'
        evt_status: Literal["ok", "cancelled", "rejected", "error"] = "rejected"
    elif status == "escalated":
        hud_msg, evt_status = f'Heard "{utterance}" -> routed to {tier}', "ok"
    elif status == "aborted":
        hud_msg, evt_status = "Cancelled", "cancelled"
    else:
        hud_msg, evt_status = f'Heard "{utterance}" - {reason}', ("error" if stage == "error" else "rejected")
    daemon._emit(ev.ActionResultEvent(action_id=plan.action_id if plan is not None else f"route-{uuid4().hex[:8]}", status=evt_status, message=hud_msg, tier=evt_tier, latency_ms=max(0.0, total_ms)))
    daemon.latency_logger.log(stage=stage, utterance=utterance, tier=tier, total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms)
    return DispatchOutcome(status=status, state=daemon.fsm.state, action_id=plan.action_id if plan is not None else None, tier=tier, message=reason, decision=decision, plan=plan, total_ms=total_ms)

def dispatch_fastpath(
    daemon: HeadlessDaemon, plan: ActionPlan, probe: ContextProbe, cleaned: str,
    trigger_source: TriggerSource, stt_ms: float, t_route: float, started: float,
) -> DispatchOutcome:
    """Safety-check and dispatch a Tier-0 / Tier-1.5 fast-path ``ActionPlan``."""
    router_ms = (time.perf_counter() - t_route) * 1000.0
    if plan.steps and all(step.kind == ActionKind.CANCEL for step in plan.steps):
        return daemon._finish_routing(status="aborted", reason="cancelled", utterance=cleaned, tier=plan.tier.value, stt_ms=stt_ms, router_ms=router_ms, started=started, stage="cancelled", plan=plan)
    redactor_ready = bool(getattr(daemon.agent_loop, "visual_redactor_ready", False))
    bf_cfg = _sg.blindfold_config_from_config(daemon.config, redactor_ready=redactor_ready)
    decision = _rtr.check_plan_safety(plan, probe, daemon.config.safety, blindfold_cfg=bf_cfg)
    if decision.blocked_by_blindfold:
        return daemon._finish_routing(status="rejected", reason=decision.reason, utterance=cleaned, tier=plan.tier.value, stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected", decision=decision, plan=plan)
    if decision.risk in {RiskTier.RED, RiskTier.YELLOW}:
        return daemon._pause_for_confirmation(plan, decision, probe, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
    return daemon._execute_verified_plan(plan, risk=RiskTier.GREEN, human_approved=False, stt_ms=stt_ms, router_ms=router_ms, started=started, stage="executed")

def _pause_destructive_if_needed(
    daemon: HeadlessDaemon, probe: ContextProbe, cleaned: str, trigger_source: TriggerSource,
    stt_ms: float, router_ms: float, started: float,
) -> DispatchOutcome | None:
    destructive, rule_name = _rtr.is_destructive_utterance(cleaned)
    if not destructive:
        return None
    red_plan = _dh.build_escalated_plan(cleaned, tier=ExecutionTier.TIER2, risk=RiskTier.RED, trigger_source=trigger_source, summary=f"Destructive command ({rule_name}): {cleaned}", requires_confirmation=True)
    redactor_ready = bool(getattr(daemon.agent_loop, "visual_redactor_ready", False))
    bf_cfg = _sg.blindfold_config_from_config(daemon.config, redactor_ready=redactor_ready)
    decision = _rtr.check_plan_safety(red_plan, probe, daemon.config.safety, blindfold_cfg=bf_cfg)
    if decision.blocked_by_blindfold:
        return daemon._finish_routing(status="rejected", reason=decision.reason, utterance=cleaned, tier="system1", stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected", decision=decision, plan=red_plan)
    return daemon._pause_for_confirmation(red_plan, decision, probe, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)

def dispatch_whyline_query(daemon: HeadlessDaemon, cleaned: str, *, stt_ms: float, t_route: float, started: float) -> DispatchOutcome | None:
    """Answer deterministic EN / ``fr-CA`` 'why didn't it?' queries strictly from logged receipts."""
    if not is_whyline_query(cleaned):
        return None
    task_id = daemon._active_task_id or daemon.control_plane.active_task_id
    cp_rec = daemon.control_plane.why_didnt_it(task_id)
    if (cp_rec.outcome != "denied" or cp_rec.reason_code == "unknown") and task_id is not None:
        cp_rec = daemon.control_plane.why_didnt_it(None)
    cp_ok = cp_rec.outcome == "denied" and cp_rec.reason_code != "unknown"
    wl_rec: Any = None
    wl_log = getattr(daemon.agent_loop, "whyline_log", None) if daemon.agent_loop is not None else None
    if wl_log is not None:
        ok_outcomes = {OutcomeCode.VERIFIED_TRANSITION, OutcomeCode.ALREADY_TRUE}
        cands = ([wl_log.query_why_not(task_id)] if task_id else []) + list(reversed(wl_log.all_receipts()))
        wl_rec = next((c for c in cands if c.event_id != "wl-none" and c.outcome not in ok_outcomes and c.reason_code.value != "unknown"), None)
    chosen: Any = cp_rec if cp_ok else wl_rec
    if cp_ok and wl_rec is not None and (wl_rec.epoch, wl_rec.step_index) > (cp_rec.epoch, cp_rec.step_index):
        chosen = wl_rec
    found = chosen is not None
    qa_evt, card_evt, answer = build_whyline_response(
        query=cleaned, task_id=str(chosen.task_id) if found else (task_id or ""),
        epoch=int(chosen.epoch) if found else max(0, daemon.control_plane.current_epoch(task_id)),
        component=str(chosen.component) if found else "whyline",
        reason_code=str(getattr(chosen.reason_code, "value", chosen.reason_code)) if found else "unknown",
        evidence_fields=dict(chosen.evidence_fields) if found else {}, found=found,
    )
    router_ms, total_ms, aid = (time.perf_counter() - t_route) * 1000.0, stt_ms + (time.perf_counter() - started) * 1000.0, f"why-{uuid4().hex[:8]}"
    daemon._emit(qa_evt)
    daemon._emit(card_evt)
    if daemon.fsm.state != DaemonState.IDLE:
        daemon._emit(daemon.fsm.complete("whyline_answered"))
    daemon._emit(ev.ActionResultEvent(action_id=aid, status="ok", message=answer, tier=ExecutionTier.QA, latency_ms=max(0.0, total_ms)))
    daemon.latency_logger.log(stage="whyline_query", utterance=cleaned, tier=ExecutionTier.QA.value, total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms)
    return DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=aid, tier=ExecutionTier.QA.value, message=answer, total_ms=total_ms)

_is_screen_qa_utterance = _fg.is_screen_qa_utterance

def dispatch_systemone(
    daemon: HeadlessDaemon, probe: ContextProbe, cleaned: str, trigger_source: TriggerSource,
    stt_ms: float, t_route: float, started: float,
) -> DispatchOutcome:
    """Handle deterministic whyline queries, fuzzy launch ties, explicit-trigger fast handoff, and System-1 routing."""
    if (why_out := dispatch_whyline_query(daemon, cleaned, stt_ms=stt_ms, t_route=t_route, started=started)) is not None:
        return why_out
    ties = find_fuzzy_launch_ties(cleaned, macros=daemon.macros, apps=daemon.apps, trigger_source=trigger_source, min_score=float(daemon.config.router.tier0_rapidfuzz_min))
    if ties:
        router_ms = (time.perf_counter() - t_route) * 1000.0
        options = ", ".join(name for name, _ in ties[:4])
        return daemon._finish_routing(status="rejected", reason=f"Ambiguous app launch - did you mean {options}?", utterance=cleaned, tier=ExecutionTier.TIER0.value, stt_ms=stt_ms, router_ms=router_ms, started=started, stage="clarification_needed")

    explicit_trigger = trigger_source in _EXPLICIT_TRIGGERS
    redactor_ready = bool(getattr(daemon.agent_loop, "visual_redactor_ready", False))
    blindfolded = _sg.check_blindfold(probe, _sg.blindfold_config_from_config(daemon.config, redactor_ready=redactor_ready)).blocked
    if explicit_trigger and daemon.config.router.skip_systemone_on_explicit_trigger and daemon.agent_loop is not None:
        router_ms = (time.perf_counter() - t_route) * 1000.0
        if blindfolded:
            return daemon._finish_routing(status="rejected", reason="sensitive_app_blindfold", utterance=cleaned, tier="system1", stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected")
        if (paused := _pause_destructive_if_needed(daemon, probe, cleaned, trigger_source, stt_ms, router_ms, started)) is not None:
            return paused
        is_qa = _is_screen_qa_utterance(cleaned)
        daemon._emit(ev.StatusUpdateEvent(phase="thinking", detail=format_thinking_status(probe.active_app, turn_index=len(daemon.recent_actions), utterance=cleaned)))
        return daemon._run_live_agent(cleaned, probe, tier=ExecutionTier.QA if is_qa else ExecutionTier.TIER2, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)

    if daemon.systemone_client is not None:
        return _dispatch_via_systemone_client(daemon, probe, cleaned, trigger_source, explicit_trigger, blindfolded, stt_ms, t_route, started)

    router_ms = (time.perf_counter() - t_route) * 1000.0
    if (paused := _pause_destructive_if_needed(daemon, probe, cleaned, trigger_source, stt_ms, router_ms, started)) is not None:
        return paused
    if explicit_trigger and daemon.agent_loop is not None and not blindfolded:
        return daemon._run_live_agent(cleaned, probe, tier=ExecutionTier.TIER2, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
    return daemon._finish_routing(status="escalated", reason="ESCALATE_SYSTEM1", utterance=cleaned, tier="system1", stt_ms=stt_ms, router_ms=router_ms, started=started, stage="escalated")

def _dispatch_via_systemone_client(
    daemon: HeadlessDaemon, probe: ContextProbe, cleaned: str, trigger_source: TriggerSource,
    explicit_trigger: bool, blindfolded: bool, stt_ms: float, t_route: float, started: float,
) -> DispatchOutcome:
    assert daemon.systemone_client is not None
    if blindfolded:
        router_ms = (time.perf_counter() - t_route) * 1000.0
        return daemon._finish_routing(status="rejected", reason="sensitive_app_blindfold", utterance=cleaned, tier="system1", stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected")
    try:
        outcome = daemon.systemone_client.route_sync(probe)
    except _rtr.SystemOneError as exc:
        router_ms = (time.perf_counter() - t_route) * 1000.0
        destructive, _ = _rtr.is_destructive_utterance(cleaned)
        if explicit_trigger and daemon.agent_loop is not None and not blindfolded and not destructive:
            return daemon._run_live_agent(cleaned, probe, tier=ExecutionTier.TIER2, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
        return daemon._finish_routing(status="rejected", reason=str(exc), utterance=cleaned, tier="system1", stt_ms=stt_ms, router_ms=router_ms, started=started, stage="error")
    router_ms = (time.perf_counter() - t_route) * 1000.0
    redactor_ready = bool(getattr(daemon.agent_loop, "visual_redactor_ready", False))
    bf_cfg = _sg.blindfold_config_from_config(daemon.config, redactor_ready=redactor_ready)
    decision = _rtr.evaluate_systemone(outcome.result, probe, outcome.thresholds, daemon.config.safety, blindfold_cfg=bf_cfg)
    if decision.blocked_by_blindfold:
        return daemon._finish_routing(status="rejected", reason=decision.reason, utterance=cleaned, tier="system1", stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected", decision=decision)
    if decision.risk == RiskTier.RED:
        red_plan = _dh.build_escalated_plan(cleaned, tier=decision.escalation_tier or ExecutionTier.TIER2, risk=RiskTier.RED, trigger_source=trigger_source, summary=f"Destructive action: {cleaned}", requires_confirmation=True)
        return daemon._pause_for_confirmation(red_plan, decision, probe, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
    if not decision.accepted:
        if explicit_trigger and daemon.agent_loop is not None and not decision.blocked_by_blindfold and not blindfolded and decision.risk != RiskTier.RED and decision.reason in {"low_choice_prob", "low_margin", "other_or_unclear", "low_directed_prob"}:
            return daemon._run_live_agent(cleaned, probe, tier=decision.escalation_tier or ExecutionTier.TIER2, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
        return daemon._finish_routing(status="rejected", reason=decision.reason, utterance=cleaned, tier="system1", stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected", decision=decision)
    tier = decision.escalation_tier or ExecutionTier.TIER2
    if decision.risk == RiskTier.YELLOW:
        yellow_plan = _dh.build_escalated_plan(cleaned, tier=tier, risk=RiskTier.YELLOW, trigger_source=trigger_source, summary=cleaned, requires_confirmation=True, veto_countdown_ms=decision.veto_countdown_ms)
        return daemon._pause_for_confirmation(yellow_plan, decision, probe, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
    if daemon.agent_loop is not None and tier in {ExecutionTier.QA, ExecutionTier.TIER2, ExecutionTier.TIER3A, ExecutionTier.TIER3B}:
        return daemon._run_live_agent(cleaned, probe, tier=tier, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
    return daemon._finish_routing(status="escalated", reason=decision.reason, utterance=cleaned, tier=tier.value, stt_ms=stt_ms, router_ms=router_ms, started=started, stage="escalated", decision=decision)

__all__ = ["VOICE_TRIGGER_SOURCES", "dispatch_fastpath", "dispatch_systemone", "dispatch_whyline_query", "execute_gated_step_direct", "execute_verified_plan", "finish_routing", "handle_confirm_red", "normalize_utterance_text", "pause_for_confirmation", "run_live_agent_controlled"]
