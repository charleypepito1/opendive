"""Routing, confirmation, control-plane approval, and plan execution helpers for ``HeadlessDaemon``."""

from __future__ import annotations

import asyncio
import concurrent.futures
import re
import time
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import opendive_router as _rtr
from opendive_daemon.agent_backends import AgentRunResult, dispatch_mcp_step, dispatch_vision_step
from opendive_daemon.cli import execute_plan
from opendive_daemon.dispatch_helpers import (
    DispatchOutcome,
    PendingConfirmation,
    build_escalated_plan,
    run_coro_sync,
)
from opendive_daemon.form_executor import try_execute_fastpath_via_bridge
from opendive_daemon.substrate import build_whyline_response, is_whyline_query
from opendive_daemon.verification import OutcomeCode
from opendive_os import AdapterResult
from opendive_protocol import events as ev
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe
from opendive_protocol.events import (
    ActionResultEvent,
    DaemonState,
    ExecutionMode,
    ExecutionTier,
    RiskTier,
    ScreenRect,
    TriggerSource,
)
from opendive_router import safety_gate as _sg
from opendive_router.tier0_fastpath import find_fuzzy_launch_ties

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

_MCP_KINDS = frozenset({ActionKind.MCP_DESKTOP, ActionKind.MCP_BROWSER, ActionKind.VISION_GROUND})
VOICE_TRIGGER_SOURCES = frozenset({TriggerSource.VOICE, TriggerSource.CLAP, TriggerSource.HOTKEY, TriggerSource.WAKEWORD})
_EXPLICIT_TRIGGERS = frozenset({TriggerSource.HOTKEY, TriggerSource.CLAP, TriggerSource.TYPED, TriggerSource.CLI})
_STANDALONE_GOODBYE_RE = re.compile(r"^(?:thank\s+you(?:\s+(?:very\s+much|so\s+much))?|thanks(?:\s+a\s+lot)?|merci(?:\s+(?:beaucoup|bien))?)[.!?\s]*$", flags=re.IGNORECASE)


def _clear_pending(daemon: HeadlessDaemon) -> None:
    daemon.pending_confirmation = daemon._pending_gated_step = daemon._pending_approval_id = None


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
    target_bounds: ScreenRect | None = None, pending_step: Any | None = None, verified_evidence: str = "",
) -> DispatchOutcome:
    """Pause FSM in ``AWAITING_CONFIRM``, issue a one-use approval, and emit HUD confirm/plan cards."""
    risk = RiskTier.RED if decision.risk == RiskTier.RED else RiskTier.YELLOW
    daemon._emit(daemon.fsm.request_confirmation(plan.action_id, risk, reason=decision.reason))
    daemon.pending_confirmation = PendingConfirmation(plan.action_id, plan, decision, probe, trigger_source, stt_ms, router_ms)
    daemon._pending_gated_step, daemon._active_task_id = pending_step, plan.action_id
    if daemon.control_plane.current_epoch(plan.action_id) < 0:
        daemon.control_plane.begin_task(plan.action_id)
    first_step = plan.steps[0] if plan.steps else None
    op = getattr(pending_step, "action", None) or (first_step.kind.value if first_step else "execute")
    target = getattr(pending_step, "target_ref", None) or (first_step.target if first_step else plan.utterance)
    approval = daemon.control_plane.issue_approval(task_id=plan.action_id, op=str(op), target=str(target), risk=risk, params={"op": str(op), "target": str(target), "summary": plan.summary}, precondition=decision.reason, scope=probe.active_app or "desktop", pending_change=plan.summary, verified_evidence=verified_evidence, approval_id=plan.action_id)
    daemon._pending_approval_id = approval.approval_id
    daemon._emit(ev.ConfirmRequestEvent(action_id=plan.action_id, risk="red" if risk == RiskTier.RED else "yellow", title=f"Confirm {risk.value} action", summary=plan.summary, details=decision.reason, countdown_ms=decision.veto_countdown_ms, target_bounds=target_bounds))
    if risk == RiskTier.RED:
        daemon._emit(approval.to_plan_card_event())
    total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
    daemon.latency_logger.log(stage="awaiting_confirm", utterance=plan.utterance, tier=plan.tier.value, total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms)
    return DispatchOutcome(status="awaiting_confirm", state=daemon.fsm.state, action_id=plan.action_id, tier=plan.tier.value, message=decision.reason, decision=decision, plan=plan, total_ms=total_ms)


def execute_gated_step_direct(
    daemon: HeadlessDaemon, pending: PendingConfirmation, gated_step: Any, *, started: float
) -> DispatchOutcome:
    """Execute one approved RED ``PlannerStep`` directly without restarting ``run_task()`` from step 1."""
    assert daemon.agent_loop is not None
    loop = daemon.agent_loop
    daemon._emit(daemon.fsm.begin_executing(pending.action_id, risk=RiskTier.RED, human_approved=True))
    if daemon.input_guard is not None:
        daemon.input_guard.activate()
    t_exec = time.perf_counter()
    try:
        if daemon.execution_mode == ExecutionMode.DRY_RUN:
            ok, msg, step_tier = True, f"[dry-run] Would {gated_step.action} {gated_step.target_ref}", pending.plan.tier
        else:
            async def _dispatch_once() -> tuple[bool, str, ExecutionTier]:
                obs = await loop.observe(pending.probe)
                if getattr(gated_step, "action", "") == "vision_fallback":
                    return await dispatch_vision_step(gated_step, pending.probe, daemon.execution_mode, config=daemon.config, change_gate=loop.change_gate, ocu=await loop._ensure_ocu(), emit=daemon._emit)
                pw = await loop._ensure_playwright() if (obs.source == "dom" or getattr(gated_step, "action", "") == "navigate") else None
                return await dispatch_mcp_step(gated_step, pending.probe, obs, daemon.execution_mode, ocu=await loop._ensure_ocu(), playwright=pw)
            ok, msg, step_tier = run_coro_sync(_dispatch_once())
    finally:
        if daemon.input_guard is not None:
            daemon.input_guard.deactivate()

    exec_ms = (time.perf_counter() - t_exec) * 1000.0
    total_ms = pending.stt_ms + (time.perf_counter() - started) * 1000.0
    if daemon.fsm.state != DaemonState.EXECUTING:
        return DispatchOutcome(status="aborted", state=daemon.fsm.state, action_id=pending.action_id, tier=step_tier.value, message="paused_or_aborted_during_execution", plan=pending.plan, total_ms=total_ms)
    daemon.recent_actions.append(msg)
    if ok:
        daemon.control_plane.record_completed_step(pending.action_id, msg)
    daemon._emit(daemon.fsm.complete("executed_red_step"))
    daemon._emit(ActionResultEvent(action_id=pending.action_id, status="ok" if ok else "error", message=msg, tier=step_tier, latency_ms=max(0.0, total_ms)))
    daemon.latency_logger.log(stage="executed_red_approved", utterance=pending.plan.utterance, tier=step_tier.value, total_ms=total_ms, stt_ms=pending.stt_ms, router_ms=pending.router_ms, exec_ms=exec_ms)
    return DispatchOutcome(status="executed" if ok else "rejected", state=daemon.fsm.state, action_id=pending.action_id, tier=step_tier.value, message=msg, plan=pending.plan, total_ms=total_ms)


def handle_confirm_red(
    daemon: HeadlessDaemon, action_id: str, *, approved: bool, epoch: int | None = None, now_ms: int | None = None
) -> DispatchOutcome:
    """Redeem one-use epoch-bound RED approval via ``ActuatorGate`` and execute the gated step directly."""
    started = time.perf_counter()
    cp = daemon.control_plane
    approval = cp.get_approval(action_id)
    if approval is not None and approval.redeemed:
        cp.gate.authorize(approval.task_id, cp.current_epoch(approval.task_id), op=approval.op, target=approval.target, approval_id=action_id, requires_approval=True, risk=RiskTier.RED, now_ms=now_ms)
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=action_id, message="approval_already_redeemed")

    pending = daemon.pending_confirmation
    if daemon.fsm.state != DaemonState.AWAITING_CONFIRM or pending is None or pending.action_id != action_id:
        if approval is not None and not cp.is_epoch_current(approval.task_id, approval.epoch):
            cp.gate.authorize(approval.task_id, approval.epoch, op=approval.op, target=approval.target, approval_id=action_id, requires_approval=True, risk=RiskTier.RED, now_ms=now_ms)
            return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=action_id, message="epoch_stale")
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=action_id, message="No matching pending confirmation for action_id")

    if not approved:
        _clear_pending(daemon)
        cp.cancel_task(approval.task_id if approval else pending.action_id, reason="red_rejected")
        daemon._emit(daemon.fsm.abort(f"red_rejected:{action_id}"))
        daemon.latency_logger.log(stage="red_rejected", utterance=pending.plan.utterance, tier=pending.plan.tier.value, total_ms=(time.perf_counter() - started) * 1000.0)
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=action_id, tier=pending.plan.tier.value, message="red_rejected_by_user", plan=pending.plan)

    decision = _rtr.check_plan_safety(pending.plan, pending.probe, daemon.config.safety, human_approved=True)
    task_id = approval.task_id if approval is not None else pending.action_id
    check_epoch = epoch if epoch is not None else (approval.epoch if approval is not None else cp.current_epoch(task_id))
    gate_dec = cp.gate.authorize(task_id, check_epoch, op=approval.op if approval else "confirm_red", target=approval.target if approval else pending.plan.utterance, blindfold_blocked=decision.blocked_by_blindfold, approval_id=action_id, requires_approval=True, risk=RiskTier.RED, now_ms=now_ms, redeem=True)
    if not gate_dec.allowed:
        if gate_dec.reason_code != "held_by_user":
            _clear_pending(daemon)
            daemon._emit(daemon.fsm.abort(gate_dec.reason_code))
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=action_id, tier=pending.plan.tier.value, message=gate_dec.reason_code, decision=decision, plan=pending.plan)
    if not decision.accepted:
        _clear_pending(daemon)
        daemon._emit(daemon.fsm.abort(decision.reason))
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=action_id, tier=pending.plan.tier.value, message=decision.reason, decision=decision, plan=pending.plan)

    gated_step = daemon._pending_gated_step
    _clear_pending(daemon)
    if gated_step is not None and daemon.agent_loop is not None:
        return execute_gated_step_direct(daemon, pending, gated_step, started=started)
    return daemon._execute_verified_plan(pending.plan, risk=RiskTier.RED, human_approved=True, stt_ms=pending.stt_ms, router_ms=pending.router_ms, started=started, stage="executed_red_approved", probe=pending.probe)


def run_live_agent_controlled(
    daemon: HeadlessDaemon, utterance: str, probe: ContextProbe, *, tier: ExecutionTier,
    trigger_source: TriggerSource, stt_ms: float, router_ms: float, started: float,
    human_approved: bool = False, action_id: str | None = None,
) -> DispatchOutcome:
    """Run ``daemon.agent_loop`` under ``ControlPlane`` epochs, capturing gated steps & HOLD cleanly."""
    assert daemon.agent_loop is not None
    resolved_id = action_id or daemon.fsm.active_action_id or f"agt-{uuid4().hex[:12]}"
    daemon._active_task_id = resolved_id
    ep = daemon.control_plane.begin_task(resolved_id)
    if daemon.fsm.state in {DaemonState.ROUTING, DaemonState.AWAITING_CONFIRM}:
        daemon._emit(daemon.fsm.begin_executing(resolved_id, risk=RiskTier.RED if human_approved else RiskTier.GREEN, human_approved=human_approved))
    if daemon.input_guard is not None:
        daemon.input_guard.activate()
    active_fut: concurrent.futures.Future[Any] | None = None

    def _register_future(fut: concurrent.futures.Future[Any]) -> None:
        nonlocal active_fut
        active_fut = fut
        daemon._active_future = fut
        if not daemon.control_plane.is_epoch_current(resolved_id, ep.epoch):
            fut.cancel()

    try:
        coro = (
            daemon.agent_loop.run_qa(utterance, probe, guide_highlight=(daemon.execution_mode == ExecutionMode.GUIDE))
            if tier == ExecutionTier.QA
            else daemon.agent_loop.run_task(utterance, probe, mode=daemon.execution_mode, abort_check=lambda: daemon.fsm.state != DaemonState.EXECUTING or not daemon.control_plane.is_epoch_current(resolved_id, ep.epoch), human_approved=human_approved)
        )
        res: AgentRunResult = run_coro_sync(coro, on_future=_register_future)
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
        red_plan = build_escalated_plan(utterance, tier=res.tier, risk=RiskTier.RED, trigger_source=trigger_source, summary=res.message, requires_confirmation=True)
        dec = _rtr.SafetyDecision(accepted=False, risk=RiskTier.RED, requires_confirmation=True, veto_countdown_ms=None, reason=res.message, escalation_tier=res.tier, forced_red_override=True)
        return pause_for_confirmation(daemon, red_plan, dec, probe, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started, target_bounds=res.target_bounds, pending_step=res.pending_step, verified_evidence="; ".join(res.history[-3:]))
    if daemon.fsm.state == DaemonState.HELD:
        return DispatchOutcome(status="aborted", state=daemon.fsm.state, action_id=resolved_id, tier=res.tier.value, message="held_by_user", total_ms=total_ms)
    if daemon.fsm.state == DaemonState.EXECUTING and daemon._active_task_id in {None, resolved_id}:
        daemon._emit(daemon.fsm.complete(res.status))
    if res.status == "ask_user" and daemon._active_task_id in {None, resolved_id}:
        from opendive_daemon.headless import PendingQuestion

        daemon._pending_question = PendingQuestion(original_goal=utterance, question=res.message, options=res.question_options, asked_at=time.monotonic())
        daemon._emit(ev.QaAnswerEvent(query=f"Question · {utterance}", answer=res.message, citations=list(res.question_options), source="general", speaking_tts=False))
        daemon.recent_actions.append(res.message)
        return DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=resolved_id, tier=res.tier.value, message=res.message, total_ms=total_ms)
    superseded = (
        daemon.fsm.state != DaemonState.IDLE
        or (daemon._active_task_id is not None and daemon._active_task_id != resolved_id)
        or daemon._suppress_abort_task_id == resolved_id
    )
    if not (res.status == "aborted" and superseded):
        evt_status: Literal["ok", "cancelled", "rejected", "error"] = "ok" if res.status in {"ok", "dry_run"} else ("cancelled" if res.status == "aborted" else ("rejected" if res.status == "blocked" else "error"))
        daemon._emit(ActionResultEvent(action_id=resolved_id, status=evt_status, message=res.message, tier=res.tier, latency_ms=max(0.0, total_ms)))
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
    daemon._emit(ActionResultEvent(action_id=plan.action_id, status="ok" if res.ok else "error", message=res.message, tier=plan.tier, latency_ms=total_ms))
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
    daemon._emit(ActionResultEvent(action_id=plan.action_id if plan is not None else f"route-{uuid4().hex[:8]}", status=evt_status, message=hud_msg, tier=evt_tier, latency_ms=max(0.0, total_ms)))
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
    decision = _rtr.check_plan_safety(plan, probe, daemon.config.safety)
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
    red_plan = build_escalated_plan(cleaned, tier=ExecutionTier.TIER2, risk=RiskTier.RED, trigger_source=trigger_source, summary=f"Destructive command ({rule_name}): {cleaned}", requires_confirmation=True)
    decision = _rtr.check_plan_safety(red_plan, probe, daemon.config.safety)
    return daemon._pause_for_confirmation(red_plan, decision, probe, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)


def dispatch_whyline_query(
    daemon: HeadlessDaemon, cleaned: str, *, stt_ms: float, t_route: float, started: float
) -> DispatchOutcome | None:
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
    chosen: Any = (
        (wl_rec if (wl_rec.epoch > cp_rec.epoch or (wl_rec.epoch == cp_rec.epoch and wl_rec.step_index > cp_rec.step_index)) else cp_rec)
        if (cp_ok and wl_rec is not None) else (cp_rec if cp_ok else wl_rec)
    )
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
    daemon._emit(ActionResultEvent(action_id=aid, status="ok", message=answer, tier=ExecutionTier.QA, latency_ms=max(0.0, total_ms)))
    daemon.latency_logger.log(stage="whyline_query", utterance=cleaned, tier=ExecutionTier.QA.value, total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms)
    return DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=aid, tier=ExecutionTier.QA.value, message=answer, total_ms=total_ms)


_POLITE_ACTION_PREFIXES = ("can you ", "could you ", "would you ", "will you ", "please ", "peux-tu ", "peux tu ", "pourrais-tu ", "pourrais tu ", "est-ce que tu peux ")
_QA_AFTER_POLITE = ("tell me", "read ", "summarize", "explain", "describe", "check what", "see what", "what ", "what's", "who ", "where ", "when ", "why ", "how many", "how much", "dis-moi", "lis ", "résume", "explique")


def _is_screen_qa_utterance(text: str) -> bool:
    """Return True for genuine screen Q&A questions, NOT polite commands like 'Can you open YouTube?'."""
    lower = text.strip().lower()
    if lower.startswith(("what's on", "what is on", "read the screen", "what does this say", "summarize this")):
        return True
    for pref in _POLITE_ACTION_PREFIXES:
        if lower.startswith(pref):
            return lower[len(pref) :].strip().startswith(_QA_AFTER_POLITE)
    return lower.endswith("?")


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
        return daemon._finish_routing(status="rejected", reason=f"Ambiguous app launch — did you mean {options}?", utterance=cleaned, tier=ExecutionTier.TIER0.value, stt_ms=stt_ms, router_ms=router_ms, started=started, stage="clarification_needed")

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
        daemon._emit(ev.StatusUpdateEvent(phase="thinking", detail=f"Checking {probe.active_app or 'screen'}…"))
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
    try:
        outcome = daemon.systemone_client.route_sync(probe)
    except _rtr.SystemOneError as exc:
        router_ms = (time.perf_counter() - t_route) * 1000.0
        destructive, _ = _rtr.is_destructive_utterance(cleaned)
        if explicit_trigger and daemon.agent_loop is not None and not blindfolded and not destructive:
            return daemon._run_live_agent(cleaned, probe, tier=ExecutionTier.TIER2, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
        return daemon._finish_routing(status="rejected", reason=str(exc), utterance=cleaned, tier="system1", stt_ms=stt_ms, router_ms=router_ms, started=started, stage="error")
    router_ms = (time.perf_counter() - t_route) * 1000.0
    decision = _rtr.evaluate_systemone(outcome.result, probe, outcome.thresholds, daemon.config.safety)
    if decision.risk == RiskTier.RED and (decision.accepted or decision.forced_red_override):
        red_plan = build_escalated_plan(cleaned, tier=decision.escalation_tier or ExecutionTier.TIER2, risk=RiskTier.RED, trigger_source=trigger_source, summary=f"Destructive action: {cleaned}", requires_confirmation=True)
        return daemon._pause_for_confirmation(red_plan, decision, probe, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
    if not decision.accepted:
        if explicit_trigger and daemon.agent_loop is not None and not decision.blocked_by_blindfold and not blindfolded and decision.reason in {"low_choice_prob", "low_margin", "other_or_unclear", "low_directed_prob"}:
            return daemon._run_live_agent(cleaned, probe, tier=decision.escalation_tier or ExecutionTier.TIER2, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
        return daemon._finish_routing(status="rejected", reason=decision.reason, utterance=cleaned, tier="system1", stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected", decision=decision)
    tier = decision.escalation_tier or ExecutionTier.TIER2
    if decision.risk == RiskTier.YELLOW:
        yellow_plan = build_escalated_plan(cleaned, tier=tier, risk=RiskTier.YELLOW, trigger_source=trigger_source, summary=cleaned, requires_confirmation=True, veto_countdown_ms=decision.veto_countdown_ms)
        return daemon._pause_for_confirmation(yellow_plan, decision, probe, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
    if daemon.agent_loop is not None and tier in {ExecutionTier.QA, ExecutionTier.TIER2, ExecutionTier.TIER3A, ExecutionTier.TIER3B}:
        return daemon._run_live_agent(cleaned, probe, tier=tier, trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started)
    return daemon._finish_routing(status="escalated", reason=decision.reason, utterance=cleaned, tier=tier.value, stt_ms=stt_ms, router_ms=router_ms, started=started, stage="escalated", decision=decision)


__all__ = ["VOICE_TRIGGER_SOURCES", "dispatch_fastpath", "dispatch_systemone", "dispatch_whyline_query", "execute_gated_step_direct", "execute_verified_plan", "finish_routing", "handle_confirm_red", "normalize_utterance_text", "pause_for_confirmation", "run_live_agent_controlled"]
