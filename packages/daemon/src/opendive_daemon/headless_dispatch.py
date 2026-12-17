"""Routing, confirmation, and plan execution helpers extracted from ``headless.py``."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from opendive_daemon.cli import execute_plan
from opendive_daemon.dispatch_helpers import (
    DispatchOutcome,
    PendingConfirmation,
    build_escalated_plan,
)
from opendive_os import AdapterResult
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe
from opendive_protocol.events import (
    ActionResultEvent,
    ConfirmRequestEvent,
    DaemonState,
    ExecutionTier,
    RiskTier,
    ScreenRect,
    StatusUpdateEvent,
    TriggerSource,
)
from opendive_router import (
    SafetyDecision,
    SystemOneError,
    check_plan_safety,
    evaluate_systemone,
    is_destructive_utterance,
)
from opendive_router.safety_gate import blindfold_config_from_safety, check_blindfold
from opendive_router.tier0_fastpath import find_fuzzy_launch_ties

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

_MCP_KINDS = frozenset({ActionKind.MCP_DESKTOP, ActionKind.MCP_BROWSER, ActionKind.VISION_GROUND})
VOICE_TRIGGER_SOURCES = frozenset(
    {TriggerSource.VOICE, TriggerSource.CLAP, TriggerSource.HOTKEY, TriggerSource.WAKEWORD}
)
_EXPLICIT_TRIGGERS = frozenset(
    {TriggerSource.HOTKEY, TriggerSource.CLAP, TriggerSource.TYPED, TriggerSource.CLI}
)


def normalize_utterance_text(text: str, trigger_source: TriggerSource) -> tuple[str, bool]:
    """Strip trailing goodbye cues ONLY for voice triggers, preserving typed/CLI literals."""
    if trigger_source in VOICE_TRIGGER_SOURCES:
        from opendive_audio.speech_branch import strip_goodbye_word

        return strip_goodbye_word(text)
    return (text.strip(), False)


def pause_for_confirmation(
    daemon: HeadlessDaemon, plan: ActionPlan, decision: SafetyDecision, probe: ContextProbe, *,
    trigger_source: TriggerSource, stt_ms: float, router_ms: float, started: float,
    target_bounds: ScreenRect | None = None,
) -> DispatchOutcome:
    """Pause the daemon FSM in ``AWAITING_CONFIRM`` and emit ``ConfirmRequestEvent``."""
    risk = RiskTier.RED if decision.risk == RiskTier.RED else RiskTier.YELLOW
    daemon._emit(daemon.fsm.request_confirmation(plan.action_id, risk, reason=decision.reason))
    daemon.pending_confirmation = PendingConfirmation(
        plan.action_id, plan, decision, probe, trigger_source, stt_ms, router_ms
    )
    daemon._emit(
        ConfirmRequestEvent(
            action_id=plan.action_id, risk="red" if risk == RiskTier.RED else "yellow",
            title=f"Confirm {risk.value} action", summary=plan.summary, details=decision.reason,
            countdown_ms=decision.veto_countdown_ms, target_bounds=target_bounds,
        )
    )
    total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
    daemon.latency_logger.log(
        stage="awaiting_confirm", utterance=plan.utterance, tier=plan.tier.value,
        total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms,
    )
    return DispatchOutcome(
        status="awaiting_confirm", state=daemon.fsm.state, action_id=plan.action_id,
        tier=plan.tier.value, message=decision.reason, decision=decision, plan=plan, total_ms=total_ms,
    )


def execute_verified_plan(
    daemon: HeadlessDaemon, plan: ActionPlan, *, risk: RiskTier, human_approved: bool,
    stt_ms: float, router_ms: float, started: float, stage: str, probe: ContextProbe | None = None,
) -> DispatchOutcome:
    """Execute a safety-verified Tier-0/1.5 plan or hand off MCP steps to ``LiveAgentLoop``."""
    if all(step.kind in _MCP_KINDS for step in plan.steps) and daemon.agent_loop is not None:
        resolved_probe = probe or daemon._build_probe(plan.utterance, plan.trigger_source)
        return daemon._run_live_agent(
            plan.utterance, resolved_probe, tier=plan.tier, trigger_source=plan.trigger_source,
            stt_ms=stt_ms, router_ms=router_ms, started=started,
            human_approved=human_approved, action_id=plan.action_id,
        )
    daemon._emit(daemon.fsm.begin_executing(plan.action_id, risk=risk, human_approved=human_approved))
    t_exec = time.perf_counter()
    if all(step.kind in _MCP_KINDS for step in plan.steps):
        res = AdapterResult(
            ok=True, code="dry_run" if daemon.dry_run else "approved_handoff",
            message=f"Approved execution: {plan.summary}",
        )
    else:
        res = execute_plan(plan, daemon.adapter, dry_run=daemon.dry_run)
    exec_ms = (time.perf_counter() - t_exec) * 1000.0
    total_ms = stt_ms + (time.perf_counter() - started) * 1000.0

    if daemon.fsm.state != DaemonState.EXECUTING:
        return DispatchOutcome(
            status="aborted", state=daemon.fsm.state, action_id=plan.action_id,
            tier=plan.tier.value, message="aborted_during_execution",
            result=res, plan=plan, total_ms=total_ms,
        )

    daemon.recent_actions.append(plan.summary)
    if res.ok:
        daemon.action_memory.record(plan)
    daemon._emit(daemon.fsm.complete("executed"))
    daemon._emit(
        ActionResultEvent(
            action_id=plan.action_id, status="ok" if res.ok else "error",
            message=res.message, tier=plan.tier, latency_ms=total_ms,
        )
    )
    daemon.latency_logger.log(
        stage=stage, utterance=plan.utterance, tier=plan.tier.value,
        total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms, exec_ms=exec_ms,
    )
    return DispatchOutcome(
        status="executed" if res.ok else "rejected", state=daemon.fsm.state,
        action_id=plan.action_id, tier=plan.tier.value,
        message=res.message, result=res, plan=plan, total_ms=total_ms,
    )


def finish_routing(
    daemon: HeadlessDaemon, *, status: Literal["rejected", "escalated", "aborted"], reason: str,
    utterance: str, tier: str, stt_ms: float, router_ms: float, started: float, stage: str,
    decision: SafetyDecision | None = None, plan: ActionPlan | None = None,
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
        hud_msg = (
            f'Heard "{utterance}" - {readiness.title}. {readiness.action_hint}'.strip()
            if not readiness.ready
            else f'Heard "{utterance}" - add an AI router in Tray -> Setup, or try "open notepad" / "volume up"'
        )
        evt_status: Literal["ok", "cancelled", "rejected", "error"] = "rejected"
    elif status == "escalated":
        hud_msg, evt_status = f'Heard "{utterance}" -> routed to {tier}', "ok"
    elif status == "aborted":
        hud_msg, evt_status = "Cancelled", "cancelled"
    else:
        hud_msg = f'Heard "{utterance}" - {reason}'
        evt_status = "error" if stage == "error" else "rejected"
    daemon._emit(
        ActionResultEvent(
            action_id=plan.action_id if plan is not None else f"route-{uuid4().hex[:8]}",
            status=evt_status, message=hud_msg, tier=evt_tier, latency_ms=max(0.0, total_ms),
        )
    )
    daemon.latency_logger.log(
        stage=stage, utterance=utterance, tier=tier,
        total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms,
    )
    return DispatchOutcome(
        status=status, state=daemon.fsm.state,
        action_id=plan.action_id if plan is not None else None,
        tier=tier, message=reason, decision=decision, plan=plan, total_ms=total_ms,
    )


def dispatch_fastpath(
    daemon: HeadlessDaemon,
    plan: ActionPlan,
    probe: ContextProbe,
    cleaned: str,
    trigger_source: TriggerSource,
    stt_ms: float,
    t_route: float,
    started: float,
) -> DispatchOutcome:
    """Safety-check and dispatch a Tier-0 / Tier-1.5 fast-path ``ActionPlan``."""
    router_ms = (time.perf_counter() - t_route) * 1000.0
    if plan.steps and all(step.kind == ActionKind.CANCEL for step in plan.steps):
        return daemon._finish_routing(
            status="aborted", reason="cancelled", utterance=cleaned, tier=plan.tier.value,
            stt_ms=stt_ms, router_ms=router_ms, started=started, stage="cancelled", plan=plan,
        )
    decision = check_plan_safety(plan, probe, daemon.config.safety)
    if decision.blocked_by_blindfold:
        return daemon._finish_routing(
            status="rejected", reason=decision.reason, utterance=cleaned, tier=plan.tier.value,
            stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected",
            decision=decision, plan=plan,
        )
    if decision.risk in {RiskTier.RED, RiskTier.YELLOW}:
        return daemon._pause_for_confirmation(
            plan, decision, probe, trigger_source=trigger_source,
            stt_ms=stt_ms, router_ms=router_ms, started=started,
        )
    return daemon._execute_verified_plan(
        plan, risk=RiskTier.GREEN, human_approved=False, stt_ms=stt_ms,
        router_ms=router_ms, started=started, stage="executed",
    )


def _pause_destructive_if_needed(
    daemon: HeadlessDaemon,
    probe: ContextProbe,
    cleaned: str,
    trigger_source: TriggerSource,
    stt_ms: float,
    router_ms: float,
    started: float,
) -> DispatchOutcome | None:
    destructive, rule_name = is_destructive_utterance(cleaned)
    if not destructive:
        return None
    red_plan = build_escalated_plan(
        cleaned, tier=ExecutionTier.TIER2, risk=RiskTier.RED, trigger_source=trigger_source,
        summary=f"Destructive command ({rule_name}): {cleaned}", requires_confirmation=True,
    )
    decision = check_plan_safety(red_plan, probe, daemon.config.safety)
    return daemon._pause_for_confirmation(
        red_plan, decision, probe, trigger_source=trigger_source,
        stt_ms=stt_ms, router_ms=router_ms, started=started,
    )


def dispatch_systemone(
    daemon: HeadlessDaemon,
    probe: ContextProbe,
    cleaned: str,
    trigger_source: TriggerSource,
    stt_ms: float,
    t_route: float,
    started: float,
) -> DispatchOutcome:
    """Handle fuzzy launch ties, explicit-trigger fast handoff, and System-1 routing."""
    ties = find_fuzzy_launch_ties(
        cleaned, macros=daemon.macros, apps=daemon.apps,
        trigger_source=trigger_source, min_score=float(daemon.config.router.tier0_rapidfuzz_min),
    )
    if ties:
        router_ms = (time.perf_counter() - t_route) * 1000.0
        options = ", ".join(name for name, _ in ties[:4])
        return daemon._finish_routing(
            status="rejected", reason=f"Ambiguous app launch — did you mean {options}?",
            utterance=cleaned, tier=ExecutionTier.TIER0.value,
            stt_ms=stt_ms, router_ms=router_ms, started=started, stage="clarification_needed",
        )

    explicit_trigger = trigger_source in _EXPLICIT_TRIGGERS
    blindfolded = check_blindfold(probe, blindfold_config_from_safety(daemon.config.safety)).blocked
    if (
        explicit_trigger
        and daemon.config.router.skip_systemone_on_explicit_trigger
        and daemon.agent_loop is not None
    ):
        router_ms = (time.perf_counter() - t_route) * 1000.0
        if blindfolded:
            return daemon._finish_routing(
                status="rejected", reason="sensitive_app_blindfold", utterance=cleaned,
                tier="system1", stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected",
            )
        if (paused := _pause_destructive_if_needed(daemon, probe, cleaned, trigger_source, stt_ms, router_ms, started)) is not None:
            return paused
        lower_q = cleaned.lower()
        is_qa = lower_q.endswith("?") or lower_q.startswith(
            ("what's on", "what is on", "read the screen", "what does this say", "summarize this")
        )
        direct_tier = ExecutionTier.QA if is_qa else ExecutionTier.TIER2
        daemon._emit(StatusUpdateEvent(phase="thinking", detail=f"Checking {probe.active_app or 'screen'}…"))
        return daemon._run_live_agent(
            cleaned, probe, tier=direct_tier, trigger_source=trigger_source,
            stt_ms=stt_ms, router_ms=router_ms, started=started,
        )

    if daemon.systemone_client is not None:
        return _dispatch_via_systemone_client(
            daemon, probe, cleaned, trigger_source, explicit_trigger, blindfolded, stt_ms, t_route, started
        )

    router_ms = (time.perf_counter() - t_route) * 1000.0
    if (paused := _pause_destructive_if_needed(daemon, probe, cleaned, trigger_source, stt_ms, router_ms, started)) is not None:
        return paused
    if explicit_trigger and daemon.agent_loop is not None and not blindfolded:
        return daemon._run_live_agent(
            cleaned, probe, tier=ExecutionTier.TIER2, trigger_source=trigger_source,
            stt_ms=stt_ms, router_ms=router_ms, started=started,
        )
    return daemon._finish_routing(
        status="escalated", reason="ESCALATE_SYSTEM1", utterance=cleaned, tier="system1",
        stt_ms=stt_ms, router_ms=router_ms, started=started, stage="escalated",
    )


def _dispatch_via_systemone_client(
    daemon: HeadlessDaemon,
    probe: ContextProbe,
    cleaned: str,
    trigger_source: TriggerSource,
    explicit_trigger: bool,
    blindfolded: bool,
    stt_ms: float,
    t_route: float,
    started: float,
) -> DispatchOutcome:
    assert daemon.systemone_client is not None
    try:
        outcome = daemon.systemone_client.route_sync(probe)
    except SystemOneError as exc:
        router_ms = (time.perf_counter() - t_route) * 1000.0
        destructive, _ = is_destructive_utterance(cleaned)
        if explicit_trigger and daemon.agent_loop is not None and not blindfolded and not destructive:
            return daemon._run_live_agent(
                cleaned, probe, tier=ExecutionTier.TIER2, trigger_source=trigger_source,
                stt_ms=stt_ms, router_ms=router_ms, started=started,
            )
        return daemon._finish_routing(
            status="rejected", reason=str(exc), utterance=cleaned, tier="system1",
            stt_ms=stt_ms, router_ms=router_ms, started=started, stage="error",
        )
    router_ms = (time.perf_counter() - t_route) * 1000.0
    decision = evaluate_systemone(outcome.result, probe, outcome.thresholds, daemon.config.safety)
    if decision.risk == RiskTier.RED and (decision.accepted or decision.forced_red_override):
        red_plan = build_escalated_plan(
            cleaned, tier=decision.escalation_tier or ExecutionTier.TIER2, risk=RiskTier.RED,
            trigger_source=trigger_source, summary=f"Destructive action: {cleaned}", requires_confirmation=True,
        )
        return daemon._pause_for_confirmation(
            red_plan, decision, probe, trigger_source=trigger_source,
            stt_ms=stt_ms, router_ms=router_ms, started=started,
        )
    if not decision.accepted:
        if (
            explicit_trigger
            and daemon.agent_loop is not None
            and not decision.blocked_by_blindfold
            and not blindfolded
            and decision.reason in {"low_choice_prob", "low_margin", "other_or_unclear", "low_directed_prob"}
        ):
            return daemon._run_live_agent(
                cleaned, probe, tier=decision.escalation_tier or ExecutionTier.TIER2,
                trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started,
            )
        return daemon._finish_routing(
            status="rejected", reason=decision.reason, utterance=cleaned, tier="system1",
            stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected", decision=decision,
        )
    tier = decision.escalation_tier or ExecutionTier.TIER2
    if decision.risk == RiskTier.YELLOW:
        yellow_plan = build_escalated_plan(
            cleaned, tier=tier, risk=RiskTier.YELLOW, trigger_source=trigger_source,
            summary=cleaned, requires_confirmation=True, veto_countdown_ms=decision.veto_countdown_ms,
        )
        return daemon._pause_for_confirmation(
            yellow_plan, decision, probe, trigger_source=trigger_source,
            stt_ms=stt_ms, router_ms=router_ms, started=started,
        )
    if daemon.agent_loop is not None and tier in {
        ExecutionTier.QA, ExecutionTier.TIER2, ExecutionTier.TIER3A, ExecutionTier.TIER3B,
    }:
        return daemon._run_live_agent(
            cleaned, probe, tier=tier, trigger_source=trigger_source,
            stt_ms=stt_ms, router_ms=router_ms, started=started,
        )
    return daemon._finish_routing(
        status="escalated", reason=decision.reason, utterance=cleaned, tier=tier.value,
        stt_ms=stt_ms, router_ms=router_ms, started=started, stage="escalated", decision=decision,
    )


__all__ = [
    "VOICE_TRIGGER_SOURCES",
    "dispatch_fastpath",
    "dispatch_systemone",
    "execute_verified_plan",
    "finish_routing",
    "normalize_utterance_text",
    "pause_for_confirmation",
]
