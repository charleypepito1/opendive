"""Shared models and live-agent dispatch bridge extracted from ``headless.py``."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Coroutine, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol
from uuid import uuid4

from opendive_os import AdapterResult
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe, PlannedStep
from opendive_protocol.events import (
    ActionResultEvent,
    DaemonState,
    ExecutionMode,
    ExecutionTier,
    RiskTier,
    TriggerSource,
)
from opendive_router import SafetyDecision

if TYPE_CHECKING:
    from opendive_daemon.agent_loop import AgentRunResult
    from opendive_daemon.headless import HeadlessDaemon


class KeytermTarget(Protocol):
    """Duck-typed target (``SpeechBranch`` or ``MoonshineTranscriberWrapper``) accepting keyterms."""

    def set_keyterms(self, terms: Sequence[str]) -> None: ...


@dataclass(frozen=True, slots=True)
class PendingConfirmation:
    """Action paused in ``AWAITING_CONFIRM`` pending explicit approval or veto expiry."""

    action_id: str
    plan: ActionPlan
    decision: SafetyDecision
    probe: ContextProbe
    trigger_source: TriggerSource
    stt_ms: float
    router_ms: float


@dataclass(frozen=True, slots=True)
class DispatchOutcome:
    """Structured result returned by ``HeadlessDaemon`` utterance and confirmation handlers."""

    status: Literal[
        "executed", "awaiting_confirm", "rejected", "escalated", "aborted", "dictated", "noop"
    ]
    state: DaemonState
    action_id: str | None = None
    tier: str = ""
    message: str = ""
    result: AdapterResult | None = None
    decision: SafetyDecision | None = None
    plan: ActionPlan | None = None
    total_ms: float = 0.0


def run_coro_sync[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine safely whether or not a loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def build_escalated_plan(
    utterance: str,
    *,
    tier: ExecutionTier,
    risk: RiskTier,
    trigger_source: TriggerSource,
    summary: str,
    requires_confirmation: bool,
    veto_countdown_ms: int | None = None,
) -> ActionPlan:
    action_id = f"act-{uuid4().hex[:12]}"
    step = PlannedStep(
        step_id=f"{action_id}-s1",
        kind=ActionKind.MCP_DESKTOP,
        target=utterance,
        summary=summary,
        risk=risk,
        requires_blindfold_clear=True,
    )
    return ActionPlan(
        action_id=action_id,
        utterance=utterance,
        tier=tier,
        risk=risk,
        summary=summary,
        steps=[step],
        trigger_source=trigger_source,
        requires_confirmation=requires_confirmation,
        veto_countdown_ms=veto_countdown_ms,
    )


def run_live_agent_turn(
    daemon: HeadlessDaemon,
    utterance: str,
    probe: ContextProbe,
    *,
    tier: ExecutionTier,
    trigger_source: TriggerSource,
    stt_ms: float,
    router_ms: float,
    started: float,
    human_approved: bool = False,
    action_id: str | None = None,
) -> DispatchOutcome:
    """Execute one live Tier-2 / Tier-3 / Q&A / Guide turn through ``daemon.agent_loop``."""
    assert daemon.agent_loop is not None
    resolved_action_id = action_id or daemon.fsm.active_action_id or f"agt-{uuid4().hex[:12]}"
    if daemon.fsm.state in {DaemonState.ROUTING, DaemonState.AWAITING_CONFIRM}:
        daemon._emit(
            daemon.fsm.begin_executing(
                resolved_action_id,
                risk=RiskTier.RED if human_approved else RiskTier.GREEN,
                human_approved=human_approved,
            )
        )
    if daemon.input_guard is not None:
        daemon.input_guard.activate()
    try:
        coro = (
            daemon.agent_loop.run_qa(
                utterance,
                probe,
                guide_highlight=(daemon.execution_mode == ExecutionMode.GUIDE),
            )
            if tier == ExecutionTier.QA
            else daemon.agent_loop.run_task(
                utterance,
                probe,
                mode=daemon.execution_mode,
                abort_check=lambda: daemon.fsm.state != DaemonState.EXECUTING,
                human_approved=human_approved,
            )
        )
        res: AgentRunResult = run_coro_sync(coro)
    finally:
        if daemon.input_guard is not None:
            daemon.input_guard.deactivate()

    total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
    if res.status == "needs_confirmation":
        if daemon.fsm.state == DaemonState.EXECUTING:
            daemon._emit(daemon.fsm.steer_mid_task("needs_red_confirm"))
        red_plan = build_escalated_plan(
            utterance,
            tier=res.tier,
            risk=RiskTier.RED,
            trigger_source=trigger_source,
            summary=res.message,
            requires_confirmation=True,
        )
        dec = SafetyDecision(
            accepted=False,
            risk=RiskTier.RED,
            requires_confirmation=True,
            veto_countdown_ms=None,
            reason=res.message,
            escalation_tier=res.tier,
            forced_red_override=True,
        )
        return daemon._pause_for_confirmation(
            red_plan,
            dec,
            probe,
            trigger_source=trigger_source,
            stt_ms=stt_ms,
            router_ms=router_ms,
            started=started,
            target_bounds=res.target_bounds,
        )
    if daemon.fsm.state == DaemonState.EXECUTING:
        daemon._emit(daemon.fsm.complete(res.status))
    evt_status: Literal["ok", "cancelled", "rejected", "error"] = (
        "ok"
        if res.status in {"ok", "dry_run"}
        else ("cancelled" if res.status == "aborted" else ("rejected" if res.status == "blocked" else "error"))
    )
    daemon._emit(
        ActionResultEvent(
            action_id=resolved_action_id,
            status=evt_status,
            message=res.message,
            tier=res.tier,
            latency_ms=max(0.0, total_ms),
        )
    )
    daemon.recent_actions.append(res.message)
    out_status: Literal["executed", "rejected", "aborted"] = (
        "executed"
        if res.status in {"ok", "dry_run"}
        else ("aborted" if res.status == "aborted" else "rejected")
    )
    return DispatchOutcome(
        status=out_status,
        state=daemon.fsm.state,
        action_id=resolved_action_id,
        tier=res.tier.value,
        message=res.message,
        total_ms=total_ms,
    )


__all__ = [
    "DispatchOutcome",
    "KeytermTarget",
    "PendingConfirmation",
    "build_escalated_plan",
    "run_coro_sync",
    "run_live_agent_turn",
]
