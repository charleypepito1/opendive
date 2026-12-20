"""Shared models and live-agent dispatch bridge extracted from ``headless.py``."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import threading
import time
from collections.abc import Callable, Coroutine, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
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


_LOOP_LOCK = threading.Lock()
_DAEMON_LOOP: asyncio.AbstractEventLoop | None = None
_DAEMON_THREAD: threading.Thread | None = None
_ATEXIT_REGISTERED = False


def _run_daemon_loop_thread(
    ready: threading.Event,
    loop_box: list[asyncio.AbstractEventLoop],
) -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop_box.append(loop)
    ready.set()
    try:
        loop.run_forever()
    finally:
        try:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            loop.close()


def get_daemon_loop() -> asyncio.AbstractEventLoop:
    """Return the persistent background daemon asyncio loop, starting it lazily if needed."""
    global _DAEMON_LOOP, _DAEMON_THREAD, _ATEXIT_REGISTERED
    with _LOOP_LOCK:
        if (
            _DAEMON_LOOP is not None
            and not _DAEMON_LOOP.is_closed()
            and _DAEMON_THREAD is not None
            and _DAEMON_THREAD.is_alive()
        ):
            return _DAEMON_LOOP
        ready = threading.Event()
        loop_box: list[asyncio.AbstractEventLoop] = []
        thread = threading.Thread(
            target=_run_daemon_loop_thread,
            args=(ready, loop_box),
            name="opendive-daemon-loop",
            daemon=True,
        )
        thread.start()
        if not ready.wait(timeout=5.0) or not loop_box:
            raise RuntimeError("Failed to start persistent daemon asyncio event loop")
        _DAEMON_LOOP = loop_box[0]
        _DAEMON_THREAD = thread
        if not _ATEXIT_REGISTERED:
            atexit.register(shutdown_daemon_loop)
            _ATEXIT_REGISTERED = True
        return _DAEMON_LOOP


def shutdown_daemon_loop(*, timeout_s: float = 2.0) -> None:
    """Stop and join the persistent background daemon asyncio loop cleanly."""
    global _DAEMON_LOOP, _DAEMON_THREAD
    with _LOOP_LOCK:
        loop = _DAEMON_LOOP
        thread = _DAEMON_THREAD
        _DAEMON_LOOP = None
        _DAEMON_THREAD = None
    if loop is not None and not loop.is_closed():
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(loop.stop)
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=timeout_s)


def run_coro_sync[T](
    coro: Coroutine[Any, Any, T],
    *,
    on_future: Callable[[Future[T]], None] | None = None,
) -> T:
    """Run an async coroutine on the persistent daemon event loop so supervisors stay alive."""
    daemon_loop = get_daemon_loop()
    running: asyncio.AbstractEventLoop | None = None
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is daemon_loop:
        # Re-entrant synchronous call from inside the daemon loop thread: avoid self-deadlock.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="opendive-reentrant") as pool:
            fut = pool.submit(asyncio.run, coro)
            if on_future is not None:
                on_future(fut)
            return fut.result()
    fut = asyncio.run_coroutine_threadsafe(coro, daemon_loop)
    if on_future is not None:
        on_future(fut)
    return fut.result()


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
        daemon.input_guard.activate(grace_ms=900.0 if human_approved else 350.0)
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
    "get_daemon_loop",
    "run_coro_sync",
    "run_live_agent_turn",
    "shutdown_daemon_loop",
]
