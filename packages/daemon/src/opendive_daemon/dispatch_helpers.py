"""Shared models and live-agent dispatch bridge extracted from ``headless.py``."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import threading
from collections.abc import Callable, Coroutine, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol
from uuid import uuid4

from opendive_os import AdapterResult
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe, PlannedStep
from opendive_protocol.events import (
    DaemonState,
    ExecutionTier,
    RiskTier,
    TriggerSource,
)
from opendive_router import SafetyDecision

if TYPE_CHECKING:
    pass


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


__all__ = [
    "DispatchOutcome",
    "KeytermTarget",
    "PendingConfirmation",
    "build_escalated_plan",
    "get_daemon_loop",
    "run_coro_sync",
    "shutdown_daemon_loop",
]
