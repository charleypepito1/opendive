"""One-use renewal of local visual task limits through the existing question card."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_daemon.task_continuation import VisualContinuationState
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon, PendingQuestion


@dataclass(frozen=True, slots=True)
class VisionPause:
    snapshot: VisualContinuationState
    mode: ev.ExecutionMode
    app: str
    url: str | None


def offer(daemon: HeadlessDaemon, goal: str, probe: ContextProbe, snapshot: VisualContinuationState) -> str:
    from opendive_daemon.headless import PendingQuestion

    options = ("Keep going", "Stop")
    msg = "I reached the vision limit for this run. Keep going from here?"
    pause = VisionPause(snapshot, daemon.execution_mode, probe.active_app, probe.active_url)
    daemon._pending_question = PendingQuestion(goal, msg, options, time.monotonic(), mode="vision", pause=pause)
    daemon._emit(ev.QaAnswerEvent(query=f"Question · {goal}", answer=msg, citations=list(options), source="general", speaking_tts=False))
    return msg


def answer(daemon: HeadlessDaemon, question: PendingQuestion, text: str, probe: ContextProbe,
           *, started: float, stt_ms: float) -> DispatchOutcome | None:
    from opendive_daemon.headless_dispatch import run_live_agent_controlled

    pause = question.pause
    assert pause is not None
    daemon._pending_question = None
    reply = text.casefold().strip(" .!?")
    if reply not in {"keep going", "continue", "yes", "yes please", "resume", "go ahead"}:
        daemon.task_queue.clear()
        if reply not in {"stop", "no", "cancel", "no thanks"}:
            return None
        reason = "Stopped"
    elif time.monotonic() - question.asked_at > 90:
        reason = "The pause expired. Start a new task to continue."
    elif (daemon.execution_mode != pause.mode or daemon.agent_loop is None
          or (pause.app and probe.active_app != pause.app) or (pause.url and probe.active_url != pause.url)):
        reason = "The active task changed. Start a new task to continue."
    else:
        # Renew the local counters only. Never carry an approved action or reset a provider ledger.
        snapshot = replace(pause.snapshot, steps_taken=0, model_requests_used=0, started_monotonic=0.0)
        return run_live_agent_controlled(
            daemon, question.original_goal, probe.model_copy(update={"utterance": question.original_goal}),
            tier=ev.ExecutionTier.TIER3A, trigger_source=probe.trigger_source, stt_ms=stt_ms,
            router_ms=0, started=started, human_approved=False, continuation=snapshot,
        )
    daemon.task_queue.clear()
    daemon._emit(daemon.fsm.complete("vision_pause_cancelled"))
    daemon._emit(ev.ActionResultEvent(action_id="vision-pause", status="cancelled", message=reason, tier=ev.ExecutionTier.TIER3A, latency_ms=0))
    return DispatchOutcome(status="aborted", state=daemon.fsm.state, message=reason)
