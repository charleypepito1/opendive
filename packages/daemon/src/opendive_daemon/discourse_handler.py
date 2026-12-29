"""Live state-aware discourse trigger precheck and fast-path browser bridge helpers."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING
from uuid import uuid4

from opendive_daemon.browser_bridge import BlindfoldBlockedError
from opendive_daemon.diag_log import log_diag
from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_daemon.task_agenda import parse_agenda_command
from opendive_os import AdapterResult
from opendive_protocol import events as _ev
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe
from opendive_protocol.events import DaemonState, ExecutionTier, TriggerSource
from opendive_router.discourse_triggers import DiscourseIntent, evaluate_discourse

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

_PASSTHROUGH_STATES = frozenset({DaemonState.DICTATING, DaemonState.HELD, DaemonState.AWAITING_CONFIRM})


def handle_discourse_precheck(
    daemon: HeadlessDaemon, text: str, trigger_source: TriggerSource, *, stt_ms: float = 0.0,
) -> tuple[DispatchOutcome | None, str, bool]:
    """Run 0 ms state-aware voice discourse triggers before normal utterance routing."""
    if daemon.fsm.state in _PASSTHROUGH_STATES:
        return (None, text, False)

    pq = daemon._pending_question
    pq_active = False
    if pq is not None and pq.pause is None:
        if (time.monotonic() - pq.asked_at) > 90.0:
            daemon._pending_question = None
        else:
            pq_active = True

    match = evaluate_discourse(
        text, state=daemon.fsm.state, trigger_source=trigger_source,
        has_pending_question=pq_active, question_options=pq.options if (pq_active and pq is not None) else (),
    )

    agenda = getattr(daemon, "task_agenda", None)
    if agenda is not None and (ag_cmd := parse_agenda_command(text, is_executing=(daemon.fsm.state == DaemonState.EXECUTING), has_paused=(agenda.depth > 0))) is not None:
        if ag_cmd.kind == "pause_and_run":
            paused_item = agenda.pause_active(note="user_interruption")
            daemon.on_abort("voice_pause_interrupt")
            if paused_item is not None:
                daemon._emit(_ev.StatusUpdateEvent(phase="thinking", detail=f"Paused '{paused_item.utterance[:36]}' - running '{ag_cmd.new_command[:36]}'"))
            return (None, ag_cmd.new_command, False)
        if ag_cmd.kind == "drop_previous":
            dropped = agenda.drop_top_paused()
            msg = f"Dropped paused task '{dropped.utterance[:48]}'" if dropped is not None else "No paused task to drop"
            daemon._emit(_ev.ActionResultEvent(action_id=f"ag-{uuid4().hex[:8]}", status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms)))
            return (DispatchOutcome(status="executed", state=daemon.fsm.state, tier="agenda", message=msg), "", False)
        if ag_cmd.kind in {"scratch_and_resume", "resume_previous"}:
            if daemon.fsm.state == DaemonState.EXECUTING:
                daemon.on_abort("voice_scratch_resume")
            resumed = agenda.pop_paused()
            if resumed is not None:
                daemon._emit(_ev.StatusUpdateEvent(phase="thinking", detail=f"Resuming '{resumed.utterance[:48]}'"))
                return (None, resumed.utterance, False)

    if daemon.fsm.state == DaemonState.EXECUTING:
        if match.intent == DiscourseIntent.SOFT_STOP_DONE:
            if agenda is not None:
                agenda.clear_all()
            daemon.on_abort("user_done")
            daemon._emit(_ev.ActionResultEvent(action_id=f"disc-{uuid4().hex[:8]}", status="ok", message="All good - stopped", tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms)))
            return (DispatchOutcome(status="executed", state=daemon.fsm.state, tier="discourse", message="All good - stopped"), "", False)
        if match.intent == DiscourseIntent.INTERRUPT_AND_LISTEN:
            daemon.on_abort("voice_wait")
            daemon._emit(daemon.fsm.arm(trigger_source, reason="voice_wait"))
            daemon._emit(_ev.StatusUpdateEvent(phase="listening", detail="Paused - listening…"))
            return (DispatchOutcome(status="aborted", state=daemon.fsm.state, tier="discourse", message="Paused - listening"), "", False)
        if match.intent == DiscourseIntent.INTERRUPT_AND_REDIRECT:
            daemon.on_abort("voice_redirect")
            return (None, match.cleaned_text, False)
        if match.intent == DiscourseIntent.HARD_ABORT:
            if agenda is not None:
                agenda.clear_all()
            daemon.on_abort("voice_abort")
            return (DispatchOutcome(status="aborted", state=daemon.fsm.state, tier="discourse", message="Stopped"), "", False)

    if pq_active and pq is not None:
        if match.intent == DiscourseIntent.PICK_OPTION and match.option_index is not None and 0 <= match.option_index < len(pq.options):
            chosen = pq.options[match.option_index]
            log_diag(f"discourse_pick: idx={match.option_index} chosen={chosen!r} raw={text!r}")
            return (None, chosen, False)
        if match.intent == DiscourseIntent.CONFIRM_NO:
            daemon._pending_question = None
            log_diag(f"discourse_dismiss_question: raw={text!r}")
            if daemon.fsm.state == DaemonState.ARMED:
                daemon._emit(daemon.fsm.complete("question_dismissed"))
            return (DispatchOutcome(status="aborted", state=daemon.fsm.state, tier="discourse", message="Dismissed"), "", False)

    if match.intent == DiscourseIntent.SPATIAL_CORRECTION and daemon.recent_actions:
        enriched = f"{text} [Spatial correction: {match.spatial_hint or 'adjust'}; last action: {daemon.recent_actions[-1]}]"
        return (None, enriched, True)
    if match.intent == DiscourseIntent.COMMIT_COMMAND:
        return (None, match.cleaned_text, False)
    if daemon.fsm.state in {DaemonState.IDLE, DaemonState.ARMED} and not pq_active:
        from opendive_daemon.mini_apps import try_handle_mini_app_command
        from opendive_daemon.scheduler import try_handle_schedule_command
        from opendive_daemon.screen_watcher import try_handle_screen_watch_command
        from opendive_daemon.talkback import try_handle_talkback_command

        for handler in (
            try_handle_talkback_command,
            try_handle_screen_watch_command,
            try_handle_schedule_command,
            try_handle_mini_app_command,
        ):
            if (handled := handler(daemon, text, stt_ms=stt_ms)) is not None:
                return (handled, "", False)
    return (None, text, False)


def try_execute_fastpath_via_bridge(
    daemon: HeadlessDaemon, plan: ActionPlan, probe: ContextProbe | None
) -> AdapterResult | None:
    """Prefer the connected MV3 browser bridge for fast-path OPEN_URL, WEB_SEARCH, and tab switching."""
    if daemon.dry_run or len(plan.steps) != 1:
        return None
    bridge = getattr(daemon.agent_loop, "browser_bridge", None) if daemon.agent_loop is not None else None
    if bridge is None or not bridge.is_connected:
        return None
    step = plan.steps[0]
    from opendive_daemon.dispatch_helpers import run_coro_sync
    from opendive_daemon.tab_actions import open_or_focus_site_via_bridge, switch_tab_via_bridge

    try:
        if step.kind in {ActionKind.OPEN_URL, ActionKind.WEB_SEARCH}:
            url = str(step.params.get("url") or step.target).strip()
            if not url.lower().startswith(("http://", "https://")):
                return None
            res = run_coro_sync(open_or_focus_site_via_bridge(bridge, url=url, utterance=plan.utterance, safety=daemon.config.safety, probe=probe))
            if res is not None:
                return AdapterResult(ok=res[0], code="ok" if res[0] else "open_url_error", message=res[1], data={"url": url})
            return None
        if step.kind == ActionKind.WINDOW_MANAGE and str(step.params.get("command") or step.target) in {"next_tab", "prev_tab"}:
            cmd = str(step.params.get("command") or step.target)
            res = run_coro_sync(switch_tab_via_bridge(bridge, command=cmd, safety=daemon.config.safety, probe=probe))
            if res is not None:
                return AdapterResult(ok=res[0], code="ok" if res[0] else "tab_switch_error", message=res[1])
            return None
        if step.kind == ActionKind.FOCUS_WINDOW and str(step.params.get("command") or "") == "focus_tab":
            q = str(step.params.get("tab_query") or step.target).strip()
            prefer_other = bool(step.params.get("prefer_other", False))
            res = run_coro_sync(switch_tab_via_bridge(bridge, query=q, prefer_other=prefer_other, safety=daemon.config.safety, probe=probe))
            if res is not None:
                return AdapterResult(ok=res[0], code="ok" if res[0] else "tab_not_found", message=res[1])
            return None
    except BlindfoldBlockedError as exc:
        return AdapterResult(ok=False, code="blindfold_blocked", message=str(exc))
    except Exception:
        return None
    return None
