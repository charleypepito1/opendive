"""Mouse-takeover HOLD latch, soft-takeover resume, and in-place plan revision for HeadlessDaemon."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

import opendive_router as _rtr
from opendive_daemon import red_binding as _rb
from opendive_daemon import session_triggers as _st_tr
from opendive_daemon import writing_style as _ws
from opendive_daemon.control_plane import PlanRevisionResult, RevisionSlot
from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_mcp.mouse_hook import release_all_modifiers
from opendive_protocol import events as ev
from opendive_protocol.events import DaemonState, RiskTier

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon


def handle_mouse_takeover(
    daemon: HeadlessDaemon,
    reason: str = "mouse_override",
    *,
    observation: Mapping[str, Any] | None = None,
) -> ev.HoldStateEvent | None:
    """Latch ``HOLD`` on user mouse takeover without wiping completed steps or task context."""
    if daemon.fsm.state == DaemonState.HELD:
        snap = daemon.control_plane.hold_snapshot
        return snap.to_hold_state_event() if snap is not None else None
    if daemon.fsm.state not in {DaemonState.EXECUTING, DaemonState.AWAITING_CONFIRM}:
        return None
    if daemon.input_guard is not None:
        daemon.input_guard.deactivate()
    release_all_modifiers()
    if daemon.agent_loop is not None:
        daemon.agent_loop.steerer.cancelled_event.set()
    tid = daemon._active_task_id or daemon.fsm.active_action_id or daemon.control_plane.active_task_id or "task-held"
    daemon._active_task_id = tid
    completed = daemon.control_plane.completed_steps(tid)
    remaining = list(daemon._remaining_steps)
    if not remaining and daemon.pending_confirmation is not None:
        remaining = [daemon.pending_confirmation.plan.summary]
    obs: dict[str, Any] = dict(observation or {})
    if not obs and daemon.adapter is not None:
        win = daemon.adapter.get_active_window()
        obs = {"active_app": win.app_name, "window_title": win.window_title, "active_url": win.url}
    daemon._emit(daemon.fsm.enter_hold(reason))
    snap = daemon.control_plane.latch_hold(
        reason, completed_steps=completed, remaining_steps=remaining, last_observation=obs, task_id=tid
    )
    hold_evt = snap.to_hold_state_event()
    daemon._emit(hold_evt)
    daemon.latency_logger.log(stage="held", utterance=reason, tier="hold")
    return hold_evt


def resume_from_hold(
    daemon: HeadlessDaemon,
    task_id: str,
    epoch: int,
    action: Literal["resume", "cancel"] = "resume",
    *,
    current_observation: Mapping[str, Any] | None = None,
    step_satisfied_fn: Callable[[Any, Mapping[str, Any]], bool] | None = None,
) -> DispatchOutcome:
    """Explicitly resume (with soft-takeover re-observe diff) or cancel a latched ``HOLD``."""
    if daemon.fsm.state != DaemonState.HELD or not daemon.control_plane.is_held():
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=task_id, message="not_held")
    snap = daemon.control_plane.hold_snapshot
    if snap is None or snap.task_id != task_id:
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=task_id, message="task_id_mismatch")
    if snap.epoch != epoch:
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, action_id=task_id, message="epoch_stale")
    if action == "cancel":
        released = daemon.control_plane.cancel_hold(task_id=task_id, expected_epoch=epoch)
        if daemon.active_cowork is not None:
            _st_tr.clear_cowork(daemon, emit_end=True)
        daemon.pending_confirmation = None
        daemon._pending_gated_step = daemon._pending_direct_action = None
        daemon._pending_approval_id = None
        daemon._remaining_steps.clear()
        daemon._emit(daemon.fsm.abort(f"hold_cancelled:{task_id}"))
        daemon._emit(ev.HoldStateEvent(held=False, reason="cancelled", task_id=task_id, epoch=daemon.control_plane.current_epoch(task_id), completed_steps=len(released.completed_steps) if released else 0, next_step=""))
        return DispatchOutcome(status="aborted", state=daemon.fsm.state, action_id=task_id, message="hold_cancelled")

    obs: dict[str, Any] = dict(current_observation or {})
    if not obs and daemon.adapter is not None:
        win = daemon.adapter.get_active_window()
        obs = {"active_app": win.app_name, "window_title": win.window_title, "active_url": win.url}
    satisfied = step_satisfied_fn or (lambda _step, _obs: False)
    soft = daemon.control_plane.compute_soft_takeover_resume(obs, satisfied, task_id=task_id, expected_epoch=epoch)
    daemon._emit(ev.HoldStateEvent(held=False, reason="resumed", task_id=task_id, epoch=soft.epoch, completed_steps=len(snap.completed_steps) + len(soft.skipped_steps), next_step=str(soft.next_steps[0])[:160] if soft.next_steps else ""))
    pending_risk = daemon.fsm.pending_risk
    if daemon.pending_confirmation is not None and pending_risk in {RiskTier.RED, RiskTier.YELLOW}:
        assert pending_risk is not None
        pending = daemon.pending_confirmation
        new_app = daemon.control_plane.issue_approval(task_id=task_id, op="confirm_red", target=pending.plan.utterance, risk=pending_risk, scope=pending.probe.active_app or "desktop", pending_change=pending.plan.summary, precondition=pending.decision.reason)
        new_plan = pending.plan.model_copy(update={"action_id": new_app.approval_id})
        daemon.pending_confirmation = _rb.rebind_confirmation(pending, new_app, plan=new_plan, probe=pending.probe, step=daemon._pending_gated_step, pending_action=daemon._pending_direct_action)
        daemon._pending_approval_id = new_app.approval_id
        daemon._emit(daemon.fsm.resume_from_hold(explicit_user_resume=True, action_id=new_app.approval_id, risk=pending_risk, reason="user_resume_gated"))
        daemon._emit(new_app.to_plan_card_event())
        return DispatchOutcome(status="awaiting_confirm", state=daemon.fsm.state, action_id=new_app.approval_id, message="resumed_to_confirm")
    daemon._remaining_steps = list(soft.next_steps)
    daemon._emit(daemon.fsm.resume_from_hold(explicit_user_resume=True, action_id=task_id, reason="user_resume"))
    if not soft.next_steps:
        daemon._emit(daemon.fsm.complete("soft_takeover_complete"))
        return DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=task_id, message="soft_takeover_all_steps_satisfied")
    # No active worker owns _remaining_steps after a hold resume; return to IDLE so FSM never wedges in EXECUTING.
    daemon._emit(daemon.fsm.complete("soft_takeover_resumed"))
    return DispatchOutcome(
        status="executed", state=daemon.fsm.state, action_id=task_id,
        message=f"resumed:{len(soft.next_steps)}_remaining:{len(soft.skipped_steps)}_skipped",
    )


def revise_pending_plan(
    daemon: HeadlessDaemon,
    task_id: str,
    epoch: int,
    slot: RevisionSlot,
    value: str,
    *,
    now_ms: int | None = None,
) -> PlanRevisionResult:
    """Edit one slot of a pending approval in-place, bumping epoch and emitting updated ``PlanCardEvent``."""
    if slot == "target" and daemon._pending_direct_action is not None:
        raise ValueError("Cannot revise target on a coordinate-bound direct action; cancel and re-issue instead")
    if slot == "pending_change" and _rtr.is_denied_shell_text(value):
        raise ValueError("Blocked by DENY_TEXT safety rule")
    rev = daemon.control_plane.revise_plan(task_id, epoch, slot, value, now_ms=now_ms)
    if daemon._pending_gated_step is not None and slot == "target" and hasattr(daemon._pending_gated_step, "target_ref"):
        daemon._pending_gated_step.target_ref = value
    if daemon.pending_confirmation is not None:
        pending = daemon.pending_confirmation
        if slot == "pending_change" and daemon._pending_direct_action is not None:
            daemon._pending_direct_action = _ws.apply_revised_visual_text(daemon._pending_direct_action, value)
            _ws.learn_from_reply_edit(value, original_draft=pending.plan.summary, active_app=pending.probe.active_app, goal=pending.plan.utterance, blindfolded=pending.decision.blocked_by_blindfold)
        new_probe = pending.probe.model_copy(update={"active_app": value}) if slot == "scope" else pending.probe
        new_plan = pending.plan.model_copy(update={"action_id": rev.approval.approval_id, "summary": value if slot == "pending_change" else pending.plan.summary})
        daemon.pending_confirmation = _rb.rebind_confirmation(pending, rev.approval, plan=new_plan, probe=new_probe, step=daemon._pending_gated_step, pending_action=daemon._pending_direct_action)
    daemon._pending_approval_id = rev.approval.approval_id
    if daemon.fsm.state == DaemonState.AWAITING_CONFIRM:
        daemon.fsm.active_action_id = rev.approval.approval_id
    daemon._emit(rev.plan_card)
    return rev
