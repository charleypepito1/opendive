"""Canonical RED approval binding, rebinding, and direct post-approval execution helpers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict

from opendive_daemon import dispatch_helpers as _dh
from opendive_daemon import task_continuation as _tc
from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon import v38_overlay_feedback as _v38
from opendive_daemon.control_plane import PendingApproval
from opendive_daemon.dispatch_helpers import DispatchOutcome, PendingConfirmation
from opendive_mcp.planner_llm import PlannerStep
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_os.native_actions import click_point, press_hotkey, scroll_with_focus_restore
from opendive_protocol import events as ev
from opendive_protocol.actions import ActionPlan, ContextProbe
from opendive_protocol.command_form import CommandForm
from opendive_protocol.events import DaemonState, ExecutionMode, ExecutionTier, RiskTier, ScreenRect

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon


class PendingDirectAction(BaseModel):
    """Frozen, serializable payload for a RED-gated non-PlannerStep action."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["visual_step", "direct_click", "system1_action", "command_form"]
    visual_step: dict[str, Any] | None = None
    logical_xy: tuple[float, float] | None = None
    end_xy: tuple[float, float] | None = None
    click_action: str = ""
    click_x: float | None = None
    click_y: float | None = None
    label: str = ""
    element_source: str = ""
    element_ref_id: str = ""
    supports_invoke: bool = False
    system1_decision: str = ""
    action_arg: str = ""
    command_form: dict[str, Any] | None = None
    tier: ExecutionTier = ExecutionTier.TIER1_5
    target_bounds: ScreenRect | None = None


@dataclass(frozen=True, slots=True)
class BoundConfirmation(PendingConfirmation):
    """Canonically bound RED/YELLOW confirmation state synchronized with ``PendingApproval``."""

    target_bounds: ScreenRect | None
    approval_param_hash: str
    plan_json: str
    card: tuple[str, ...]
    epoch: int
    step_json: str | None
    from_agent: bool
    pending_action_json: str | None = None
    task_id: str = ""
    continuation: Any | None = None


def approval_param_hash(
    summary: str,
    bounds: ScreenRect | None,
    probe: ContextProbe,
    pending_action_json: str | None = None,
) -> str:
    """Compute canonical SHA-256 digest binding summary, bounds, window context, and optional direct action."""
    payload: dict[str, Any] = {
        "action_summary": summary,
        "target_bounds": bounds.model_dump() if bounds else None,
        "active_app": probe.active_app,
        "window_title": probe.active_window_title,
    }
    if pending_action_json is not None:
        payload["pending_action"] = pending_action_json
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def rebind_confirmation(
    pending: PendingConfirmation,
    approval: PendingApproval,
    *,
    plan: ActionPlan,
    probe: ContextProbe,
    step: Any | None = None,
    pending_action: PendingDirectAction | None = None,
) -> BoundConfirmation:
    """Synchronize ``BoundConfirmation`` and ``approval.params_hash`` after revision or hold resume."""
    target_bounds = pending.target_bounds if isinstance(pending, BoundConfirmation) else None
    from_agent = pending.from_agent if isinstance(pending, BoundConfirmation) else False
    step_json = step.model_dump_json() if isinstance(step, PlannerStep) else None
    action_json = pending_action.model_dump_json() if isinstance(pending_action, PendingDirectAction) else None
    digest = approval_param_hash(plan.summary, target_bounds, probe, action_json)
    approval.params_hash = digest
    return BoundConfirmation(
        action_id=approval.approval_id,
        plan=plan,
        decision=pending.decision,
        probe=probe,
        trigger_source=pending.trigger_source,
        stt_ms=pending.stt_ms,
        router_ms=pending.router_ms,
        target_bounds=target_bounds,
        approval_param_hash=digest,
        plan_json=plan.model_dump_json(),
        card=(approval.op, approval.target, approval.scope, approval.pending_change),
        epoch=approval.epoch,
        step_json=step_json,
        from_agent=from_agent,
        pending_action_json=action_json,
        task_id=approval.task_id,
        continuation=pending.continuation if isinstance(pending, BoundConfirmation) else None,
    )


def make_visual_pending_action(
    step: VisualPlanStep,
    *,
    logical_xy: tuple[float, float] | None,
    end_xy: tuple[float, float] | None = None,
    target_bounds: ScreenRect | None = None,
) -> PendingDirectAction:
    return PendingDirectAction(
        kind="visual_step",
        visual_step=step.model_dump(mode="json"),
        logical_xy=logical_xy,
        end_xy=end_xy,
        label=step.label or step.text or "",
        tier=ExecutionTier.TIER3A,
        target_bounds=target_bounds,
    )


def make_direct_click_pending_action(
    action: str, elem: Any | None, *, label: str, target_bounds: ScreenRect | None = None
) -> PendingDirectAction | None:
    if elem is None:
        return None
    cx, cy = elem.center
    return PendingDirectAction(
        kind="direct_click",
        click_action=action,
        click_x=float(cx),
        click_y=float(cy),
        label=label,
        element_source=str(getattr(elem, "source", "") or ""),
        element_ref_id=str(getattr(elem, "ref_id", "") or ""),
        supports_invoke=bool(getattr(elem, "supports_invoke", False)),
        tier=ExecutionTier.TIER1_5,
        target_bounds=target_bounds,
    )


def make_system1_pending_action(
    dec: Any, snap: Any, *, target_bounds: ScreenRect | None = None
) -> PendingDirectAction:
    cx: float | None = None
    cy: float | None = None
    src = ""
    ref_id = ""
    supports_invoke = False
    if dec.decision == "click_element" and getattr(dec, "element_id", None):
        el = next((e for e in getattr(snap, "elements", ()) if e.id == dec.element_id), None)
        if el is not None:
            cx, cy = float(el.center[0]), float(el.center[1])
            src = str(el.source or "")
            ref_id = str(el.ref_id or "")
            supports_invoke = bool(el.supports_invoke)
    if cx is None and target_bounds is not None:
        cx = target_bounds.x + target_bounds.width / 2.0
        cy = target_bounds.y + target_bounds.height / 2.0
    return PendingDirectAction(
        kind="system1_action",
        system1_decision=str(dec.decision),
        action_arg=str(getattr(dec, "action_arg", "") or ""),
        label=str(getattr(dec, "label", "") or getattr(dec, "action_arg", "") or ""),
        click_action="click" if dec.decision == "click_element" else "",
        click_x=cx,
        click_y=cy,
        element_source=src,
        element_ref_id=ref_id,
        supports_invoke=supports_invoke,
        tier=ExecutionTier.TIER1_5,
        target_bounds=target_bounds,
    )


def make_command_form_pending_action(form: CommandForm) -> PendingDirectAction:
    return PendingDirectAction(
        kind="command_form",
        command_form=form.model_dump(mode="json"),
        label=form.target or form.summary,
        tier=ExecutionTier.TIER1_5,
    )


def _execute_click_payload(
    action: PendingDirectAction, *, win_native_rpc: Any | None
) -> tuple[bool, str]:
    click_act = action.click_action or "click"
    if (
        action.element_source == "uia"
        and action.supports_invoke
        and click_act == "click"
        and win_native_rpc is not None
    ):
        uia_res = win_native_rpc.uia_act(
            "invoke",
            automation_id=action.element_ref_id or None,
            name=action.label or None,
        )
        if uia_res.ok:
            return (True, f"Clicked '{action.label}' via Direct-Hit UIA")
        rc = str(getattr(uia_res, "reason_code", "") or "").strip().lower()
        if rc in {"blindfold_blocked", "no_permission", "element_disabled", "uia_timeout", "perm_denied"}:
            return (False, f"Direct-Hit UIA blocked ({rc}): {uia_res.error or action.label}")
    if action.click_x is None or action.click_y is None:
        return (False, "Missing click coordinates for approved direct action")
    from opendive_daemon import v37_runtime_wiring as _v37

    fn = getattr(_v37, "click_point", click_point)
    res = fn(
        action.click_x,
        action.click_y,
        button="right" if click_act == "right_click" else "left",
        clicks=2 if click_act == "double_click" else 1,
    )
    return (bool(res.ok), f"{click_act} '{action.label}'" if res.ok else str(res.message))


def _resolve_approved_xy(action: PendingDirectAction) -> tuple[float, float] | None:
    """Recover target click/input coordinates from ``logical_xy`` or ``target_bounds`` center."""
    if action.logical_xy is not None:
        return action.logical_xy
    if action.target_bounds is not None and action.target_bounds.width > 0 and action.target_bounds.height > 0:
        tb = action.target_bounds
        return (tb.x + tb.width * 0.5, tb.y + tb.height * 0.5)
    return None


def _is_live_adapter(adapter: Any | None) -> bool:
    """Return True when ``adapter`` is a real OSAdapter (macOS/Windows/Linux), not a test stub."""
    if adapter is None:
        return False
    runner = getattr(adapter, "_runner", "stub")
    if runner is None:
        return True
    return callable(runner) and getattr(runner, "__name__", "") == "_default_runner"


def _restore_target_app_focus_for_red(adapter: Any | None, preferred_app: str | None) -> None:
    """Re-activate the target desktop app after approval so HUD dismissal never leaves focus stranded."""
    if adapter is None or not preferred_app:
        return
    is_live_adapter = _is_live_adapter(adapter)
    if sys.platform == "darwin":
        from opendive_os.native_actions import restore_non_hud_focus

        restore_non_hud_focus(preferred_app=preferred_app)
        if is_live_adapter:
            time.sleep(0.12)
    elif is_live_adapter:
        adapter.focus_app(preferred_app)
        time.sleep(0.10)


def execute_pending_direct_action(
    daemon: HeadlessDaemon,
    pending: BoundConfirmation,
    action: PendingDirectAction,
    *,
    started: float,
    task_id: str,
) -> DispatchOutcome:
    """Execute an approved RED ``PendingDirectAction`` directly without restarting ``run_task()``."""
    daemon._emit(daemon.fsm.begin_executing(pending.action_id, risk=RiskTier.RED, human_approved=True))
    if daemon.input_guard is not None:
        daemon.input_guard.activate(grace_ms=900.0)
    t_exec = time.perf_counter()
    step_tier = action.tier
    try:
        if daemon.execution_mode == ExecutionMode.DRY_RUN:
            ok, msg = True, f"[dry-run] Would {action.kind} {action.label}".strip()
        else:
            async def _dispatch_once() -> tuple[bool, str]:
                if daemon.fsm.state != DaemonState.EXECUTING or not daemon.control_plane.is_epoch_current(task_id, pending.epoch):
                    return (False, "approval_target_changed")
                if action.target_bounds and pending.target_bounds and action.target_bounds != pending.target_bounds:
                    return (False, "approval_target_changed")
                if daemon.adapter is not None:
                    from opendive_os.native_actions import restore_non_hud_focus

                    win = daemon.adapter.get_active_window()
                    if "opendive" in (win.app_name or "").lower():
                        restore_non_hud_focus(preferred_app=pending.probe.active_app)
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
                    if (
                        win.app_name != pending.probe.active_app
                        or win_title != pending.probe.active_window_title
                        or win.url != pending.probe.active_url
                    ):
                        return (False, "approval_target_changed")
                    # Always re-focus the target app after approval (HUD cards resign/steal key focus
                    # across macOS NSPanels and Windows/Linux popups) before dispatching input.
                    _restore_target_app_focus_for_red(daemon.adapter, pending.probe.active_app)
                loop = daemon.agent_loop
                gbuffer = getattr(loop, "desktop_gbuffer", None) if loop is not None else None
                ring = getattr(loop, "keyframe_ring", None) if loop is not None else None
                redactor = getattr(loop, "visual_redactor", None) if loop is not None else None
                bf_msg, _ = _v38.check_live_blindfold_and_purge(
                    pending.probe,
                    config=daemon.config,
                    adapter=daemon.adapter,
                    keyframe_ring=ring,
                    desktop_gbuffer=gbuffer,
                    visual_redactor=redactor,
                )
                if bf_msg is not None:
                    return (False, bf_msg)

                abort_fn = lambda: (  # noqa: E731
                    daemon.fsm.state != DaemonState.EXECUTING
                    or not daemon.control_plane.is_epoch_current(task_id, pending.epoch)
                )

                if action.kind == "visual_step":
                    if not action.visual_step:
                        return (False, "missing_pending_step")
                    from opendive_daemon import verification as _ver
                    from opendive_daemon import visual_executor as _ve
                    from opendive_daemon.diag_log import log_diag
                    from opendive_daemon.speculative_capture import capture_via_win_rpc
                    from opendive_mcp.vision_tier3 import capture_active_window_ram

                    vstep = VisualPlanStep.model_validate(action.visual_step)
                    effective_xy = _resolve_approved_xy(action)
                    rpc = getattr(loop, "win_native_rpc", None) if loop is not None else None

                    def _cap_now() -> Any | None:
                        try:
                            return capture_via_win_rpc(rpc, daemon.config) or capture_active_window_ram(None)
                        except Exception:
                            return None

                    should_verify = (
                        vstep.action in {"click", "double_click", "type", "press"}
                        and _is_live_adapter(daemon.adapter)
                    )
                    before_cap = await asyncio.to_thread(_cap_now) if should_verify else None
                    ok_v, msg_v = await asyncio.to_thread(
                        _ve._execute_visual_action,
                        vstep,
                        logical_xy=effective_xy,
                        end_xy=action.end_xy,
                        adapter=daemon.adapter,
                        abort_check=abort_fn,
                    )
                    if ok_v and before_cap is not None:
                        await asyncio.sleep(0.22)
                        after_cap = await asyncio.to_thread(_cap_now)
                        if after_cap is not None:
                            verif = _ver.verify_visual_transition(
                                before_cap.image, after_cap.image,
                                focus_xy=effective_xy, window_bounds=after_cap.window_bounds,
                            )
                            retryable_input = vstep.action == "type" or (
                                vstep.action == "press" and (vstep.text or "").strip().lower() in {"enter", "return"}
                            )
                            if not verif.changed and retryable_input:
                                await asyncio.to_thread(_restore_target_app_focus_for_red, daemon.adapter, pending.probe.active_app)
                                ok_v, msg_v = await asyncio.to_thread(
                                    _ve._execute_visual_action, vstep,
                                    logical_xy=effective_xy, end_xy=action.end_xy,
                                    adapter=daemon.adapter, abort_check=abort_fn,
                                )
                                await asyncio.sleep(0.22)
                                if (after_cap2 := await asyncio.to_thread(_cap_now)) is not None:
                                    verif = _ver.verify_visual_transition(
                                        before_cap.image, after_cap2.image,
                                        focus_xy=effective_xy, window_bounds=after_cap2.window_bounds,
                                    )
                            log_diag(f"red_verify: act={vstep.action} changed={verif.changed} mad={verif.global_mad:.1f} roi={verif.roi_mad:.1f}")
                            if not verif.changed:
                                ok_v = False
                                msg_v = f"Ran {vstep.action} ({vstep.label or vstep.text or 'action'}), but nothing changed on screen - please verify it went through"
                            else:
                                msg_v = f"{msg_v} (verified)"
                    log_diag(f"red_exec: act={vstep.action} has_xy={effective_xy is not None} submit={vstep.submit} ok={ok_v}")
                    if ok_v and gbuffer is not None:
                        gbuffer.invalidate()
                    return (ok_v, msg_v)

                if action.kind == "direct_click":
                    rpc = getattr(loop, "win_native_rpc", None) if loop is not None else None
                    ok_c, msg_c = await asyncio.to_thread(_execute_click_payload, action, win_native_rpc=rpc)
                    if ok_c and gbuffer is not None:
                        gbuffer.invalidate()
                    return (ok_c, msg_c)

                if action.kind == "system1_action":
                    dec_name = action.system1_decision
                    if dec_name == "click_element":
                        rpc = getattr(loop, "win_native_rpc", None) if loop is not None else None
                        ok_s, msg_s = await asyncio.to_thread(_execute_click_payload, action, win_native_rpc=rpc)
                    elif dec_name in {"focus_app", "open_app"}:
                        ok_s, msg_s = await asyncio.to_thread(_v36.execute_app_switch_action, dec_name, action.action_arg, daemon.adapter)
                    elif dec_name == "window_manage":
                        ok_s, msg_s = await asyncio.to_thread(_v36.execute_window_manage_action, action.action_arg, action.label, daemon.adapter)
                    elif dec_name == "scroll":
                        r_sc = await asyncio.to_thread(scroll_with_focus_restore, action.action_arg or "down", 360)
                        ok_s, msg_s = bool(r_sc.ok), str(r_sc.message)
                    elif dec_name == "press":
                        r_pr = await asyncio.to_thread(press_hotkey, action.action_arg)
                        ok_s, msg_s = bool(r_pr.ok), str(r_pr.message)
                    else:
                        return (False, f"Unsupported approved System-1 decision: {dec_name}")
                    if ok_s and gbuffer is not None:
                        gbuffer.invalidate()
                    return (ok_s, msg_s)

                if action.kind == "command_form":
                    if not action.command_form:
                        return (False, "missing_pending_step")
                    from opendive_daemon.form_executor import execute_command_form

                    form = CommandForm.model_validate(action.command_form)
                    bridge = getattr(loop, "browser_bridge", None) if loop is not None else None
                    res = await execute_command_form(
                        form,
                        adapter=daemon.adapter,
                        browser_bridge=bridge,
                        probe=pending.probe,
                        safety=daemon.config.safety,
                        dry_run=False,
                        emit=daemon._emit,
                    )
                    ok_f, msg_f = res if res is not None else (False, f"Approved CommandForm '{form.action.value}' failed")
                    if ok_f and gbuffer is not None:
                        gbuffer.invalidate()
                    return (ok_f, msg_f)

                return (False, f"Unsupported approved action kind: {action.kind}")

            ok, msg = _dh.run_coro_sync(_dispatch_once())
    finally:
        if daemon.input_guard is not None:
            daemon.input_guard.deactivate()

    exec_ms = (time.perf_counter() - t_exec) * 1000.0
    total_ms = pending.stt_ms + (time.perf_counter() - started) * 1000.0
    if daemon.fsm.state != DaemonState.EXECUTING:
        return DispatchOutcome(
            status="aborted",
            state=daemon.fsm.state,
            action_id=pending.action_id,
            tier=step_tier.value,
            message="paused_or_aborted_during_execution",
            plan=pending.plan,
            total_ms=total_ms,
        )
    daemon.recent_actions.append(msg)
    if ok:
        daemon.control_plane.record_completed_step(task_id, msg)
        cont = pending.continuation
        if (
            daemon.execution_mode != ExecutionMode.DRY_RUN
            and daemon.agent_loop is not None
            and isinstance(cont, _tc.VisualContinuationState)
            and _tc.should_continue_after_red(cont)
        ):
            from uuid import uuid4

            from opendive_daemon import headless_dispatch as _hd

            next_cont = _tc.advance_continuation(cont, msg)
            resume_probe = (
                daemon._build_probe(next_cont.goal, pending.trigger_source)
                if hasattr(daemon, "_build_probe")
                else pending.probe.model_copy(deep=True)
            )
            daemon._emit(ev.StatusUpdateEvent(phase="thinking", detail="Continuing multi-step plan…", step_index=next_cont.steps_taken + 1, total_steps=next_cont.max_steps))
            return _hd.run_live_agent_controlled(
                daemon, next_cont.goal, resume_probe, tier=ExecutionTier.TIER3A,
                trigger_source=pending.trigger_source, stt_ms=pending.stt_ms,
                router_ms=pending.router_ms, started=started, human_approved=False,
                action_id=f"agt-{uuid4().hex[:12]}", continuation=next_cont,
            )
    daemon._emit(daemon.fsm.complete("executed_red_step"))
    daemon._emit(
        ev.ActionResultEvent(
            action_id=pending.action_id,
            status="ok" if ok else "error",
            message=msg,
            tier=step_tier,
            latency_ms=max(0.0, total_ms),
        )
    )
    daemon.latency_logger.log(
        stage="executed_red_approved",
        utterance=pending.plan.utterance,
        tier=step_tier.value,
        total_ms=total_ms,
        stt_ms=pending.stt_ms,
        router_ms=pending.router_ms,
        exec_ms=exec_ms,
    )
    return DispatchOutcome(
        status="executed" if ok else "rejected",
        state=daemon.fsm.state,
        action_id=pending.action_id,
        tier=step_tier.value,
        message=msg,
        plan=pending.plan,
        total_ms=total_ms,
    )


__all__ = [
    "BoundConfirmation",
    "PendingDirectAction",
    "approval_param_hash",
    "execute_pending_direct_action",
    "make_command_form_pending_action",
    "make_direct_click_pending_action",
    "make_system1_pending_action",
    "make_visual_pending_action",
    "rebind_confirmation",
]
