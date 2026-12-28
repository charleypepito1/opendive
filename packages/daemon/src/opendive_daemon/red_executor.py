"""Direct post-approval execution for RED-gated ``PendingDirectAction`` payloads."""

from __future__ import annotations

import asyncio
import sys
import time
from typing import TYPE_CHECKING, Any

from opendive_daemon import dispatch_helpers as _dh
from opendive_daemon import task_continuation as _tc
from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon import v38_overlay_feedback as _v38
from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_os.native_actions import click_point, press_hotkey, scroll_with_focus_restore
from opendive_protocol import events as ev
from opendive_protocol.command_form import CommandForm
from opendive_protocol.events import DaemonState, ExecutionMode, ExecutionTier, RiskTier

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon
    from opendive_daemon.red_binding import BoundConfirmation, PendingDirectAction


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
