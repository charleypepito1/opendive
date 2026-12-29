"""Typed batch-step runner extracted from ``VisualActionExecutor.run`` for modularity and fast type checking."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from PIL import Image

from opendive_daemon import brain_runtime as _br
from opendive_daemon import icon_cache as _ic
from opendive_daemon import local_visual_tracker as _lvt
from opendive_daemon import noca_controls as _nc
from opendive_daemon import stateful_vision as _sv
from opendive_daemon import v37_runtime_wiring as _v37
from opendive_daemon import v38_overlay_feedback as _v38
from opendive_daemon import verification as _ver
from opendive_daemon import visual_actions as _va
from opendive_daemon import workflow_compiler as _wc
from opendive_daemon import writing_style as _ws
from opendive_daemon.agent_backends import AgentRunResult
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_protocol import events as _ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.events import ExecutionMode, ExecutionTier, ScreenRect
from opendive_router.structured_router import scrub_secrets

if TYPE_CHECKING:
    from opendive_daemon.visual_executor import VisualActionExecutor

_POINTER_VERIFY_ACTIONS: frozenset[str] = frozenset({"click", "double_click", "right_click", "drag", "type"})
_RECROP_CLICK_ACTIONS: frozenset[str] = frozenset({"click", "double_click", "right_click"})
_NAV_ACTIONS: frozenset[str] = frozenset({"open_url", "focus_tab", "open_app", "focus_app", "window_manage"})
_FOCUS_SHIFT_ACTIONS: frozenset[str] = frozenset({"click", "double_click", "right_click", "drag", "press", "type", "open_url", "focus_tab", "open_app", "focus_app", "window_manage"})
_ENTER_KEYS: frozenset[str] = frozenset({"enter", "return"})
_MEDIA_PRESS_KEYS: frozenset[str] = frozenset({"space", "k", "f", "m", "play_pause", "media_play_pause"})


def sanitize_step_for_reply(step: VisualPlanStep, goal: str, active_app: str) -> VisualPlanStep:
    if step.action == "type" and step.text and _ws.is_reply_or_writing_context(goal, active_app, step.label):
        cleaned = _ws.sanitize_reply_text(step.text)
        if cleaned != step.text:
            return step.model_copy(update={"text": cleaned})
    return step


def resolve_enter_focus_xy(
    step: VisualPlanStep, logical_xy: tuple[float, float] | None, typed_focus: list[tuple[float, float] | None], b_idx: int
) -> tuple[float, float] | None:
    if logical_xy is None and typed_focus[0] is not None:
        if step.action == "type":
            return typed_focus[0]
        if b_idx == 0 and step.action == "press" and (step.text or "").strip().lower() in _ENTER_KEYS:
            return typed_focus[0]
    return logical_xy


def should_verify_step_action(step: VisualPlanStep, goal: str, has_trailing_done: bool) -> bool:
    if step.action in _POINTER_VERIFY_ACTIONS or step.action == "open_url":
        return True
    key = (step.text or "").strip().lower()
    return step.action == "press" and (key in _ENTER_KEYS or key in _MEDIA_PRESS_KEYS or "[RETRY:" in goal or has_trailing_done)


def record_enter_hint_and_typed_focus(
    step: VisualPlanStep, logical_xy: tuple[float, float] | None, last_batch_click_xy: tuple[float, float] | None,
    typed_focus: list[tuple[float, float] | None], changed: bool, history: list[str],
) -> None:
    if not changed and ((step.action == "type" and step.submit) or (step.action == "press" and (step.text or "").strip().lower() in _ENTER_KEYS)):
        history.append("[ENTER DID NOT SUBMIT: re-click inside the search/URL input and press Enter, or click the visible Search/magnifying-glass/Go button directly!]")
    elif not changed and step.action == "press" and (step.text or "").strip().lower() in _MEDIA_PRESS_KEYS:
        history.append("[KEYPRESS HAD NO VISUAL EFFECT: the video player was probably not focused - click the visible Play/Pause/Fullscreen button directly instead of moving on!]")
    if step.action == "type":
        typed_focus[0] = logical_xy if logical_xy is not None else (last_batch_click_xy or typed_focus[0])
    elif step.action in {"click", "double_click"} and logical_xy is not None:
        typed_focus[0] = logical_xy
    elif step.action in _NAV_ACTIONS:
        typed_focus[0] = None


@dataclass
class VisualRunState:
    """Mutable loop-carried state shared cleanly between ``run`` and ``execute_visual_batch``."""

    goal: str
    probe: ContextProbe
    mode: ExecutionMode
    max_steps: int
    resolved_task_id: str
    epoch: int
    abort_check: Callable[[], bool] | None
    human_approved: bool
    history: list[str]
    step_ledger: _nc.CompactStepLedger
    plan_tracker: _nc.MultiStepPlanTracker
    working_memory: _nc.AgentWorkingMemory
    brain_state: _br.BrainSessionState
    expected_app: str
    with_cont: Callable[[AgentRunResult, int], AgentRunResult]
    verified_major_clicks: dict[str, int] = field(default_factory=dict)
    last_verified_label: str = ""
    prev_step_was_major_click: bool = False
    prev_nav_action: bool = False
    typed_focus: list[tuple[float, float] | None] = field(default_factory=lambda: [None])
    recorded_steps: list[dict[str, Any]] = field(default_factory=list)
    world_state: _sv.WorldStateTracker = field(default_factory=_sv.WorldStateTracker)
    game_done_vetoes: int = 0
    local_track_hits: int = 0


@dataclass
class BatchTurnOutcome:
    """Result of executing one planned batch of visual steps."""

    terminal: AgentRunResult | None = None
    pivot_blocked: bool = False
    post_click_settle: bool = False
    post_url_settle: bool = False
    step_pre_app: str = ""
    step_may_shift: bool = False
    acted_mutating: bool = False
    acted_drag: bool = False
    post_action_img: Image.Image | None = None
    settled_capture: tuple[_vt.CapturedWindow, Image.Image] | None = None
    repeat_target_template: Any | None = None


async def _resolve_step_xy(
    ex: VisualActionExecutor,
    st: VisualRunState,
    *,
    step: VisualPlanStep,
    active_transform: _vt.LetterboxTransform,
    cur_img: Image.Image,
    cur_bounds: ScreenRect | None,
    step_idx: int,
    recrop_used: int,
) -> tuple[VisualPlanStep, _vt.LetterboxTransform, tuple[float, float] | None, int, AgentRunResult | None, bool]:
    """Unmap normalized step coordinates, performing at most one native recrop when out of bounds."""
    if step.x is None or step.y is None:
        return (step, active_transform, None, recrop_used, None, False)
    try:
        pt = _vt.unmap_normalized_point(step.x, step.y, active_transform, strict_content_bounds=True)
        return (step, active_transform, (pt.x, pt.y), recrop_used, None, False)
    except _vt.OutOfContentBoundsError as exc:
        min_nx, min_ny, max_nx, max_ny = _vt.content_bounds_normalized(active_transform)
        dx_oob = max(0.0, min_nx - step.x, step.x - max_nx)
        dy_oob = max(0.0, min_ny - step.y, step.y - max_ny)
        if max(dx_oob, dy_oob) <= 30.0 and step.action in {"type", "click", "double_click"}:
            cx = min(max(step.x, min_nx + 1.0), max_nx - 1.0)
            cy = min(max(step.y, min_ny + 1.0), max_ny - 1.0)
            pt = _vt.unmap_normalized_point(cx, cy, active_transform, strict_content_bounds=True)
            return (step, active_transform, (pt.x, pt.y), recrop_used, None, False)
        ex._record_oob(exc, st.resolved_task_id, st.epoch, step_idx, recrop_used)
        if recrop_used >= ex.max_recrop_retries:
            st.history.append(f"Rejected out-of-content point ({exc.norm_x:.1f}, {exc.norm_y:.1f})")
            return (step, active_transform, None, recrop_used, None, True)
        recrop_used += 1
        if (veto := ex._check_control_gates(step=step, step_idx=step_idx, task_id=st.resolved_task_id, epoch=st.epoch, abort_check=st.abort_check, history=st.history)) is not None:
            return (step, active_transform, None, recrop_used, veto, True)
        try:
            step, active_transform = await ex._request_native_recrop(
                goal=st.goal, probe=st.probe, base_img=cur_img, norm_x=step.x, norm_y=step.y,
                transform=active_transform, history=st.history,
                reason_note="Previous point landed in letterbox padding; zoomed native 2x2 content quadrant.",
                window_bounds=cur_bounds,
            )
        except Exception as exc_rec:
            err = AgentRunResult(status="error", message=scrub_secrets(f"Visual planner failed during recrop: {exc_rec}"), tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=st.history)
            return (step, active_transform, None, recrop_used, err, True)
        if (term := ex._terminal_step_result(step, step_idx, st.history)) is not None:
            return (step, active_transform, None, recrop_used, term, True)
        if step.x is not None and step.y is not None:
            try:
                pt = _vt.unmap_normalized_point(step.x, step.y, active_transform, strict_content_bounds=True)
                return (step, active_transform, (pt.x, pt.y), recrop_used, None, False)
            except _vt.OutOfContentBoundsError as exc2:
                ex._record_oob(exc2, st.resolved_task_id, st.epoch, step_idx, recrop_used)
                st.history.append(f"Rejected recropped out-of-content point ({exc2.norm_x:.1f}, {exc2.norm_y:.1f})")
                return (step, active_transform, None, recrop_used, None, True)
        return (step, active_transform, None, recrop_used, None, False)


async def _next_batch_step(
    batch: tuple[VisualPlanStep, ...],
    b_idx: int,
    stream_queue: asyncio.Queue[Any] | None,
) -> tuple[VisualPlanStep | None, bool, float | None]:
    """Pull next step from pre-planned ``batch`` or live SSE ``stream_queue``."""
    if stream_queue is None:
        if b_idx >= len(batch):
            return (None, False, None)
        has_next = b_idx + 1 < len(batch)
        return (batch[b_idx], has_next, None)
    item = await stream_queue.get()
    if item is None:
        return (None, False, None)
    if isinstance(item, Exception):
        raise item
    # StreamedStepChunk: step arrives incrementally; peek non-blocking to see if more steps are already queued.
    return (item.step, not stream_queue.empty(), float(item.elapsed_ms))


async def execute_visual_batch(
    ex: VisualActionExecutor,
    st: VisualRunState,
    *,
    batch: tuple[VisualPlanStep, ...],
    step_idx: int,
    base_img: Image.Image,
    captured_bounds: ScreenRect,
    transform: _vt.LetterboxTransform,
    frame_bytes: bytes,
    image_mime: str,
    rendered_hist: list[str],
    state_token: Any,
    t_step: float,
    obs_ms: float,
    inf_ms: float,
    stream_queue: asyncio.Queue[Any] | None = None,
) -> BatchTurnOutcome:
    """Execute one planned step batch (or live SSE stream) with full safety gates, verification, and recrop."""
    out = BatchTurnOutcome()
    recrop_used, zoom_used = 0, 0
    cur_img, cur_bounds = base_img, captured_bounds
    batch_prior_actions: list[str] = []
    last_batch_click_xy: tuple[float, float] | None = None
    b_idx = 0

    while True:
        raw_step, has_more, chunk_ms = await _next_batch_step(batch, b_idx, stream_queue)
        if raw_step is None:
            break
        cur_inf_ms = chunk_ms if chunk_ms is not None else inf_ms
        step, active_transform = raw_step, transform
        if step.plan or step.plan_step is not None:
            st.plan_tracker.adopt_llm_plan(step.plan, step.plan_step)
        if step.memo:
            st.working_memory.add(step.memo, source_app=ex._active_app_name() or st.probe.active_app or "")
        st.world_state.record_step_hints(step.state_summary, step.next_obs)
        if (veto := ex._check_control_gates(step=step, step_idx=step_idx, task_id=st.resolved_task_id, epoch=st.epoch, abort_check=st.abort_check, history=st.history)) is not None:
            out.terminal = veto
            return out
        if (bf_batch := _v38.check_live_blindfold_and_purge(st.probe, config=ex.config, adapter=ex.adapter, keyframe_ring=ex.keyframe_ring, desktop_gbuffer=ex.desktop_gbuffer, visual_redactor=ex.visual_redactor)[0]) is not None:
            st.world_state.clear()
            out.terminal = AgentRunResult(status="blocked", message=bf_batch, tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=st.history)
            return out
        if step.action == "remember":
            note_txt = (step.text or step.memo or step.label or "").strip()
            st.working_memory.add(note_txt, source_app=ex._active_app_name() or st.probe.active_app or "")
            desc = f"Remembered: {note_txt[:120]}" if note_txt else "Remembered note"
            st.history.append(desc)
            st.step_ledger.record(step_index=step_idx, obs_id=state_token.state_id, action="remember", label=step.label or "memo", outcome=desc, changed=True)
            batch_prior_actions.append("remember")
            b_idx += 1
            continue
        if step.action == "research":
            await _br.execute_research_action(brain=ex.brain, query=step.text or step.label or st.goal, state=st.brain_state, working_memory=st.working_memory, history=st.history, step_ledger=st.step_ledger, obs_id=state_token.state_id, step_index=step_idx, emit=ex._emit, max_steps=st.max_steps)
            batch_prior_actions.append("research")
            break
        if step.action == "run_cli":
            await _br.execute_cli_action(command=step.text or step.label or "", state=st.brain_state, working_memory=st.working_memory, history=st.history, step_ledger=st.step_ledger, obs_id=state_token.state_id, step_index=step_idx, emit=ex._emit, max_steps=st.max_steps)
            batch_prior_actions.append("run_cli")
            break
        if step.action == "zoom":
            z_step, active_transform, zoom_used, z_err = await _nc.handle_zoom_action(goal=st.goal, step=step, zoom_used=zoom_used, base_img=cur_img, active_transform=active_transform, window_bounds=cur_bounds or captured_bounds, canvas_size=ex.config.vision.letterbox_size, encode_fn=ex._encode_frame, plan_fn=ex._plan_step, history=st.history, rendered_history=rendered_hist, active_app=ex._active_app_name() or st.probe.active_app)
            if z_err is not None:
                out.terminal = AgentRunResult(status="error", message=scrub_secrets(z_err), tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=st.history)
                return out
            if z_step is None:
                break
            step = z_step
        if step.action == "done":
            game_veto = None if st.local_track_hits > 0 else _sv.check_premature_game_done(
                st.goal, step.text or "", step_idx=step_idx, max_steps=st.max_steps, consecutive_vetoes=st.game_done_vetoes,
            )
            if game_veto is not None:
                st.game_done_vetoes += 1
                st.history.append(game_veto)
                break
            ev_veto = (
                st.plan_tracker.check_premature_batch_done(step_index=step_idx, max_steps=st.max_steps, prior_batch_actions=batch_prior_actions, reported_plan_step=step.plan_step)
                or st.step_ledger.check_done_evidence(step_index=step_idx, max_steps=st.max_steps)
            )
            if ev_veto is None:
                if b_idx > 0 and ex.brain is not None and ex.batch_delay_s > 0:
                    await asyncio.sleep(0.55)
                    _settle_cap, cur_img = ex._capture_screen()
                    cur_bounds = _settle_cap.window_bounds
                assess_bytes, assess_mime = (ex._encode_frame(cur_img) if b_idx > 0 else (frame_bytes, image_mime))
                assess = await _br.maybe_assess_done(brain=ex.brain, goal=st.goal, plan_tracker=st.plan_tracker, working_memory=st.working_memory, history=st.history, active_app=ex._active_app_name() or st.probe.active_app or "", frame_bytes=assess_bytes, image_mime=assess_mime, step_index=step_idx, max_steps=st.max_steps, state=st.brain_state, emit=ex._emit)
                if assess.unverified_message is not None:
                    out.terminal = AgentRunResult(status="ask_user", message=assess.unverified_message, tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=st.history, question_options=("Try again", "I'll take over", "Cancel"))
                    return out
                ev_veto = assess.veto_note
            if ev_veto is not None:
                st.history.append(ev_veto)
                break
        if (term := ex._terminal_step_result(step, step_idx, st.history)) is not None:
            out.terminal = term
            return out
        if step.action == "wait":
            from opendive_daemon import session_compactor as _sc
            st.prev_step_was_major_click = False
            st.world_state.note_model_wait()
            if _sc.parse_semantic_wait_spec(step.text) is not None and ex.desktop_gbuffer is not None:
                ok_sw, msg_sw = await _sc.wait_for_gbuffer_condition(ex.desktop_gbuffer, spec_text=step.text or "", timeout_s=4.5 if ex.step_delay_s > 0 else 0.2, poll_s=0.15 if ex.step_delay_s > 0 else 0.02, abort_check=st.abort_check)
                st.world_state.note_change_wait_result(changed=ok_sw)
                st.history.append(msg_sw)
            elif ex.step_delay_s > 0:
                waited_ok, wait_ms, s_cap, s_img = await _sv.wait_for_screen_response(cur_img, ex._capture_screen, max_wait_s=2.4, abort_check=st.abort_check)
                st.world_state.note_change_wait_result(changed=waited_ok)
                if s_cap is not None and s_img is not None:
                    cur_img, cur_bounds, out.settled_capture = s_img, s_cap.window_bounds, (s_cap, s_img)
                st.history.append(f"Waited {wait_ms / 1000.0:.2f}s ({'screen updated' if waited_ok else 'no change'})")
            else:
                st.history.append("Waited for UI")
            st.expected_app = wait_app if ((wait_app := ex._active_app_name()) and "opendive" not in wait_app.lower()) else st.expected_app
            b_idx += 1
            continue
        if step.action == "scroll" and st.prev_step_was_major_click and max(st.verified_major_clicks.values(), default=0) >= 2:
            out.terminal = AgentRunResult(status="ok", message=f"Completed: {st.last_verified_label}", tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=st.history)
            return out
        if step.action in _RECROP_CLICK_ACTIONS and (lbl := (step.label or "").strip()) and st.verified_major_clicks.get(f"{step.action}:{lbl.lower()}", 0) >= 2:
            out.terminal = AgentRunResult(status="ok", message=f"Completed: {lbl}", tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=st.history)
            return out
        st.prev_step_was_major_click = False

        step, active_transform, logical_xy, recrop_used, xy_term, xy_break = await _resolve_step_xy(
            ex, st, step=step, active_transform=active_transform, cur_img=cur_img, cur_bounds=cur_bounds, step_idx=step_idx, recrop_used=recrop_used
        )
        if xy_term is not None:
            out.terminal = xy_term
            return out
        if xy_break:
            break

        logical_xy = resolve_enter_focus_xy(step, logical_xy, st.typed_focus, b_idx)
        step = sanitize_step_for_reply(step, st.goal, st.probe.active_app or ex._active_app_name())
        end_xy = _v38.unmap_drag_end(step, active_transform)
        pending_xy = logical_xy if logical_xy is not None else ((last_batch_click_xy or st.typed_focus[0]) if step.action in {"type", "press"} else None)
        focus_xy = end_xy if (step.action == "drag" and end_xy is not None) else pending_xy
        target_bounds = ScreenRect(x=focus_xy[0] - 18.0, y=focus_xy[1] - 18.0, width=36.0, height=36.0) if focus_xy is not None else None
        _v38.emit_action_animation(ex._emit, step.action, bounds=target_bounds, logical_xy=focus_xy, arrow_from=logical_xy if step.action == "drag" else None, window_bounds=cur_bounds, label=(step.text or step.label or step.action) if step.action == "window_manage" else (step.label or step.text or step.action), direction=step.direction, target_id=f"vis-{step_idx}-{b_idx}", step_index=step_idx, total_steps=st.max_steps, dry_run=(st.mode == ExecutionMode.DRY_RUN))
        for early in (ex._check_safety(step, probe=st.probe, step_idx=step_idx, mode=st.mode, human_approved=st.human_approved, history=st.history, target_bounds=target_bounds, logical_xy=pending_xy, end_xy=end_xy), ex._check_control_gates(step=step, step_idx=step_idx, task_id=st.resolved_task_id, epoch=st.epoch, abort_check=st.abort_check, history=st.history)):
            if early is not None:
                out.terminal = st.with_cont(early, step_idx)
                return out

        if (stale_msg := _nc.verify_state_token_fresh(state_token, action=step.action, adapter=ex.adapter, desktop_gbuffer=ex.desktop_gbuffer, prior_batch_shifted_focus=out.step_may_shift)) is not None:
            st.history.append(stale_msg)
            break
        if (pivot_msg := st.step_ledger.check_repeated_action_pivot(step, logical_xy)) is not None:
            ex._emit(_ev.StatusUpdateEvent(phase="thinking", detail="Trying a different approach…", step_index=step_idx, total_steps=st.max_steps))
            st.history.append(pivot_msg)
            if (replan_note := await _br.maybe_replan_stuck(brain=ex.brain, goal=st.goal, working_memory=st.working_memory, history=st.history, active_app=ex._active_app_name() or st.probe.active_app or "", frame_bytes=frame_bytes, image_mime=image_mime, step_index=step_idx, max_steps=st.max_steps, state=st.brain_state, emit=ex._emit)) is not None:
                st.history.append(replan_note)
            out.pivot_blocked = True
            break
        if logical_xy is not None and (sv := _v37.verify_visual_click_stencil(cur_img, logical_xy, action=step.action, window_bounds=cur_bounds, config=ex.config, win_native_rpc=ex.win_native_rpc, capture_fn=ex._stencil_capture_fn)) is not None and not sv.passed:
            st.history.append(f"[STENCIL DRIFT (l1={sv.l1_drift:.2f}): target shifted before click - re-planning]")
            break
        ex._emit(_ev.StatusUpdateEvent(phase="acting", detail=f"{step.action.replace('_', ' ').title()} {step.label or step.text or ''}".strip(), step_index=step_idx, total_steps=st.max_steps))
        if step.action in _FOCUS_SHIFT_ACTIONS and not out.step_may_shift:
            out.step_pre_app, out.step_may_shift = ex._active_app_name(), True
        t_disp0 = time.perf_counter()
        if step.action == "open_url" and ex._action_runner is _va.execute_visual_action and ex.browser_bridge is not None:
            ok, desc = await _va.execute_open_url_turbo(step.text or "", browser_bridge=ex.browser_bridge, adapter=ex.adapter, safety=ex.config.safety, probe=st.probe, steal_focus=(step_idx < 2 or "[CO-WORK MODE:" not in st.goal))
        else:
            run_kw: dict[str, Any] = {"logical_xy": logical_xy, "adapter": ex.adapter, "abort_check": st.abort_check, **({"end_xy": end_xy} if step.action == "drag" else {})}
            ok, desc = await asyncio.to_thread(ex._action_runner, step, **run_kw)
        disp_ms = (time.perf_counter() - t_disp0) * 1000.0
        ex.telemetry.log(stage="visual_step", utterance=st.goal, tier=ExecutionTier.TIER3A.value, total_ms=(time.perf_counter() - t_step) * 1000.0, observation_ms=obs_ms if b_idx == 0 else 0.0, inference_ms=cur_inf_ms if b_idx == 0 else 0.0, dispatch_ms=disp_ms, exec_ms=disp_ms)
        st.history.append(desc)
        st.human_approved = False
        if not ok:
            ex.outcome_ledger.record(_ver.OutcomeCode.TOOL_ERROR, task_id=st.resolved_task_id, epoch=st.epoch, step_index=step_idx, component="visual_executor", detail=desc)
            ex.whyline_log.record(task_id=st.resolved_task_id, epoch=st.epoch, step_index=step_idx, component="visual_executor", outcome=_ver.OutcomeCode.TOOL_ERROR, reason_code=_ver.WhylineReasonCode.UNKNOWN, evidence_fields={"action": step.action})
            out.terminal = AgentRunResult(status="error", message=desc, tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=st.history)
            return out
        _wc.record_visual_step_for_compiler(st.recorded_steps, step, logical_xy=logical_xy, cur_bounds=cur_bounds)

        step_changed, step_major = False, False
        step_sig = _nc.action_signature(step, logical_xy)
        has_trailing_done = (stream_queue is None) and (b_idx + 1 < len(batch)) and (batch[b_idx + 1].action == "done")
        if should_verify_step_action(step, st.goal, has_trailing_done):
            if ex.batch_delay_s > 0:
                is_media_press = step.action == "press" and (step.text or "").strip().lower() in _MEDIA_PRESS_KEYS
                await asyncio.sleep(max(ex.batch_delay_s, 0.55) if (step.action == "open_url" or (has_trailing_done and step.action in _RECROP_CLICK_ACTIONS)) else (max(ex.batch_delay_s, 0.35) if is_media_press else (max(ex.batch_delay_s, 0.16) if has_trailing_done else (max(ex.batch_delay_s, 0.12) if step.action in _RECROP_CLICK_ACTIONS else ex.batch_delay_s))))
            before_click_img, before_click_bounds = cur_img, cur_bounds
            after_cap, after_img = ex._capture_screen()
            changed, major_jump, note = ex._verify_and_record(before_img=cur_img, after_cap=after_cap, after_img=after_img, logical_xy=logical_xy, task_id=st.resolved_task_id, epoch=st.epoch, step_idx=step_idx, recrop_attempt=recrop_used)
            if changed and logical_xy is not None and step.action in _RECROP_CLICK_ACTIONS:
                learned_ic = _ic.maybe_learn_verified_icon_click(ex.icon_cache, app_id=out.step_pre_app or st.probe.active_app or "", label=step.label or "", before_img=before_click_img, logical_xy=logical_xy, window_bounds=(before_click_bounds.x, before_click_bounds.y, before_click_bounds.width, before_click_bounds.height) if before_click_bounds is not None else None, gbuffer_elements=ex.desktop_gbuffer.snapshot().elements if ex.desktop_gbuffer is not None else ()) if ex.icon_cache is not None else None
                from opendive_daemon.gbuffer_live import find_gbuffer_anchor_at_point
                _wc.attach_anchors_to_last_step(st.recorded_steps, icon_id=learned_ic.icon_id if learned_ic is not None else "", anchor_text=find_gbuffer_anchor_at_point(ex.desktop_gbuffer, logical_xy))
            if changed and logical_xy is not None and step.action == "click" and not step.is_destructive_ui and (step.repeat_target or _lvt.goal_implies_repeat_target(st.goal)) and before_click_bounds is not None:
                out.repeat_target_template = _lvt.extract_visual_target_template(label=step.label or "target", app_id=out.step_pre_app or st.probe.active_app or "", before_img=before_click_img, after_img=after_img, logical_xy=logical_xy, window_bounds=before_click_bounds)
                out.settled_capture = (after_cap, after_img)
            st.history[-1] = f"{st.history[-1]} {note}"
            cur_img, cur_bounds = after_img, after_cap.window_bounds
            hit_major, hit_lbl = ex._record_major_click(step, "", major_jump, st.verified_major_clicks, st.history)
            if hit_major:
                st.prev_step_was_major_click, st.last_verified_label = True, hit_lbl
            elif not changed and step.action in _RECROP_CLICK_ACTIONS and step.x is not None and step.y is not None and recrop_used < ex.max_recrop_retries:
                recrop_used += 1
                early, cur_img, cur_bounds, rec_changed, rec_hit, rec_lbl = await ex._try_recrop_after_miss(goal=st.goal, probe=st.probe, step=step, active_transform=active_transform, cur_img=cur_img, cur_bounds=cur_bounds, step_idx=step_idx, mode=st.mode, human_approved=st.human_approved, task_id=st.resolved_task_id, epoch=st.epoch, recrop_attempt=recrop_used, abort_check=st.abort_check, history=st.history, verified_major_clicks=st.verified_major_clicks)
                if early is not None:
                    out.terminal = st.with_cont(early, step_idx)
                    return out
                changed = changed or rec_changed
                if rec_hit:
                    st.prev_step_was_major_click, st.last_verified_label = True, rec_lbl
                if rec_changed and (rc := getattr(ex, "_last_recrop_click", None)) is not None and rc[0].action == "click" and not rc[0].is_destructive_ui and (rc[0].repeat_target or step.repeat_target or _lvt.goal_implies_repeat_target(st.goal)) and rc[3] is not None:
                    out.repeat_target_template, out.settled_capture = _lvt.extract_visual_target_template(label=rc[0].label or step.label or "target", app_id=out.step_pre_app or st.probe.active_app or "", before_img=rc[2], after_img=rc[5], logical_xy=rc[1], window_bounds=rc[3]), (rc[4], rc[5])
            step_changed, step_major = changed, major_jump
            if step.action in _RECROP_CLICK_ACTIONS:
                out.post_click_settle = True
            if has_trailing_done and (not changed or (ex.brain is None and st.plan_tracker.is_multi_step and step.action in _RECROP_CLICK_ACTIONS and not major_jump)):
                if changed and not major_jump:
                    st.history.append("[VERIFY: click caused only a small local change, not a page/video transition - inspect screen before done]")
                st.step_ledger.record(step_index=step_idx, obs_id=state_token.state_id, action=step.action, label=step.label or step.text or "", outcome=st.history[-1], changed=step_changed, major_jump=step_major, sig=step_sig)
                break
        elif has_more and ex.batch_delay_s > 0:
            await asyncio.sleep(max(ex.batch_delay_s, 0.35) if step.action in {"focus_app", "open_app"} else ex.batch_delay_s)
        app_shifted = bool(out.step_may_shift and out.step_pre_app and (now_app := ex._active_app_name()) and now_app.lower() != out.step_pre_app.lower())
        if step_changed or app_shifted:
            _br.mark_post_veto_progress(st.brain_state)
        st.step_ledger.record(step_index=step_idx, obs_id=state_token.state_id, action=step.action, label=step.label or step.text or "", outcome=st.history[-1], changed=step_changed or app_shifted, major_jump=step_major, sig=step_sig)
        post_tab = await _va.fetch_live_browser_tab(ex.browser_bridge, safety=ex.config.safety, probe=st.probe) if (step.action in {"open_url", "type", "press"} or not (step_changed or app_shifted)) else ("", "")
        if (diag := _va.build_screen_diagnosis_note(action=step.action, desc=desc, changed=step_changed or app_shifted, goal=st.goal, live_url=post_tab[1], live_title=post_tab[0])) is not None:
            st.history.append(diag)
        record_enter_hint_and_typed_focus(step, logical_xy, last_batch_click_xy, st.typed_focus, step_changed or app_shifted, st.history)
        batch_prior_actions.append(step.action)
        if step.action in {"click", "double_click"} and logical_xy is not None:
            last_batch_click_xy = logical_xy
        out.post_url_settle = out.post_url_settle or (step.action == "open_url")
        out.acted_mutating = True
        out.acted_drag = out.acted_drag or (step.action == "drag")
        out.post_action_img = cur_img if should_verify_step_action(step, st.goal, has_trailing_done) else None
        st.game_done_vetoes = 0
        st.prev_nav_action = st.prev_nav_action or (step.action in _NAV_ACTIONS)
        st.world_state.note_action_outcome(changed=step_changed or app_shifted, nav_shift=st.prev_nav_action, action_kind=step.action)
        b_idx += 1
    return out
