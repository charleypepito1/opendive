"""Bounded native 2x2 recrop retry helper for VisualActionExecutor."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING

from PIL import Image

from opendive_daemon import noca_controls as _nc
from opendive_daemon import v38_overlay_feedback as _v38
from opendive_daemon import verification as _ver
from opendive_daemon.agent_backends import AgentRunResult
from opendive_mcp import vision_helpers as _vh
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_protocol.actions import ContextProbe
from opendive_protocol.events import ExecutionMode, ExecutionTier, ScreenRect
from opendive_router.structured_router import scrub_secrets

if TYPE_CHECKING:
    from opendive_daemon.visual_executor import VisualActionExecutor


async def request_native_recrop(
    executor: VisualActionExecutor,
    *,
    goal: str,
    probe: ContextProbe,
    base_img: Image.Image,
    norm_x: float,
    norm_y: float,
    transform: _vt.LetterboxTransform,
    history: list[str],
    reason_note: str,
    window_bounds: ScreenRect | None = None,
) -> tuple[VisualPlanStep, _vt.LetterboxTransform]:
    rx, ry, aligned_tx = _v38.realign_recrop_transform(
        base_img, norm_x, norm_y, transform,
        window_bounds=window_bounds, canvas_size=executor.config.vision.letterbox_size,
    )
    zoom_canvas, zoom_tx = _vt.crop_zoom_quadrant(base_img, rx, ry, aligned_tx)
    zoom_bytes, zoom_mime = executor._encode_frame(_vh.annotate_letterbox_for_vlm(zoom_canvas, zoom_tx))
    live_app = executor._active_app_name()
    eff_app = live_app if (live_app and "opendive" not in live_app.lower()) else probe.active_app
    outcome = await executor._plan_step(
        goal, frame_bytes=zoom_bytes, history=[*history, reason_note],
        active_app=eff_app, image_mime=zoom_mime, transform=zoom_tx, prefer_escalation=True,
    )
    return (outcome.steps[0] if outcome.steps else outcome.step, zoom_tx)


async def try_recrop_after_miss(
    executor: VisualActionExecutor,
    *,
    goal: str,
    probe: ContextProbe,
    step: VisualPlanStep,
    active_transform: _vt.LetterboxTransform,
    cur_img: Image.Image,
    cur_bounds: ScreenRect | None,
    step_idx: int,
    mode: ExecutionMode,
    human_approved: bool,
    task_id: str,
    epoch: int,
    recrop_attempt: int,
    abort_check: Callable[[], bool] | None,
    history: list[str],
    verified_major_clicks: dict[str, int],
) -> tuple[AgentRunResult | None, Image.Image, ScreenRect | None, bool, bool, str]:
    assert step.x is not None and step.y is not None
    if (veto := executor._check_control_gates(step=step, step_idx=step_idx, task_id=task_id, epoch=epoch, abort_check=abort_check, history=history)) is not None:
        return (veto, cur_img, cur_bounds, False, False, "")
    try:
        retry_step, zoom_tx = await executor._request_native_recrop(
            goal=goal, probe=probe, base_img=cur_img, norm_x=step.x, norm_y=step.y,
            transform=active_transform, history=history,
            reason_note="Previous click produced no visual change; zoomed 2x2 native recrop around target.",
            window_bounds=cur_bounds,
        )
    except Exception as exc:
        return (
            AgentRunResult(status="error", message=scrub_secrets(f"Visual planner failed during recrop: {exc}"), tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history),
            cur_img, cur_bounds, False, False, "",
        )
    if (term := executor._terminal_step_result(retry_step, step_idx, history)) is not None:
        return (term, cur_img, cur_bounds, False, False, "")
    r_xy, r_bounds = None, None
    if retry_step.x is not None and retry_step.y is not None:
        try:
            rpt = _vt.unmap_normalized_point(retry_step.x, retry_step.y, zoom_tx, strict_content_bounds=True)
        except _vt.OutOfContentBoundsError as exc:
            executor._record_oob(exc, task_id, epoch, step_idx, recrop_attempt)
            return (None, cur_img, cur_bounds, False, False, "")
        r_xy, r_bounds = (rpt.x, rpt.y), ScreenRect(x=rpt.x - 18.0, y=rpt.y - 18.0, width=36.0, height=36.0)
    for early in (
        executor._check_safety(retry_step, probe=probe, step_idx=step_idx, mode=mode, human_approved=human_approved, history=history, target_bounds=r_bounds, logical_xy=r_xy),
        executor._check_control_gates(step=retry_step, step_idx=step_idx, task_id=task_id, epoch=epoch, abort_check=abort_check, history=history),
    ):
        if early is not None:
            return (early, cur_img, cur_bounds, False, False, "")
    r_ok, r_desc = await asyncio.to_thread(executor._action_runner, retry_step, logical_xy=r_xy, adapter=executor.adapter, abort_check=abort_check)
    history.append(f"[recrop] {r_desc}")
    if not r_ok:
        executor.outcome_ledger.record(_ver.OutcomeCode.TOOL_ERROR, task_id=task_id, epoch=epoch, step_index=step_idx, component="visual_executor", detail=r_desc)
        return (AgentRunResult(status="error", message=r_desc, tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history), cur_img, cur_bounds, False, False, "")
    if executor.batch_delay_s > 0:
        await asyncio.sleep(max(executor.batch_delay_s, 0.12))
    before_recrop_img, before_recrop_bounds = cur_img, cur_bounds
    retry_cap, retry_img = executor._capture_screen()
    r_changed, r_major, r_note = executor._verify_and_record(
        before_img=cur_img, after_cap=retry_cap, after_img=retry_img, logical_xy=r_xy,
        task_id=task_id, epoch=epoch, step_idx=step_idx, recrop_attempt=recrop_attempt,
    )
    history[-1] = f"{history[-1]} {r_note}"
    if r_changed and len(history) >= 2 and "[NO visual change" in history[-2]:
        history[-2] = history[-2].replace("[NO visual change - click may have missed]", "[initial click missed; succeeded on recrop]")
    rec_hit, rec_lbl = executor._record_major_click(retry_step, step.label, r_major, verified_major_clicks, history)
    executor._last_recrop_click = (retry_step, r_xy, before_recrop_img, before_recrop_bounds, retry_cap, retry_img) if (r_changed and r_xy is not None) else None  # type: ignore[attr-defined]
    return (None, retry_img, retry_cap.window_bounds, r_changed or (retry_step.action in _nc.SELF_EVIDENT_ACTIONS), rec_hit, rec_lbl)
