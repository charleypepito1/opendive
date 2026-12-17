"""Universal multimodal Vision+Native-OS task runner for ``LiveAgentLoop``."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from opendive_daemon.agent_backends import AgentRunResult, ObservationSnapshot
from opendive_daemon.telemetry import LatencyLogger
from opendive_mcp.vision_helpers import ChangeGate, image_to_jpeg_bytes, mask_outside_window
from opendive_mcp.vision_tier3 import (
    capture_active_window_ram,
    image_to_png_bytes,
    letterbox_pad_image,
    unmap_normalized_point,
)
from opendive_mcp.visual_planner import VisualPlannerClient, VisualPlanStep
from opendive_os.base import OSAdapter
from opendive_os.native_actions import (
    click_point,
    press_hotkey,
    restore_non_hud_focus,
    scroll_with_focus_restore,
    slow_scroll,
)
from opendive_os.tab_switcher import focus_browser_tab
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    ExecutionMode,
    ExecutionTier,
    OverlayClearEvent,
    OverlayHighlightEvent,
    ScreenRect,
    StatusUpdateEvent,
)
from opendive_router.safety_gate import (
    check_name_floor_override,
    is_clipboard_paste_action,
    is_denied_shell_text,
)
from opendive_router.structured_router import scrub_secrets


def _execute_visual_action(
    step: VisualPlanStep,
    *,
    logical_xy: tuple[float, float] | None,
    adapter: OSAdapter | None,
    abort_check: Callable[[], bool] | None,
) -> tuple[bool, str]:
    act = step.action
    if act in {"click", "double_click", "right_click"}:
        if logical_xy is None:
            return (False, f"Vision planner omitted (x, y) for {act}")
        btn = "right" if act == "right_click" else "left"
        clicks = 2 if act == "double_click" else 1
        res = click_point(logical_xy[0], logical_xy[1], button=btn, clicks=clicks)
        return (res.ok, f"{act} {step.label or res.message}".strip())

    if act == "type":
        if logical_xy is not None:
            click_point(logical_xy[0], logical_xy[1])
        text = step.text or ""
        if adapter is None:
            return (False, "No OSAdapter available to type text")
        res = adapter.inject_text(text)
        if res.ok and step.submit:
            press_hotkey("enter")
        return (res.ok, f"Typed '{text[:40]}'" if res.ok else res.message)

    if act == "press":
        res = press_hotkey(step.text or "")
        return (res.ok, res.message)

    if act == "scroll":
        direction = step.direction or "down"
        amt = int(step.amount or 360)
        x_val = logical_xy[0] if logical_xy is not None else None
        y_val = logical_xy[1] if logical_xy is not None else None
        res = scroll_with_focus_restore(direction, amt, x=x_val, y=y_val)
        return (res.ok, res.message)

    if act == "slow_scroll":
        direction = step.direction or "down"
        steps = int(step.amount or 12)
        res = slow_scroll(direction, steps=steps, abort_check=abort_check)
        return (res.ok, res.message)

    if act == "open_url":
        if adapter is None or not step.text:
            return (False, "Missing URL or OSAdapter")
        res = adapter.open_url(step.text)
        return (res.ok, f"Opened {step.text}" if res.ok else res.message)

    if act == "focus_tab":
        res = focus_browser_tab(step.text or step.label)
        return (res.ok, res.message)

    if act == "read_clipboard":
        if adapter is None:
            return (False, "No OSAdapter available to read clipboard")
        res = adapter.clipboard_read()
        snippet = (res.message or "").strip()[:800]
        return (res.ok, f"Clipboard content: {snippet}" if res.ok else res.message)

    return (True, step.reasoning or act)


async def run_visual_task(
    goal: str,
    probe: ContextProbe,
    *,
    visual_planner: VisualPlannerClient,
    config: OpenDiveConfig,
    mode: ExecutionMode,
    max_steps: int,
    observe_fn: Callable[[ContextProbe], Awaitable[ObservationSnapshot]],
    adapter: OSAdapter | None,
    change_gate: ChangeGate,
    telemetry: LatencyLogger,
    emit: Callable[[Any], None],
    abort_check: Callable[[], bool] | None = None,
    human_approved: bool = False,
) -> AgentRunResult:
    """Run a universal screenshot+AX multi-step loop across any desktop or browser app."""
    history: list[str] = []
    restore_non_hud_focus()

    try:
        for step_idx in range(1, max_steps + 1):
            if abort_check is not None and abort_check():
                return AgentRunResult(status="aborted", message="Aborted by user", tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)

            t_step = time.perf_counter()
            emit(
                StatusUpdateEvent(
                    phase="seeing",
                    detail=f"Seeing {probe.active_app or 'screen'}…",
                    step_index=step_idx,
                    total_steps=max_steps,
                )
            )
            captured = capture_active_window_ram(None)
            img = captured.image
            if config.safety.scoped_app:
                img = mask_outside_window(img, captured.window_bounds)
            change_gate.check(img)
            padded, transform = letterbox_pad_image(
                img, canvas_size=config.vision.letterbox_size, window_bounds=captured.window_bounds
            )
            if config.vision.prefer_jpeg:
                frame_bytes = image_to_jpeg_bytes(
                    padded,
                    max_edge=config.vision.jpeg_max_edge,
                    quality=config.vision.jpeg_quality,
                )
                image_mime = "image/jpeg"
            else:
                frame_bytes = image_to_png_bytes(padded)
                image_mime = "image/png"
            # Skip slow sequential ocu AX pre-scrape on visual steps (cut ~1-3 s/step!).
            _ = observe_fn
            obs_ms = (time.perf_counter() - t_step) * 1000.0

            t_inf0 = time.perf_counter()
            try:
                outcome = await visual_planner.plan_visual_step(
                    goal,
                    screenshot_png=frame_bytes,
                    ax_text="",
                    history=history,
                    active_app=probe.active_app,
                    image_mime=image_mime,
                )
            except Exception as exc:
                return AgentRunResult(
                    status="error",
                    message=scrub_secrets(f"Visual planner failed: {exc}"),
                    tier=ExecutionTier.TIER3A,
                    steps_taken=step_idx - 1,
                    history=history,
                )
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0
            batch = outcome.steps if outcome.steps else (outcome.step,)
            for b_idx, step in enumerate(batch):
                if abort_check is not None and abort_check():
                    return AgentRunResult(status="aborted", message="Aborted by user", tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
                if step.action == "done":
                    return AgentRunResult(
                        status="ok",
                        message=step.text or step.reasoning or "Done",
                        tier=ExecutionTier.TIER3A,
                        steps_taken=step_idx,
                        history=history,
                    )
                if step.action == "ask_user":
                    return AgentRunResult(
                        status="ok",
                        message=step.text or step.reasoning or "Needs user input",
                        tier=ExecutionTier.TIER3A,
                        steps_taken=step_idx,
                        history=history,
                    )
                if step.action == "wait":
                    await asyncio.sleep(0.5)
                    history.append("Waited 0.5s for UI")
                    continue

                logical_xy: tuple[float, float] | None = None
                target_bounds: ScreenRect | None = None
                if step.x is not None and step.y is not None:
                    pt = unmap_normalized_point(step.x, step.y, transform)
                    logical_xy = (pt.x, pt.y)
                    target_bounds = ScreenRect(
                        x=max(0.0, pt.x - 18.0), y=max(0.0, pt.y - 18.0), width=36.0, height=36.0
                    )
                    emit(
                        OverlayHighlightEvent(
                            target_id=f"vis-{step_idx}-{b_idx}",
                            bounds=target_bounds,
                            label=f"[dry-run] {step.label or step.action}" if mode == ExecutionMode.DRY_RUN else (step.label or step.action),
                            step_index=step_idx,
                            total_steps=max_steps,
                            style="box" if step.action == "type" else "ring",
                            ttl_ms=config.overlay.highlight_ttl_ms,
                        )
                    )

                if step.text and is_denied_shell_text(step.text):
                    return AgentRunResult(
                        status="blocked",
                        message=f"Blocked by DENY_TEXT safety rule: {step.text[:60]}",
                        tier=ExecutionTier.TIER3A,
                        steps_taken=step_idx,
                        history=history,
                    )

                needs_red = (
                    step.is_destructive_ui
                    or check_name_floor_override(step.label or step.target_ref)
                    or (config.safety.confirm_clipboard_paste and is_clipboard_paste_action(step.action, step.text))
                )
                if needs_red and not human_approved:
                    return AgentRunResult(
                        status="needs_confirmation",
                        message=f"Confirm irreversible action: {step.action} {step.label or step.text or ''}".strip(),
                        tier=ExecutionTier.TIER3A,
                        steps_taken=step_idx - 1,
                        history=history,
                        target_bounds=target_bounds,
                    )

                if mode == ExecutionMode.DRY_RUN:
                    preview = f"[dry-run] Would {step.action} {step.label or step.text or ''}".strip()
                    history.append(preview)
                    return AgentRunResult(
                        status="dry_run",
                        message=preview,
                        tier=ExecutionTier.TIER3A,
                        steps_taken=step_idx,
                        history=history,
                        target_bounds=target_bounds,
                    )

                emit(
                    StatusUpdateEvent(
                        phase="acting",
                        detail=f"{step.action.replace('_', ' ').title()} {step.label or step.text or ''}".strip(),
                        step_index=step_idx,
                        total_steps=max_steps,
                    )
                )
                t_disp0 = time.perf_counter()
                ok, desc = await asyncio.to_thread(
                    _execute_visual_action,
                    step,
                    logical_xy=logical_xy,
                    adapter=adapter,
                    abort_check=abort_check,
                )
                disp_ms = (time.perf_counter() - t_disp0) * 1000.0
                telemetry.log(
                    stage="visual_step",
                    utterance=goal,
                    tier=ExecutionTier.TIER3A.value,
                    total_ms=(time.perf_counter() - t_step) * 1000.0,
                    observation_ms=obs_ms if b_idx == 0 else 0.0,
                    inference_ms=inf_ms if b_idx == 0 else 0.0,
                    dispatch_ms=disp_ms,
                    exec_ms=disp_ms,
                )
                history.append(desc)
                human_approved = False
                if not ok:
                    return AgentRunResult(status="error", message=desc, tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history)
                if b_idx + 1 < len(batch):
                    await asyncio.sleep(0.08)
            await asyncio.sleep(0.18)

        return AgentRunResult(
            status="ok",
            message=history[-1] if history else "Reached max visual steps",
            tier=ExecutionTier.TIER3A,
            steps_taken=max_steps,
            history=history,
        )
    finally:
        emit(OverlayClearEvent(target_id=None))


__all__ = ["run_visual_task"]
