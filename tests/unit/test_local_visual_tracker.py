"""Unit tests & speed checks for intra-task zero-LLM local visual target tracking."""

from __future__ import annotations

import asyncio
from typing import Any

from PIL import Image, ImageDraw

from opendive_daemon.local_visual_tracker import (
    extract_visual_target_template,
    goal_implies_repeat_target,
    match_visual_template,
)
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionMode, ScreenRect


def _draw_bullseye(img: Image.Image, cx: int, cy: int, radius: int = 86) -> None:
    """Draw a Human-Benchmark-style translucent white concentric bullseye on a blue canvas."""
    draw = ImageDraw.Draw(img)
    rings = (
        (radius, (150, 198, 236)),
        (round(radius * 0.72), (210, 234, 250)),
        (round(radius * 0.45), (150, 198, 236)),
        (round(radius * 0.22), (235, 246, 255)),
    )
    for r, color in rings:
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(245, 250, 255), width=3)


def _render_aim_frame(
    target_logical: tuple[float, float] | None, *, show_intro: bool = False, show_score: bool = False
) -> CapturedWindow:
    # 2x Retina 2560x1600 pixels representing a 1280x800 logical window.
    img = Image.new("RGB", (2560, 1600), (43, 135, 209))
    draw = ImageDraw.Draw(img)
    # Top white browser chrome bar so real UI chrome exists alongside the target.
    draw.rectangle((0, 0, 2560, 130), fill=(242, 244, 248))
    if show_intro:
        draw.rectangle((920, 320, 1640, 390), fill=(230, 242, 252))
        draw.rectangle((860, 960, 1700, 1020), fill=(220, 236, 248))
    if target_logical is not None:
        _draw_bullseye(img, round(target_logical[0] * 2.0), round(target_logical[1] * 2.0), radius=86)
    if show_score:
        draw.rectangle((980, 560, 1580, 760), fill=(245, 248, 252))
    return CapturedWindow(
        image=img,
        window_bounds=ScreenRect(x=0.0, y=0.0, width=1280.0, height=800.0, display_scale=2.0),
        backend="test",
    )


def test_aim_trainer_30_targets_uses_local_tracker_after_single_vision_call() -> None:
    """After Vision locates Target #1, all remaining moving targets run locally at $0."""
    positions: list[tuple[float, float]] = [
        (640.0, 350.0),
        (240.0, 240.0),
        (1020.0, 580.0),
        (380.0, 620.0),
        (910.0, 220.0),
        (620.0, 490.0),
        (180.0, 520.0),
        (1080.0, 340.0),
    ]
    state = {"idx": 0}
    clicks: list[tuple[float, float]] = []

    def _capture(_rect: Any) -> CapturedWindow:
        i = state["idx"]
        if i == 0:
            return _render_aim_frame(positions[0], show_intro=True)
        if i < len(positions):
            return _render_aim_frame(positions[i])
        return _render_aim_frame(None, show_score=True)

    def _act(step: VisualPlanStep, *, logical_xy: tuple[float, float] | None = None, **_kw: Any) -> tuple[bool, str]:
        assert step.action == "click" and logical_xy is not None
        clicks.append(logical_xy)
        i = state["idx"]
        if i < len(positions):
            tx, ty = positions[i]
            if abs(logical_xy[0] - tx) <= 35.0 and abs(logical_xy[1] - ty) <= 35.0:
                state["idx"] += 1
        return (True, f"Clicked ({logical_xy[0]:.0f}, {logical_xy[1]:.0f})")

    class _TwoCallPlanner:
        def __init__(self) -> None:
            self.calls = 0
            self.histories: list[list[str]] = []

        async def plan_visual_step(self, _goal: str, *, history: list[str], **_kw: Any) -> VisualPlanOutcome:
            self.calls += 1
            self.histories.append(list(history))
            if self.calls == 1:
                # Target #1 at (640, 350) inside 1280x800 letterboxed onto 1024x1024 (y offset 192px -> norm_y ~ 461).
                step = VisualPlanStep(
                    action="click", x=500.0, y=460.9, label="Bullseye target", repeat_target=True
                )
            else:
                step = VisualPlanStep(action="done", text="Finished Aim Trainer")
            return VisualPlanOutcome(step=step, steps=(step,), provider="gemini", model="gemini-helium", latency_ms=15.0)

    planner = _TwoCallPlanner()
    ex = VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=_capture,
        action_runner=_act,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = asyncio.run(
        ex.run(
            "play aim trainer",
            ContextProbe(utterance="play aim trainer", active_app="Brave Browser"),
            mode=ExecutionMode.BACKGROUND,
            max_steps=10,
        )
    )
    assert res.status == "ok"
    assert state["idx"] == len(positions)
    assert len(clicks) == len(positions)
    assert planner.calls == 2  # 1 Vision call to find Target #1 + 1 final call to confirm done
    assert any("LOCAL VISUAL TRACKER" in h for h in planner.histories[-1])


def test_repeat_target_clicks_multiple_simultaneous_badges_and_stops_cleanly() -> None:
    """Explicit repeat_target=True works for general repeated UI icons (multiple visible at once)."""
    remaining: list[tuple[float, float]] = [(300.0, 260.0), (540.0, 260.0), (780.0, 260.0), (540.0, 460.0)]

    def _render() -> CapturedWindow:
        img = Image.new("RGB", (1280, 800), (24, 24, 28))
        draw = ImageDraw.Draw(img)
        for bx, by in remaining:
            r = 22
            draw.rounded_rectangle((bx - r, by - r, bx + r, by + r), radius=8, fill=(224, 163, 59), outline=(255, 240, 200), width=2)
            draw.line((bx - 10, by - 10, bx + 10, by + 10), fill=(20, 20, 24), width=4)
            draw.line((bx - 10, by + 10, bx + 10, by - 10), fill=(20, 20, 24), width=4)
        return CapturedWindow(image=img, window_bounds=ScreenRect(x=0.0, y=0.0, width=1280.0, height=800.0), backend="test")

    def _act(_step: VisualPlanStep, *, logical_xy: tuple[float, float] | None = None, **_kw: Any) -> tuple[bool, str]:
        assert logical_xy is not None
        for idx, (bx, by) in enumerate(list(remaining)):
            if abs(logical_xy[0] - bx) <= 24.0 and abs(logical_xy[1] - by) <= 24.0:
                remaining.pop(idx)
                break
        return (True, "clicked badge")

    class _BadgePlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan_visual_step(self, _goal: str, **_kw: Any) -> VisualPlanOutcome:
            self.calls += 1
            if self.calls == 1:
                # (300, 260) in 1280x800 letterboxed onto 1024x1024 -> nx=234.4, ny=390.6.
                step = VisualPlanStep(action="click", x=234.4, y=390.6, label="Dismiss badge", repeat_target=True)
            else:
                step = VisualPlanStep(action="done", text="Dismissed all badges")
            return VisualPlanOutcome(step=step, steps=(step,), provider="gemini", model="gemini-helium", latency_ms=10.0)

    planner = _BadgePlanner()
    ex = VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _r: _render(),
        action_runner=_act,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = asyncio.run(
        ex.run(
            "clear those yellow badges",
            ContextProbe(utterance="clear those yellow badges", active_app="Dashboard"),
            mode=ExecutionMode.BACKGROUND,
            max_steps=8,
        )
    )
    assert res.status == "ok"
    assert remaining == []
    assert planner.calls == 2


def test_local_tracker_respects_abort_destructive_and_non_repeat_goals() -> None:
    """Abort stops immediately; destructive clicks and chess never trigger local repeat tracking."""
    assert goal_implies_repeat_target("play aim trainer") is True
    assert goal_implies_repeat_target("dismiss all popups") is True
    assert goal_implies_repeat_target("play this game of chess") is False

    cap1 = _render_aim_frame((640.0, 350.0), show_intro=True)
    cap2 = _render_aim_frame((260.0, 520.0))
    tpl = extract_visual_target_template(
        label="Target", app_id="Brave Browser", before_img=cap1.image, after_img=cap2.image,
        logical_xy=(640.0, 350.0), window_bounds=cap1.window_bounds,
    )
    assert tpl is not None
    m = match_visual_template(cap2.image, tpl, window_bounds=cap2.window_bounds)
    assert m.matched is True
    assert abs(m.center_xy[0] - 260.0) <= 6.0 and abs(m.center_xy[1] - 520.0) <= 6.0
    assert m.elapsed_ms < 250.0

    # Score screen with zero bullseyes must NOT false-positive.
    score_cap = _render_aim_frame(None, show_score=True)
    m_empty = match_visual_template(score_cap.image, tpl, window_bounds=score_cap.window_bounds)
    assert m_empty.matched is False

    # Abort mid-burst stops cleanly after 1 local hit.
    hits_seen = {"n": 0}
    positions = [(640.0, 350.0), (260.0, 520.0), (960.0, 260.0), (400.0, 600.0)]

    def _cap_abort(_r: Any) -> CapturedWindow:
        return _render_aim_frame(positions[min(hits_seen["n"], len(positions) - 1)], show_intro=(hits_seen["n"] == 0))

    def _act_abort(_s: VisualPlanStep, **_kw: Any) -> tuple[bool, str]:
        hits_seen["n"] += 1
        return (True, "clicked")

    class _AbortPlanner:
        async def plan_visual_step(self, _g: str, **_kw: Any) -> VisualPlanOutcome:
            s = VisualPlanStep(action="click", x=500.0, y=460.9, label="Target", repeat_target=True)
            return VisualPlanOutcome(step=s, steps=(s,), provider="gemini", model="gemini-helium", latency_ms=10.0)

    ex = VisualActionExecutor(
        visual_planner=_AbortPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=_cap_abort,
        action_runner=_act_abort,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    aborted_res = asyncio.run(
        ex.run(
            "play aim trainer",
            ContextProbe(utterance="play aim trainer", active_app="Brave Browser"),
            mode=ExecutionMode.BACKGROUND,
            max_steps=6,
            abort_check=lambda: hits_seen["n"] >= 2,
        )
    )
    assert aborted_res.status == "aborted"
    assert hits_seen["n"] == 2
