"""Tests for visual completion verification feedback, loop guard, natural scroll fastpath, and polite stops."""

from __future__ import annotations

from typing import Any

import pytest
from PIL import Image, ImageDraw

from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import (
    VISUAL_PLANNER_SYSTEM_PROMPT,
    VisualPlanOutcome,
    VisualPlanStep,
)
from opendive_protocol.actions import ActionKind, ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionTier, ScreenRect
from opendive_router import match_fastpath, match_parametric, match_tier0


def _frame(color: tuple[int, int, int], size: tuple[int, int] = (1280, 720)) -> Image.Image:
    return Image.new("RGB", size, color)


def _roi_toggled(img: Image.Image, cx: int = 640, cy: int = 360, half: int = 8) -> Image.Image:
    out = img.copy()
    ImageDraw.Draw(out).rectangle([cx - half, cy - half, cx + half, cy + half], fill=(245, 245, 245))
    return out


class _ScriptedPlanner:
    def __init__(self, steps: list[VisualPlanStep]) -> None:
        self._steps = list(steps)
        self.histories: list[list[str]] = []

    async def plan_visual_step(
        self, goal: str, *, screenshot_png: bytes, ax_text: str = "",
        history: Any = (), active_app: str = "", image_mime: str = "image/png",
    ) -> VisualPlanOutcome:
        _ = (goal, screenshot_png, ax_text, active_app, image_mime)
        self.histories.append(list(history))
        step = self._steps.pop(0) if self._steps else VisualPlanStep(action="done", text="Fallback done")
        return VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="stub-vlm", latency_ms=2.0)


@pytest.mark.asyncio
async def test_verify_and_record_appends_rich_notes_to_planner_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    dark = _frame((20, 20, 20))
    roi_changed = _roi_toggled(dark)
    bright_jump = _frame((220, 220, 220))

    # Step 1: click misses (dark -> dark) -> NO visual change; recrop disabled so planner sees note directly.
    # Step 2: click causes localized ROI change (dark -> roi_changed) -> UI changed.
    # Step 3: click causes major page jump (roi_changed -> bright_jump) -> major screen/page transition.
    # Step 4: done.
    frames = [dark, dark, dark, roi_changed, roi_changed, bright_jump, bright_jump]
    planner = _ScriptedPlanner([
        VisualPlanStep(action="click", x=500.0, y=500.0, label="MissTarget"),
        VisualPlanStep(action="click", x=500.0, y=500.0, label="SmallToggle"),
        VisualPlanStep(action="click", x=500.0, y=500.0, label="ChapterLink"),
        VisualPlanStep(action="done", text="All checked"),
    ])
    executor = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=frames.pop(0) if frames else bright_jump, window_bounds=bounds, backend="test"),
        action_runner=lambda s, **__: (True, f"{s.action} {s.label}"),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await executor.run(
        "click chapter", ContextProbe(utterance="click chapter", active_app="Chrome"), max_steps=5,
    )
    assert res.status == "ok"
    assert len(planner.histories) == 4
    assert any("[NO visual change - click may have missed]" in h for h in planner.histories[1])
    assert any("[LOCAL UI CHANGE (roi_mad=" in h for h in planner.histories[2])
    assert any("[VERIFIED: major screen/page transition (mad=" in h for h in planner.histories[3])
    assert any("NOTE: Click on 'ChapterLink' already caused a major page jump" in h for h in planner.histories[3])


@pytest.mark.asyncio
async def test_youtube_timestamp_loop_guard_breaks_cleanly_after_second_verified_jump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replays live YouTube bug: miss -> recrop jump (wrong) -> scroll -> jump (right) -> scroll blocked cleanly."""
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    desc_view = _frame((25, 25, 25))
    wrong_player = _frame((180, 40, 40))
    desc_view_2 = _frame((30, 30, 30))
    right_player = _frame((40, 200, 80))

    # Captures:
    # Step 1: start(desc_view) -> click misses(desc_view) -> recrop click jumps(wrong_player)
    # Step 2: start(wrong_player) -> scroll down (no pointer verify capture)
    # Step 3: start(desc_view_2) -> click jumps(right_player)
    # Step 4: start(right_player) -> planner tries to scroll down again -> loop guard breaks cleanly!
    frames = [desc_view, desc_view, wrong_player, wrong_player, desc_view_2, right_player, right_player]
    executed: list[str] = []
    label = "Jump to The 2008 Blackout"
    planner = _ScriptedPlanner([
        VisualPlanStep(action="click", x=500.0, y=500.0, label=label),      # Step 1 initial (misses)
        VisualPlanStep(action="click", x=500.0, y=500.0, label=label),      # Step 1 recrop (jumps -> count=1)
        VisualPlanStep(action="scroll", direction="down", amount=600),      # Step 2 (allowed since count==1)
        VisualPlanStep(action="click", x=500.0, y=500.0, label=label),      # Step 3 (jumps -> count=2)
        VisualPlanStep(action="scroll", direction="down", amount=600),      # Step 4 (blocked -> status="ok")
        VisualPlanStep(action="click", x=500.0, y=500.0, label=label),      # Should never execute
    ])
    executor = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=frames.pop(0) if frames else right_player, window_bounds=bounds, backend="test"),
        action_runner=lambda s, **__: executed.append(f"{s.action}:{s.label or s.direction}") or (True, f"{s.action} {s.label or s.direction}"),
        max_recrop_retries=1, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await executor.run(
        "click the 2008 blackout timestamp",
        ContextProbe(utterance="click the 2008 blackout timestamp", active_app="Chrome"),
        max_steps=12,
    )
    assert res.status == "ok"
    assert res.steps_taken == 4
    assert label in res.message
    assert executed == [f"click:{label}", f"click:{label}", "scroll:down", f"click:{label}"]


@pytest.mark.asyncio
async def test_loop_guard_breaks_on_third_identical_verified_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    f_a, f_b, f_c = _frame((10, 10, 10)), _frame((210, 210, 210)), _frame((20, 140, 220))
    frames = [f_a, f_b, f_b, f_c, f_c]
    executed: list[str] = []
    label = "Jump to The 2008 Blackout"
    planner = _ScriptedPlanner([
        VisualPlanStep(action="click", x=500.0, y=500.0, label=label),
        VisualPlanStep(action="click", x=500.0, y=500.0, label=label),
        VisualPlanStep(action="click", x=500.0, y=500.0, label=label),
    ])
    executor = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=frames.pop(0) if frames else f_c, window_bounds=bounds, backend="test"),
        action_runner=lambda s, **__: executed.append(s.label) or (True, f"click {s.label}"),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await executor.run("click blackout", ContextProbe(utterance="click blackout", active_app="Chrome"), max_steps=8)
    assert res.status == "ok"
    assert res.steps_taken == 3
    assert len(executed) == 2


@pytest.mark.asyncio
async def test_missed_clicks_never_trigger_premature_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    static = _frame((40, 40, 40))
    planner = _ScriptedPlanner([
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Missing Button"),
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Missing Button"),
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Missing Button"),
    ])
    executor = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=static, window_bounds=bounds, backend="test"),
        action_runner=lambda s, **__: (True, f"click {s.label}"),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await executor.run("click missing", ContextProbe(utterance="click missing", active_app="Chrome"), max_steps=3)
    assert res.status == "max_steps_exhausted"
    assert res.continuation is not None and res.continuation.steps_taken == 3
    assert res.ok is False


@pytest.mark.parametrize(
    ("utterance", "expected_direction"),
    [
        ("Actually can you go back up", "up"),
        ("Actually, can you go back up?", "up"),
        ("Scroll back up", "up"),
        ("go back up", "up"),
        ("go back down", "down"),
        ("scroll back down", "down"),
        ("Wait, scroll back up", "up"),
        ("Hey, can you scroll back down?", "down"),
        ("Okay go back up", "up"),
        ("Ok, scroll back down a little", "down"),
    ],
)
def test_natural_scroll_back_phrases_hit_tier15_fastpath(utterance: str, expected_direction: str) -> None:
    plan = match_fastpath(utterance)
    assert plan is not None
    assert plan.tier == ExecutionTier.TIER1_5
    step = plan.steps[0]
    assert step.kind == ActionKind.WINDOW_MANAGE
    assert step.params["command"] == "scroll"
    assert step.params["direction"] == expected_direction


@pytest.mark.parametrize("utterance", ["go back", "can you go back", "actually go back", "please go back"])
def test_bare_go_back_still_matches_browser_back(utterance: str) -> None:
    plan = match_parametric(utterance)
    assert plan is not None
    assert plan.tier == ExecutionTier.TIER1_5
    assert plan.steps[0].kind == ActionKind.WINDOW_MANAGE
    assert plan.steps[0].target == "browser_back"
    assert plan.steps[0].params == {"command": "browser_back"}


@pytest.mark.parametrize(
    "utterance",
    ["that's good", "That's good.", "That\u2019s good!", "all good", "you're good", "that's enough", "c'est bon", "arrête"],
)
def test_natural_polite_stop_phrases_match_tier0_cancel(utterance: str) -> None:
    plan = match_tier0(utterance)
    assert plan is not None
    assert plan.tier == ExecutionTier.TIER0
    assert plan.steps[0].kind == ActionKind.CANCEL
    assert plan.steps[0].target == "active_task"


def test_visual_planner_prompt_includes_page_jump_and_verification_discipline() -> None:
    assert "[VERIFIED: major screen/page transition]" in VISUAL_PLANNER_SYSTEM_PROMPT
    assert "[NO visual change]" in VISUAL_PLANNER_SYSTEM_PROMPT
    assert "action='done'" in VISUAL_PLANNER_SYSTEM_PROMPT
    assert "FAST SINGLE-CLICK COMPLETION" in VISUAL_PLANNER_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_compound_click_done_finishes_in_one_step_when_verified_and_drops_done_on_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    f0, f1 = _frame((20, 20, 20)), _frame((210, 210, 210))

    class _BatchPlanner:
        def __init__(self, batches: list[tuple[VisualPlanStep, ...]]) -> None:
            self._batches = list(batches)
            self.calls = 0

        async def plan_visual_step(self, *_a: Any, **_kw: Any) -> VisualPlanOutcome:
            self.calls += 1
            steps = self._batches.pop(0) if self._batches else (VisualPlanStep(action="done", text="Done"),)
            return VisualPlanOutcome(step=steps[0], steps=steps, provider="stub", model="stub", latency_ms=5.0)

    # 1) Verified click -> executes trailing done in Step 1 with ZERO Step 2 vision call!
    frames_ok = [f0, f1]
    p_ok = _BatchPlanner([
        (VisualPlanStep(action="click", x=500.0, y=500.0, label="Open History"), VisualPlanStep(action="done", text="Opened History")),
    ])
    res_ok = await VisualActionExecutor(
        visual_planner=p_ok, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=frames_ok.pop(0) if frames_ok else f1, window_bounds=bounds, backend="test"),
        action_runner=lambda s, **__: (True, f"click {s.label}"),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    ).run("open history", ContextProbe(utterance="open history", active_app="Brave Browser"), max_steps=4)
    assert res_ok.status == "ok" and res_ok.message == "Opened History" and p_ok.calls == 1

    # 2) Missed click (f0 -> f0) -> MUST drop trailing done and call Step 2 instead of falsely completing!
    frames_miss = [f0, f0, f0, f1]
    p_miss = _BatchPlanner([
        (VisualPlanStep(action="click", x=500.0, y=500.0, label="Open History"), VisualPlanStep(action="done", text="False done")),
        (VisualPlanStep(action="click", x=500.0, y=500.0, label="Open History"), VisualPlanStep(action="done", text="Retry succeeded")),
    ])
    res_miss = await VisualActionExecutor(
        visual_planner=p_miss, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=frames_miss.pop(0) if frames_miss else f1, window_bounds=bounds, backend="test"),
        action_runner=lambda s, **__: (True, f"click {s.label}"),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    ).run("open history", ContextProbe(utterance="open history", active_app="Brave Browser"), max_steps=4)
    assert res_miss.status == "ok" and res_miss.message == "Retry succeeded" and p_miss.calls == 2


@pytest.mark.asyncio
async def test_visual_executor_pauses_cleanly_when_user_switches_app_mid_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    f0, f1 = _frame((20, 20, 20)), _frame((200, 200, 200))

    class _SwitchAdapter:
        def get_active_window(self) -> Any:
            return type("W", (), {"app_name": "Notes", "window_title": "Notes", "url": None})()

    frames = [f0, f1]
    planner = _ScriptedPlanner([
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Open History"),
        VisualPlanStep(action="open_url", text="https://youtube.com/feed/history", label="Hijack screen"),
    ])
    res = await VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(), adapter=_SwitchAdapter(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=frames.pop(0) if frames else f1, window_bounds=bounds, backend="test"),
        action_runner=lambda s, **__: (True, f"{s.action} {s.label}"),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    ).run("open history", ContextProbe(utterance="open history", active_app="Brave Browser"), max_steps=4)
    assert res.status == "ok" and "switched to Notes" in res.message
    assert len(planner.histories) == 1
