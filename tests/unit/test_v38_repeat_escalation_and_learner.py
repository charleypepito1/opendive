"""Unit tests for repeat-command Vision escalation, LearningRuntime verb/failure tracking, and post-press verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.learning_runtime import LearningRuntime
from opendive_daemon.repeat_escalation import (
    RepeatEscalationTracker,
    infer_intent_verb,
    is_naturally_repeatable,
    normalize_repeat_key,
)
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionTier, ScreenRect, TriggerSource
from opendive_router.skill_schema import SkillTier


def test_intent_verb_inference_and_repeat_normalization() -> None:
    assert infer_intent_verb("can you full screen it") == "fullscreen"
    assert infer_intent_verb("scroll down a bit") == "scroll"
    assert infer_intent_verb("pause the video") == "media"
    assert infer_intent_verb("open GeForce NOW") == "open_app"
    assert infer_intent_verb("click the dots next to play") == "click"

    assert normalize_repeat_key("Can you full screen it?") == "fullscreen it"
    assert normalize_repeat_key("full screen it again please") == "fullscreen it"
    assert is_naturally_repeatable("scroll down") is True
    assert is_naturally_repeatable("volume up") is True
    assert is_naturally_repeatable("again") is True
    assert is_naturally_repeatable("can you full screen it") is False
    assert is_naturally_repeatable("can you full screen it again") is False


def test_repeat_tracker_escalates_fullscreen_repeat_and_ignores_scroll() -> None:
    tracker = RepeatEscalationTracker(window_s=25.0)
    tracker.record(
        "can you full screen it",
        app_id="brave.exe",
        tier="tier1.5",
        message="Pressed f",
        now_s=100.0,
    )
    sig = tracker.check_repeat("full screen it again", app_id="brave.exe", now_s=106.0)
    assert sig is not None
    assert sig.previous_tier == "tier1.5"
    assert "Pressed f" in sig.retry_prompt_note
    assert sig.retry_prompt_note.startswith("[RETRY:")

    # Naturally repeatable actions like scroll never trigger failure escalation.
    tracker.record("scroll down", app_id="brave.exe", tier="tier1.5", message="Scrolled down", now_s=120.0)
    assert tracker.check_repeat("scroll down", app_id="brave.exe", now_s=122.0) is None


def test_daemon_repeat_command_penalizes_learner_and_escalates_with_retry_note(tmp_path: Path) -> None:
    seen_goals: list[str] = []

    class _StubAgentLoop:
        def __init__(self) -> None:
            self.visual_redactor_ready = False
            self.learning_runtime: Any = None
            self.keyframe_ring: Any = None
            self.keyframe_watcher: Any = None

        async def run_task(self, utterance: str, probe: ContextProbe, **_kw: Any) -> Any:
            from opendive_daemon.agent_backends import AgentRunResult

            seen_goals.append(utterance)
            if len(seen_goals) == 1:
                return AgentRunResult(status="ok", message="Pressed f", tier=ExecutionTier.TIER1_5, steps_taken=1, history=["Pressed f"])
            return AgentRunResult(status="ok", message="Clicked Fullscreen button", tier=ExecutionTier.TIER3A, steps_taken=2, history=["Clicked Fullscreen button"])

    class _StubAdapter:
        def get_active_window(self) -> Any:
            from types import SimpleNamespace

            return SimpleNamespace(os_name="windows", session_type="win32", app_name="brave.exe", window_title="YouTube - Brave", url="https://www.youtube.com/watch?v=abc")

    with LearningRuntime(tmp_path / "skills") as lr:
        daemon = HeadlessDaemon(
            config=OpenDiveConfig(),
            adapter=_StubAdapter(),  # type: ignore[arg-type]
            agent_loop=_StubAgentLoop(),  # type: ignore[arg-type]
            learning_runtime=lr,
        )
        # First attempt: normal utterance -> agent loop tries fast shortcut ("Pressed f").
        out1 = daemon.on_utterance("can you full screen it", trigger_source=TriggerSource.HOTKEY)
        assert out1.status == "executed"
        assert seen_goals[0] == "can you full screen it"

        # Second identical attempt seconds later -> escalates with [RETRY:...] and logs failure to bandit!
        out2 = daemon.on_utterance("can you full screen it again", trigger_source=TriggerSource.HOTKEY)
        assert out2.status == "executed"
        assert len(seen_goals) == 2
        assert seen_goals[1].startswith("[RETRY:")
        assert "Pressed f" in seen_goals[1]

        # Verify LearningRuntime recorded under "fullscreen" verb (not hardcoded "click") and prefers VISION after silent failure!
        rows = lr.store._conn.execute(
            "SELECT tier, pulls, reward_sum FROM bandit_arms WHERE app_id = ? AND etld_plus_1 = ? AND intent_verb = ?",
            ("brave.exe", "youtube.com", "fullscreen"),
        ).fetchall()
        by_tier = {r[0]: (int(r[1]), float(r[2])) for r in rows}
        assert "DOM_MAP" in by_tier and by_tier["DOM_MAP"][0] >= 2
        assert "VISION" in by_tier
        assert lr.store.select_tier("brave.exe", "youtube.com", "fullscreen", [SkillTier.DOM_MAP, SkillTier.VISION]) == SkillTier.VISION


@pytest.mark.asyncio
async def test_visual_executor_verifies_press_before_trailing_done_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If Vision emits [press('f'), done] and screen does NOT change, break before done and click UI."""
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    normal_frame = Image.new("RGB", (1280, 720), (24, 24, 24))
    fullscreen_frame = Image.new("RGB", (1280, 720), (220, 220, 220))

    # Step 1 capture: normal -> press('f') -> post-press capture: STILL normal (no change -> skip trailing done!)
    # Step 2 capture: normal -> click Fullscreen -> post-click capture: fullscreen_frame (changed!) -> done
    frames = [normal_frame, normal_frame, normal_frame, fullscreen_frame, fullscreen_frame]
    histories: list[list[str]] = []
    executed: list[str] = []

    class _TwoStepPlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan_visual_step(
            self, goal: str, *, screenshot_png: bytes, ax_text: str = "",
            history: Any = (), active_app: str = "", image_mime: str = "image/png",
        ) -> VisualPlanOutcome:
            _ = (goal, screenshot_png, ax_text, active_app, image_mime)
            self.calls += 1
            histories.append(list(history))
            if self.calls == 1:
                steps = (
                    VisualPlanStep(action="press", text="f", label="Fullscreen shortcut"),
                    VisualPlanStep(action="done", text="Fullscreened"),
                )
            elif self.calls == 2:
                steps = (
                    VisualPlanStep(action="click", x=900.0, y=740.0, label="Fullscreen button"),
                    VisualPlanStep(action="done", text="Fullscreened via button"),
                )
            else:
                steps = (VisualPlanStep(action="done", text="Done"),)
            return VisualPlanOutcome(step=steps[0], steps=steps, provider="stub", model="stub", latency_ms=2.0)

    executor = VisualActionExecutor(
        visual_planner=_TwoStepPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _: CapturedWindow(image=frames.pop(0) if frames else fullscreen_frame, window_bounds=bounds, backend="test"),
        action_runner=lambda s, **__: executed.append(f"{s.action}:{s.text or s.label}") or (True, f"{s.action} {s.text or s.label}"),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await executor.run(
        "full screen it",
        ContextProbe(utterance="full screen it", active_app="brave.exe"),
        max_steps=4,
    )
    assert res.status == "ok"
    assert executed == ["press:f", "click:Fullscreen button"]
    assert len(histories) >= 2
    assert any("[NO visual change" in h for h in histories[1])


def test_retry_goal_never_routes_to_qa_and_relative_tab_skips_literal_fastpath() -> None:
    from opendive_daemon.headless_dispatch import _is_screen_qa_utterance
    from opendive_daemon.repeat_escalation import strip_retry_header
    from opendive_router import match_fastpath

    retry_goal = "[RETRY: Previous attempt did NOT take effect.]\nGoal: Can you check the other YouTube tab?"
    assert _is_screen_qa_utterance(retry_goal) is False
    assert strip_retry_header(retry_goal) == "Can you check the other YouTube tab?"

    # Conversational lead-ins + Whisper trailing '?' on actions must NEVER route to read-only Q&A!
    assert _is_screen_qa_utterance("Now can you click the Stormy Rain and Thunder from Inside Car?") is False
    assert _is_screen_qa_utterance("Okay, hey can you open the video?") is False
    assert _is_screen_qa_utterance("Wait can you pause it?") is False
    # Genuine questions still route to Screen Q&A cleanly.
    assert _is_screen_qa_utterance("Now what is on my screen?") is True
    assert _is_screen_qa_utterance("Can you tell me what this says?") is True
    assert _is_screen_qa_utterance("Summarize this page") is True

    # "other YouTube tab" must NOT search for literal title "other YouTube" - it extracts "YouTube" + prefer_other=True.
    other_plan = match_fastpath("Can you click the other YouTube tab?")
    assert other_plan is not None and other_plan.steps[0].target.lower() == "youtube"
    assert other_plan.steps[0].params.get("prefer_other") is True
    # Explicit tab name still uses instant Tier-1.5 tab switch.
    direct = match_fastpath("Can you open the YouTube tab?")
    assert direct is not None and direct.steps[0].params.get("tab_query") == "YouTube"
