"""Unit tests for Codex immediate tool-call break, sidebar scroll escape, move_pointer, and PendingQuestion."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest
from PIL import Image

from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.headless import HeadlessDaemon, PendingQuestion
from opendive_daemon.visual_executor import VisualActionExecutor, _extract_question_options
from opendive_mcp.codex_app_server import TOOL_NAME, CodexAppServerClient
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import (
    VISUAL_PLANNER_SYSTEM_PROMPT,
    VisualPlanOutcome,
    VisualPlanStep,
)
from opendive_os import native_actions as na
from opendive_os.base import AdapterResult
from opendive_os.native_actions import (
    _move_pointer_macos,
    _resolve_safe_scroll_point,
    click_point,
    move_pointer,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    ActionResultEvent,
    DaemonState,
    ExecutionTier,
    QaAnswerEvent,
    ScreenRect,
    TriggerSource,
)


@pytest.mark.asyncio
async def test_codex_run_visual_turn_breaks_immediately_on_tool_call() -> None:
    """run_visual_turn returns as soon as opendive_actions arrives without waiting for turn/completed."""
    client = CodexAppServerClient("codex")
    replies: list[dict[str, Any]] = []
    expected_json = json.dumps({"action": "click", "x": 510, "y": 320, "label": "History"})

    async def _fake_start(*, timeout_s: float = 20.0) -> None:
        _ = timeout_s
        client.closed = False

    async def _fake_reply(req: dict[str, Any], *, result: Any = None, error: dict[str, Any] | None = None) -> None:
        replies.append({"id": req["id"], "result": result, "error": error})

    async def _fake_request(method: str, params: dict[str, Any], *, timeout_s: float = 30.0) -> Any:
        _ = timeout_s
        if method == "thread/start":
            return {"thread": {"id": "thr-fast-1"}}
        if method == "turn/start":
            tid = params["threadId"]
            # Push ONLY item/tool/call - intentionally NEVER send turn/completed!
            client._threads[tid].put_nowait(
                {
                    "id": 77,
                    "method": "item/tool/call",
                    "params": {
                        "threadId": tid,
                        "tool": TOOL_NAME,
                        "arguments": {"actions_json": expected_json},
                    },
                }
            )
            return {}
        raise AssertionError(f"Unexpected method: {method}")

    client.start = _fake_start  # type: ignore[method-assign]
    client._reply = _fake_reply  # type: ignore[method-assign]
    client.request = _fake_request  # type: ignore[method-assign]

    # Would time out after 0.4s if it kept waiting for turn/completed.
    out = await asyncio.wait_for(
        client.run_visual_turn(
            model="gpt-6.1-terra",
            system_prompt="sys",
            user_prompt="usr",
            image_bytes=b"\x89PNG\r\n",
            timeout_s=0.4,
        ),
        timeout=0.5,
    )
    assert out == expected_json
    assert replies == [
        {
            "id": 77,
            "result": {"success": True, "contentItems": [{"type": "inputText", "text": "ok"}]},
            "error": None,
        }
    ]
    assert "thr-fast-1" not in client._threads


def test_resolve_safe_scroll_point_escapes_agent_sidebar_click_only(monkeypatch: pytest.MonkeyPatch) -> None:
    size_fn = lambda: (1440.0, 900.0)  # noqa: E731
    monkeypatch.setattr(na, "_LAST_AGENT_CLICK_XY", None)

    # User hovered YouTube left sidebar (109, 325) manually -> do NOT move cursor away.
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (109.0, 325.0), screen_size_fn=size_fn) is None

    # OpenDive clicked "History" at (109, 325) in left sidebar -> scrolling escapes to page center!
    monkeypatch.setattr(na, "_LAST_AGENT_CLICK_XY", (109.0, 325.0))
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (109.0, 325.0), screen_size_fn=size_fn) == (720.0, 450.0)
    # Within 28 px jitter still escapes to page center.
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (130.0, 345.0), screen_size_fn=size_fn) == (720.0, 450.0)
    # If user moved mouse > 28 px away inside sidebar, respect user hover.
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (150.0, 390.0), screen_size_fn=size_fn) is None
    # Explicit last_agent_click=None overrides module state.
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (109.0, 325.0), screen_size_fn=size_fn, last_agent_click=None) is None

    # Agent click in main content (600, 325) stays in main content (not left sidebar).
    monkeypatch.setattr(na, "_LAST_AGENT_CLICK_XY", (600.0, 325.0))
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (600.0, 325.0), screen_size_fn=size_fn) is None


def test_click_point_records_and_move_pointer_clears_last_agent_click(monkeypatch: pytest.MonkeyPatch) -> None:
    posted: list[tuple[int, float, float]] = []

    class _FakeCG:
        def CGEventSourceCreate(self, _state: int) -> int:
            return 101

        def CGEventSourceSetUserData(self, _src: int, _tag: int) -> None:
            return None

        def CGEventSourceSetLocalEventsSuppressionInterval(self, _src: int, _sec: float) -> None:
            return None

        def CGEventSetIntegerValueField(self, _ev: int, _field: int, _val: int) -> None:
            return None

        def CGEventCreateMouseEvent(self, _src: int, ev_type: int, pt: Any, _btn: int) -> int:
            posted.append((int(ev_type), float(pt.x), float(pt.y)))
            return 202

        def CGEventPost(self, _tap: int, _ev: int) -> None:
            return None

    class _FakeCF:
        def CFRelease(self, _ref: int) -> None:
            return None

    # Verify _move_pointer_macos posts ONLY kCGEventMouseMoved (type=5), zero click down/up events!
    res_raw = _move_pointer_macos(820, 410, cg=_FakeCG(), cf=_FakeCF())
    assert res_raw.ok is True
    assert posted == [(5, 820.0, 410.0)]

    # Verify click_point sets _LAST_AGENT_CLICK_XY and move_pointer clears it.
    monkeypatch.setattr(na.sys, "platform", "darwin")
    monkeypatch.setattr(na, "_macos_ax_trusted", lambda: True)
    monkeypatch.setattr(na, "_click_point_macos", lambda ix, iy, **_kw: AdapterResult(ok=True, code="ok", message=f"Clicked ({ix}, {iy})"))
    monkeypatch.setattr(na, "_move_pointer_macos", lambda ix, iy, **_kw: AdapterResult(ok=True, code="ok", message=f"Moved pointer to ({ix}, {iy})"))
    monkeypatch.setattr(na, "_LAST_AGENT_CLICK_XY", None)

    assert click_point(109, 325).ok is True
    assert na._LAST_AGENT_CLICK_XY == (109.0, 325.0)
    assert move_pointer(900, 325).ok is True
    assert na._LAST_AGENT_CLICK_XY is None


@pytest.mark.asyncio
async def test_visual_executor_move_action_moves_without_clicking(monkeypatch: pytest.MonkeyPatch) -> None:
    moved: list[tuple[float, float]] = []
    clicked: list[tuple[float, float]] = []
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    monkeypatch.setattr("opendive_daemon.visual_executor.move_pointer", lambda x, y: moved.append((x, y)) or AdapterResult(ok=True, code="ok", message=f"Moved ({x}, {y})"))
    monkeypatch.setattr("opendive_daemon.visual_executor.click_point", lambda x, y, **_kw: clicked.append((x, y)) or AdapterResult(ok=True, code="ok", message="clicked"))

    class _MovePlanner:
        async def plan_visual_step(self, *_a: Any, **_kw: Any) -> VisualPlanOutcome:
            s1 = VisualPlanStep(action="move", x=750.0, y=500.0, label="Right side of History")
            s2 = VisualPlanStep(action="done", text="Moved pointer to the right")
            return VisualPlanOutcome(step=s1, steps=(s1, s2), provider="stub", model="stub-vlm", latency_ms=5.0)

    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=1000.0, display_scale=1.0)
    executor = VisualActionExecutor(
        visual_planner=_MovePlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _: CapturedWindow(image=Image.new("RGB", (1000, 1000), (20, 20, 20)), window_bounds=bounds, backend="test"),
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = await executor.run("move pointer right", ContextProbe(utterance="move pointer right", active_app="Chrome"))
    assert res.status == "ok"
    assert len(moved) == 1
    assert abs(moved[0][0] - 750.0) < 2.0 and abs(moved[0][1] - 500.0) < 2.0
    assert clicked == []
    assert "action='move'" in VISUAL_PLANNER_SYSTEM_PROMPT
    assert "action='ask_user'" in VISUAL_PLANNER_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_visual_executor_ask_user_parses_options_and_logs_diag(monkeypatch: pytest.MonkeyPatch) -> None:
    diags: list[str] = []
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    monkeypatch.setattr("opendive_daemon.visual_executor.log_diag", diags.append)

    class _AskPlanner:
        async def plan_visual_step(self, *_a: Any, **_kw: Any) -> VisualPlanOutcome:
            step = VisualPlanStep(
                action="ask_user",
                text="What would you like me to move right: the page, the pointer, or something else?",
            )
            return VisualPlanOutcome(step=step, steps=(step,), provider="chatgpt", model="gpt-6.1-terra", latency_ms=12.0)

    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    executor = VisualActionExecutor(
        visual_planner=_AskPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _: CapturedWindow(image=Image.new("RGB", (1280, 720), (30, 30, 30)), window_bounds=bounds, backend="test"),
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = await executor.run("put it to the right on history", ContextProbe(utterance="put it to the right on history", active_app="Chrome"))
    assert res.status == "ask_user"
    assert res.question_options == ("The page", "The pointer", "Something else")
    assert any("visual_step:" in line and "provider=chatgpt" in line and "act=ask_user" in line for line in diags)

    explicit = VisualPlanStep(action="ask_user", text="Which history?", options=["YouTube history", "Chrome history"])
    assert _extract_question_options(explicit) == ("YouTube history", "Chrome history")


class _StubSteerer:
    def __init__(self) -> None:
        self.steering_history: list[str] = []
        self.cancelled_event = asyncio.Event()


class _StubAgentLoop:
    def __init__(self, responses: list[AgentRunResult]) -> None:
        self._responses = list(responses)
        self.received_goals: list[str] = []
        self.steerer = _StubSteerer()
        self.config = OpenDiveConfig()

    async def run_task(self, utterance: str, probe: ContextProbe, **_kw: Any) -> AgentRunResult:
        _ = probe
        self.received_goals.append(utterance)
        return self._responses.pop(0)


def test_pending_question_followup_expiry_and_cancel() -> None:
    events: list[Any] = []
    q_text = "What would you like me to move right: the page, the pointer, or something else?"
    agent = _StubAgentLoop(
        [
            AgentRunResult(
                status="ask_user",
                message=q_text,
                tier=ExecutionTier.TIER3A,
                steps_taken=1,
                question_options=("The page", "The pointer", "Something else"),
            ),
            AgentRunResult(
                status="ok",
                message="Moved pointer to the right on History",
                tier=ExecutionTier.TIER3A,
                steps_taken=1,
            ),
            AgentRunResult(
                status="ok",
                message="Done third",
                tier=ExecutionTier.TIER3A,
                steps_taken=1,
            ),
        ]
    )
    daemon = HeadlessDaemon(
        config=OpenDiveConfig(),
        agent_loop=agent,  # type: ignore[arg-type]
        on_event=events.append,
    )

    # 1. Initial ambiguous command -> agent returns ask_user -> emits QaAnswerEvent, NO ActionResultEvent!
    out1 = daemon.on_utterance("put it to the right on history", trigger_source=TriggerSource.HOTKEY)
    assert out1.status == "executed"
    assert out1.state == DaemonState.IDLE
    qa_events = [e for e in events if isinstance(e, QaAnswerEvent)]
    assert len(qa_events) == 1
    assert qa_events[0].query == "Question · put it to the right on history"
    assert qa_events[0].answer == q_text
    assert qa_events[0].citations == ["The page", "The pointer", "Something else", "Teach me"]
    assert not any(isinstance(e, ActionResultEvent) for e in events)
    assert daemon._pending_question is not None

    # 2. Short follow-up answer -> combines original goal + question + user answer; one-use!
    out2 = daemon.on_utterance("The pointer", trigger_source=TriggerSource.HOTKEY)
    assert out2.status == "executed"
    assert daemon._pending_question is None
    assert len(agent.received_goals) == 2
    assert "put it to the right on history" in agent.received_goals[1]
    assert q_text in agent.received_goals[1]
    assert "User answered: The pointer" in agent.received_goals[1]

    # 3. Verify one-use: next utterance is NOT merged with the old question.
    out3 = daemon.on_utterance("scroll around here", trigger_source=TriggerSource.HOTKEY)
    assert out3.status == "executed"
    assert agent.received_goals[2] == "scroll around here"

    # 4. Verify expiry after 90s: expired PendingQuestion is dropped cleanly.
    daemon._pending_question = PendingQuestion(
        original_goal="old goal",
        question="old question?",
        options=("A", "B"),
        asked_at=time.monotonic() - 95.0,
    )
    out_exp = daemon.on_utterance("mute", trigger_source=TriggerSource.HOTKEY)
    assert daemon._pending_question is None
    assert out_exp.tier == ExecutionTier.TIER0.value

    # 5. Verify "stop" / "cancel" clears PendingQuestion cleanly and runs Tier-0 cancel (never sent to agent).
    daemon._pending_question = PendingQuestion(
        original_goal="move something",
        question="Which one?",
        options=("One", "Two"),
        asked_at=time.monotonic(),
    )
    prev_goals = len(agent.received_goals)
    out_cancel = daemon.on_utterance("cancel", trigger_source=TriggerSource.HOTKEY)
    assert out_cancel.status == "aborted"
    assert daemon._pending_question is None
    assert len(agent.received_goals) == prev_goals

    # 6. Verify on_abort() clears PendingQuestion even while IDLE.
    daemon._pending_question = PendingQuestion(
        original_goal="another goal",
        question="Confirm?",
        asked_at=time.monotonic(),
    )
    daemon.on_abort("esc_twice")
    assert daemon._pending_question is None


@pytest.mark.parametrize("reply", ["Keep going", "yes", "Stop", "no"])
def test_visual_limit_requires_explicit_continuation(reply: str) -> None:
    from opendive_daemon.task_continuation import VisualContinuationState

    goal = "play this chess game until it ends"
    snapshot = VisualContinuationState(goal=goal, steps_taken=14, max_steps=14, model_requests_used=18,
                                       max_model_requests=24, history=("played e4",), working_memory_notes=("white",))
    calls: list[dict[str, Any]] = []

    class Agent(_StubAgentLoop):
        async def run_task(self, utterance: str, probe: ContextProbe, **kw: Any) -> AgentRunResult:
            calls.append(kw)
            return await super().run_task(utterance, probe, **kw)

    agent = Agent([
        AgentRunResult(status="max_steps_exhausted", message="limit", tier=ExecutionTier.TIER3A, continuation=snapshot),
        AgentRunResult(status="ok", message="finished", tier=ExecutionTier.TIER3A),
    ])
    events: list[Any] = []
    daemon = HeadlessDaemon(config=OpenDiveConfig(), agent_loop=agent, on_event=events.append)  # type: ignore[arg-type]
    daemon.on_utterance(goal, trigger_source=TriggerSource.HOTKEY)
    assert agent.received_goals == [goal]
    assert any(isinstance(e, QaAnswerEvent) and e.citations == ["Keep going", "Stop"] for e in events)
    daemon.on_utterance(reply, trigger_source=TriggerSource.TYPED)
    assert daemon._pending_question is None
    if reply in {"Stop", "no"}:
        assert len(calls) == 1
    else:
        assert agent.received_goals == [goal, goal]
        resumed = calls[1]["continuation"]
        assert resumed.history == snapshot.history and resumed.working_memory_notes == snapshot.working_memory_notes
        assert resumed.steps_taken == resumed.model_requests_used == 0
        assert resumed.max_model_requests == 24 and not calls[1]["human_approved"]


@pytest.mark.parametrize("reason", ["expired", "app", "queue"])
def test_vision_pause_never_resumes_on_stale_context_or_queued_input(reason: str) -> None:
    from dataclasses import replace

    from opendive_daemon.task_continuation import VisualContinuationState

    goal = "play this chess game until it ends"
    snapshot = VisualContinuationState(goal=goal, steps_taken=14, max_steps=14)
    agent = _StubAgentLoop([AgentRunResult(status="max_steps_exhausted", message="limit",
                            tier=ExecutionTier.TIER3A, continuation=snapshot)])
    daemon = HeadlessDaemon(config=OpenDiveConfig(), agent_loop=agent)  # type: ignore[arg-type]
    daemon.enqueue_tasks(["Keep going"])
    daemon.on_utterance(goal, trigger_source=TriggerSource.HOTKEY)
    pending = daemon._pending_question
    assert pending and pending.pause and len(daemon.task_queue) == 1
    if reason == "expired":
        daemon._pending_question = replace(pending, asked_at=time.monotonic() - 91)
    elif reason == "app":
        daemon._pending_question = replace(pending, pause=replace(pending.pause, app="Other"))
    result = daemon.on_utterance("Stop" if reason == "queue" else "Keep going", trigger_source=TriggerSource.TYPED)
    assert result.status == "aborted"
    assert agent.received_goals == [goal] and daemon._pending_question is None and not len(daemon.task_queue)
