"""Unit tests for NOCA-style multi-step continuation, batch sweeps, and clean RED card formatting."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from PIL import Image

from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.task_continuation import (
    DEFAULT_BATCH_MAX_STEPS,
    VisualContinuationState,
    advance_continuation,
    format_visual_red_summary,
    is_batch_or_long_multi_step_goal,
    should_continue_after_red,
)
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os.base import ActiveWindowInfo, AdapterResult
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    DaemonState,
    ExecutionMode,
    ExecutionTier,
    ScreenRect,
    TriggerSource,
)


class _StubAdapter:
    def __init__(self, app: str = "Mail", title: str = "Inbox") -> None:
        self.app = app
        self.title = title
        self.focused: list[str] = []

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(os_name="darwin", session_type="aqua", app_name=self.app, window_title=self.title, url=None)

    def focus_app(self, app_name: str) -> AdapterResult:
        self.focused.append(app_name)
        return AdapterResult(ok=True, code="ok", message=f"Focused {app_name}")

    def list_open_windows(self) -> list[str]:
        return [self.app]


def _make_cap(color: tuple[int, int, int]) -> CapturedWindow:
    return CapturedWindow(
        image=Image.new("RGB", (640, 400), color),
        window_bounds=ScreenRect(x=0.0, y=0.0, width=640.0, height=400.0),
        backend="stub",
    )


def test_batch_goal_detection_and_continuation_policy() -> None:
    assert is_batch_or_long_multi_step_goal("open my email and answer all new emails") is True
    assert is_batch_or_long_multi_step_goal("reply to every unread message one by one") is True
    assert is_batch_or_long_multi_step_goal("open YouTube, open history, and play the latest video") is True
    assert is_batch_or_long_multi_step_goal("read latest message from T and answer it") is False

    # Single-message reply should NOT trigger an extra post-RED loop turn.
    single_reply = VisualContinuationState(
        goal="read latest message from T and answer it",
        plan_steps=("Read message", "Send reply"),
        plan_current_step=2,
        steps_taken=2,
        max_steps=28,
        batch_goal=False,
    )
    assert should_continue_after_red(single_reply) is False

    # Batch email sweep MUST resume after approving Email #1 even if approval took 10+ minutes.
    batch_cont = VisualContinuationState(
        goal="open my email and answer all new emails",
        plan_steps=("Open Mail", "Reply to unread emails"),
        plan_current_step=2,
        steps_taken=4,
        max_steps=DEFAULT_BATCH_MAX_STEPS,
        model_requests_used=4,
        max_model_requests=120,
        started_monotonic=1.0,
        batch_goal=True,
    )
    assert should_continue_after_red(batch_cont, now_monotonic=9999.0) is True
    exhausted_reqs = VisualContinuationState(
        goal="open my email and answer all new emails",
        steps_taken=4,
        max_steps=DEFAULT_BATCH_MAX_STEPS,
        model_requests_used=120,
        max_model_requests=120,
        batch_goal=True,
    )
    assert should_continue_after_red(exhausted_reqs) is False

    # Multi-step plan with remaining steps MUST resume after mid-plan RED step.
    mid_plan = VisualContinuationState(
        goal="send the reply to T and then open YouTube",
        plan_steps=("Send reply to T", "Open YouTube"),
        plan_current_step=1,
        steps_taken=2,
        max_steps=28,
        batch_goal=False,
    )
    assert should_continue_after_red(mid_plan) is True
    advanced = advance_continuation(mid_plan, "Typed reply (verified)")
    assert advanced.steps_taken == 3
    assert advanced.plan_current_step == 2
    assert any("APPROVED & EXECUTED" in h for h in advanced.history)


def test_format_visual_red_summary_includes_action_and_exact_message() -> None:
    msg_step = VisualPlanStep(
        action="type",
        x=500.0,
        y=850.0,
        text="Hey T, jumping on in 10 minutes!",
        label="Message #general",
        submit=True,
        is_destructive_ui=True,
    )
    title, summary = format_visual_red_summary(msg_step, active_app="Discord")
    assert title == "Send message"
    assert summary == 'Send message: "Hey T, jumping on in 10 minutes!"'

    mail_step = VisualPlanStep(
        action="type",
        x=500.0,
        y=500.0,
        text="Hi Alex, Friday at 2 PM works great.",
        label="Reply body",
        submit=True,
        is_destructive_ui=True,
    )
    m_title, m_summary = format_visual_red_summary(mail_step, active_app="Mail")
    assert m_title == "Send email"
    assert m_summary == 'Send email: "Hi Alex, Friday at 2 PM works great."'


def test_batch_email_sweep_resumes_across_multiple_red_approvals(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Approving Email #1 automatically resumes the visual loop to handle Email #2 and finish."""
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    monkeypatch.setenv("HOME", str(tmp_path))

    adapter = _StubAdapter(app="Mail", title="Inbox")
    calls: list[dict[str, Any]] = []
    executed_texts: list[str] = []

    class _TwoEmailPlanner:
        async def plan_visual_step(self, goal: str, **kw: Any) -> VisualPlanOutcome:
            calls.append({"goal": goal, "history": list(kw.get("history", []))})
            idx = len(calls)
            if idx == 1:
                step = VisualPlanStep(
                    action="type",
                    x=500.0,
                    y=500.0,
                    text="Thanks Alex, confirmed for Friday.",
                    label="Reply to Alex",
                    submit=True,
                    is_destructive_ui=True,
                    plan=["Open Mail", "Reply to Alex", "Reply to Sam"],
                    plan_step=2,
                    memo="Read email #1 from Alex",
                )
            elif idx == 2:
                step = VisualPlanStep(
                    action="type",
                    x=500.0,
                    y=520.0,
                    text="Got it Sam, I will review tonight.",
                    label="Reply to Sam",
                    submit=True,
                    is_destructive_ui=True,
                    plan_step=3,
                    memo="Replied to Alex; read email #2 from Sam",
                )
            else:
                step = VisualPlanStep(
                    action="done",
                    text="Replied to both unread emails (Alex and Sam).",
                )
            return VisualPlanOutcome(step=step, provider="stub", model="stub", latency_ms=5.0)

    def _fake_exec(step: VisualPlanStep, **kw: Any) -> tuple[bool, str]:
        if step.text:
            executed_texts.append(step.text)
        return (True, f"Sent '{step.text}'")

    from opendive_daemon import visual_executor as _ve

    monkeypatch.setattr(_ve, "_execute_visual_action", _fake_exec)
    monkeypatch.setattr(_ve, "capture_active_window_ram", lambda _b=None: _make_cap((24, 24, 24)))
    monkeypatch.setattr(_ve, "restore_non_hud_focus", lambda *a, **k: True)

    cfg = OpenDiveConfig()
    loop = LiveAgentLoop(cfg, visual_planner=_TwoEmailPlanner(), adapter=adapter)  # type: ignore[arg-type]
    daemon = HeadlessDaemon(config=cfg, adapter=adapter, agent_loop=loop)  # type: ignore[arg-type]

    # Step 1: Run batch goal -> pauses on Email #1 with clean RED summary + continuation state.
    daemon.fsm.arm(TriggerSource.VOICE)
    daemon.fsm.begin_routing("open my email and answer all new emails")
    probe = ContextProbe(
        utterance="open my email and answer all new emails",
        trigger_source=TriggerSource.VOICE,
        active_app="Mail",
        active_window_title="Inbox",
    )
    out1 = daemon._run_live_agent(
        "open my email and answer all new emails",
        probe,
        tier=ExecutionTier.TIER3A,
        trigger_source=TriggerSource.VOICE,
        stt_ms=10.0,
        router_ms=5.0,
        started=0.0,
    )
    assert out1.status == "awaiting_confirm"
    assert out1.action_id is not None
    assert daemon.pending_confirmation is not None
    assert daemon.pending_confirmation.plan.summary == 'Send email: "Thanks Alex, confirmed for Friday."'

    # Step 2: Approve Email #1 -> executes Email #1 AND automatically resumes to Email #2!
    out2 = daemon.confirm_red(out1.action_id, approved=True)
    assert out2.status == "awaiting_confirm"
    assert out2.action_id is not None
    assert out2.action_id != out1.action_id
    assert executed_texts == ["Thanks Alex, confirmed for Friday."]
    assert daemon.pending_confirmation is not None
    assert daemon.pending_confirmation.plan.summary == 'Send email: "Got it Sam, I will review tonight."'
    # Resumed planner call received working memory + approved action note from Email #1.
    assert any("APPROVED & EXECUTED" in h for h in calls[1]["history"])

    # Step 3: Approve Email #2 -> executes Email #2 AND automatically resumes to finish (`done`)!
    out3 = daemon.confirm_red(out2.action_id, approved=True)
    assert out3.status == "executed"
    assert daemon.fsm.state == DaemonState.IDLE
    assert executed_texts == [
        "Thanks Alex, confirmed for Friday.",
        "Got it Sam, I will review tonight.",
    ]
    assert "both unread emails" in out3.message.lower()


def test_visual_executor_noca_request_budget_stops_honestly() -> None:
    class _NeverDonePlanner:
        async def plan_visual_step(self, goal: str, **kw: Any) -> VisualPlanOutcome:
            return VisualPlanOutcome(
                step=VisualPlanStep(action="wait"),
                provider="stub",
                model="stub",
                latency_ms=1.0,
            )

    exe = VisualActionExecutor(
        visual_planner=_NeverDonePlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _b=None: _make_cap((10, 10, 10)),
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    cont = VisualContinuationState(
        goal="open my email and answer all new emails",
        steps_taken=2,
        max_steps=72,
        model_requests_used=5,
        max_model_requests=5,
        started_monotonic=1.0,
        batch_goal=True,
    )
    res = asyncio.run(
        exe.run(
            "open my email and answer all new emails",
            ContextProbe(utterance="open my email and answer all new emails", active_app="Mail"),
            mode=ExecutionMode.BACKGROUND,
            max_steps=72,
            continuation=cont,
        )
    )
    assert res.status == "max_steps_exhausted"
    assert "request budget" in res.message.lower()
    assert res.continuation is not None and res.continuation.model_requests_used == 5
