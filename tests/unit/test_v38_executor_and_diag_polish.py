"""Tests for P1-07 executor recrop/batch/sleep safety, P1-11 L1 cooldown recovery, and readable diag_log."""

from __future__ import annotations

from typing import Any

import pytest
from PIL import Image

from opendive_daemon import diag_log
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.cascading_vision import CascadingVisualPlannerClient
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import (
    VisionEndpoint,
    VisualPlannerClient,
    VisualPlanOutcome,
    VisualPlanStep,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    ActionResultEvent,
    DaemonState,
    ExecutionTier,
    ScreenRect,
    StateChangedEvent,
    StatusUpdateEvent,
)

_BOUNDS = ScreenRect(x=0.0, y=0.0, width=1920.0, height=1080.0, display_scale=1.0)


def _frame(color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", (1920, 1080), color)


class _QueuePlanner:
    def __init__(self, items: list[tuple[VisualPlanStep, ...] | Exception]) -> None:
        self._items = list(items)
        self.calls = 0

    async def plan_visual_step(self, *_a: Any, **_kw: Any) -> VisualPlanOutcome:
        self.calls += 1
        item = self._items.pop(0) if self._items else (VisualPlanStep(action="done", text="Done"),)
        if isinstance(item, Exception):
            raise item
        return VisualPlanOutcome(step=item[0], steps=item, provider="stub", model="stub", latency_ms=2.0)


@pytest.mark.asyncio
async def test_recrop_exception_returns_scrubbed_error_without_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-secret-token-999")
    static = _frame((30, 30, 30))
    planner = _QueuePlanner([
        (VisualPlanStep(action="click", x=500.0, y=500.0, label="Settings"),),
        RuntimeError("upstream error synthetic-secret-token-999"),
    ])
    ex = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=static, window_bounds=_BOUNDS, backend="test"),
        action_runner=lambda s, **__: (True, f"click {s.label}"),
        max_recrop_retries=1, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await ex.run("open settings", ContextProbe(utterance="open settings", active_app="App"), max_steps=2)
    assert res.status == "error"
    assert "Visual planner failed during recrop" in res.message
    assert "synthetic-secret-token-999" not in res.message


@pytest.mark.asyncio
async def test_recrop_ask_user_returns_clean_ask_user_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    static = _frame((30, 30, 30))
    planner = _QueuePlanner([
        (VisualPlanStep(action="click", x=500.0, y=500.0, label="Open Menu"),),
        (VisualPlanStep(action="ask_user", text="Which item: Profile, Billing", options=["Profile", "Billing"]),),
    ])
    ex = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=static, window_bounds=_BOUNDS, backend="test"),
        action_runner=lambda s, **__: (True, f"click {s.label}"),
        max_recrop_retries=1, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await ex.run("open menu", ContextProbe(utterance="open menu", active_app="App"), max_steps=2)
    assert res.status == "ask_user"
    assert res.question_options == ("Profile", "Billing")


@pytest.mark.asyncio
async def test_rejected_padding_breaks_compound_batch_before_dependent_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    static, executed = _frame((30, 30, 30)), []
    # y=40 lands inside the top letterbox bar for 1920x1080 on a 1024x1024 canvas.
    planner = _QueuePlanner([(
        VisualPlanStep(action="click", x=500.0, y=40.0, label="Padding Focus"),
        VisualPlanStep(action="type", text="must_not_run"),
        VisualPlanStep(action="done", text="False done"),
    )])
    ex = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=static, window_bounds=_BOUNDS, backend="test"),
        action_runner=lambda s, **__: executed.append(s.action) or (True, s.action),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await ex.run("focus and type", ContextProbe(utterance="focus and type", active_app="App"), max_steps=1)
    assert res.status == "max_steps_exhausted" and executed == []


@pytest.mark.asyncio
async def test_no_trailing_step_delay_sleep_on_final_step(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("opendive_daemon.visual_executor.asyncio.sleep", _fake_sleep)
    frames = [_frame((10, 10, 10)), _frame((120, 120, 120)), _frame((120, 120, 120)), _frame((220, 220, 220))]
    planner = _QueuePlanner([
        (VisualPlanStep(action="click", x=500.0, y=500.0, label="First"),),
        (VisualPlanStep(action="click", x=500.0, y=500.0, label="Second"),),
    ])
    ex = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=frames.pop(0) if frames else _frame((220, 220, 220)), window_bounds=_BOUNDS, backend="test"),
        action_runner=lambda s, **__: (True, f"click {s.label}"),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.18,
    )
    res = await ex.run("two clicks", ContextProbe(utterance="two clicks", active_app="App"), max_steps=2)
    assert res.status == "max_steps_exhausted" and sleeps == [0.42]


@pytest.mark.asyncio
async def test_l1_circuit_breaker_trips_skips_during_cooldown_and_recovers_half_open() -> None:
    class _Stub(VisualPlannerClient):
        def __init__(self, ep: VisionEndpoint, fn: Any) -> None:
            super().__init__(ep)
            self._fn, self.calls = fn, 0

        async def plan_visual_step(self, goal: str, **kw: Any) -> VisualPlanOutcome:
            self.calls += 1
            return self._fn(goal, kw)

    l1_ep = VisionEndpoint("ollama", "qwen3-vl:2b", "http://127.0.0.1:11434/v1/chat/completions", None, "ollama")
    l2_ep = VisionEndpoint("gemini", "gemini-helium", "https://gemini.test/generate", "k", "gemini_native")
    fail_l1, now = [True], [100.0]

    def _l1(_g: str, _kw: dict[str, Any]) -> VisualPlanOutcome:
        if fail_l1[0]:
            raise RuntimeError("ollama down")
        s = VisualPlanStep(action="click", x=500.0, y=500.0, label="OK")
        return VisualPlanOutcome(step=s, steps=(s,), provider="ollama", model="qwen3-vl:2b", latency_ms=10.0)

    def _l2(_g: str, _kw: dict[str, Any]) -> VisualPlanOutcome:
        s = VisualPlanStep(action="click", x=500.0, y=500.0, label="Cloud")
        return VisualPlanOutcome(step=s, steps=(s,), provider="gemini", model="gemini-helium", latency_ms=20.0)

    l1, l2 = _Stub(l1_ep, _l1), _Stub(l2_ep, _l2)
    cascade = CascadingVisualPlannerClient(l1, l2, l1_cooldown_s=60.0, clock=lambda: now[0])
    for _ in range(3):
        assert (await cascade.plan_visual_step("go", screenshot_png=b"x")).provider == "gemini"
    assert l1.calls == 3 and l2.calls == 3
    now[0] = 159.0  # In cooldown: L1 skipped completely.
    assert (await cascade.plan_visual_step("go", screenshot_png=b"x")).provider == "gemini"
    assert l1.calls == 3 and l2.calls == 4
    now[0] = 160.0  # Half-open probe fails -> re-arms cooldown until 220.0.
    assert (await cascade.plan_visual_step("go", screenshot_png=b"x")).provider == "gemini"
    assert l1.calls == 4 and l2.calls == 5
    now[0] = 200.0
    assert (await cascade.plan_visual_step("go", screenshot_png=b"x")).provider == "gemini"
    assert l1.calls == 4 and l2.calls == 6
    fail_l1[0], now[0] = False, 220.0  # Healthy half-open probe resets failures.
    assert (await cascade.plan_visual_step("go", screenshot_png=b"x")).provider == "ollama"
    now[0] = 221.0
    assert (await cascade.plan_visual_step("go", screenshot_png=b"x")).provider == "ollama"
    assert l1.calls == 6 and l2.calls == 6


def test_diag_log_preserves_safe_event_metadata_and_strips_secrets() -> None:
    kv_line = "event_out: action_result status=error tier=tier3a message='secret canary' api_key=sk-proj-secret123"
    assert diag_log.redact_diag_line(kv_line) == "event_out: action_result status=error tier=tier3a"
    ar = ActionResultEvent(action_id="a1", status="error", message="secret canary sk-proj-9999 'tier': 'tier0'", tier=ExecutionTier.TIER3A, latency_ms=42.5)
    ar_clean = diag_log.redact_diag_line(f"event_out: action_result {ar.model_dump()}")
    assert ar_clean == "event_out: action_result status=error tier=tier3a latency_ms=42.5"
    assert "canary" not in ar_clean and "sk-proj" not in ar_clean
    su = StatusUpdateEvent(phase="seeing", detail="Seeing Private Bank", step_index=1, total_steps=4)
    assert diag_log.redact_diag_line(f"event_out: status_update {su.model_dump()}") == "event_out: status_update phase=seeing"
    sc = StateChangedEvent(state=DaemonState.EXECUTING, previous_state=DaemonState.ROUTING, reason="voice_command")
    assert diag_log.redact_diag_line(f"event_out: state_changed {sc.model_dump()}") == "event_out: state_changed state=EXECUTING reason=voice_command"
    assert diag_log.redact_diag_line("event_out: state_changed {'state': 'IDLE', 'reason': 'Send private mail', 'text': 'canary'}") == "event_out: state_changed state=IDLE"
    assert diag_log.redact_diag_line("event_in: typed_command {'text': 'my secret password', 'source': 'hud_pill'}") == "event_in: typed_command"
