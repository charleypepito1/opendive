"""Unit tests for native OS click-and-drag (Windows + macOS), abort-safe release, and Vision drag execution."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep, _parse_visual_steps_json
from opendive_os.smooth_pointer import drag_between_macos, drag_between_windows
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


def test_windows_drag_sequence_and_abort_safe_button_release(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    monkeypatch.delenv("OPENDIVE_INSTANT_POINTER", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr("opendive_os.smooth_pointer.time.sleep", lambda _s: None)

    pos = [100, 100]
    events: list[tuple[str, Any]] = []

    def set_pos(x: int, y: int) -> int:
        pos[0], pos[1] = x, y
        events.append(("set", (x, y)))
        return 1

    def get_pos(pt_ref: Any) -> int:
        pt = pt_ref._obj
        pt.x, pt.y = pos[0], pos[1]
        return 1

    def mouse_ev(flag: int, *_args: Any) -> None:
        events.append(("mouse", flag))

    u32 = SimpleNamespace(SetCursorPos=set_pos, GetCursorPos=get_pos, mouse_event=mouse_ev)

    # Normal drag: glide to start -> LEFTDOWN (0x0002) -> drag moves -> LEFTUP (0x0004).
    ok, msg = drag_between_windows(200, 300, 600, 320, dpi_fn=lambda: None, user32=u32)
    assert ok is True and "(200, 300)" in msg and "(600, 320)" in msg
    mouse_flags = [val for kind, val in events if kind == "mouse"]
    assert 0x0002 in mouse_flags and mouse_flags[-1] == 0x0004
    assert pos == [600, 320]

    # Mid-drag abort MUST still release LEFTUP (0x0004) so the mouse button never sticks down!
    events.clear()
    ticks = [0]

    def abort_after_two() -> bool:
        ticks[0] += 1
        return ticks[0] >= 2

    ok_abort, msg_abort = drag_between_windows(
        200, 300, 600, 320, abort_check=abort_after_two, dpi_fn=lambda: None, user32=u32,
    )
    assert ok_abort is False and "aborted" in msg_abort.lower()
    mouse_flags_abort = [val for kind, val in events if kind == "mouse"]
    assert 0x0002 in mouse_flags_abort and mouse_flags_abort[-1] == 0x0004


def test_macos_drag_posts_dragged_events_and_always_releases_on_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    monkeypatch.delenv("OPENDIVE_INSTANT_POINTER", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr("opendive_os.smooth_pointer.time.sleep", lambda _s: None)

    posted: list[tuple[int, float, float]] = []

    class _Pt:
        def __init__(self, x: float, y: float) -> None:
            self.x, self.y = x, y

    def create_mouse(_src: Any, ev_type: int, pt: _Pt, _mb: int) -> tuple[int, float, float]:
        return (ev_type, pt.x, pt.y)

    ok, msg = drag_between_macos(
        src=1, create_mouse=create_mouse, post_tagged=posted.append, cg_point_cls=_Pt,
        x1=150, y1=250, x2=550, y2=260, start_pos=(100.0, 100.0),
    )
    assert ok is True and "(550, 260)" in msg
    ev_types = [t for t, _, _ in posted]
    assert 1 in ev_types  # kCGEventLeftMouseDown
    assert 6 in ev_types  # kCGEventLeftMouseDragged
    assert ev_types[-1] == 2  # kCGEventLeftMouseUp

    # Abort on step 1 still guarantees kCGEventLeftMouseUp (2) at the end!
    posted.clear()
    ok2, _ = drag_between_macos(
        src=1, create_mouse=create_mouse, post_tagged=posted.append, cg_point_cls=_Pt,
        x1=150, y1=250, x2=550, y2=260, start_pos=(100.0, 100.0), abort_check=lambda: True,
    )
    assert ok2 is False
    assert posted[-1][0] == 2


def test_visual_planner_parses_drag_step_and_end_xy() -> None:
    steps = _parse_visual_steps_json(
        '{"action": "drag", "x": 200, "y": 420, "end_x": 750, "end_y": 420, "label": "Select paragraph"}'
    )
    assert len(steps) == 1
    assert steps[0].action == "drag"
    assert (steps[0].x, steps[0].y, steps[0].end_x, steps[0].end_y) == (200.0, 420.0, 750.0, 420.0)

    compact = _parse_visual_steps_json(
        '{"action": "drag", "xy": [180, 300], "end_xy": [620, 310], "label": "Slider"}'
    )
    assert compact[0].action == "drag"
    assert (compact[0].x, compact[0].y, compact[0].end_x, compact[0].end_y) == (180.0, 300.0, 620.0, 310.0)


@pytest.mark.asyncio
async def test_visual_executor_runs_drag_with_overlay_arrow_and_post_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    before = Image.new("RGB", (1280, 720), (24, 24, 24))
    after = Image.new("RGB", (1280, 720), (190, 190, 190))
    frames = [before, after, after]
    emitted: list[Any] = []
    drag_calls: list[tuple[Any, Any]] = []

    class _DragPlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan_visual_step(self, *_a: Any, **_kw: Any) -> VisualPlanOutcome:
            self.calls += 1
            if self.calls == 1:
                steps = (
                    VisualPlanStep(action="drag", x=250.0, y=500.0, end_x=750.0, end_y=500.0, label="Select text"),
                    VisualPlanStep(action="done", text="Selected text"),
                )
            else:
                steps = (VisualPlanStep(action="done", text="Selected text"),)
            return VisualPlanOutcome(step=steps[0], steps=steps, provider="stub", model="stub", latency_ms=2.0)

    def fake_runner(step: VisualPlanStep, *, logical_xy: Any = None, end_xy: Any = None, **_kw: Any) -> tuple[bool, str]:
        drag_calls.append((logical_xy, end_xy))
        return (True, f"drag {step.label}")

    executor = VisualActionExecutor(
        visual_planner=_DragPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        emit=emitted.append,
        capture_fn=lambda _: CapturedWindow(image=frames.pop(0) if frames else after, window_bounds=bounds, backend="test"),
        action_runner=fake_runner,
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await executor.run(
        "select that text",
        ContextProbe(utterance="select that text", active_app="brave.exe"),
        max_steps=3,
    )
    assert res.status == "ok"
    assert len(drag_calls) == 1
    start_xy, end_xy = drag_calls[0]
    assert start_xy is not None and end_xy is not None and end_xy[0] > start_xy[0] + 400.0
    drag_highlights = [e for e in emitted if isinstance(e, ev.OverlayHighlightEvent) and e.arrow_from is not None]
    assert len(drag_highlights) == 1
    assert drag_highlights[0].arrow_from is not None
    assert abs(drag_highlights[0].arrow_from.x - start_xy[0]) < 1.0
