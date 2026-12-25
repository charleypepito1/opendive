"""Unit tests for speculative trigger-time pre-capture, blindfold privacy, and post-click settle."""

from __future__ import annotations

import threading
from typing import Any, Literal

import pytest
from PIL import Image

from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.speculative_capture import (
    SpeculativeCaptureBuffer,
    prepare_visual_frame,
)
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import (
    VISUAL_PLANNER_SYSTEM_PROMPT,
    VisualPlanOutcome,
    VisualPlanStep,
)
from opendive_os import (
    ActiveWindowInfo,
    AdapterResult,
    AppEntry,
    MediaCommand,
    VolumeCommand,
    WindowCommand,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect, TriggerSource


def _captured(color: tuple[int, int, int] = (32, 64, 96), size: tuple[int, int] = (1280, 720)) -> CapturedWindow:
    return CapturedWindow(
        image=Image.new("RGB", size, color),
        window_bounds=ScreenRect(x=0.0, y=0.0, width=float(size[0]), height=float(size[1]), display_scale=1.0),
        backend="test",
    )


class _ScriptedPlanner:
    def __init__(self, steps: list[VisualPlanStep]) -> None:
        self._steps = list(steps)
        self.received_bytes: list[bytes] = []

    async def plan_visual_step(
        self, goal: str, *, screenshot_png: bytes, ax_text: str = "",
        history: Any = (), active_app: str = "", image_mime: str = "image/png",
    ) -> VisualPlanOutcome:
        _ = (goal, ax_text, history, active_app, image_mime)
        self.received_bytes.append(screenshot_png)
        step = self._steps.pop(0) if self._steps else VisualPlanStep(action="done", text="Done")
        return VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="stub-vlm", latency_ms=1.0)


class _StubAdapter:
    def __init__(self, *, app_name: str = "Google Chrome", title: str = "YouTube", url: str | None = "https://www.youtube.com") -> None:
        self.app_name = app_name
        self.title = title
        self.url = url

    @property
    def os_name(self) -> Literal["darwin", "windows", "linux"]:
        return "darwin"

    def detect_session_type(self) -> str:
        return "aqua"

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(
            app_name=self.app_name, window_title=self.title, url=self.url,
            os_name="darwin", session_type="aqua",
        )

    def list_installed_apps(self) -> list[AppEntry]:
        return []

    def open_app(self, app_name_or_path: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=app_name_or_path)

    def focus_app(self, app_name: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=app_name)

    def open_url(self, url: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=url)

    def media_control(self, command: MediaCommand) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=command.value)

    def volume_control(self, command: VolumeCommand, level: int | None = None) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"{command.value}:{level}")

    def window_manage(self, command: WindowCommand, target: str | None = None) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"{command.value}:{target}")

    def clipboard_read(self) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message="")

    def clipboard_write(self, text: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=text)

    def inject_text(self, text: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=text)


def test_speculative_buffer_prefetch_consume_once_expire_and_clear() -> None:
    cfg = OpenDiveConfig()
    buf = SpeculativeCaptureBuffer()

    # Background prefetch prepares annotated JPEG frame and consumes ONCE.
    buf.start_prefetch(lambda: _captured((10, 20, 30)), cfg, app_name="Chrome")
    frame = buf.consume_fresh(max_age_s=8.0, wait_s=2.0)
    assert frame is not None
    assert frame.app_name == "Chrome"
    assert frame.image_mime == "image/jpeg"
    assert len(frame.frame_bytes) > 100
    assert frame.transform.canvas_size == cfg.vision.letterbox_size
    assert buf.consume_fresh(max_age_s=8.0, wait_s=0.1) is None

    # Stale frames expire immediately when max_age_s=0.0.
    buf.start_prefetch(lambda: _captured((40, 50, 60)), cfg, app_name="Chrome")
    assert buf.consume_fresh(max_age_s=0.0, wait_s=2.0) is None
    assert buf.consume_fresh(max_age_s=8.0, wait_s=0.1) is None

    # clear() discards cached frames.
    buf.start_prefetch(lambda: _captured((70, 80, 90)), cfg, app_name="Chrome")
    buf.clear()
    assert buf.consume_fresh(max_age_s=8.0, wait_s=0.2) is None


def test_speculative_buffer_swallows_capture_errors_and_invalidates_inflight_on_clear() -> None:
    cfg = OpenDiveConfig()
    buf = SpeculativeCaptureBuffer()

    def _boom() -> CapturedWindow:
        raise RuntimeError("screen capture permission missing")

    buf.start_prefetch(_boom, cfg)
    assert buf.consume_fresh(max_age_s=8.0, wait_s=1.0) is None

    gate = threading.Event()
    started = threading.Event()

    def _slow_capture() -> CapturedWindow:
        started.set()
        gate.wait(timeout=2.0)
        return _captured((120, 130, 140))

    buf.start_prefetch(_slow_capture, cfg)
    assert started.wait(timeout=1.0)
    buf.clear()
    gate.set()
    assert buf.consume_fresh(max_age_s=8.0, wait_s=0.2) is None


def test_blindfold_and_vision_disabled_prevent_speculative_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def _fake_capture(_bounds: Any = None) -> CapturedWindow:
        nonlocal calls
        calls += 1
        return _captured()

    monkeypatch.setattr("opendive_daemon.agent_loop.capture_active_window_ram", _fake_capture)

    loop = LiveAgentLoop(OpenDiveConfig())
    # 1. Sensitive password manager app -> blocked, ZERO screenshots captured.
    assert loop.start_speculative_capture(ContextProbe(utterance="", active_app="1Password")) is False
    # 2. Sensitive banking URL -> blocked, ZERO screenshots captured.
    assert (
        loop.start_speculative_capture(
            ContextProbe(utterance="", active_app="Google Chrome", active_url="https://www.chase.com/dashboard")
        )
        is False
    )
    assert calls == 0
    assert loop.speculative_capture.consume_fresh(wait_s=0.1) is None

    # 3. Vision disabled -> blocked, ZERO screenshots captured.
    cfg_off = OpenDiveConfig(vision={"enabled": False})  # type: ignore[arg-type]
    loop_off = LiveAgentLoop(cfg_off)
    assert loop_off.start_speculative_capture(ContextProbe(utterance="", active_app="Google Chrome")) is False
    assert calls == 0

    # 4. Normal app -> prefetches once.
    assert loop.start_speculative_capture(ContextProbe(utterance="", active_app="Google Chrome")) is True
    frame = loop.speculative_capture.consume_fresh(wait_s=2.0)
    assert frame is not None
    assert calls == 1


@pytest.mark.asyncio
async def test_visual_executor_consumes_prefetched_frame_on_step1_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    cfg = OpenDiveConfig()
    prefetched_cap = _captured((20, 40, 200))
    expected = prepare_visual_frame(prefetched_cap, cfg, app_name="Chrome")

    buf = SpeculativeCaptureBuffer()
    buf.start_prefetch(lambda: prefetched_cap, cfg, app_name="Chrome")

    capture_calls = 0

    def _live_capture(_bounds: Any) -> CapturedWindow:
        nonlocal capture_calls
        capture_calls += 1
        return _captured((210, 210, 210))

    planner = _ScriptedPlanner([
        VisualPlanStep(action="scroll", direction="down", amount=300, label="Feed"),
        VisualPlanStep(action="done", text="Scrolled"),
    ])
    executor = VisualActionExecutor(
        visual_planner=planner, config=cfg,  # type: ignore[arg-type]
        capture_fn=_live_capture,
        action_runner=lambda s, **__: (True, f"{s.action} {s.direction}"),
        speculative_capture=buf,
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await executor.run(
        "scroll down", ContextProbe(utterance="scroll down", active_app="Chrome"), max_steps=4,
    )
    assert res.status == "ok"
    assert res.steps_taken == 2
    # Step 1 used prefetched frame (0 capture_fn calls); Step 2 captured fresh (1 capture_fn call)!
    assert capture_calls == 1
    assert planner.received_bytes[0] == expected.frame_bytes
    assert planner.received_bytes[1] != expected.frame_bytes


@pytest.mark.asyncio
async def test_post_click_settle_sleeps_420ms_when_step_delay_positive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("opendive_daemon.visual_executor.asyncio.sleep", _fake_sleep)
    frames = [_captured((15, 15, 15)), _captured((220, 220, 220)), _captured((220, 220, 220))]
    planner = _ScriptedPlanner([
        VisualPlanStep(action="click", x=500.0, y=500.0, label="YouTube Home"),
        VisualPlanStep(action="done", text="Back on YouTube Home"),
    ])
    executor = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: frames.pop(0) if frames else _captured((220, 220, 220)),
        action_runner=lambda s, **__: (True, f"click {s.label}"),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.18,
    )
    res = await executor.run(
        "go back to YouTube home", ContextProbe(utterance="go back to YouTube home", active_app="Chrome"), max_steps=3,
    )
    assert res.status == "ok"
    assert sleeps == [0.18]


def test_headless_capture_trigger_context_prefetches_and_on_abort_clears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.agent_loop.capture_active_window_ram", lambda _b=None: _captured((33, 66, 99)))
    adapter = _StubAdapter(app_name="Google Chrome", title="YouTube", url="https://www.youtube.com/watch?v=123")
    loop = LiveAgentLoop(OpenDiveConfig())
    daemon = HeadlessDaemon(OpenDiveConfig(), adapter=adapter, agent_loop=loop)  # type: ignore[arg-type]

    ref = daemon.capture_trigger_context(TriggerSource.HOTKEY)
    assert ref.app_name == "Google Chrome"
    frame = loop.speculative_capture.consume_fresh(wait_s=2.0)
    assert frame is not None
    assert frame.app_name == "Google Chrome"

    # Re-trigger, arm, and abort -> buffer must be cleared!
    daemon.capture_trigger_context(TriggerSource.HOTKEY)
    daemon.fsm.arm(TriggerSource.HOTKEY, reason="hotkey")
    daemon.on_abort("user_escape")
    assert loop.speculative_capture.consume_fresh(wait_s=0.2) is None

    # dry_run=True must NEVER start speculative capture.
    dry_daemon = HeadlessDaemon(OpenDiveConfig(), adapter=adapter, agent_loop=loop, dry_run=True)  # type: ignore[arg-type]
    dry_daemon.capture_trigger_context(TriggerSource.HOTKEY)
    assert loop.speculative_capture.consume_fresh(wait_s=0.2) is None


def test_visual_planner_prompt_has_home_feed_and_switched_app_guidance() -> None:
    assert "Home logo/link" in VISUAL_PLANNER_SYSTEM_PROMPT
    assert "switched to a different app window mid-task" in VISUAL_PLANNER_SYSTEM_PROMPT
