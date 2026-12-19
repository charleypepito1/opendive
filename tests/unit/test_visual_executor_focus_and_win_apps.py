"""Unit tests for visual_executor self-caused focus switches and Windows app discovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os.base import ActiveWindowInfo
from opendive_os.windows import WindowsAdapter
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


class _FocusTrackingAdapter:
    def __init__(self, app_name: str) -> None:
        self.app_name = app_name

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(
            os_name="windows", session_type="desktop", app_name=self.app_name, window_title=self.app_name
        )


class _ScriptedVisualPlanner:
    def __init__(self, steps: list[VisualPlanStep]) -> None:
        self._steps = list(steps)

    async def plan_visual_step(self, *_args: Any, **_kwargs: Any) -> VisualPlanOutcome:
        step = self._steps.pop(0)
        return VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="stub", latency_ms=1.0)


def _dummy_capture(_bounds: ScreenRect | None) -> CapturedWindow:
    img = Image.new("RGB", (640, 360), color=(20, 20, 20))
    return CapturedWindow(
        image=img,
        window_bounds=ScreenRect(x=0.0, y=0.0, width=640.0, height=360.0),
        backend="stub",
    )


@pytest.mark.asyncio
async def test_visual_executor_does_not_pause_when_own_click_opens_explorer() -> None:
    adapter = _FocusTrackingAdapter("brave.exe")
    planner = _ScriptedVisualPlanner([
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Taskbar"),
        VisualPlanStep(action="done", text="Opened Discord"),
    ])

    def _run_action(step: VisualPlanStep, **_kwargs: Any) -> tuple[bool, str]:
        if step.action == "click":
            adapter.app_name = "explorer.exe"
        return (True, f"ran {step.action}")

    executor = VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        adapter=adapter,  # type: ignore[arg-type]
        capture_fn=_dummy_capture,
        action_runner=_run_action,
        batch_delay_s=0.0,
        step_delay_s=0.0,
        max_recrop_retries=0,
    )
    res = await executor.run("open discord", ContextProbe(utterance="open discord", active_app="brave.exe"), max_steps=4)
    assert res.status == "ok"
    assert res.message == "Opened Discord"


@pytest.mark.asyncio
async def test_visual_executor_still_pauses_when_user_switches_app_during_scroll() -> None:
    adapter = _FocusTrackingAdapter("brave.exe")
    planner = _ScriptedVisualPlanner([
        VisualPlanStep(action="scroll", direction="down", amount=360),
        VisualPlanStep(action="done", text="Should not run"),
    ])

    def _run_action(step: VisualPlanStep, **_kwargs: Any) -> tuple[bool, str]:
        # Simulate user manually Alt-Tabbing to notepad while OpenDive only scrolled.
        adapter.app_name = "notepad.exe"
        return (True, f"ran {step.action}")

    executor = VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        adapter=adapter,  # type: ignore[arg-type]
        capture_fn=_dummy_capture,
        action_runner=_run_action,
        batch_delay_s=0.0,
        step_delay_s=0.0,
        max_recrop_retries=0,
    )
    res = await executor.run("scroll down", ContextProbe(utterance="scroll down", active_app="brave.exe"), max_steps=4)
    assert res.status == "ok"
    assert res.message == "Paused - you switched to notepad.exe"


def test_windows_discovers_discord_in_localappdata_and_desktop(tmp_path: Path) -> None:
    local = tmp_path / "Local"
    discord_root = local / "Discord"
    (discord_root / "app-1.0.9165").mkdir(parents=True)
    (discord_root / "Update.exe").write_bytes(b"upd")
    discord_exe = discord_root / "app-1.0.9165" / "Discord.exe"
    discord_exe.write_bytes(b"exe")

    profile = tmp_path / "User"
    (profile / "Desktop").mkdir(parents=True)
    spotify_lnk = profile / "Desktop" / "Spotify.lnk"
    spotify_lnk.write_bytes(b"lnk")

    launched: list[str] = []
    adapter = WindowsAdapter(
        startfile_fn=launched.append,
        env={"LOCALAPPDATA": str(local), "USERPROFILE": str(profile)},
    )
    names = {a.name: a.path for a in adapter.list_installed_apps()}
    assert names["Discord"] == str(discord_exe)
    assert names["Spotify"] == str(spotify_lnk)

    res = adapter.open_app("discord")
    assert res.ok
    assert launched == [str(discord_exe)]


def test_capture_via_win_rpc_downscaled_wgc_and_retina_unmap_accurately() -> None:
    import io

    from opendive_daemon.speculative_capture import capture_via_win_rpc
    from opendive_mcp.vision_tier3 import letterbox_pad_image, unmap_normalized_point
    from opendive_os.win_native_rpc import NativeCaptureBounds, NativeCaptureResult

    def _jpeg_bytes(w: int, h: int) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (w, h), color=(40, 40, 40)).save(buf, format="JPEG")
        return buf.getvalue()

    class _FakeRpc:
        def __init__(self, result: NativeCaptureResult) -> None:
            self._result = result

        def capture_window(self, **_kwargs: Any) -> NativeCaptureResult:
            return self._result

    # Case 1: Windows 1920x1080 window at 125% DPI downscaled by WIC to 1024x576
    win_rpc = _FakeRpc(
        NativeCaptureResult(
            ok=True, jpeg_bytes=_jpeg_bytes(1024, 576), width=1024, height=576,
            bounds=NativeCaptureBounds(x=100, y=50, width=1920, height=1080),
            dpi_scale=1.25, backend="wgc",
        )
    )
    cap_win = capture_via_win_rpc(win_rpc, OpenDiveConfig())  # type: ignore[arg-type]
    assert cap_win is not None
    assert abs(cap_win.window_bounds.display_scale - (1024.0 / 1920.0)) < 1e-6
    _, tx_win = letterbox_pad_image(cap_win.image, canvas_size=1024, window_bounds=cap_win.window_bounds)
    center_win = unmap_normalized_point(500.0, 500.0, tx_win)
    assert abs(center_win.x - (100.0 + 960.0)) <= 1.5
    assert abs(center_win.y - (50.0 + 540.0)) <= 1.5

    # Case 2: macOS Retina 2880x1800 image over 1440x900 logical display
    mac_rpc = _FakeRpc(
        NativeCaptureResult(
            ok=True, jpeg_bytes=_jpeg_bytes(2880, 1800), width=1440, height=900,
            bounds=NativeCaptureBounds(x=0, y=0, width=1440, height=900),
            dpi_scale=1.0, backend="macos_app_screencapture",
        )
    )
    cap_mac = capture_via_win_rpc(mac_rpc, OpenDiveConfig())  # type: ignore[arg-type]
    assert cap_mac is not None
    assert abs(cap_mac.window_bounds.display_scale - 2.0) < 1e-6
    _, tx_mac = letterbox_pad_image(cap_mac.image, canvas_size=1024, window_bounds=cap_mac.window_bounds)
    center_mac = unmap_normalized_point(500.0, 500.0, tx_mac)
    assert abs(center_mac.x - 720.0) <= 1.5
    assert abs(center_mac.y - 450.0) <= 1.5
