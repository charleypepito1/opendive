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
    assert res.message == "Paused — you switched to notepad.exe"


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
