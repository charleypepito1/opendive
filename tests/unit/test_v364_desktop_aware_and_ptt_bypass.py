"""Unit tests for v3.6.4 desktop-aware app switching and Push-to-Talk NS/VAD bypass."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from opendive_audio.speech_branch import SpeechBranch
from opendive_daemon.telemetry import LatencyLogger
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.vision_helpers import ChangeGate
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os.base import ActiveWindowInfo, AdapterResult
from opendive_os.windows import WindowsAdapter
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import DaemonState, ExecutionMode, ScreenRect
from opendive_router.command_form_filler import fill_command_form_deterministic


def test_browser_dom_fastpath_does_not_hijack_foreign_app_click() -> None:
    probe = ContextProbe(
        utterance="click play on GeForce NOW",
        active_app="brave.exe",
        active_window_title="TikTok - Make Your Day - Brave",
        active_url="https://www.tiktok.com/@creator/video/123",
    )
    dom = [{"ref": 7, "label": "Play", "role": "button"}]

    # Must NOT click TikTok's Play button when user explicitly targeted GeForce NOW.
    foreign = fill_command_form_deterministic(
        "click play on GeForce NOW",
        probe=probe,
        browser_bridge_connected=True,
        dom_elements=dom,
    )
    assert foreign is None

    # Plain "click play" on the active page still hits the fast DOM path.
    local_click = fill_command_form_deterministic(
        "click play",
        probe=probe,
        browser_bridge_connected=True,
        dom_elements=dom,
    )
    assert local_click is not None and local_click.target == "Play"


@pytest.mark.asyncio
async def test_visual_executor_focuses_geforce_now_before_clicking_play() -> None:
    class _FakeAdapter:
        def __init__(self) -> None:
            self.active_app = "brave.exe"
            self.focused: list[str] = []
            self.opened: list[str] = []

        def get_active_window(self) -> ActiveWindowInfo:
            return ActiveWindowInfo(os_name="windows", session_type="desktop", app_name=self.active_app)

        def list_open_windows(self) -> list[str]:
            return ["TikTok - Brave (brave.exe)", "NVIDIA GeForce NOW (GeForceNOW.exe)"]

        def focus_app(self, name: str) -> AdapterResult:
            self.focused.append(name)
            if "geforce" in name.lower():
                self.active_app = "GeForceNOW.exe"
                return AdapterResult(ok=True, message=f"Focused {name}")
            return AdapterResult(ok=False, code="window_not_found", message="not found")

        def open_app(self, name: str) -> AdapterResult:
            self.opened.append(name)
            self.active_app = f"{name}.exe"
            return AdapterResult(ok=True, message=f"Opened {name}")

    class _FakePlanner:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def plan_visual_step(self, goal: str, **kw: Any) -> VisualPlanOutcome:
            self.calls.append({"goal": goal, "active_app": kw["active_app"], "ax_text": kw["ax_text"]})
            if len(self.calls) == 1:
                step = VisualPlanStep(action="focus_app", text="GeForce NOW", label="GeForce NOW")
                return VisualPlanOutcome(step=step, steps=(step,), provider="gemini", model="gemini-helium", latency_ms=10.0)
            s1 = VisualPlanStep(action="click", x=500.0, y=500.0, label="Play")
            s2 = VisualPlanStep(action="done", text="Clicked Play on GeForce NOW")
            return VisualPlanOutcome(step=s1, steps=(s1, s2), provider="gemini", model="gemini-helium", latency_ms=10.0)

    adapter = _FakeAdapter()
    planner = _FakePlanner()
    captures = [
        Image.new("RGB", (320, 200), (20, 20, 20)),
        Image.new("RGB", (320, 200), (10, 80, 30)),
        Image.new("RGB", (320, 200), (180, 220, 40)),
    ]
    cap_idx = 0

    def _capture(_bounds: ScreenRect | None) -> CapturedWindow:
        nonlocal cap_idx
        img = captures[min(cap_idx, len(captures) - 1)]
        cap_idx += 1
        return CapturedWindow(image=img, window_bounds=ScreenRect(x=0, y=0, width=320, height=200), backend="test")

    clicked: list[tuple[float, float]] = []

    def _run_action(step: VisualPlanStep, *, logical_xy: tuple[float, float] | None, adapter: Any, abort_check: Any) -> tuple[bool, str]:
        _ = abort_check
        if step.action in {"focus_app", "open_app"}:
            res = adapter.focus_app(step.text or "")
            return (res.ok, res.message)
        if step.action == "click" and logical_xy is not None:
            clicked.append(logical_xy)
            return (True, "click Play")
        return (True, step.action)

    executor = VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        adapter=adapter,  # type: ignore[arg-type]
        change_gate=ChangeGate(diff_threshold=2.0),
        telemetry=LatencyLogger(None),
        capture_fn=_capture,
        action_runner=_run_action,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    probe = ContextProbe(utterance="click play on GeForce NOW", active_app="brave.exe")
    result = await executor.run("click play on GeForce NOW", probe, mode=ExecutionMode.BACKGROUND, max_steps=4)

    assert result.status == "ok" and "GeForce NOW" in result.message
    assert adapter.focused == ["GeForce NOW"]
    assert len(planner.calls) == 2
    assert "NVIDIA GeForce NOW" in planner.calls[0]["ax_text"]
    assert planner.calls[0]["active_app"] == "brave.exe"
    assert planner.calls[1]["active_app"] == "GeForceNOW.exe"
    assert len(clicked) == 1


def test_windows_adapter_fuzzy_matches_nvidia_geforce_now_shortcut(tmp_path: Path) -> None:
    programs = tmp_path / "Programs"
    programs.mkdir()
    lnk = programs / "NVIDIA GeForce NOW.lnk"
    lnk.write_bytes(b"lnk")
    launched: list[str] = []
    adapter = WindowsAdapter(app_dirs=[programs], startfile_fn=launched.append)

    res = adapter.open_app("GeForce NOW")
    assert res.ok is True
    assert launched == [str(lnk)]


def test_ptt_force_finalize_bypasses_ns_vad_suppression() -> None:
    class _AlwaysLowVad:
        def process_chunk(self, _chunk: np.ndarray) -> float:
            return 0.05  # Simulates loud video + WebRTC NS suppressing voice below 0.35

        def reset(self) -> None:
            pass

    class _RecordingTranscriber:
        def __init__(self) -> None:
            self.chunks: list[np.ndarray] = []

        def set_keyterms(self, terms: Any) -> None:
            _ = terms

        def start_stream(self) -> None:
            self.chunks.clear()

        def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
            _ = sample_rate
            self.chunks.append(np.asarray(chunk, dtype=np.float32))

        def finalize_stream(self) -> tuple[str, float]:
            total = sum(c.size for c in self.chunks)
            return (f"captured {total} samples", 42.0) if total >= 3200 else ("", 0.0)

        def stop(self) -> None:
            self.chunks.clear()

    tx = _RecordingTranscriber()
    branch = SpeechBranch(vad=_AlwaysLowVad(), transcriber=tx, enable_noise_escape=False)  # type: ignore[arg-type]

    # Feed ~640 ms of speech while ARMED: NS frame is suppressed (VAD=0.05), raw frame has voice!
    ns_frame = np.zeros(160, dtype=np.float32)
    raw_frame = np.full(160, 0.25, dtype=np.float32)
    for _ in range(64):
        assert branch.process_frame(ns_frame, DaemonState.ARMED, raw_frame_160=raw_frame) == []

    # PTT release -> force_finalize recovers the full raw mic buffer!
    res = branch.force_finalize()
    assert res is not None
    assert res.text == "captured 10240 samples"
    assert res.stt_ms == 42.0
