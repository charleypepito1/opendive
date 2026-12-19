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


@pytest.mark.asyncio
async def test_command_form_stage_falls_through_on_blind_llm_miss_and_executes_window_manage() -> None:
    from opendive_daemon.form_executor import run_command_form_stage
    from opendive_daemon.v36_runtime_wiring import execute_window_manage_action
    from opendive_os.base import WindowCommand
    from opendive_protocol.command_form import CommandAction, CommandForm, ExecutionMethod
    from opendive_protocol.config import SafetyConfig

    class _BlindLlmFiller:
        def __init__(self, form: CommandForm) -> None:
            self._form = form

        async def fill(self, *args: Any, **kwargs: Any) -> CommandForm:
            _ = (args, kwargs)
            return self._form

    class _MinAdapter:
        def __init__(self) -> None:
            self.wm_calls: list[tuple[WindowCommand, str | None]] = []

        def open_app(self, name: str) -> AdapterResult:
            return AdapterResult(ok=False, code="app_not_found", message=f"App not found: {name}")

        def window_manage(self, cmd: WindowCommand, target: str | None = None) -> AdapterResult:
            self.wm_calls.append((cmd, target))
            return AdapterResult(ok=True, message=f"Executed {cmd.value}")

    probe = ContextProbe(utterance="can you minimize the powershell window", active_app="brave.exe")
    adapter = _MinAdapter()

    # 1. Blind LLM guessing open_app("minimize") must fall through to Vision instead of returning blocked!
    hallucinated_app = CommandForm(
        utterance=probe.utterance, action=CommandAction.OPEN_APP, target="minimize",
        method=ExecutionMethod.OS_ADAPTER, filled_by="tier1_local_llm",
    )
    res_app, _ = await run_command_form_stage(
        probe.utterance, probe.utterance, probe=probe, browser_bridge=None,
        adapter=adapter, form_filler=_BlindLlmFiller(hallucinated_app), safety=SafetyConfig(),  # type: ignore[arg-type]
    )
    assert res_app is None

    # 2. Blind LLM asking "What is the application minimize?" without seeing screen must fall through to Vision!
    blind_ask = CommandForm(
        utterance=probe.utterance, action=CommandAction.ASK_USER, missing_info="What is the application minimized?",
        method=ExecutionMethod.CONTROL, filled_by="tier1_local_llm",
    )
    res_ask, _ = await run_command_form_stage(
        probe.utterance, probe.utterance, probe=probe, browser_bridge=None,
        adapter=adapter, form_filler=_BlindLlmFiller(blind_ask), safety=SafetyConfig(),  # type: ignore[arg-type]
    )
    assert res_ask is None

    # 3. Vision planner window_manage primitive executes OSAdapter.window_manage directly!
    ok, msg = execute_window_manage_action("minimize", "PowerShell", adapter)
    assert ok is True and "minimize" in msg.lower()
    assert adapter.wm_calls == [(WindowCommand.MINIMIZE, "PowerShell")]


@pytest.mark.asyncio
async def test_native_app_click_cancel_never_queries_background_browser_dom_or_false_matches() -> None:
    from opendive_daemon.form_executor import run_command_form_stage
    from opendive_protocol.command_form import CommandAction, CommandForm, ExecutionMethod
    from opendive_protocol.config import SafetyConfig

    class _SpyBrowserBridge:
        is_connected = True

        def __init__(self) -> None:
            self.dom_calls = 0
            self.click_calls = 0

        async def call(self, method: str, params: dict[str, Any], **kw: Any) -> dict[str, Any]:
            _ = (params, kw)
            if method == "click_text":
                self.click_calls += 1
            return {"tabs": [{"title": "Switchboard", "url": "http://localhost:8765"}]}

        async def dom_snapshot(self, **kw: Any) -> dict[str, Any]:
            _ = kw
            self.dom_calls += 1
            return {"elements": [{"ref": 1, "label": "Needs you 46"}, {"ref": 2, "label": "Ask"}]}

    class _BadBrowserFiller:
        async def fill(self, *args: Any, **kw: Any) -> CommandForm:
            assert kw.get("dom_elements") == []
            assert kw.get("browser_bridge_connected") is False
            return CommandForm(
                utterance="Can you click Cancel?", window="obs64.exe",
                action=CommandAction.CLICK_DOM, target="Ask",
                method=ExecutionMethod.BROWSER_BRIDGE, filled_by="tier1_cloud_llm",
            )

    bridge = _SpyBrowserBridge()
    obs_probe = ContextProbe(utterance='Can you click "Cancel"?', active_app="obs64.exe", active_window_title="OBS Studio")
    res, _ = await run_command_form_stage(
        'Can you click "Cancel"?', 'Can you click "Cancel"?', probe=obs_probe,
        browser_bridge=bridge, adapter=None, form_filler=_BadBrowserFiller(), safety=SafetyConfig(),  # type: ignore[arg-type]
    )
    assert res is None
    assert bridge.dom_calls == 0
    assert bridge.click_calls == 0

    # Even inside Brave, "Can you open the... Can you click cancel on..." must NEVER false-match "Needs you 46".
    brave_probe = ContextProbe(utterance="Can you open the... Can you click cancel on...", active_app="brave.exe", active_url="http://localhost:8765")
    assert fill_command_form_deterministic(
        "Can you open the... Can you click cancel on...", probe=brave_probe,
        browser_bridge_connected=True, dom_elements=[{"ref": 1, "label": "Needs you 46"}],
    ) is None


def test_windows_open_app_focuses_already_running_obs_instead_of_spawning_duplicate(tmp_path: Path) -> None:
    from opendive_os.windows_apps import _window_matches_query

    assert _window_matches_query("obs studio", "obs 30.2.3 - profile: untitled", "obs64.exe") is True
    assert _window_matches_query("obs", "obs 30.2.3", "obs64.exe") is True

    programs = tmp_path / "Programs"
    programs.mkdir()
    (programs / "OBS Studio.lnk").write_bytes(b"lnk")
    launched: list[str] = []
    focused_hwnds: list[int] = []

    class _RunningObsWin32:
        def find_window(self, query: str) -> int | None:
            return 4242 if "obs" in query.lower() else None

        def set_foreground_window(self, hwnd: int) -> bool:
            focused_hwnds.append(hwnd)
            return True

    adapter = WindowsAdapter(app_dirs=[programs], startfile_fn=launched.append, win32_backend=_RunningObsWin32())  # type: ignore[arg-type]
    res = adapter.open_app("OBS Studio")
    assert res.ok is True and res.data.get("reused") is True
    assert focused_hwnds == [4242]
    assert launched == []  # Never spawns a second OBS instance!


@pytest.mark.asyncio
async def test_click_launch_anyway_on_obs_skips_brave_dom_and_rejects_hallucinated_open() -> None:
    import httpx

    from opendive_daemon.form_executor import _dom_target_grounded, run_command_form_stage
    from opendive_protocol.command_form import CommandAction, CommandForm, ExecutionMethod
    from opendive_protocol.config import SafetyConfig
    from opendive_router.command_form_filler import CommandFormFiller

    class _FailIfCalledBridge:
        is_connected = True

        async def call(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            raise AssertionError("Browser bridge must NOT be called for foreign app OBS")

        async def dom_snapshot(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            raise AssertionError("DOM snapshot must NOT be fetched for foreign app OBS")

    class _HallucinateOpenFiller:
        async def fill(self, *_a: Any, **_kw: Any) -> CommandForm:
            return CommandForm(
                utterance="can you click launch anyway", window="brave.exe",
                action=CommandAction.CLICK_DOM, target="Open",
                method=ExecutionMethod.BROWSER_BRIDGE, filled_by="tier1_cloud_llm",
            )

    brave_probe = ContextProbe(utterance="can you click launch anyway on OBS", active_app="brave.exe", active_url="http://localhost:8765")
    res_foreign, _ = await run_command_form_stage(
        "can you click launch anyway on OBS", "can you click launch anyway on OBS",
        probe=brave_probe, browser_bridge=_FailIfCalledBridge(), adapter=None,  # type: ignore[arg-type]
        form_filler=_HallucinateOpenFiller(), safety=SafetyConfig(),  # type: ignore[arg-type]
    )
    assert res_foreign is None

    assert _dom_target_grounded("can you click launch anyway", "Open") is False
    assert _dom_target_grounded("can you click launch anyway", "Launch Anyway") is True

    # Even without "on OBS", hallucinated CLICK_DOM("Open") for "click launch anyway" is rejected -> Vision!
    class _QuietBridge:
        is_connected = True

        async def call(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"tabs": []}

        async def dom_snapshot(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"elements": [{"ref": 1, "label": "Open"}]}

    res_halluc, _ = await run_command_form_stage(
        "can you click launch anyway", "can you click launch anyway",
        probe=brave_probe, browser_bridge=_QuietBridge(), adapter=None,  # type: ignore[arg-type]
        form_filler=_HallucinateOpenFiller(), safety=SafetyConfig(),  # type: ignore[arg-type]
    )
    assert res_halluc is None

    # CommandFormFiller(allow_cloud_fallback=False) skips redundant cloud text calls when local LLM is offline.
    cloud_called = False

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal cloud_called
        if "googleapis.com" in str(req.url):
            cloud_called = True
        return httpx.Response(503, request=req)

    filler = CommandFormFiller(
        transport=httpx.MockTransport(_handler), env={"GEMINI_API_KEY": "gm-key"}, allow_cloud_fallback=False
    )
    assert await filler.fill("click launch anyway", probe=brave_probe) is None
    assert cloud_called is False
