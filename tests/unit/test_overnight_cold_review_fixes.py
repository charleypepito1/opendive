"""Regression unit tests for Wave 4B Cold-Review Hardening (CR-P0-1..4 and CR-P1-2..4)."""

from __future__ import annotations

import asyncio
import ctypes
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from PIL import Image

from opendive_audio.duplex_stream import AudioDeviceInfo, DuplexAudioStream
from opendive_audio.speech_branch import SpeechBranch
from opendive_daemon import red_binding as rb
from opendive_daemon import visual_executor as ve
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.desktop_gbuffer import DesktopGBuffer
from opendive_daemon.direct_hit_resolver import DirectHitDecision, DirectHitResolver
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.v37_runtime_wiring import try_direct_hit_stage, try_system1_grounded_stage
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.system1_grounded_planner import GroundedDecision, System1GroundedPlanner
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os import smooth_pointer as sp
from opendive_os import windows_apps
from opendive_os.base import ActiveWindowInfo, AdapterResult, AppEntry
from opendive_os.native_ocr import OcrElement
from opendive_os.windows import WindowsAdapter
from opendive_protocol.actions import ContextProbe
from opendive_protocol.command_form import CommandAction, CommandForm, ExecutionMethod
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    DaemonState,
    ExecutionTier,
    PlanCardEvent,
    RiskTier,
    ScreenRect,
    TriggerSource,
)


class _CtypesFuncStub:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.argtypes: Any = None
        self.restype: Any = None

    def __call__(self, *args: Any) -> Any:
        return self._fn(*args)


def _dummy_uia_node(name: str = "Save") -> Any:
    return SimpleNamespace(
        id="n1", name=name, automation_id="btn-save", control_type=50000,
        bounds=(40.0, 40.0, 90.0, 32.0), is_enabled=True, is_password=False, supports_invoke=False,
    )


def _solid_cap(color: tuple[int, int, int] = (40, 40, 40)) -> CapturedWindow:
    return CapturedWindow(
        image=Image.new("RGB", (640, 480), color),
        window_bounds=ScreenRect(x=0.0, y=0.0, width=640.0, height=480.0),
        backend="test",
    )


def test_cr_p0_1_send_input_argtypes_and_cursor_poll_settling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    monkeypatch.delenv("OPENDIVE_INSTANT_POINTER", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    sleeps: list[float] = []
    monkeypatch.setattr("opendive_os.smooth_pointer.time.sleep", sleeps.append)

    polls, land_on_poll = [0], [4]
    send_stub = _CtypesFuncStub(lambda _n, _p, _sz: 1)

    def fake_get_pos(pt_ref: Any) -> int:
        polls[0] += 1
        pt_ref._obj.x, pt_ref._obj.y = (600, 400) if polls[0] >= land_on_poll[0] else (100, 100)
        return 1

    metrics = {76: 0, 77: 0, 78: 1920, 79: 1080, 0: 1920, 1: 1080}
    u32 = SimpleNamespace(SendInput=send_stub, GetSystemMetrics=lambda k: metrics[k], GetCursorPos=fake_get_pos)

    sp.glide_cursor_windows(600, 400, start_pos=(100.0, 100.0), instant=True, dpi_fn=lambda: None, user32=u32)
    assert send_stub.argtypes == [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    assert send_stub.restype is ctypes.c_uint32
    assert polls[0] == 4 and sleeps == [0.002, 0.002, 0.002]

    # Stuck cursor raises OSError after 15 poll iterations.
    polls[0], land_on_poll[0] = 0, 99
    sleeps.clear()
    with pytest.raises(OSError, match="Cursor clipped"):
        sp.glide_cursor_windows(600, 400, start_pos=(100.0, 100.0), instant=True, dpi_fn=lambda: None, user32=u32)
    assert polls[0] == 15 and len(sleeps) == 14

    # Instant/test mode polls up to 2 times with zero sleeps.
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    polls[0], land_on_poll[0] = 0, 2
    sleeps.clear()
    sp.glide_cursor_windows(600, 400, start_pos=(100.0, 100.0), dpi_fn=lambda: None, user32=u32)
    assert polls[0] == 2 and sleeps == []


def test_cr_p0_2_open_app_requires_process_identity_and_ignores_browser_title(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ctypes, "WINFUNCTYPE", lambda *_a: (lambda fn: fn), raising=False)
    windows: dict[int, tuple[str, str]] = {101: ("OBS Studio Download - Google Chrome", "chrome.exe")}
    user32 = SimpleNamespace(
        IsWindowVisible=lambda _h: 1,
        EnumWindows=lambda cb, lp: all(cb(h, lp) for h in list(windows)),
    )
    get_text = lambda h: windows[h][0]  # noqa: E731
    get_proc = lambda h: windows[h][1]  # noqa: E731

    # Default min_rank=1 still matches title substring (focus_window behavior unchanged).
    assert windows_apps.find_matching_window(user32, "OBS Studio", get_text, get_proc) == 101
    # min_rank=4 rejects browser tab title match.
    assert windows_apps.find_matching_window(user32, "OBS Studio", get_text, get_proc, min_rank=4) is None

    launched: list[str] = []
    focused: list[int] = []

    class _RankAwareWin32:
        def find_window(self, query: str, *, min_rank: int = 1) -> int | None:
            return windows_apps.find_matching_window(user32, query, get_text, get_proc, min_rank=min_rank)

        def set_foreground_window(self, hwnd: int) -> bool:
            focused.append(hwnd)
            return True

    obs_entry = AppEntry(name="OBS Studio", path=r"C:\Program Files\obs-studio\bin\64bit\obs64.exe", aliases=("obs", "obs studio"))
    custom_entry = AppEntry(name="My Tool", path=r"C:\Tools\mycustomtool.exe", aliases=("my tool",))
    adapter = WindowsAdapter(startfile_fn=launched.append, win32_backend=_RankAwareWin32(), app_dirs=[])  # type: ignore[arg-type]
    monkeypatch.setattr(adapter, "list_installed_apps", lambda: [obs_entry, custom_entry])

    res_launch = adapter.open_app("OBS Studio")
    assert res_launch.ok is True and res_launch.data.get("reused") is None
    assert launched == [obs_entry.path] and focused == []

    windows[202] = ("OBS 30.2 - Profile", "obs64.exe")
    launched.clear()
    res_reuse = adapter.open_app("OBS Studio")
    assert res_reuse.ok is True and res_reuse.data.get("reused") is True and res_reuse.data.get("hwnd") == 202
    assert focused == [202] and launched == []

    # Resolved .exe stem (mycustomtool.exe) also matches at rank 4 via open_app.
    windows[303] = ("Workspace", "mycustomtool.exe")
    focused.clear()
    res_stem = adapter.open_app("My Tool")
    assert res_stem.ok is True and res_stem.data.get("reused") is True and res_stem.data.get("hwnd") == 303
    assert focused == [303] and launched == []


def test_cr_p0_3_visual_executor_blocks_toctou_blindfold_on_b_idx_0_and_recrop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)

    class _SwitchAdapter:
        def __init__(self) -> None:
            self.app, self.title = "Safari", "Docs"

        def get_active_window(self) -> ActiveWindowInfo:
            return ActiveWindowInfo("darwin", "aqua", self.app, self.title)

    # Case A: focus shifts to 1Password during VLM inference before b_idx == 0 executes.
    adapter_a = _SwitchAdapter()
    gbuf_a = DesktopGBuffer()
    gbuf_a.update_from_sources(app_id="Safari", ocr_elements=[OcrElement("Docs", 10, 10, 40, 20)])
    dispatched_a: list[str] = []

    class _ShiftDuringPlan:
        async def plan_visual_step(self, *_a: Any, **_kw: Any) -> VisualPlanOutcome:
            adapter_a.app, adapter_a.title = "1Password", "1Password Vault"
            step = VisualPlanStep(action="click", x=500.0, y=500.0, label="Next")
            return VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="m", latency_ms=1.0)

    ex_a = VisualActionExecutor(
        visual_planner=_ShiftDuringPlan(), config=OpenDiveConfig(), adapter=adapter_a,  # type: ignore[arg-type]
        desktop_gbuffer=gbuf_a, capture_fn=lambda _r: _solid_cap(),
        action_runner=lambda s, **_kw: (dispatched_a.append(s.action), (True, "clicked"))[1],
        batch_delay_s=0.0, step_delay_s=0.0,
    )
    res_a = asyncio.run(ex_a.run("click next", ContextProbe(utterance="click next", active_app="Safari"), max_steps=1))
    assert res_a.status == "blocked" and "blindfold" in res_a.message.lower()
    assert dispatched_a == [] and gbuf_a.snapshot().elements == ()

    # Case B: focus shifts to Bitwarden during recrop VLM call after initial click misses.
    adapter_b = _SwitchAdapter()
    gbuf_b = DesktopGBuffer()
    gbuf_b.update_from_sources(app_id="Safari", ocr_elements=[OcrElement("Docs", 10, 10, 40, 20)])
    dispatched_b: list[str] = []
    plan_calls = [0]

    class _ShiftDuringRecrop:
        async def plan_visual_step(self, *_a: Any, **_kw: Any) -> VisualPlanOutcome:
            plan_calls[0] += 1
            if plan_calls[0] >= 2:
                adapter_b.app, adapter_b.title = "Bitwarden", "Bitwarden Vault"
            step = VisualPlanStep(action="click", x=500.0, y=500.0, label="Next")
            return VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="m", latency_ms=1.0)

    ex_b = VisualActionExecutor(
        visual_planner=_ShiftDuringRecrop(), config=OpenDiveConfig(), adapter=adapter_b,  # type: ignore[arg-type]
        desktop_gbuffer=gbuf_b, capture_fn=lambda _r: _solid_cap(),
        action_runner=lambda s, **_kw: (dispatched_b.append(s.action), (True, "clicked"))[1],
        max_recrop_retries=1, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res_b = asyncio.run(ex_b.run("click next", ContextProbe(utterance="click next", active_app="Safari"), max_steps=1))
    assert res_b.status == "blocked" and "blindfold" in res_b.message.lower()
    assert plan_calls[0] == 2 and len(dispatched_b) == 1 and gbuf_b.snapshot().elements == ()


def test_cr_p0_4_audio_runner_serializes_aec_and_clap_across_pump_and_ptt_release() -> None:
    overlaps: list[str] = []
    aec_busy, clap_busy = threading.Lock(), threading.Lock()

    class _RaceDetectingAec:
        def process(self, near: np.ndarray, _far: np.ndarray) -> Any:
            if not aec_busy.acquire(blocking=False):
                overlaps.append("aec")
                return SimpleNamespace(branch_a=near, branch_b=near)
            try:
                time.sleep(0.0005)
                return SimpleNamespace(branch_a=near, branch_b=near)
            finally:
                aec_busy.release()

    class _RaceDetectingClap:
        def process_frame(self, _frame: np.ndarray) -> Any:
            if not clap_busy.acquire(blocking=False):
                overlaps.append("clap")
                return None
            try:
                time.sleep(0.0005)
                return None
            finally:
                clap_busy.release()

    class _DummyHandle:
        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _StubTranscriber:
        def set_keyterms(self, terms: Any) -> None:
            _ = terms

        def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
            _ = (chunk, sample_rate)

        def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
            _ = samples
            return ("hello", 1.0)

        def finalize_stream(self) -> tuple[str, float]:
            return ("hello", 1.0)

        def stop(self) -> None:
            pass

    devs = [AudioDeviceInfo(0, "Built-in Mic", 1, 1, 16000.0, transport="bltn")]
    stream = DuplexAudioStream(stream_factory=lambda *_a: _DummyHandle(), device_query=lambda: devs, auto_watchdog_thread=False)
    stream.start()
    cfg = OpenDiveConfig()
    daemon = HeadlessDaemon(config=cfg, dry_run=True)
    branch = SpeechBranch(cfg.audio, transcriber=_StubTranscriber(), enable_noise_escape=False)
    runner = AudioPipelineRunner(
        daemon, stream=stream, aec_bridge=_RaceDetectingAec(), clap_detector=_RaceDetectingClap(),  # type: ignore[arg-type]
        speech_branch=branch, enable_earcons=False, async_finalize=True,
    )
    assert hasattr(runner, "_frame_lock")
    tone, zero = np.full(160, 4000, dtype=np.int16), np.zeros(160, dtype=np.int16)
    done, errors = threading.Event(), []

    def pump_worker() -> None:
        try:
            while not done.is_set():
                runner.process_frame_pair(tone, zero)
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=pump_worker)
    t.start()
    try:
        for _ in range(12):
            if daemon.fsm.state == DaemonState.IDLE:
                runner.handle_voice_trigger("arm")
            for _ in range(4):
                stream._frame_queue.put((tone.copy(), zero.copy()))
            runner.handle_voice_trigger("ptt_release")
            time.sleep(0.002)
    finally:
        done.set()
        t.join(timeout=5.0)
        runner.stop()

    assert errors == [] and overlaps == []


def test_cr_p1_2_force_foreground_window_binds_64bit_hwnd_argtypes_restype() -> None:
    attempts, fg_returns = [0], [0x0000_0001_9000_0042, None]
    u32 = SimpleNamespace(
        GetForegroundWindow=_CtypesFuncStub(lambda: fg_returns.pop(0)),
        IsIconic=_CtypesFuncStub(lambda _h: 1),
        ShowWindow=_CtypesFuncStub(lambda _h, _c: 1),
        SetForegroundWindow=_CtypesFuncStub(lambda _h: (attempts.__setitem__(0, attempts[0] + 1), 1 if attempts[0] >= 2 else 0)[1]),
        BringWindowToTop=_CtypesFuncStub(lambda _h: 1),
        GetWindowThreadProcessId=_CtypesFuncStub(lambda _h, _p: 500),
        AttachThreadInput=_CtypesFuncStub(lambda _a, _b, _f: 1),
    )
    k32 = SimpleNamespace(GetCurrentThreadId=lambda: 700)
    big_hwnd = 0x0000_0001_8000_1234

    assert windows_apps.force_foreground_window(u32, big_hwnd, kernel32=k32) is True
    assert u32.GetForegroundWindow.argtypes == [] and u32.GetForegroundWindow.restype is ctypes.c_void_p
    assert u32.IsIconic.argtypes == [ctypes.c_void_p] and u32.IsIconic.restype is ctypes.c_int
    assert u32.ShowWindow.argtypes == [ctypes.c_void_p, ctypes.c_int] and u32.ShowWindow.restype is ctypes.c_int
    assert u32.SetForegroundWindow.argtypes == [ctypes.c_void_p] and u32.SetForegroundWindow.restype is ctypes.c_int
    assert u32.BringWindowToTop.argtypes == [ctypes.c_void_p] and u32.BringWindowToTop.restype is ctypes.c_int
    assert u32.GetWindowThreadProcessId.argtypes == [ctypes.c_void_p, ctypes.c_void_p]
    assert u32.GetWindowThreadProcessId.restype is ctypes.c_uint32
    assert u32.AttachThreadInput.argtypes == [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
    assert u32.AttachThreadInput.restype is ctypes.c_int

    attempts[0] = 0
    assert windows_apps.force_foreground_window(u32, big_hwnd, kernel32=k32) is True


def test_cr_p1_3_direct_hit_and_system1_block_blindfold_target_before_app_switch() -> None:
    cfg = OpenDiveConfig()
    probe = ContextProbe(utterance="click Save in 1Password", active_app="Safari", active_window_title="Docs")

    # 1. Direct-Hit requires_app_focus="1Password" blocks BEFORE calling adapter.focus_app.
    gbuf1 = DesktopGBuffer()
    gbuf1.update_from_sources(app_id="Safari", window_title="Docs", uia_nodes=(_dummy_uia_node(),), now=time.monotonic())
    adapter1 = Mock()
    adapter1.get_active_window.return_value = ActiveWindowInfo("darwin", "aqua", "Safari", "Docs")
    resolver = Mock(spec=DirectHitResolver)
    resolver.resolve.return_value = DirectHitDecision(status="miss", requires_app_focus="1Password")

    res_dh, esc_dh = asyncio.run(
        try_direct_hit_stage("click Save in 1Password", probe, gbuffer=gbuf1, resolver=resolver, config=cfg, adapter=adapter1)
    )
    assert esc_dh is None and res_dh is not None and res_dh.status == "blocked"
    assert "blindfold" in res_dh.message.lower()
    adapter1.focus_app.assert_not_called()
    assert gbuf1.snapshot().elements == ()

    # 2. System-1 open_app/focus_app to Blindfold app blocks BEFORE execute_app_switch_action.
    for dec_kind, target_app in (("open_app", "1Password"), ("focus_app", "Bitwarden")):
        gbuf2 = DesktopGBuffer()
        gbuf2.update_from_sources(app_id="Safari", window_title="Docs", uia_nodes=(_dummy_uia_node(),), now=time.monotonic())
        adapter2 = Mock()
        adapter2.get_active_window.return_value = ActiveWindowInfo("darwin", "aqua", "Safari", "Docs")

        class _FakeSys1(System1GroundedPlanner):
            def __init__(self, d: str, arg: str) -> None:
                self._d, self._arg = d, arg

            async def plan(self, *_a: Any, **_kw: Any) -> GroundedDecision:
                return GroundedDecision(decision=self._d, action_arg=self._arg, label=self._arg)  # type: ignore[arg-type]

        res_s1, esc_s1 = asyncio.run(
            try_system1_grounded_stage(
                f"open {target_app}", probe, gbuffer=gbuf2, snap=gbuf2.snapshot(),
                config=cfg, adapter=adapter2, system1_planner=_FakeSys1(dec_kind, target_app),
            )
        )
        assert esc_s1 is None and res_s1 is not None and res_s1.status == "blocked"
        assert "blindfold" in res_s1.message.lower()
        adapter2.open_app.assert_not_called()
        adapter2.focus_app.assert_not_called()
        assert gbuf2.snapshot().elements == ()


def test_cr_p1_4_revise_target_fails_closed_on_direct_action_and_all_branches_invalidate_gbuffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, events = OpenDiveConfig(), []
    mail_adapter = Mock()
    mail_adapter.get_active_window.return_value = ActiveWindowInfo("darwin", "aqua", "Mail", "Draft")

    vis_step = VisualPlanStep(action="click", x=500.0, y=500.0, label="Send", is_destructive_ui=True)
    vis_pa = rb.make_visual_pending_action(
        vis_step, logical_xy=(400.0, 300.0), target_bounds=ScreenRect(x=382.0, y=282.0, width=36.0, height=36.0),
    )
    gbuf_vis = DesktopGBuffer()
    gbuf_vis.update_from_sources(app_id="Mail", window_title="Draft", uia_nodes=(_dummy_uia_node("Send"),), now=time.monotonic())

    loop_vis = Mock(desktop_gbuffer=gbuf_vis, keyframe_ring=None, visual_redactor=None, visual_redactor_ready=False)
    loop_vis.run_task = AsyncMock(
        return_value=AgentRunResult(
            status="needs_confirmation", message="Confirm Send", tier=ExecutionTier.TIER3A,
            target_bounds=vis_pa.target_bounds, pending_action=vis_pa,
        )
    )
    daemon = HeadlessDaemon(cfg, adapter=mail_adapter, agent_loop=loop_vis, on_event=events.append)
    paused = daemon.on_utterance("send the draft", TriggerSource.HOTKEY)
    assert paused.status == "awaiting_confirm" and paused.action_id is not None
    cards = [e for e in events if isinstance(e, PlanCardEvent)]
    assert cards

    # Revising target on a PendingDirectAction MUST fail closed without mutating epoch or approval.
    orig_epoch = cards[-1].epoch
    with pytest.raises(ValueError, match="Cannot revise target"):
        daemon.revise_pending_plan(cards[-1].task_id, orig_epoch, "target", "Archive")
    assert daemon.control_plane.current_epoch(cards[-1].task_id) == orig_epoch
    assert daemon._pending_approval_id == paused.action_id

    # Approving visual_step invalidates gbuffer!
    monkeypatch.setattr(ve, "click_point", lambda *_a, **_kw: AdapterResult(ok=True, code="ok", message="clicked"))
    assert daemon.confirm_red(paused.action_id, approved=True).status == "executed"
    assert gbuf_vis.snapshot().elements == ()

    # Approving command_form also invalidates gbuffer!
    chrome_adapter = Mock()
    chrome_adapter.get_active_window.return_value = ActiveWindowInfo("darwin", "aqua", "Google Chrome", "Gmail", url="https://mail.google.com")
    gbuf_cf = DesktopGBuffer()
    gbuf_cf.update_from_sources(app_id="Google Chrome", window_title="Gmail", uia_nodes=(_dummy_uia_node("Send"),), now=time.monotonic())
    bridge = Mock(is_connected=True, call=AsyncMock(return_value={"clicked": True, "label": "Send"}))
    form = CommandForm(
        utterance="click Send", window="Google Chrome", action=CommandAction.CLICK_DOM, target="Send",
        method=ExecutionMethod.BROWSER_BRIDGE, params={"query": "Send"}, risk=RiskTier.RED, summary="Click Send",
    )
    cf_pa = rb.make_command_form_pending_action(form)
    loop_cf = Mock(browser_bridge=bridge, desktop_gbuffer=gbuf_cf, keyframe_ring=None, visual_redactor=None, visual_redactor_ready=False)
    loop_cf.run_task = AsyncMock(
        return_value=AgentRunResult(status="needs_confirmation", message="Confirm Send", tier=ExecutionTier.TIER1_5, pending_action=cf_pa)
    )
    daemon_cf = HeadlessDaemon(cfg, adapter=chrome_adapter, agent_loop=loop_cf)
    paused_cf = daemon_cf.on_utterance("hit send now", TriggerSource.HOTKEY)
    assert paused_cf.status == "awaiting_confirm" and paused_cf.action_id is not None
    assert daemon_cf.confirm_red(paused_cf.action_id, approved=True).status == "executed"
    assert gbuf_cf.snapshot().elements == ()
