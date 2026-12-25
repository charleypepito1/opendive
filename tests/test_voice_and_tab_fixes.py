"""Regression tests for VAD pre-roll, whisper.cpp STT auto-discovery, and browser tab switching."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np

from opendive_audio.speech_branch import SpeechBranch
from opendive_audio.whisper_stt import NOISE_ONLY_RE, find_whisper_cli_and_model
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_mcp.ax_pruner import prune_ax_snapshot
from opendive_mcp.ocu_client import OcuStateResult
from opendive_mcp.supervisor import McpCallResult
from opendive_protocol.actions import ActionKind, ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import DaemonState
from opendive_router import match_fastpath


class _SeqVad:
    def __init__(self, probs: list[float]) -> None:
        self._probs = list(probs)
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def process_chunk(self, _chunk: np.ndarray) -> float:
        return self._probs.pop(0) if self._probs else 0.0


class _CaptureTranscriber:
    def __init__(self) -> None:
        self.chunks: list[np.ndarray] = []

    def set_keyterms(self, terms: Any) -> None:
        _ = terms
        return None

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        _ = sample_rate
        self.chunks.append(chunk.copy())

    def finalize_stream(self) -> tuple[str, float]:
        return ("open the youtube tab", 15.0)

    def stop(self) -> None:
        self.chunks.clear()


def test_speech_branch_flushes_preroll_before_vad_onset() -> None:
    # 3 silent pre-roll chunks (probs 0.1) followed by 1 speech chunk (0.8) + 2 silence chunks.
    vad = _SeqVad([0.1, 0.1, 0.1, 0.8, 0.0, 0.0])
    trans = _CaptureTranscriber()
    branch = SpeechBranch(
        vad=vad,  # type: ignore[arg-type]
        transcriber=trans,
        vad_threshold=0.35,
        silence_chunks_for_turn_check=2,
        preroll_chunks=10,
    )
    # Push enough 160-sample frames to emit 6 chunks of 512 samples (6*512 = 3072 -> 20 frames).
    emitted: list[Any] = []
    for i in range(20):
        frame = np.full(160, float(i + 1) * 0.01, dtype=np.float32)
        emitted.extend(branch.process_frame(frame, DaemonState.ARMED))

    assert len(emitted) == 1
    assert emitted[0].text == "open the youtube tab"
    # All 3 pre-roll chunks + 1 speech chunk + 2 trailing silence chunks = 6 chunks preserved!
    assert len(trans.chunks) == 6


def test_whisper_noise_filter_and_discovery(tmp_path: Path) -> None:
    assert NOISE_ONLY_RE.match("[BLANK_AUDIO]") is not None
    assert NOISE_ONLY_RE.match("Thank you.") is not None
    assert NOISE_ONLY_RE.match("open the youtube tab") is None

    fake_bin = tmp_path / "whisper-cli"
    fake_model = tmp_path / "ggml-large-v3-turbo-q5_0.bin"
    fake_bin.write_bytes(b"bin")
    fake_model.write_bytes(b"model")
    b, m = find_whisper_cli_and_model(binary_override=fake_bin, model_override=fake_model)
    assert b == fake_bin and m == fake_model


def test_youtube_tab_phrases_match_tier15_focus_tab() -> None:
    for phrase in (
        "open the youtube tab on my screen",
        "can you open the youtube tab",
        "could you please open the youtube tab?",
        "switch to the youtube tab",
        "go to my YouTube tab",
        "click on the gmail tab",
        "focus the github tab in chrome",
    ):
        plan = match_fastpath(phrase)
        assert plan is not None, f"Expected match for {phrase!r}"
        assert plan.steps[0].kind == ActionKind.FOCUS_WINDOW
        assert plan.steps[0].params["command"] == "focus_tab"
        assert plan.steps[0].params["tab_query"]


def test_polite_scroll_and_explicit_trigger_bypasses_low_directed_prob() -> None:
    from opendive_protocol.config import ModelThresholds, SafetyConfig
    from opendive_protocol.events import TriggerSource
    from opendive_protocol.systemone import ChoiceResult, ScoreResult, SystemOneResult
    from opendive_router import evaluate_systemone

    for phrase, expected_dir in (
        ("can you scroll down", "down"),
        ("please scroll up", "up"),
        ("scroll down a little", "down"),
    ):
        plan = match_fastpath(phrase)
        assert plan is not None, f"Expected scroll match for {phrase!r}"
        assert plan.steps[0].kind == ActionKind.WINDOW_MANAGE
        assert plan.steps[0].params["command"] == "scroll"
        assert plan.steps[0].params["direction"] == expected_dir

    # When user explicitly pressed Ctrl+Space (HOTKEY) or double-clapped (CLAP),
    # low_directed_prob from ambient-chatter scoring must NOT reject their command.
    s1 = SystemOneResult(
        noul_answers={"is_directed_command": 0.30, "needs_tier2_agent": 0.9},
        choice_answers={
            "intent": ChoiceResult(
                choice="multi_step_task",
                confidence=0.9,
                probabilities={"multi_step_task": 0.9, "other_or_unclear": 0.1},
                top1_prob=0.9,
                top2_prob=0.1,
                margin=0.8,
            )
        },
        score_answers={"risk_level": ScoreResult(score=0.0, level_index=0, probabilities=[1.0, 0.0, 0.0])},
    )
    thresh = ModelThresholds(directed_min=0.56, choice_min=0.45, margin_min=0.15)
    dec_hotkey = evaluate_systemone(
        s1, ContextProbe(utterance="can you do that thing", trigger_source=TriggerSource.HOTKEY), thresh, SafetyConfig()
    )
    assert dec_hotkey.accepted is True
    dec_passive = evaluate_systemone(
        s1, ContextProbe(utterance="can you do that thing", trigger_source=TriggerSource.VOICE), thresh, SafetyConfig()
    )
    assert dec_passive.accepted is False and dec_passive.reason == "low_directed_prob"


def test_observe_does_not_spawn_isolated_playwright_on_real_browser() -> None:
    class _OcuSpy:
        def __init__(self) -> None:
            self.queried_apps: list[str] = []
            self.supervisor = type("_S", (), {"is_running": True})()

        async def start(self) -> dict[str, Any]:
            return {}

        async def close(self) -> None:
            return None

        async def list_apps(self) -> list[dict[str, Any]]:
            return [{"name": "opendive-overlay"}, {"name": "Google Chrome", "title": "YouTube - Google Chrome"}]

        async def get_app_state(self, app_name: str) -> OcuStateResult:
            self.queried_apps.append(app_name)
            snap = prune_ax_snapshot({"role": "window", "name": app_name, "children": []})
            return OcuStateResult(raw=McpCallResult(content=[{"type": "text", "text": "ok"}]), snapshot=snap, bounds=[])

    ocu = _OcuSpy()
    loop = LiveAgentLoop(OpenDiveConfig(), ocu_client=ocu)  # type: ignore[arg-type]
    # Even when active_app is Google Chrome (managed browser_mode), observe should use OCU on the real desktop.
    obs = asyncio.run(loop.observe(ContextProbe(utterance="click play", active_app="Google Chrome")))
    assert obs.source == "ax"
    assert ocu.queried_apps == ["Google Chrome"]

    # When HUD pill itself is active, observe scans list_apps and picks Google Chrome (matching "youtube").
    obs2 = asyncio.run(loop.observe(ContextProbe(utterance="click youtube video", active_app="opendive-overlay")))
    assert obs2.source == "ax"
    assert ocu.queried_apps[-1] == "Google Chrome"


def test_goodbye_word_stripped_cleanly_and_new_tab_and_slow_scroll() -> None:
    from opendive_audio.speech_branch import strip_goodbye_word

    cmd, had = strip_goodbye_word("can you open a new tab, thank you.")
    assert had is True
    assert cmd == "can you open a new tab"

    cmd2, had2 = strip_goodbye_word("scroll slowly down thanks!")
    assert had2 is True
    assert cmd2 == "scroll slowly down"

    cmd3, had3 = strip_goodbye_word("open youtube")
    assert had3 is False and cmd3 == "open youtube"

    plan_tab = match_fastpath(cmd)
    assert plan_tab is not None and plan_tab.steps[0].params["command"] == "new_tab"

    plan_slow = match_fastpath(cmd2)
    assert plan_slow is not None and plan_slow.steps[0].params["command"] == "slow_scroll"

    plan_past = match_fastpath("scrolled down")
    assert plan_past is not None and plan_past.steps[0].params["command"] == "scroll"

    for phrase in (
        "scroll down more",
        "scroll down some more",
        "scroll down a little more",
        "keep scrolling down",
        "scroll down, more",
    ):
        p = match_fastpath(phrase)
        assert p is not None and p.steps[0].params["command"] == "scroll", f"Missed {phrase!r}"
        assert p.steps[0].params["amount"] >= 480


def test_universal_visual_planner_loop_end_to_end(monkeypatch: Any) -> None:
    import json as _json

    import httpx
    from PIL import Image

    from opendive_daemon import visual_executor as ve
    from opendive_mcp.vision_tier3 import CapturedWindow
    from opendive_mcp.visual_planner import VisionEndpoint, VisualPlannerClient
    from opendive_protocol.events import OverlayHighlightEvent, ScreenRect

    responses = [
        {"action": "click", "x": 500, "y": 500, "label": "Chess video", "reasoning": "Open chess video", "is_destructive_ui": False},
        {"action": "slow_scroll", "direction": "down", "amount": 3, "label": "Comments", "reasoning": "Slowly scroll comments", "is_destructive_ui": False},
        {"action": "done", "text": "Opened chess video and scrolled comments", "label": "Done", "reasoning": "Finished", "is_destructive_ui": False},
    ]

    def _handler(_req: httpx.Request) -> httpx.Response:
        step = responses.pop(0)
        return httpx.Response(200, json={"choices": [{"message": {"content": _json.dumps(step)}}]})

    ep = VisionEndpoint("openai", "gpt-4o-mini", "https://api.openai.com/v1/chat/completions", "sk-test-12345678", "openai")
    vclient = VisualPlannerClient(ep, transport=httpx.MockTransport(_handler))

    fake_img = Image.new("RGB", (800, 600), (40, 40, 40))
    monkeypatch.setattr(
        ve,
        "capture_active_window_ram",
        lambda _b: CapturedWindow(image=fake_img, window_bounds=ScreenRect(x=0, y=0, width=800, height=600), backend="test"),
    )
    executed: list[str] = []
    monkeypatch.setattr(ve, "click_point", lambda x, y, **kw: executed.append(f"click:{round(x)},{round(y)}") or type("_R", (), {"ok": True, "message": "clicked"})())
    monkeypatch.setattr(ve, "slow_scroll", lambda d, **kw: executed.append(f"slow_scroll:{d}") or type("_R", (), {"ok": True, "message": "scrolled"})())

    events: list[Any] = []
    loop = LiveAgentLoop(OpenDiveConfig(), visual_planner=vclient, on_event=events.append)
    res = asyncio.run(
        loop.run_task(
            "open the chess video right here and slowly scroll comments",
            ContextProbe(utterance="open chess video", active_app="Chrome"),
        )
    )
    assert res.status == "ok"
    assert "chess video" in res.message.lower()
    assert len(executed) == 2
    assert executed[0].startswith("click:")
    assert executed[1] == "slow_scroll:down"
    assert any(isinstance(e, OverlayHighlightEvent) and e.label == "Chess video" for e in events)


def test_whisper_installer_skips_source_only_github_tags() -> None:
    from opendive_daemon.whisper_installer import _find_windows_asset_url

    releases = [
        {"tag_name": "v1.9.6", "assets": []},
        {
            "tag_name": "b5907",
            "assets": [
                {"name": "whisper-bin-Win32.zip", "browser_download_url": "https://example/win32.zip"},
                {"name": "whisper-bin-x64.zip", "browser_download_url": "https://example/x64.zip"},
            ],
        },
    ]
    found = _find_windows_asset_url(releases)
    assert found == ("b5907", "https://example/x64.zip")


def test_visual_planner_uses_gpt_6_3_astra_via_codex_cli(monkeypatch: Any, tmp_path: Path) -> None:
    import json as _json

    from opendive_mcp import visual_planner as vp

    fake_codex = tmp_path / "codex"
    fake_codex.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(vp, "find_codex_binary", lambda: fake_codex)
    ep = vp.resolve_vision_planner_endpoint(env={}, probe_local=False)
    assert ep is not None
    assert ep.provider == "chatgpt"
    assert ep.model == "gpt-6.3-astra"
    assert ep.wire_format == "codex_cli"

    captured_cmd: list[str] = []

    def _fake_codex_run(codex_bin: str, model: str, screenshot_png: bytes, full_prompt: str, timeout_s: float) -> str:
        captured_cmd.extend([codex_bin, model, str(len(screenshot_png))])
        assert "open chess video" in full_prompt
        return _json.dumps(
            {"action": "click", "x": 450, "y": 320, "label": "Chess video", "reasoning": "Click", "is_destructive_ui": False}
        )

    monkeypatch.setattr(vp, "_run_codex_exec_sync", _fake_codex_run)
    client = vp.VisualPlannerClient(ep)
    outcome = asyncio.run(client.plan_visual_step("open chess video", screenshot_png=b"\x89PNG\r\n"))
    assert outcome.provider == "chatgpt"
    assert outcome.model == "gpt-6.3-astra"
    assert outcome.step.action == "click"
    assert captured_cmd[1] == "gpt-6.3-astra"


def test_armed_silence_timeout_and_empty_speech_never_freeze_bar() -> None:
    import numpy as np

    from opendive_daemon.headless import HeadlessDaemon
    from opendive_daemon.runner import AudioPipelineRunner
    from opendive_protocol.config import OpenDiveConfig
    from opendive_protocol.events import DaemonState, TriggerSource

    cfg = OpenDiveConfig()
    cfg = cfg.model_copy(update={"audio": cfg.audio.model_copy(update={"armed_silence_timeout_s": 0.05})})
    events: list[object] = []
    daemon = HeadlessDaemon(config=cfg, dry_run=True, on_event=events.append)

    class _SilentBranch:
        def __init__(self) -> None:
            self._speech_active = False

        def process_frame(self, frame: np.ndarray, state: DaemonState) -> list[object]:
            return []

        def reset(self) -> None:
            self._speech_active = False

    branch = _SilentBranch()
    runner = AudioPipelineRunner(daemon, speech_branch=branch, enable_earcons=False)  # type: ignore[arg-type]
    daemon.fsm.arm(TriggerSource.HOTKEY, reason="hotkey")
    runner._armed_since_monotonic = 0.0
    runner._last_speech_monotonic = 0.0
    zeros = np.zeros(160, dtype=np.int16)
    runner.process_frame_pair(zeros, zeros)
    assert daemon.fsm.state == DaemonState.IDLE

    # Empty speech finalization also returns cleanly to IDLE with feedback.
    daemon.fsm.arm(TriggerSource.HOTKEY, reason="hotkey")
    runner.reset_arm_timer()

    class _EmptyFinalizeBranch:
        def __init__(self) -> None:
            self._speech_active = True

        def process_frame(self, frame: np.ndarray, state: DaemonState) -> list[object]:
            self._speech_active = False
            return []

        def reset(self) -> None:
            self._speech_active = False

    runner.speech_branch = _EmptyFinalizeBranch()  # type: ignore[assignment]
    runner.process_frame_pair(zeros, zeros)
    assert daemon.fsm.state == DaemonState.IDLE
    assert any(getattr(e, "type", None) == "action_result" for e in events)


def test_explicit_hotkey_low_choice_prob_escalates_to_vision_agent() -> None:
    from opendive_daemon.agent_backends import AgentRunResult
    from opendive_daemon.headless import HeadlessDaemon
    from opendive_protocol.config import ModelThresholds
    from opendive_protocol.events import ExecutionTier, TriggerSource
    from opendive_protocol.systemone import ChoiceResult, ScoreResult, SystemOneResult
    from opendive_router.systemone_client import SystemOneCallOutcome

    class _UncertainRouter:
        def route_sync(self, probe: object) -> SystemOneCallOutcome:
            return SystemOneCallOutcome(
                result=SystemOneResult(
                    model="kev-4b-q4_k_m",
                    provider="local",
                    noul_answers={
                        "is_directed_command": 0.95,
                        "has_arguments": 0.10,
                        "needs_tier2_agent": 0.60,
                    },
                    choice_answers={
                        "intent": ChoiceResult(
                            choice="other_or_unclear",
                            confidence=0.32,
                            probabilities={"other_or_unclear": 0.32, "multi_step_task": 0.30},
                            top1_prob=0.32,
                            top2_prob=0.30,
                            margin=0.02,
                        )
                    },
                    score_answers={
                        "risk_level": ScoreResult(score=0.05, level_index=0, probabilities=[0.9, 0.05, 0.05])
                    },
                ),
                provider="local",
                model="kev-4b-q4_k_m",
                thresholds=ModelThresholds(directed_min=0.50, choice_min=0.45, margin_min=0.15),
                latency_ms=12.0,
            )

    called: list[str] = []

    class _FakeAgent:
        async def run_task(self, utterance: str, probe: object, **kwargs: object) -> AgentRunResult:
            called.append(utterance)
            return AgentRunResult(status="ok", tier=ExecutionTier.TIER2, message="found crypto video")

    daemon = HeadlessDaemon(
        systemone_client=_UncertainRouter(),  # type: ignore[arg-type]
        agent_loop=_FakeAgent(),  # type: ignore[arg-type]
        dry_run=True,
    )
    outcome = daemon.on_utterance("look up a video about crypto", TriggerSource.HOTKEY)
    assert outcome.status == "executed"
    assert called == ["look up a video about crypto"]


def test_status_dashboard_renders_all_five_plain_english_sections() -> None:
    from opendive_daemon.doctor import run_doctor
    from opendive_daemon.doctor_ping import format_status_dashboard
    from opendive_protocol.config import OpenDiveConfig

    cfg = OpenDiveConfig()
    report = run_doctor(
        cfg,
        probe_overrides={"audio_devices": [{"name": "USB Mic", "max_input_channels": 1, "is_default_input": True}]},
    )
    text = format_status_dashboard(cfg, report, probe_local=False)
    for label in ("1. Voice (STT)", "2. Microphone", "3. Fast Router", "4. Vision Brain", "5. Desktop Control"):
        assert label in text


def test_windows_usb_gaming_headset_mic_not_rejected_and_matches_hostapi() -> None:
    from opendive_audio.duplex_stream import AudioDeviceInfo, select_pinned_devices

    devices = [
        AudioDeviceInfo(0, "Microsoft Sound Mapper - Input", 1, 0, 44100.0, hostapi=0),
        AudioDeviceInfo(1, "Headset Microphone (CORSAIR VOI", 1, 0, 48000.0, hostapi=0),
        AudioDeviceInfo(2, "AirPods Hands-Free AG Audio", 1, 0, 16000.0, hostapi=0),
        AudioDeviceInfo(3, "Speakers (WASAPI)", 0, 2, 48000.0, hostapi=2),
        AudioDeviceInfo(4, "Speakers (MME)", 0, 2, 44100.0, hostapi=0),
        AudioDeviceInfo(5, "Headset Microphone (CORSAIR VOID ELITE)", 1, 0, 48000.0, hostapi=2),
    ]
    in_dev, out_dev = select_pinned_devices(
        devices,
        preferred_input="Headset Microphone (CORSAIR VOI",
        reject_bluetooth_hfp=True,
    )
    assert in_dev.name == "Headset Microphone (CORSAIR VOI"
    assert out_dev.hostapi == in_dev.hostapi == 0

    in_dev2, out_dev2 = select_pinned_devices(
        devices,
        preferred_input="Headset Microphone (CORSAIR VOID ELITE)",
        reject_bluetooth_hfp=True,
    )
    assert in_dev2.index == 5
    assert out_dev2.hostapi == 2
