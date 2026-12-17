"""Comprehensive tests for OpenDive Snappy v2 architecture upgrades."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import websockets
from PIL import Image
from websockets.typing import Origin

from opendive_audio.aec_bridge import SplitAecBridge
from opendive_audio.noise_escape import NoiseEscapeTracker, rms_dbfs
from opendive_audio.speech_branch import SpeechBranch
from opendive_audio.warm_stt import (
    HybridStreamingTranscriber,
    WarmWhisperServerTranscriber,
    encode_wav_bytes,
)
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.bench import format_benchmark_report, run_benchmark
from opendive_daemon.browser_bridge import DEFAULT_EXTENSION_ID, BrowserBridgeServer
from opendive_daemon.headless import HeadlessDaemon
from opendive_mcp.codex_app_server import (
    TOOL_NAME,
    CodexAppServerClient,
    build_app_server_argv,
)
from opendive_mcp.gemini_live_client import (
    GeminiLiveConfig,
    LiveToolDeclaration,
    build_gemini_live_ws_url,
    build_live_setup_payload,
)
from opendive_mcp.vision_helpers import image_to_jpeg_bytes
from opendive_mcp.visual_planner import (
    VisionEndpoint,
    VisualPlannerClient,
    _parse_visual_steps_json,
)
from opendive_protocol.actions import ContextProbe, MacrosFile
from opendive_protocol.config import AudioConfig, OpenDiveConfig
from opendive_protocol.events import (
    DaemonState,
    ExecutionTier,
    StatusUpdateEvent,
    TriggerSource,
    VoiceTriggerEvent,
    WsEnvelope,
)
from opendive_router import match_fastpath

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeVad:
    def __init__(self, probs: list[float]) -> None:
        self._probs = list(probs)
        self._idx = 0

    def reset(self) -> None:
        pass

    def process_chunk(self, chunk: np.ndarray) -> float:
        _ = chunk
        if self._idx < len(self._probs):
            val = self._probs[self._idx]
            self._idx += 1
            return val
        return 0.0


class _StreamingStubTranscriber:
    def __init__(self, partials: list[str], final: str) -> None:
        self._partials = list(partials)
        self._final = final
        self._calls = 0
        self.audio_chunks = 0

    def set_keyterms(self, terms: Any) -> None:
        _ = terms

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        _ = (chunk, sample_rate)
        self.audio_chunks += 1

    def get_partial_text(self) -> str:
        idx = min(self._calls, len(self._partials) - 1)
        self._calls += 1
        return self._partials[idx] if self._partials else ""

    def finalize_stream(self) -> tuple[str, float]:
        return (self._final, 14.2)

    def stop(self) -> None:
        pass


def test_noise_escape_closes_steady_fan_noise_after_speech() -> None:
    tracker = NoiseEscapeTracker(sample_rate=16000, escape_ms=640, escape_db=10.0, steady_db=6.0)
    loud_speech = np.full(512, 0.4, dtype=np.float32)
    steady_fan = np.full(512, 0.05, dtype=np.float32)
    assert rms_dbfs(loud_speech) > rms_dbfs(steady_fan) + 12.0

    # Loud speech does not escape.
    for _ in range(4):
        assert tracker.observe_active(loud_speech, speech_detected=True) is False

    # Steady quiet fan noise for >= 640 ms (20 chunks of 32 ms) triggers escape cleanly.
    escaped = False
    for _ in range(22):
        if tracker.observe_active(steady_fan, speech_detected=True):
            escaped = True
            break
    assert escaped is True


def test_speech_branch_live_partials_early_goodbye_and_ptt_finalize() -> None:
    partials_seen: list[str] = []
    tr = _StreamingStubTranscriber(
        partials=["scroll down", "scroll down thank you"],
        final="scroll down thank you",
    )
    branch = SpeechBranch(
        AudioConfig(),
        vad=_FakeVad([0.9] * 40),  # type: ignore[arg-type]
        transcriber=tr,
        silence_chunks_for_turn_check=20,
        partial_interval_chunks=2,
        enable_noise_escape=False,
        on_partial=lambda txt, _ms: partials_seen.append(txt),
    )
    frame = np.full(160, 2000, dtype=np.int16)
    emitted = []
    for _ in range(16):
        emitted.extend(branch.process_frame(frame, DaemonState.ARMED, raw_frame_160=frame))
        if emitted:
            break
    # Closed immediately via live streaming "thank you" without waiting for silence!
    assert len(emitted) == 1
    assert emitted[0].text == "scroll down"
    assert "scroll down" in partials_seen

    # Push-to-Talk force_finalize fires immediately with buffered audio.
    tr2 = _StreamingStubTranscriber(partials=["open youtube"], final="open youtube")
    branch2 = SpeechBranch(
        AudioConfig(),
        vad=_FakeVad([0.9] * 20),  # type: ignore[arg-type]
        transcriber=tr2,
        silence_chunks_for_turn_check=40,
        enable_noise_escape=False,
    )
    for _ in range(5):
        branch2.process_frame(frame, DaemonState.ARMED, raw_frame_160=frame)
    ptt_res = branch2.force_finalize()
    assert ptt_res is not None
    assert ptt_res.text == "open youtube"


def test_aec_bridge_bypass_ns_preserves_clean_raw_audio_when_silent_far_end() -> None:
    bridge = SplitAecBridge(AudioConfig(), bypass_ns_for_stt=True)
    near = np.linspace(-4000, 4000, 160, dtype=np.int16)
    far_silent = np.zeros(160, dtype=np.int16)
    out = bridge.process(near, far_silent)
    assert np.array_equal(out.branch_b, near)
    assert np.array_equal(out.branch_a, near)


def test_warm_whisper_server_loopback_guard_and_hybrid_transcriber() -> None:
    with pytest.raises(ValueError, match=r"127\.0\.0\.1"):
        WarmWhisperServerTranscriber(base_url="http://example.com:8178")

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/inference"
        return httpx.Response(200, json={"text": "open that chess video"})

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    warm = WarmWhisperServerTranscriber(base_url="http://127.0.0.1:8178", http_client=client)
    samples = np.full(8000, 0.08, dtype=np.float32)
    wav = encode_wav_bytes(samples)
    assert wav[:4] == b"RIFF"
    text, ms = warm.transcribe_samples(samples)
    assert text == "open that chess video"
    assert ms >= 0.0

    streamer = _StreamingStubTranscriber(partials=["open that chess"], final="open that chess")
    hybrid = HybridStreamingTranscriber(streamer, finalizer=warm)  # type: ignore[arg-type]
    hybrid.add_audio(samples, 16000)
    assert hybrid.get_partial_text() == "open that chess"
    final_text, _ = hybrid.finalize_stream()
    assert final_text == "open that chess video"


def test_explicit_trigger_bypasses_kev4b_but_preserves_safety_gates() -> None:
    class _ForbiddenRouter:
        def route_sync(self, probe: ContextProbe) -> Any:
            raise AssertionError("Kev-4B should be bypassed on explicit trigger!")

    called: list[str] = []

    class _FakeAgent:
        async def run_task(self, utterance: str, probe: ContextProbe, **kwargs: Any) -> AgentRunResult:
            called.append(utterance)
            return AgentRunResult(status="ok", tier=ExecutionTier.TIER3A, message="Clicked video")

    events: list[Any] = []
    daemon = HeadlessDaemon(
        OpenDiveConfig(),
        systemone_client=_ForbiddenRouter(),  # type: ignore[arg-type]
        agent_loop=_FakeAgent(),  # type: ignore[arg-type]
        on_event=events.append,
    )
    out = daemon.on_utterance("open that chess video right there", TriggerSource.HOTKEY)
    assert out.status == "executed"
    assert called == ["open that chess video right there"]
    assert any(isinstance(e, StatusUpdateEvent) and e.phase == "thinking" for e in events)

    # Deterministic RED gate still blocks destructive commands without calling Kev-4B or agent!
    red = daemon.on_utterance("delete all my files permanently", TriggerSource.HOTKEY)
    assert red.status == "awaiting_confirm"
    assert len(called) == 1


def test_expanded_tier0_shortcuts_and_jpeg_encode() -> None:
    for phrase, expected_target in (
        ("go back", "browser_back"),
        ("reload page", "browser_reload"),
        ("reopen tab", "reopen_tab"),
        ("scroll to bottom", "scroll_bottom"),
        ("undo", "undo"),
    ):
        plan = match_fastpath(phrase, macros=MacrosFile(), apps=(), trigger_source=TriggerSource.HOTKEY)
        assert plan is not None, phrase
        assert plan.steps[0].target == expected_target

    img = Image.new("RGB", (1920, 1080), (40, 80, 120))
    jpg = image_to_jpeg_bytes(img, max_edge=1280, quality=80)
    assert jpg[:2] == b"\xff\xd8"
    assert len(jpg) < 40_000


def test_codex_app_server_argv_batch_parse_and_gemini_live_payload() -> None:
    argv = build_app_server_argv("C:\\Users\\Charley\\codex.cmd")
    assert argv[0].endswith("codex.cmd")
    assert "app-server" in argv and "stdio://" in argv
    assert "--disable" in argv and "shell_tool" in argv

    batch_json = json.dumps(
        [
            {"action": "click", "x": 500, "y": 120, "label": "Search box", "reasoning": "Focus search"},
            {"action": "type", "text": "chess endgame", "submit": True, "label": "Query", "reasoning": "Type"},
        ]
    )
    steps = _parse_visual_steps_json(batch_json)
    assert len(steps) == 2
    assert steps[0].action == "click" and steps[1].action == "type" and steps[1].submit is True

    # HTTP VisualPlannerClient sends JPEG mime and reasoning_effort=none for gpt-6.1-terra.
    captured_body: dict[str, Any] = {}

    def _vlm_handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"choices": [{"message": {"content": batch_json}}]})

    ep = VisionEndpoint("openai", "gpt-6.1-terra", "https://api.openai.com/v1/chat/completions", "sk-test", "openai")
    planner = VisualPlannerClient(ep, transport=httpx.MockTransport(_vlm_handler))
    outcome = asyncio.run(
        planner.plan_visual_step("search chess", screenshot_png=b"\xff\xd8fake", image_mime="image/jpeg")
    )
    assert len(outcome.steps) == 2
    assert captured_body["reasoning_effort"] == "none"
    assert "data:image/jpeg;base64," in captured_body["messages"][1]["content"][1]["image_url"]["url"]
    asyncio.run(planner.close())

    # Gemini 4 Live setup payload checks.
    ws_url = build_gemini_live_ws_url()
    assert ws_url.startswith("wss://") and "BidiGenerateContent" in ws_url
    setup = build_live_setup_payload(
        GeminiLiveConfig(),
        system_instruction="Help user",
        tools=[LiveToolDeclaration("act", "Run desktop action")],
        resumption_handle="hdl-123",
    )["setup"]
    assert setup["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert setup["tools"][0]["functionDeclarations"][0]["behavior"] == "NON_BLOCKING"
    assert setup["sessionResumption"]["handle"] == "hdl-123"
    assert "contextWindowCompression" in setup


@pytest.mark.asyncio
async def test_browser_bridge_live_rpc_and_blindfold(tmp_path: Path) -> None:
    bridge = BrowserBridgeServer(port=0, token_path=tmp_path / "bridge_token")
    port = await bridge.start()
    try:
        async def _fake_extension() -> None:
            async with websockets.connect(
                f"ws://127.0.0.1:{port}/browser",
                origin=Origin(f"chrome-extension://{DEFAULT_EXTENSION_ID}"),
            ) as ws:
                await ws.send(json.dumps({"type": "auth_hello", "token": bridge.pairing_token, "agent": "test"}))
                ack = json.loads(await ws.recv())
                assert ack["type"] == "auth_ack" and ack["ok"] is True
                async for raw in ws:
                    req = json.loads(raw)
                    method = req["method"]
                    tab = {"url": "https://youtube.com/watch?v=1", "title": "YouTube", "incognito": False}
                    if method == "get_active_tab":
                        await ws.send(json.dumps({"id": req["id"], "ok": True, "result": tab}))
                    elif method == "youtube_action":
                        await ws.send(json.dumps({"id": req["id"], "ok": True, "result": {"ok": True, "detail": "Scrolled to comments", "tab": tab}}))
                    elif method == "click_text":
                        await ws.send(json.dumps({"id": req["id"], "ok": True, "result": {"clicked": True, "label": "Chess Endgame Masterclass", "tab": tab}}))

        ext_task = asyncio.create_task(_fake_extension())
        for _ in range(30):
            if bridge.is_connected:
                break
            await asyncio.sleep(0.02)
        assert bridge.is_connected

        cfg = OpenDiveConfig()
        yt_probe = ContextProbe(utterance="scroll to comments", active_app="Chrome", active_url="https://youtube.com/watch?v=1")
        res1 = await bridge.try_fast_browser_goal("scroll down and check the comments", yt_probe, safety=cfg.safety)
        assert res1 == (True, "Scrolled to comments")

        res2 = await bridge.try_fast_browser_goal("open that chess video right there", yt_probe, safety=cfg.safety)
        assert res2 is not None and res2[0] is True and "Chess Endgame" in res2[1]

        # Blindfold MUST still block banking/incognito pages on the browser bridge!
        bank_probe = ContextProbe(utterance="click pay", active_app="Chrome", active_url="https://chase.com/account")
        blocked = await bridge.try_fast_browser_goal("click transfer", bank_probe, safety=cfg.safety)
        assert blocked is not None and blocked[0] is False and "blindfold" in blocked[1]

        ext_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ext_task
    finally:
        await bridge.stop()


def test_new_protocol_events_panel_win_contract_and_bench_harness() -> None:
    e1 = WsEnvelope(seq=1, timestamp_ms=100, event=VoiceTriggerEvent(action="ptt_release"))
    e2 = WsEnvelope(seq=2, timestamp_ms=101, event=StatusUpdateEvent(phase="seeing", detail="Looking at YouTube…", step_index=1, total_steps=3))
    assert WsEnvelope.model_validate_json(e1.model_dump_json()) == e1
    assert WsEnvelope.model_validate_json(e2.model_dump_json()) == e2

    panel_win_src = (REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri" / "src" / "panel_win.rs").read_text(encoding="utf-8")
    assert "WS_EX_NOACTIVATE" in panel_win_src
    assert "WDA_EXCLUDEFROMCAPTURE" in panel_win_src
    assert "SW_SHOWNOACTIVATE" in panel_win_src
    assert len(panel_win_src.splitlines()) <= 450

    ext_manifest = json.loads((REPO_ROOT / "apps" / "browser-extension" / "manifest.json").read_text(encoding="utf-8"))
    assert ext_manifest["manifest_version"] == 3

    report = run_benchmark(OpenDiveConfig(), iterations=3)
    formatted = format_benchmark_report(report)
    assert "OpenDive Snappy v2 Benchmark" in formatted
    assert report["tier0_ms"]["p50"] < 20.0
    assert CodexAppServerClient("codex").is_ready is False
    assert TOOL_NAME == "opendive_actions"
