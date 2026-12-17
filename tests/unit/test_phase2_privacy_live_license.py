"""Phase 2 unit tests: mic_only_on_trigger privacy, safe GeminiLiveClient bridge, and SPDX+SHA-256 ratchet."""

from __future__ import annotations

import hashlib
import json
import queue
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from opendive_audio.speech_branch import SpeechBranch, UtteranceResult
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.control_plane import ControlPlane
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.model_catalog import (
    MODEL_CATALOG,
    ModelArtifact,
    download_artifact,
    register_model_artifact,
    validate_model_license_and_checksum,
)
from opendive_mcp.gemini_live_client import GeminiLiveClient, LiveServerEvent, SafeLiveToolBridge
from opendive_protocol.config import AudioConfig, OpenDiveConfig
from opendive_protocol.events import (
    ActionResultEvent,
    DaemonState,
    StatusUpdateEvent,
    TriggerSource,
)

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_licenses  # noqa: E402
import download_models  # noqa: E402


class _FakeDuplexStream:
    """In-memory stand-in for DuplexAudioStream tracking physical open/close calls."""

    def __init__(self, *, fail_on_start: bool = False) -> None:
        self.start_calls = self.stop_calls = self.playback_calls = 0
        self.is_running = False
        self.selected_devices: tuple[str, str] | None = None
        self.fail_on_start = fail_on_start

    def start(self) -> tuple[str, str]:
        if self.fail_on_start:
            raise RuntimeError("hardware mic unavailable")
        self.start_calls += 1
        self.is_running = True
        self.selected_devices = ("fake-in", "fake-out")
        return self.selected_devices

    def stop(self) -> None:
        self.stop_calls += 1
        self.is_running = False

    def enqueue_playback(self, _pcm: np.ndarray) -> int:
        self.playback_calls += 1
        return 1

    def read_frame(self, timeout: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        if timeout:
            time.sleep(min(timeout, 0.005))
        raise queue.Empty


class _StubSpeechBranch:
    def __init__(self, emit_text: str | None = None) -> None:
        self._speech_active = False
        self.reset_calls = 0
        self._emit_text = emit_text

    def reset(self) -> None:
        self._speech_active = False
        self.reset_calls += 1

    def process_frame(self, _frame: np.ndarray, state: DaemonState) -> list[UtteranceResult]:
        if state == DaemonState.ARMED and self._emit_text:
            txt, self._emit_text = self._emit_text, None
            return [UtteranceResult(txt, TriggerSource.VOICE, 18.0, 0.95, 22.0)]
        return []


class _SeqVad:
    def __init__(self, probs: list[float]) -> None:
        self._probs, self._idx = list(probs), 0

    def reset(self) -> None:
        pass

    def process_chunk(self, _chunk: np.ndarray) -> float:
        if self._idx < len(self._probs):
            val = self._probs[self._idx]
            self._idx += 1
            return val
        return 0.0


class _StubTranscriber:
    def __init__(self, text: str = "mute") -> None:
        self._text = text

    def set_keyterms(self, _terms: Any) -> None: ...
    def add_audio(self, _chunk: np.ndarray, sample_rate: int | None = None) -> None: ...
    def get_partial_text(self) -> str: return self._text
    def finalize_stream(self) -> tuple[str, float]: return (self._text, 11.5)
    def stop(self) -> None: ...


class _FakeLiveWs:
    """Fake WebSocket yielding scripted JSON frames and capturing outbound payloads."""

    def __init__(self, inbound_frames: list[dict[str, Any]]) -> None:
        self._inbound = [json.dumps(frame) for frame in inbound_frames]
        self.sent: list[dict[str, Any]] = []

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    async def close(self) -> None: ...

    def __aiter__(self) -> _FakeLiveWs:
        self._iter = iter(self._inbound)
        return self

    async def __anext__(self) -> str:
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


def _wait_idle(daemon: HeadlessDaemon, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while daemon.fsm.state != DaemonState.IDLE and time.monotonic() < deadline:
        time.sleep(0.01)


# --- 1. Explicit mic_only_on_trigger Hardware Privacy Mode ---


def test_mic_only_on_trigger_stays_closed_at_start_and_closes_on_cancel_and_toggle() -> None:
    cfg = OpenDiveConfig()
    assert cfg.audio.mic_privacy_mode == "mic_only_on_trigger"

    events: list[Any] = []
    daemon = HeadlessDaemon(config=cfg, dry_run=True, on_event=events.append)
    stream, branch = _FakeDuplexStream(), _StubSpeechBranch()
    runner = AudioPipelineRunner(
        daemon, stream=stream, speech_branch=branch, enable_earcons=False  # type: ignore[arg-type]
    )
    try:
        assert runner.mic_privacy_mode == "mic_only_on_trigger"
        runner.start()
        assert stream.start_calls == 0 and runner.mic_hardware_open is False

        # Arm opens hardware mic on demand, measures cold-open latency, emits listening ready cue, resets branch.
        runner.handle_voice_trigger("arm")
        assert stream.start_calls == 1 and runner.mic_hardware_open is True
        assert runner.last_mic_cold_open_ms is not None and runner.last_mic_cold_open_ms >= 0.0
        assert branch.reset_calls == 1 and daemon.fsm.state == DaemonState.ARMED
        assert any(isinstance(e, StatusUpdateEvent) and e.phase == "listening" and e.detail == "Mic active" for e in events)

        # Cancel immediately closes hardware mic stream and returns to IDLE.
        runner.handle_voice_trigger("cancel")
        assert stream.stop_calls == 1 and runner.mic_hardware_open is False and daemon.fsm.state == DaemonState.IDLE

        # Toggle opens and second toggle (while silent) closes hardware mic again.
        runner.handle_voice_trigger("toggle")
        assert stream.start_calls == 2 and runner.mic_hardware_open is True
        runner.handle_voice_trigger("toggle")
        assert stream.stop_calls == 2 and runner.mic_hardware_open is False and daemon.fsm.state == DaemonState.IDLE
    finally:
        runner.stop()


def test_mic_only_on_trigger_closes_on_utterance_finalization_and_silence_timeout() -> None:
    cfg = OpenDiveConfig(audio=AudioConfig(mic_privacy_mode="mic_only_on_trigger", armed_silence_timeout_s=0.02))
    daemon = HeadlessDaemon(config=cfg, dry_run=True)
    stream, branch = _FakeDuplexStream(), _StubSpeechBranch(emit_text="mute")
    runner = AudioPipelineRunner(
        daemon, stream=stream, speech_branch=branch, enable_earcons=False  # type: ignore[arg-type]
    )
    zeros = np.zeros(160, dtype=np.int16)
    try:
        runner.start()
        runner.handle_voice_trigger("arm")
        assert runner.mic_hardware_open is True and stream.start_calls == 1

        # Utterance completion closes hardware mic immediately.
        runner.process_frame_pair(zeros, zeros)
        assert runner.mic_hardware_open is False and stream.stop_calls == 1
        _wait_idle(daemon)
        assert daemon.fsm.state == DaemonState.IDLE

        # Re-arm and trigger armed silence timeout -> hardware mic closes immediately.
        runner.handle_voice_trigger("arm")
        assert runner.mic_hardware_open is True and stream.start_calls == 2
        runner._last_speech_monotonic = 0.0
        runner.process_frame_pair(zeros, zeros)
        assert daemon.fsm.state == DaemonState.IDLE
        assert runner.mic_hardware_open is False and stream.stop_calls == 2
    finally:
        runner.stop()


def test_mic_only_on_trigger_async_finalization_closes_mic_and_standby_gated_stays_open() -> None:
    cfg_priv = OpenDiveConfig(audio=AudioConfig(mic_privacy_mode="mic_only_on_trigger"))
    daemon1 = HeadlessDaemon(config=cfg_priv, dry_run=True)
    stream1 = _FakeDuplexStream()
    speech1 = SpeechBranch(
        cfg_priv.audio, vad=_SeqVad([0.9, 0.9, 0.0, 0.0]), transcriber=_StubTranscriber("pause"),  # type: ignore[arg-type]
        silence_chunks_for_turn_check=2, enable_noise_escape=False,
    )
    runner1 = AudioPipelineRunner(
        daemon1, stream=stream1, speech_branch=speech1, enable_earcons=False, async_finalize=True  # type: ignore[arg-type]
    )
    try:
        runner1.start()
        assert runner1.mic_hardware_open is False
        runner1.handle_voice_trigger("arm")
        assert runner1.mic_hardware_open is True
        frame, zeros = np.full(160, 1200, dtype=np.int16), np.zeros(160, dtype=np.int16)
        for _ in range(13):
            runner1.process_frame_pair(frame, zeros)
        assert runner1.finalizer_worker is not None and runner1.finalizer_worker.drain(timeout_s=2.0) is True
        assert runner1.mic_hardware_open is False and stream1.stop_calls >= 1
    finally:
        runner1.stop()

    # standby_gated opt-in preserves always-on standby stream across cancel & utterance completion.
    cfg_standby = OpenDiveConfig(audio=AudioConfig(mic_privacy_mode="standby_gated"))
    daemon2 = HeadlessDaemon(config=cfg_standby, dry_run=True)
    stream2 = _FakeDuplexStream()
    runner2 = AudioPipelineRunner(
        daemon2, stream=stream2, speech_branch=_StubSpeechBranch(emit_text="mute"), enable_earcons=False  # type: ignore[arg-type]
    )
    try:
        runner2.start()
        assert runner2.mic_privacy_mode == "standby_gated"
        assert stream2.start_calls == 1 and runner2.mic_hardware_open is True
        runner2.handle_voice_trigger("arm")
        runner2.handle_voice_trigger("cancel")
        assert stream2.stop_calls == 0 and runner2.mic_hardware_open is True
    finally:
        runner2.stop()
    assert stream2.stop_calls == 1 and runner2.mic_hardware_open is False


def test_mic_open_failure_and_stream_none_compatibility() -> None:
    events: list[Any] = []
    daemon = HeadlessDaemon(config=OpenDiveConfig(), dry_run=True, on_event=events.append)
    runner = AudioPipelineRunner(daemon, stream=_FakeDuplexStream(fail_on_start=True), enable_earcons=False)  # type: ignore[arg-type]
    try:
        runner.start()
        runner.handle_voice_trigger("arm")
        assert runner.mic_hardware_open is False and daemon.fsm.state == DaemonState.IDLE
        assert any(isinstance(e, ActionResultEvent) and e.action_id == "mic-open-err" for e in events)
    finally:
        runner.stop()

    runner_none = AudioPipelineRunner(daemon, stream=None, enable_earcons=False)
    try:
        runner_none.start()
        runner_none.handle_voice_trigger("arm")
        assert daemon.fsm.state == DaemonState.ARMED and runner_none.mic_hardware_open is False
        runner_none.handle_voice_trigger("cancel")
        assert daemon.fsm.state == DaemonState.IDLE
    finally:
        runner_none.stop()


# --- 2. Safe GeminiLiveClient Epoch Supremacy & Non-Wedging FunctionResponse Bridge ---


@pytest.mark.asyncio
async def test_gemini_live_parses_cancellation_and_enforces_local_epoch_supremacy() -> None:
    client = GeminiLiveClient("test-api-key")
    client._ws = _FakeLiveWs(
        [
            {"setupComplete": {}},
            {"toolCall": {"functionCalls": [{"id": "fc-1", "name": "click", "args": {"target": "Play"}}]}},
            {"serverContent": {"interrupted": True}},
            {"toolCallCancellation": {"ids": ["fc-1", "fc-2"]}},
        ]
    )
    seen: list[LiveServerEvent] = [evt async for evt in client.events()]
    assert [e.kind for e in seen] == ["setup_complete", "tool_call", "interrupted", "tool_call_cancellation"]
    assert [e.epoch for e in seen] == [0, 0, 1, 2]
    assert seen[3].cancelled_ids == ("fc-1", "fc-2")
    assert {"fc-1", "fc-2"}.issubset(client.cancelled_tool_ids) and "fc-1" in client.pending_tool_ids
    assert client.bump_epoch("held_by_user") == 3 and client.current_epoch == 3


@pytest.mark.asyncio
async def test_safe_live_tool_bridge_with_actuator_gate_and_non_wedging_responses() -> None:
    cp = ControlPlane()
    ep = cp.begin_task("live-task")
    client = GeminiLiveClient("test-api-key", initial_epoch=ep.epoch)
    ws = _FakeLiveWs([])
    client._ws = ws
    executed: list[tuple[str, dict[str, Any]]] = []

    async def _handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
        executed.append((name, args))
        if name == "crash_tool":
            raise RuntimeError("boom")
        return {"clicked": True}

    bridge = SafeLiveToolBridge(client, _handler, gate_check=cp.gate.authorize, task_id="live-task")

    # 1. Allowed fresh call executes and emits 1:1 FunctionResponse.
    r_ok = await bridge.handle_tool_call({"id": "fc-ok", "name": "click", "args": {"target": "Save"}}, call_epoch=ep.epoch)
    assert (r_ok.executed, r_ok.ok, r_ok.reason_code) == (True, True, "ok")

    # 2. Cancelled fc.id NEVER executes side effect, STILL emits FunctionResponse(ok=False, reason_code="cancelled").
    client.cancelled_tool_ids.add("fc-cancel")
    r_can = await bridge.handle_tool_call({"id": "fc-cancel", "name": "click", "args": {"target": "Send"}}, call_epoch=ep.epoch)
    assert (r_can.executed, r_can.ok, r_can.reason_code) == (False, False, "cancelled")

    # 3. Crashing handler NEVER leaks and emits FunctionResponse(ok=False, reason_code="tool_error").
    r_err = await bridge.handle_tool_call({"id": "fc-err", "name": "crash_tool", "args": {"target": "X"}}, call_epoch=ep.epoch)
    assert (r_err.executed, r_err.ok, r_err.reason_code) == (True, False, "tool_error")

    # 4. Latched HOLD in ActuatorGate denies with held_by_user, NEVER executes, emits FunctionResponse!
    hold_snap = cp.latch_hold("mouse_override", task_id="live-task")
    client._epoch = hold_snap.epoch
    r_hold = await bridge.handle_tool_call({"id": "fc-hold", "name": "click", "args": {"target": "Pay"}}, call_epoch=hold_snap.epoch)
    assert (r_hold.executed, r_hold.ok, r_hold.reason_code) == (False, False, "held_by_user")

    # 5. Stale epoch after barge-in NEVER executes, emits epoch_stale FunctionResponse!
    stale_epoch = client.current_epoch
    bridge.cancel_external("barge_in")
    r_stale = await bridge.handle_tool_call({"id": "fc-stale", "name": "click", "args": {"target": "Next"}}, call_epoch=stale_epoch)
    assert (r_stale.executed, r_stale.ok, r_stale.reason_code) == (False, False, "epoch_stale")

    # 6. Mid-flight epoch bump during async gate_check blocks execution and emits epoch_stale.
    async def _midflight_gate(_tid: str, _ep: int, _op: str, _tgt: str) -> tuple[bool, str]:
        client.bump_epoch("interrupted")
        return True, "allowed"

    bridge_mid = SafeLiveToolBridge(client, _handler, gate_check=_midflight_gate, task_id="live-task")
    r_mid = await bridge_mid.handle_tool_call({"id": "fc-mid", "name": "click", "args": {"target": "Go"}}, call_epoch=client.current_epoch)
    assert (r_mid.executed, r_mid.ok, r_mid.reason_code) == (False, False, "epoch_stale")

    # 7. Blindfold & approval_required denials emit exact reason_code without executing.
    for reason in ("blindfold_blocked", "approval_required"):
        b_deny = SafeLiveToolBridge(client, _handler, gate_check=lambda _t, _e, _o, _g, rc=reason: (False, rc), task_id="live-task")
        res = await b_deny.handle_tool_call({"id": f"fc-{reason}", "name": "type", "args": {"target": "pw"}})
        assert (res.executed, res.ok, res.reason_code) == (False, False, reason)

    # Strict 1:1 FunctionResponse emission for all 8 fc.ids and zero leftover pending_tool_ids!
    assert len(executed) == 2
    sent_ids = [msg["toolResponse"]["functionResponses"][0]["id"] for msg in ws.sent]
    assert sent_ids == [
        "fc-ok", "fc-cancel", "fc-err", "fc-hold", "fc-stale", "fc-mid", "fc-blindfold_blocked", "fc-approval_required"
    ]
    assert client.pending_tool_ids == set()


# --- 3. Strict SPDX + SHA-256 License Drift Ratchet ---


@pytest.mark.parametrize(
    ("model_id", "spdx", "sha", "match"),
    [
        ("whisper-cc", "CC-BY-4.0", "a" * 64, "disallowed license"),
        ("model-nc", "CC-BY-NC-4.0", "a" * 64, "disallowed license"),
        ("model-gpl", "GPL-3.0", "a" * 64, "disallowed license"),
        ("model-agpl", "AGPL-3.0", "a" * 64, "disallowed license"),
        ("model-lgpl", "LGPL-2.1", "a" * 64, "disallowed license"),
        ("model-cpml", "CPML", "a" * 64, "disallowed license"),
        ("parakeet-tdt-0.6b-v3", "Apache-2.0", "a" * 64, "blocked weight family"),
        ("kyutai-stt-1b", "MIT", "a" * 64, "blocked weight family"),
        ("funasr-paraformer", "MIT", "a" * 64, "blocked weight family"),
        ("moonshine-tiny-fr", "MIT", "a" * 64, "non-EN Moonshine"),
        ("valid-whisper", "MIT", "not-a-valid-sha256", "invalid sha256"),
        ("valid-whisper", "MIT", "", "invalid sha256"),
    ],
)
def test_runtime_license_and_checksum_gate_rejects_drift(model_id: str, spdx: str, sha: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_model_license_and_checksum(model_id, spdx, sha)
    with pytest.raises(ValueError, match=match):
        download_models.validate_model_license_and_checksum(model_id, spdx, sha)


def test_runtime_gate_blocks_download_and_registration_before_network(tmp_path: Path) -> None:
    validate_model_license_and_checksum("ggml-large-v3-turbo-q5_0", "MIT", "0" * 64)
    validate_model_license_and_checksum("qwen3-asr-0.6b-int8", "Apache-2.0")

    payload = b"poisoned-weights"
    sha = hashlib.sha256(payload).hexdigest()
    poisoned_cc = ModelArtifact(
        "parakeet_tdt_0_6b_v3", "stt", "https://models.example.test/p.onnx",
        "stt/parakeet-tdt.onnx", len(payload), sha, "CC-BY-4.0",
    )

    def _forbidden_http(_req: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP must never be called for blocked license/family!")

    with httpx.Client(transport=httpx.MockTransport(_forbidden_http)) as client, pytest.raises(ValueError):
        download_artifact(poisoned_cc, tmp_path, client=client)

    registry: list[ModelArtifact] = []
    with pytest.raises(ValueError):
        register_model_artifact(poisoned_cc, registry)
    assert registry == []

    good = ModelArtifact(
        "whisper_turbo_q5", "stt", "https://models.example.test/w.bin",
        "stt/ggml-large-v3-turbo-q5_0.bin", len(payload), sha, "MIT",
    )
    assert register_model_artifact(good, registry) == good and len(registry) == 1


def test_check_licenses_audits_both_catalogs_and_catches_poisoned_entries() -> None:
    assert check_licenses.check_model_catalog() == []
    assert check_licenses.audit_model_catalog_entries(MODEL_CATALOG) == []
    assert check_licenses.audit_model_catalog_entries(download_models.MODEL_CATALOG) == []

    poisoned = [
        {"id": "parakeet-tdt-0.6b-v3", "license": "CC-BY-4.0", "sha256": "a" * 64, "relpath": "stt/parakeet-tdt.onnx", "url": ""},
        {"id": "kyutai-stt-1b", "license": "MIT", "sha256": "b" * 64, "relpath": "stt/kyutai.onnx", "url": ""},
        {"id": "funasr-sensevoice", "license": "Apache-2.0", "sha256": "c" * 64, "relpath": "stt/funasr.onnx", "url": ""},
        {"id": "moonshine_fr", "license": "MIT", "sha256": "d" * 64, "relpath": "moonshine/small-streaming-fr/encoder.ort", "url": ""},
        {"id": "unpinned-whisper", "license": "MIT", "sha256": "short", "relpath": "stt/w.bin", "url": ""},
    ]
    joined = "\n".join(check_licenses.audit_model_catalog_entries(poisoned, source_label="synthetic"))
    for token in ("CC-BY-4.0", "parakeet-tdt", "kyutai", "funasr", "non-EN Moonshine", "SHA-256"):
        assert token in joined
