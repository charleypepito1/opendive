"""Sprint 3A unit tests: Hands-Free EXECUTING-Only Interrupt Gate, Call Detection & BT A2DP Pinning."""

from __future__ import annotations

import queue
import time
from pathlib import Path

import numpy as np
import pytest

from opendive_audio import (
    AudioDeviceInfo,
    ErleEnergyGuard,
    ExecInterruptGate,
    ExternalCallDetector,
    LocalKwsHook,
    SplitAudioFrame,
    select_non_hfp_input_device,
)
from opendive_audio.call_detector import (
    DEBOUNCE_MS,
    K_AUDIO_PROCESS_PROPERTY_IS_RUNNING,
    K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT,
    WASAPI_AUDIO_SESSION_STATE_ACTIVE,
    AudioProcessActivity,
    WasapiCaptureSession,
)
from opendive_audio.exec_interrupt import DEFAULT_KWS_PHRASES, validate_kws_model_license
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.headless import HeadlessDaemon
from opendive_protocol.config import AudioConfig, OpenDiveConfig
from opendive_protocol.events import DaemonState, RiskTier, TriggerSource
from opendive_router.discourse_triggers import DiscourseIntent


class _FakeClock:
    def __init__(self, start_s: float = 100.0) -> None:
        self.now = start_s

    def __call__(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += ms / 1000.0


class _FakeDuplexStream:
    def __init__(self) -> None:
        self.start_calls = self.stop_calls = 0
        self.is_running = False

    def start(self) -> tuple[str, str]:
        self.start_calls += 1
        self.is_running = True
        return ("MacBook Pro Microphone", "AirPods Pro")

    def stop(self) -> None:
        self.stop_calls += 1
        self.is_running = False

    def enqueue_playback(self, _pcm: np.ndarray) -> int:
        return 1

    def read_frame(self, timeout: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        if timeout:
            time.sleep(min(timeout, 0.002))
        raise queue.Empty


class _StubAppleTranscriber:
    def __init__(self, partial: str = "") -> None:
        self.partial = partial
        self.audio_calls = self.stop_calls = 0

    def add_audio(self, _chunk: np.ndarray, sample_rate: int | None = None) -> None:
        self.audio_calls += 1

    def get_partial_text(self) -> str:
        return self.partial

    def stop(self) -> None:
        self.stop_calls += 1


class _ConstVad:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def reset(self) -> None:
        pass

    def process_chunk(self, _chunk: np.ndarray) -> float:
        return self.prob


def _pcm_tone(amp: int, length: int = 160) -> np.ndarray:
    t = np.arange(length, dtype=np.float32)
    return (np.sin(2.0 * np.pi * t / 16.0) * float(amp)).astype(np.int16)


def _enter_executing(daemon: HeadlessDaemon) -> None:
    daemon.fsm.arm(TriggerSource.HOTKEY, reason="test_arm")
    daemon.fsm.begin_routing("test_route")
    daemon.fsm.begin_executing("test_exec", risk=RiskTier.GREEN)
    assert daemon.fsm.state == DaemonState.EXECUTING


# --- 1. Mic Lifetime Strictly Scoped to EXECUTING ---


def test_should_mic_be_open_strictly_scoped_to_executing() -> None:
    call_active = False
    det = ExternalCallDetector(platform="darwin", probe_fn=lambda: call_active, debounce_ms=0)
    gate = ExecInterruptGate(call_detector=det, platform="darwin")

    for state in (DaemonState.IDLE, DaemonState.HELD, DaemonState.ARMED, DaemonState.ROUTING, DaemonState.AWAITING_CONFIRM, DaemonState.DICTATING):
        want, reason = gate.should_mic_be_open(state, enabled=True)
        assert want is False
        assert reason == f"state_{state.value.lower()}"

    want_exec, reason_exec = gate.should_mic_be_open(DaemonState.EXECUTING, enabled=True)
    assert (want_exec, reason_exec) == (True, "executing_interrupt_gate")

    want_off, reason_off = gate.should_mic_be_open(DaemonState.EXECUTING, enabled=False)
    assert (want_off, reason_off) == (False, "exec_interrupt_disabled")

    call_active = True
    want_call, reason_call = gate.should_mic_be_open(DaemonState.EXECUTING, enabled=True)
    assert (want_call, reason_call) == (False, "external_call_active")


# --- 2. macOS 26 2-Step 50 ms Debounce & Windows WASAPI Active-Call Detection ---


def test_macos26_two_step_debounce_and_own_pid_exclusion() -> None:
    clock = _FakeClock()
    processes: list[AudioProcessActivity] = [
        AudioProcessActivity(pid=1000, is_running=True, is_running_input=True, name="opendive"),
        AudioProcessActivity(pid=2000, is_running=True, is_running_input=False, name="Spotify"),
    ]
    det = ExternalCallDetector(platform="darwin", own_pid=1000, debounce_ms=DEBOUNCE_MS, probe_fn=lambda: list(processes), clock=clock)
    assert det.observed_selector == K_AUDIO_PROCESS_PROPERTY_IS_RUNNING
    assert det.read_selector == K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT

    # Initial probe: own PID capturing + external output-only Spotify -> NOT an external call.
    assert det.is_external_call_active() is False
    assert det.probe_count == 1

    # Simulate macOS 26 burst of kAudioProcessPropertyIsRunning notifications within 25 ms.
    processes.append(AudioProcessActivity(pid=3000, is_running=True, is_running_input=True, name="Zoom"))
    for _ in range(5):
        det.notify_is_running_changed()
        clock.advance_ms(5.0)
        assert det.is_external_call_active() is False  # Coalesced; debounce window not elapsed!
    assert det.probe_count == 1
    assert det.running_events_seen == 5

    # Advance past 50 ms debounce -> single IsRunningInput re-read detects Zoom!
    clock.advance_ms(50.0)
    assert det.is_external_call_active() is True
    assert det.probe_count == 2


def test_windows_wasapi_ecapture_active_session_detection() -> None:
    clock = _FakeClock()
    sessions: list[WasapiCaptureSession] = [
        WasapiCaptureSession(pid=4242, state=WASAPI_AUDIO_SESSION_STATE_ACTIVE, display_name="opendive.exe"),
        WasapiCaptureSession(pid=7777, state=0, display_name="teams-inactive.exe"),
    ]
    det = ExternalCallDetector(platform="win32", own_pid=4242, debounce_ms=50, session_probe_fn=lambda: list(sessions), clock=clock)
    assert det.is_external_call_active() is False

    sessions.append(WasapiCaptureSession(pid=8888, state=WASAPI_AUDIO_SESSION_STATE_ACTIVE, display_name="Discord.exe"))
    clock.advance_ms(60.0)
    assert det.is_external_call_active() is True


# --- 3. Bluetooth A2DP -> Built-in / Wired Mic Pinning ---


@pytest.mark.parametrize("bt_output_name", ["AirPods Pro", "Sony WH-1000XM5", "Bose QC45", "Jabra Evolve2", "Beats Studio Buds"])
def test_bluetooth_a2dp_pins_builtin_or_wired_mic_never_hfp(bt_output_name: str) -> None:
    devices = [
        AudioDeviceInfo(0, f"{bt_output_name} Hands-Free", 1, 0, 16000.0, transport="blue"),
        AudioDeviceInfo(1, bt_output_name, 1, 2, 48000.0, transport="blue"),
        AudioDeviceInfo(2, "MacBook Pro Microphone", 1, 0, 48000.0, transport="bltn"),
        AudioDeviceInfo(3, "Blue Yeti USB Mic", 1, 0, 48000.0, transport="usb"),
    ]
    picked = select_non_hfp_input_device(devices, active_output=bt_output_name, preferred_input=bt_output_name)
    assert picked is not None
    assert picked.name == "MacBook Pro Microphone"

    # When built-in mic absent, falls back to wired USB mic instead of Bluetooth HFP.
    no_builtin = [d for d in devices if d.index != 2]
    picked_usb = select_non_hfp_input_device(no_builtin, active_output=bt_output_name)
    assert picked_usb is not None
    assert picked_usb.name == "Blue Yeti USB Mic"

    # When ONLY Bluetooth inputs exist under BT A2DP output, refuse to downgrade A2DP -> HFP!
    bt_only = devices[:2]
    assert select_non_hfp_input_device(bt_only, active_output=bt_output_name) is None


# --- 4. ERLE Playback-Energy Guard ---


def test_erle_energy_guard_blocks_youtube_bleed_and_allows_human_interrupt() -> None:
    guard = ErleEnergyGuard(base_vad_threshold=0.55, max_threshold=0.96, weak_erle_db=8.0)

    # Silent speaker playback -> unchanged base threshold.
    assert guard.compute_threshold(far_rms=0.0, residual_rms=0.08, erle_db=None) == pytest.approx(0.55)

    # Loud YouTube playback with weak ERLE & small residual bleed -> threshold spikes near 0.96.
    bleed_thresh = guard.compute_threshold(far_rms=0.30, residual_rms=0.05, erle_db=3.5)
    assert 0.90 <= bleed_thresh <= 0.96
    assert bleed_thresh > 0.85  # False YouTube VAD prob 0.85 blocked!

    # Clear human interrupt voice dominates residual with healthy AEC3 ERLE -> threshold stays low.
    human_thresh = guard.compute_threshold(far_rms=0.20, residual_rms=0.30, erle_db=14.0)
    assert 0.55 <= human_thresh <= 0.62
    assert human_thresh <= 0.80  # Clear human VAD prob 0.80 passes!

    # int16-scale RMS inputs auto-normalize identically.
    bleed_i16 = guard.compute_threshold(far_rms=10000.0, residual_rms=1200.0, erle_db=3.0)
    assert 0.90 <= bleed_i16 <= 0.96


# --- 5. macOS Warm Apple Speech Streaming Partial Interrupts ---


@pytest.mark.parametrize(
    ("partial", "expected_intent", "expected_cleaned"),
    [
        ("thank you", DiscourseIntent.SOFT_STOP_DONE, ""),
        ("wait, click the second one", DiscourseIntent.INTERRUPT_AND_REDIRECT, "click the second one"),
        ("arrête", DiscourseIntent.HARD_ABORT, ""),
        ("hold on", DiscourseIntent.INTERRUPT_AND_LISTEN, ""),
    ],
)
def test_macos_apple_speech_executing_interrupts(partial: str, expected_intent: DiscourseIntent, expected_cleaned: str) -> None:
    det = ExternalCallDetector(platform="darwin", probe_fn=lambda: False, debounce_ms=0)
    transcriber = _StubAppleTranscriber(partial=partial)
    gate = ExecInterruptGate(call_detector=det, apple_transcriber=transcriber, platform="darwin")

    near, far = _pcm_tone(9000), np.zeros(160, dtype=np.int16)
    split = SplitAudioFrame(branch_a=near, branch_b=near, erle_db=15.0)

    # Strictly no-op outside EXECUTING.
    assert gate.process_executing_frame(near, far, state=DaemonState.IDLE, split_frame=split, vad_prob=0.95) is None
    assert gate.process_executing_frame(near, far, state=DaemonState.HELD, split_frame=split, vad_prob=0.95) is None
    assert transcriber.audio_calls == 0

    # Fires in EXECUTING.
    sig = gate.process_executing_frame(near, far, state=DaemonState.EXECUTING, split_frame=split, vad_prob=0.88)
    assert sig is not None
    assert sig.intent == expected_intent
    assert sig.cleaned_text == expected_cleaned
    assert sig.backend == "apple_speech"
    assert transcriber.audio_calls == 1


def test_macos_youtube_bleed_blocked_by_erle_guard_before_apple_speech() -> None:
    det = ExternalCallDetector(platform="darwin", probe_fn=lambda: False, debounce_ms=0)
    transcriber = _StubAppleTranscriber(partial="stop")
    gate = ExecInterruptGate(call_detector=det, apple_transcriber=transcriber, platform="darwin")

    far_loud, residual_small = _pcm_tone(12000), _pcm_tone(1200)
    split = SplitAudioFrame(branch_a=residual_small, branch_b=residual_small, erle_db=3.0)
    sig = gate.process_executing_frame(residual_small, far_loud, state=DaemonState.EXECUTING, split_frame=split, vad_prob=0.82)
    assert sig is None
    assert transcriber.audio_calls == 0


# --- 6. Win11 Silero VAD + Permissive Apache-2.0 LocalKwsHook ---


@pytest.mark.parametrize(
    ("phrase", "expected_intent", "expected_dispatch"),
    [
        ("hold on", DiscourseIntent.INTERRUPT_AND_LISTEN, "hold on"),
        ("merci", DiscourseIntent.SOFT_STOP_DONE, "merci"),
        ("stop now", DiscourseIntent.HARD_ABORT, "stop"),
        ("attends", DiscourseIntent.INTERRUPT_AND_LISTEN, "attends"),
        ("arrête", DiscourseIntent.HARD_ABORT, "arrête"),
    ],
)
def test_win11_silero_vad_and_local_kws_hook_interrupts(
    phrase: str, expected_intent: DiscourseIntent, expected_dispatch: str
) -> None:
    assert set(DEFAULT_KWS_PHRASES) >= {"stop now", "hold on", "thank you", "attends", "merci", "arrête"}
    det = ExternalCallDetector(platform="win32", session_probe_fn=lambda: False, debounce_ms=0)
    kws = LocalKwsHook(license_spdx="Apache-2.0", threshold=0.60, score_fn=lambda _f: (phrase, 0.92))
    gate = ExecInterruptGate(call_detector=det, kws_hook=kws, vad=_ConstVad(0.90), platform="win32")

    near, far = _pcm_tone(8000), np.zeros(160, dtype=np.int16)
    split = SplitAudioFrame(branch_a=near, branch_b=near, erle_db=14.0)
    # Feed 4 frames (640 samples >= 512) so FrameRechunker triggers Silero VAD chunk evaluation.
    sig = None
    for _ in range(4):
        sig = gate.process_executing_frame(near, far, state=DaemonState.EXECUTING, split_frame=split)
        if sig is not None:
            break
    assert sig is not None
    assert sig.intent == expected_intent
    assert sig.backend == "win_kws"
    assert sig.dispatch_utterance() == expected_dispatch


def test_local_kws_hook_rejects_hosted_and_non_permissive_licenses() -> None:
    for bad_path, bad_lic, bad_url in (
        ("https://openwakeword.com/models/stop.onnx", "Apache-2.0", ""),
        ("/models/wakewordlab_custom.onnx", "Apache-2.0", ""),
        ("/models/stop_cc-by-4.0.onnx", "Apache-2.0", ""),
        ("/models/stop.onnx", "CC-BY-4.0", ""),
        ("/models/stop.onnx", "GPL-3.0", ""),
        ("/models/stop.onnx", "AGPL-3.0", ""),
        ("/models/stop.onnx", "Apache-2.0", "https://example.com/noncommercial/stop.onnx"),
    ):
        with pytest.raises(ValueError):
            LocalKwsHook(model_path=bad_path, license_spdx=bad_lic, source_url=bad_url, score_fn=lambda _: None)

    # Permissive SPDX licenses pass cleanly.
    for ok_lic in ("Apache-2.0", "MIT", "BSD-3-Clause"):
        validate_kws_model_license("/local/self_trained/stop_now.onnx", license_spdx=ok_lic)


# --- 7. AudioPipelineRunner Integration: EXECUTING Open -> Interrupt -> Immediate Close ---


def test_audio_pipeline_runner_executing_mic_lifecycle_and_interrupt_dispatch() -> None:
    cfg = OpenDiveConfig(audio=AudioConfig(mic_privacy_mode="mic_only_on_trigger", exec_interrupt_enabled=True))
    assert cfg.audio.exec_interrupt_enabled is True
    daemon = HeadlessDaemon(config=cfg, dry_run=True)
    stream = _FakeDuplexStream()

    call_active = False
    det = ExternalCallDetector(platform="darwin", probe_fn=lambda: call_active, debounce_ms=0)
    transcriber = _StubAppleTranscriber(partial="thank you")
    gate = ExecInterruptGate(call_detector=det, apple_transcriber=transcriber, vad_fn=lambda _f: 0.91, platform="darwin")
    runner = AudioPipelineRunner(daemon, stream=stream, exec_interrupt_gate=gate, enable_earcons=False)  # type: ignore[arg-type]
    near, far = _pcm_tone(8000), np.zeros(160, dtype=np.int16)

    try:
        runner.start()
        # 1. IDLE: mic stays closed.
        assert runner.sync_executing_mic(DaemonState.IDLE) is False
        assert runner.mic_hardware_open is False and stream.start_calls == 0

        # 2. HELD: mic never opens.
        assert runner.sync_executing_mic(DaemonState.HELD) is False
        assert runner.mic_hardware_open is False and stream.start_calls == 0

        # 3. Enter EXECUTING -> mic opens strictly for interrupt gate.
        _enter_executing(daemon)
        assert runner.sync_executing_mic(DaemonState.EXECUTING) is True
        assert runner.mic_hardware_open is True and stream.start_calls == 1

        # 4. Transition to HELD -> mic drops immediately.
        assert runner.sync_executing_mic(DaemonState.HELD) is False
        assert runner.mic_hardware_open is False and stream.stop_calls == 1

        # 5. External call active during EXECUTING -> mic stays closed / drops immediately!
        call_active = True
        assert runner.sync_executing_mic(DaemonState.EXECUTING) is False
        assert runner.mic_hardware_open is False
        call_active = False

        # 6. Re-open for EXECUTING -> hands-free "thank you" fires SOFT_STOP_DONE -> IDLE -> mic closes immediately!
        assert runner.sync_executing_mic(DaemonState.EXECUTING) is True
        assert runner.mic_hardware_open is True and stream.start_calls == 2
        runner.process_frame_pair(near, far)
        assert daemon.fsm.state == DaemonState.IDLE
        assert runner.mic_hardware_open is False
        assert stream.stop_calls == 2
    finally:
        runner.stop()


def test_audio_pipeline_runner_win11_stop_now_and_hold_on_interrupts() -> None:
    cfg = OpenDiveConfig(audio=AudioConfig(mic_privacy_mode="mic_only_on_trigger", exec_interrupt_enabled=True))
    daemon = HeadlessDaemon(config=cfg, dry_run=True)
    stream = _FakeDuplexStream()
    phrase_box = ["hold on"]
    det = ExternalCallDetector(platform="win32", session_probe_fn=lambda: False, debounce_ms=0)
    kws = LocalKwsHook(license_spdx="Apache-2.0", threshold=0.60, score_fn=lambda _f: (phrase_box[0], 0.93))
    gate = ExecInterruptGate(call_detector=det, kws_hook=kws, vad_fn=lambda _f: 0.90, platform="win32")
    runner = AudioPipelineRunner(daemon, stream=stream, exec_interrupt_gate=gate, enable_earcons=False)  # type: ignore[arg-type]
    near, far = _pcm_tone(8000), np.zeros(160, dtype=np.int16)

    try:
        runner.start()
        _enter_executing(daemon)
        assert runner.sync_executing_mic(DaemonState.EXECUTING) is True

        # "hold on" -> INTERRUPT_AND_LISTEN -> transitions to ARMED and keeps mic open!
        runner.process_frame_pair(near, far)
        assert daemon.fsm.state == DaemonState.ARMED
        assert runner.mic_hardware_open is True

        # Re-enter EXECUTING -> "stop now" -> HARD_ABORT -> IDLE -> closes mic immediately!
        daemon.fsm.begin_routing("r2")
        daemon.fsm.begin_executing("e2", risk=RiskTier.GREEN)
        phrase_box[0] = "stop now"
        runner.process_frame_pair(near, far)
        assert daemon.fsm.state == DaemonState.IDLE
        assert runner.mic_hardware_open is False
    finally:
        runner.stop()


def test_no_voice_processing_io_usage_in_interrupt_modules() -> None:
    root = Path(__file__).resolve().parents[2] / "packages" / "audio_engine" / "src" / "opendive_audio"
    for fname in ("call_detector.py", "exec_interrupt.py"):
        src = (root / fname).read_text(encoding="utf-8")
        assert "VoiceProcessingIO" not in src
        assert "setVoiceProcessingEnabled" not in src
