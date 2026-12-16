"""Unit tests for full-duplex stream, split AEC3/NS+AGC2 bridge, earcons, and lazy Kokoro TTS."""

from __future__ import annotations

import math
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest

from opendive_audio.aec_bridge import SplitAecBridge, coerce_1d_int16
from opendive_audio.duplex_stream import (
    AudioCallback,
    AudioDeviceInfo,
    CoreAudioRateWatcher,
    DuplexAudioStream,
    select_pinned_devices,
)
from opendive_audio.feedback import (
    EarconKind,
    LazyKokoroTts,
    build_ort_session_options,
    earcon_cache_bytes,
    resample_24k_to_16k_int16,
    synthesize_earcon,
    text_to_tokens,
)
from opendive_protocol.config import AudioConfig


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class _FakeStream:
    def __init__(
        self,
        samplerate: int,
        channels: int,
        blocksize: int,
        device: tuple[int, int],
        callback: AudioCallback,
    ) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.blocksize = blocksize
        self.device = device
        self.callback = callback
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True

    def push_block(self, near_1d: np.ndarray, *, status: Any = None) -> np.ndarray:
        indata = near_1d.reshape(self.blocksize, 1).astype(np.int16)
        outdata = np.zeros((self.blocksize, 1), dtype=np.int16)
        self.callback(indata, outdata, self.blocksize, None, status)
        return outdata[:, 0].copy()


class _FakeKokoroSession:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, Any],
    ) -> list[Any]:
        assert output_names is None
        self.calls.append(input_feed)
        t = np.arange(2400, dtype=np.float32) / 24000.0  # 100 ms @ 24 kHz
        audio = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        return [audio]


def _sample_devices() -> list[AudioDeviceInfo]:
    return [
        AudioDeviceInfo(0, "AirPods Pro", 1, 2, 16000.0, transport="blue"),
        AudioDeviceInfo(1, "Bose QuietComfort Headset", 1, 2, 48000.0, transport="unknown"),
        AudioDeviceInfo(2, "BLE Audio Earbuds", 1, 2, 16000.0, transport="blea"),
        AudioDeviceInfo(3, "MacBook Pro Microphone", 1, 0, 48000.0, transport="bltn"),
        AudioDeviceInfo(4, "Shure MV7 USB", 1, 0, 48000.0, transport="usb"),
        AudioDeviceInfo(5, "MacBook Pro Speakers", 0, 2, 48000.0, transport="bltn"),
    ]


def test_select_pinned_devices_rejects_bluetooth_hfp_and_pins_builtin() -> None:
    devices = _sample_devices()
    in_dev, out_dev = select_pinned_devices(devices, reject_bluetooth_hfp=True)
    assert in_dev.name == "MacBook Pro Microphone"
    assert in_dev.transport == "bltn"
    assert out_dev.name == "MacBook Pro Speakers"

    # Rejects explicit Bluetooth preferred_input when reject_bluetooth_hfp=True
    in_dev2, out_dev2 = select_pinned_devices(
        devices,
        preferred_input="AirPods Pro",
        preferred_output="AirPods Pro",
        reject_bluetooth_hfp=True,
    )
    assert in_dev2.name == "MacBook Pro Microphone"
    assert out_dev2.name == "AirPods Pro"  # A2DP output remains allowed

    # Falls back to wired USB mic when built-in is absent
    usb_only = [d for d in devices if d.index != 3]
    in_usb, _ = select_pinned_devices(usb_only, reject_bluetooth_hfp=True)
    assert in_usb.name == "Shure MV7 USB"

    # Raises when only Bluetooth HFP inputs exist
    bt_only = [
        AudioDeviceInfo(0, "AirPods Hands-Free", 1, 2, 16000.0, transport="blue"),
        AudioDeviceInfo(1, "BT HFP Mic", 1, 0, 16000.0, transport="unknown"),
    ]
    with pytest.raises(RuntimeError, match="non-Bluetooth-HFP"):
        select_pinned_devices(bt_only, reject_bluetooth_hfp=True)


def test_duplex_stream_playback_framing_and_two_second_zero_watchdog() -> None:
    clock = _FakeClock(500.0)
    created_streams: list[_FakeStream] = []
    delivered: list[tuple[np.ndarray, np.ndarray]] = []

    def fake_factory(
        samplerate: int,
        channels: int,
        blocksize: int,
        device: tuple[int, int],
        callback: AudioCallback,
    ) -> _FakeStream:
        st = _FakeStream(samplerate, channels, blocksize, device, callback)
        created_streams.append(st)
        return st

    watcher = CoreAudioRateWatcher(event=threading.Event())
    stream = DuplexAudioStream(
        AudioConfig(),
        on_frame=lambda near, far: delivered.append((near, far)),
        stream_factory=fake_factory,
        device_query=_sample_devices,
        clock=clock,
        rate_watcher=watcher,
        auto_watchdog_thread=False,
    )
    in_dev, out_dev = stream.start()
    assert (in_dev.index, out_dev.index) == (3, 5)
    assert len(created_streams) == 1
    first = created_streams[0]
    assert first.started
    assert (first.samplerate, first.channels, first.blocksize) == (16000, 1, 160)

    # Enqueue 240 samples -> 2 frames (second zero-padded)
    tone = np.arange(1, 241, dtype=np.int16)
    assert stream.enqueue_playback(tone) == 2

    nonzero_near = np.full(160, 1200, dtype=np.int16)
    played0 = first.push_block(nonzero_near)
    assert np.array_equal(played0, tone[:160])
    assert len(delivered) == 1
    assert delivered[0][0].shape == (160,) and delivered[0][1].shape == (160,)
    assert np.array_equal(delivered[0][1], tone[:160])

    clock.advance(0.5)
    played1 = first.push_block(nonzero_near, status="input overflow")
    assert stream.xrun_count == 1
    assert np.array_equal(played1[:80], tone[160:240])
    assert np.all(played1[80:] == 0)

    # Idle playback emits zeros
    played2 = first.push_block(nonzero_near)
    assert np.all(played2 == 0)
    assert not stream.check_watchdog()

    # Feed zero-buffer frames for 2.0 s -> watchdog MUST close and reopen stream
    zeros = np.zeros(160, dtype=np.int16)
    clock.advance(1.9)
    first.push_block(zeros)
    assert not stream.check_watchdog()
    assert stream.reopen_count == 0

    clock.advance(0.15)
    first.push_block(zeros)
    assert stream.check_watchdog() is True
    assert stream.reopen_count == 1
    assert first.stopped and first.closed
    assert len(created_streams) == 2 and created_streams[1].started

    # CoreAudio rate-change event triggers immediate clean reopen
    watcher.changed_event.set()
    assert stream.check_watchdog() is True
    assert stream.reopen_count == 2
    assert created_streams[1].closed
    assert len(created_streams) == 3

    stream.stop()
    assert created_streams[2].stopped and created_streams[2].closed
    assert not stream.is_running


def test_coreaudio_rate_watcher_noop_on_non_darwin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    watcher = CoreAudioRateWatcher()
    assert watcher.start() is False
    assert watcher.is_running is False
    watcher.stop()


def test_split_aec_bridge_synthetic_erle_and_split_clock_detection() -> None:
    rng = np.random.default_rng(42)
    sr = 16000
    n_frames = 250  # 2.5 seconds
    n_samples = n_frames * 160
    t = np.arange(n_samples) / float(sr)

    far_f = (
        0.25 * rng.standard_normal(n_samples)
        + 0.20 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 880.0 * t)
    )
    far = np.clip(far_f * 32767.0, -32768, 32767).astype(np.int16)
    delay = int(0.075 * sr)
    echo = np.zeros_like(far)
    echo[delay:] = (0.6 * far[:-delay]).astype(np.int16)

    bridge = SplitAecBridge(AudioConfig(stream_delay_ms=75, aec_mode="webrtc"))
    aec_frames: list[np.ndarray] = []
    for i in range(n_frames):
        res = bridge.process(echo[i * 160 : (i + 1) * 160], far[i * 160 : (i + 1) * 160])
        assert res.branch_a.shape == (160,) and res.branch_a.dtype == np.int16
        assert res.branch_b.shape == (160,) and res.branch_b.dtype == np.int16
        assert res.chime_muted is False
        aec_frames.append(res.branch_a)

    out_all = np.concatenate(aec_frames)
    near_tail = echo[150 * 160 :].astype(np.float64)
    out_tail = out_all[150 * 160 :].astype(np.float64)
    measured_erle_db = 10.0 * math.log10(
        (float(np.mean(near_tail**2)) + 1e-12) / (float(np.mean(out_tail**2)) + 1e-12)
    )
    assert measured_erle_db >= 12.0, f"Expected >= 12 dB ERLE, got {measured_erle_db:.2f} dB"
    assert bridge.rolling_erle_db is not None and bridge.rolling_erle_db >= 12.0
    assert bridge.recommend_chime_mute() is False

    # Uncancelled out-of-band echo simulates split-clock AEC3 failure -> recommend_chime_mute()
    bridge_bad = SplitAecBridge(AudioConfig(stream_delay_ms=75, aec_mode="webrtc"))
    t_bad = np.arange(80 * 160) / float(sr)
    far_bad = np.clip((0.30 * np.sin(2.0 * np.pi * 300.0 * t_bad)) * 32767.0, -32768, 32767).astype(np.int16)
    near_bad = np.clip(
        (0.35 * np.sin(2.0 * np.pi * 1200.0 * t_bad) + 0.25 * np.sin(2.0 * np.pi * 2100.0 * t_bad)) * 32767.0,
        -32768,
        32767,
    ).astype(np.int16)
    for i in range(80):
        bridge_bad.process(near_bad[i * 160 : (i + 1) * 160], far_bad[i * 160 : (i + 1) * 160])
    assert bridge_bad.rolling_erle_db is not None and bridge_bad.rolling_erle_db < 8.0
    assert bridge_bad.recommend_chime_mute() is True


def test_split_aec_bridge_branch_a_preserves_clap_branch_b_attenuates() -> None:
    rng = np.random.default_rng(7)
    sr = 16000
    clap_offset = int(2.5 * sr)  # allow AGC2 to settle to 0 dB before measuring NS attenuation
    n_samples = int(2.8 * sr)
    sig = rng.standard_normal(n_samples) * 1200.0

    clap_len = 480  # 30 ms sharp broadband clap impulse
    ct = np.arange(clap_len) / float(sr)
    burst = np.exp(-ct / 0.006) * rng.standard_normal(clap_len)
    burst = (burst / float(np.max(np.abs(burst)))) * 12000.0
    sig[clap_offset : clap_offset + clap_len] += burst
    near_i16 = np.clip(sig, -32768, 32767).astype(np.int16)
    zero_far = np.zeros(160, dtype=np.int16)

    bridge = SplitAecBridge(AudioConfig(stream_delay_ms=75, aec_mode="webrtc"))
    a_chunks: list[np.ndarray] = []
    b_chunks: list[np.ndarray] = []
    for i in range(n_samples // 160):
        frame = bridge.process(near_i16[i * 160 : (i + 1) * 160], zero_far)
        a_chunks.append(frame.branch_a)
        b_chunks.append(frame.branch_b)

    a_all = np.concatenate(a_chunks)
    b_all = np.concatenate(b_chunks)
    sl = slice(clap_offset, clap_offset + clap_len)
    in_peak = float(np.max(np.abs(near_i16[sl])))
    a_peak = float(np.max(np.abs(a_all[sl])))
    b_peak = float(np.max(np.abs(b_all[sl])))

    a_delta_db = 20.0 * math.log10((a_peak + 1e-9) / (in_peak + 1e-9))
    b_vs_a_db = 20.0 * math.log10((b_peak + 1e-9) / (a_peak + 1e-9))
    assert abs(a_delta_db) <= 1.5, f"Branch A clap peak drifted by {a_delta_db:+.2f} dB"
    assert b_vs_a_db <= -3.0, f"Expected Branch B NS to attenuate clap, got {b_vs_a_db:+.2f} dB"


def test_split_aec_bridge_2d_auto_slice_and_chime_mute_and_off_modes() -> None:
    near_2d = np.full((160, 1), 2000, dtype=np.int16)
    far_2d = np.zeros((160, 1), dtype=np.int16)
    coerced = coerce_1d_int16(near_2d)
    assert coerced.shape == (160,) and coerced.dtype == np.int16 and coerced.flags["C_CONTIGUOUS"]

    # 2-D (160, 1) inputs work seamlessly on real pywebrtc_audio processor
    bridge = SplitAecBridge(AudioConfig(aec_mode="webrtc"))
    out = bridge.process(near_2d, far_2d)
    assert out.branch_a.shape == (160,) and out.branch_b.shape == (160,)

    # chime_mute mode mutes active chime + 150 ms (15 frames) tail, then unmutes
    mute_bridge = SplitAecBridge(AudioConfig(aec_mode="chime_mute"), chime_tail_ms=150)
    loud_far = np.full(160, 3000, dtype=np.int16)
    active_out = mute_bridge.process(near_2d, loud_far)
    assert active_out.chime_muted is True
    assert np.all(active_out.branch_a == 0) and np.all(active_out.branch_b == 0)

    silent_far = np.zeros(160, dtype=np.int16)
    for _ in range(15):
        tail_out = mute_bridge.process(near_2d, silent_far)
        assert tail_out.chime_muted is True
        assert np.all(tail_out.branch_a == 0) and np.all(tail_out.branch_b == 0)

    unmuted = mute_bridge.process(near_2d, silent_far)
    assert unmuted.chime_muted is False
    assert np.array_equal(unmuted.branch_a, coerced)

    # off mode passes through verbatim
    off_bridge = SplitAecBridge(AudioConfig(aec_mode="off"))
    off_out = off_bridge.process(near_2d, loud_far)
    assert off_out.chime_muted is False
    assert np.array_equal(off_out.branch_a, coerced)
    assert np.array_equal(off_out.branch_b, coerced)


def test_earcon_synthesis_all_kinds_gentle_level_and_tiny_cache() -> None:
    kinds: tuple[EarconKind, ...] = ("arm", "confirm", "unclear", "abort", "blindfold")
    waves: dict[str, np.ndarray] = {}
    for kind in kinds:
        pcm = synthesize_earcon(kind, sample_rate=16000)
        assert pcm.ndim == 1 and pcm.dtype == np.int16 and pcm.size > 400
        peak = float(np.max(np.abs(pcm)))
        peak_dbfs = 20.0 * math.log10(peak / 32767.0)
        assert -19.5 <= peak_dbfs <= -16.5, f"{kind} peak {peak_dbfs:.2f} dBFS outside -18 dBFS band"
        # Smooth raised-cosine envelope prevents start/end clicks
        assert abs(int(pcm[0])) <= 10 and abs(int(pcm[-1])) <= 10
        waves[kind] = pcm

    assert not np.array_equal(waves["arm"], waves["abort"])
    assert earcon_cache_bytes() < 1_000_000  # strictly < 1 MB RAM


def test_lazy_kokoro_tts_ort_options_lazy_load_resample_and_idle_unload() -> None:
    opts = build_ort_session_options(AudioConfig())
    assert opts.intra_op_num_threads == 1
    assert opts.inter_op_num_threads == 1
    assert opts.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert opts.enable_cpu_mem_arena is False

    tokens = text_to_tokens("Hello, OpenDive!")
    assert tokens.dtype == np.int64 and tokens.ndim == 2 and tokens.shape[0] == 1
    assert int(tokens[0, 0]) == 0 and int(tokens[0, -1]) == 0 and tokens.shape[1] > 4

    resampled = resample_24k_to_16k_int16(np.ones(2400, dtype=np.float32) * 0.5)
    assert resampled.dtype == np.int16 and resampled.shape == (1600,)

    clock = _FakeClock(100.0)
    sessions_created: list[_FakeKokoroSession] = []

    def fake_session_factory(_path: Path, _cfg: AudioConfig) -> _FakeKokoroSession:
        sess = _FakeKokoroSession()
        sessions_created.append(sess)
        return sess

    def fake_voices_loader(_path: Path) -> dict[str, np.ndarray]:
        return {"af_heart": np.zeros((510, 1, 256), dtype=np.float32)}

    tts = LazyKokoroTts(
        AudioConfig(kokoro_unload_idle_s=60),
        session_factory=fake_session_factory,
        voices_loader=fake_voices_loader,
        clock=clock,
    )
    assert tts.is_loaded is False
    assert tts.load_count == 0
    assert len(sessions_created) == 0

    # Lazy loads on first call and outputs 16 kHz int16
    pcm = tts.synthesize("Open Chrome", speed=1.0)
    assert tts.is_loaded is True
    assert tts.load_count == 1
    assert pcm.dtype == np.int16 and pcm.shape == (1600,)
    feed = sessions_created[0].calls[0]
    assert set(feed.keys()) == {"tokens", "style", "speed"}
    assert feed["tokens"].dtype == np.int64
    assert feed["style"].shape == (1, 256) and feed["style"].dtype == np.float32
    assert feed["speed"].shape == (1,) and feed["speed"].dtype == np.float32

    # Not unloaded before 60 s idle
    clock.advance(59.9)
    assert tts.unload_if_idle() is False
    assert tts.is_loaded is True

    # Unloads cleanly at >= 60 s idle
    clock.advance(0.1)
    assert tts.unload_if_idle() is True
    assert tts.is_loaded is False
    assert tts.unload_count == 1

    # Reloads cleanly if called again
    pcm2 = tts.synthesize("Done.")
    assert tts.is_loaded is True
    assert tts.load_count == 2
    assert pcm2.dtype == np.int16 and pcm2.shape == (1600,)

    # Zero forbidden GPL/scipy modules imported
    for forbidden in ("scipy", "kokoro_onnx", "phonemizer", "espeakng_loader"):
        assert forbidden not in sys.modules
