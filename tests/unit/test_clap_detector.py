"""Deterministic offline unit tests for 3-stage DSP + 1D YAMNet double-clap detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from opendive_audio.clap_detector import (
    COMPETING_VETO_INDICES,
    FRAME_SAMPLES,
    PHASE1_SHIFT_SAMPLES,
    SAMPLE_RATE,
    YAMNET_NUM_CLASSES,
    YAMNET_SAMPLES,
    ClapDetector,
    ClapState,
    Stage1ImpulseFilter,
    YamnetOnnxScorer,
    apply_mild_peak_agc,
)
from opendive_protocol.config import ClapConfig


def _scores(**class_probs: float) -> np.ndarray:
    """Build a 521-class YAMNet probability vector from stringified AudioSet indices."""
    arr = np.zeros(YAMNET_NUM_CLASSES, dtype=np.float32)
    for key, val in class_probs.items():
        arr[int(key)] = np.float32(val)
    return arr


def _make_frames(
    total_ms: int,
    clap_times_ms: list[int],
    *,
    amplitude: float = 0.70,
    clap_decay_ms: float = 20.0,
    ambient_rms: float = 0.002,
    reverb_after_idx: int | None = None,
    reverb_amp: float = 0.22,
    reverb_tau_ms: float = 75.0,
    seed: int = 1234,
) -> list[np.ndarray]:
    """Synthesize 10 ms int16 mono Branch-A frames with broadband claps and optional reverb."""
    rng = np.random.default_rng(seed)
    total_samples = (total_ms * SAMPLE_RATE) // 1000
    sig = rng.normal(0.0, ambient_rms, size=total_samples).astype(np.float64)

    for idx, t_ms in enumerate(clap_times_ms):
        start = (t_ms * SAMPLE_RATE) // 1000
        burst_len = min((60 * SAMPLE_RATE) // 1000, total_samples - start)
        if burst_len <= 0:
            continue
        t = np.arange(burst_len, dtype=np.float64) / SAMPLE_RATE
        env = np.exp(-t / (clap_decay_ms / 1000.0))
        burst = rng.normal(0.0, 1.0, size=burst_len) * env
        burst *= amplitude / max(float(np.max(np.abs(burst))), 1e-6)
        sig[start : start + burst_len] += burst

        if reverb_after_idx == idx:
            tail_start = start + (20 * SAMPLE_RATE) // 1000
            tail_len = min((280 * SAMPLE_RATE) // 1000, total_samples - tail_start)
            if tail_len > 0:
                tt = np.arange(tail_len, dtype=np.float64) / SAMPLE_RATE
                tail_env = np.exp(-tt / (reverb_tau_ms / 1000.0))
                tail = rng.normal(0.0, 1.0, size=tail_len) * tail_env * reverb_amp
                sig[tail_start : tail_start + tail_len] += tail

    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16)
    return [pcm[i : i + FRAME_SAMPLES] for i in range(0, total_samples, FRAME_SAMPLES)]


def _make_clean_yamnet(clap_prob: float = 0.78) -> Any:
    def _scorer(window: np.ndarray) -> np.ndarray:
        assert window.shape == (YAMNET_SAMPLES,)
        assert window.dtype == np.float32
        return _scores(**{"58": clap_prob, "56": clap_prob * 0.8})

    return _scorer


@pytest.mark.parametrize("gap_ms", [180, 260, 400])
def test_double_clap_normal_gaps_trigger_under_350ms(gap_ms: int) -> None:
    clap1 = 300
    clap2 = clap1 + gap_ms
    frames = _make_frames(clap2 + 500, [clap1, clap2], amplitude=0.72)

    detector = ClapDetector(
        ClapConfig(),
        yamnet_scorer=_make_clean_yamnet(0.82),
        vad_scorer=lambda _w: 0.05,
    )
    events = detector.process_frames(frames)

    assert len(events) == 1
    evt = events[0]
    assert evt.detection_latency_ms < 350.0
    assert evt.phase_used == 0
    assert evt.clap_score == pytest.approx(0.82)
    assert evt.margin == pytest.approx(0.82)
    assert abs((evt.clap2_ms - evt.clap1_ms) - gap_ms) <= 10.0
    assert detector.state == ClapState.COOLDOWN


@pytest.mark.parametrize("gap_ms", [180, 260, 400])
def test_double_clap_minus_24db_double_talk_with_adaptive_snr_and_agc(gap_ms: int) -> None:
    # -24 dB attenuation (~0.0631x) simulates AEC3 double-talk attenuation over residual floor.
    attenuated_amp = 0.70 * (10.0 ** (-24.0 / 20.0))  # ~0.044 peak
    clap1 = 300
    clap2 = clap1 + gap_ms
    frames = _make_frames(
        clap2 + 500,
        [clap1, clap2],
        amplitude=attenuated_amp,
        ambient_rms=0.0012,
    )

    observed_peaks: list[float] = []

    def recording_yamnet(window: np.ndarray) -> np.ndarray:
        observed_peaks.append(float(np.max(np.abs(window))))
        return _scores(**{"58": 0.74})

    detector = ClapDetector(
        ClapConfig(),
        yamnet_scorer=recording_yamnet,
        vad_scorer=lambda _w: 0.08,
    )
    events = detector.process_frames(frames)

    assert len(events) == 1
    assert events[0].detection_latency_ms < 350.0
    assert len(observed_peaks) == 2
    # Mild double-talk peak AGC must boost <0.25 peaks toward ~0.45 (capped at 10x).
    assert all(0.35 <= pk <= 0.46 for pk in observed_peaks)


def test_quiet_room_reverb_tail_does_not_abort_quiet_confirm() -> None:
    clap1, clap2 = 300, 560
    frames = _make_frames(
        1100,
        [clap1, clap2],
        amplitude=0.75,
        ambient_rms=0.0008,
        reverb_after_idx=1,
        reverb_amp=0.14,
        reverb_tau_ms=70.0,
    )

    # Directly verify Stage-1 sees >+12 dB SNR during reverb tail yet rising-edge stays False.
    stage1 = Stage1ImpulseFilter(ClapConfig())
    reverb_high_snr_frames = 0
    for idx, frame in enumerate(frames):
        now_ms = (idx + 1) * 10.0
        f32 = frame.astype(np.float32) / 32768.0
        res = stage1.process(f32, now_ms)
        if clap2 + 90 <= now_ms <= clap2 + 260 and res.snr_db >= 12.0:
            reverb_high_snr_frames += 1
            assert not res.rising_edge_transient
    assert reverb_high_snr_frames >= 8

    # End-to-end FSM must NOT abort QUIET_CONFIRM during the decaying reverb tail.
    detector = ClapDetector(
        ClapConfig(),
        yamnet_scorer=_make_clean_yamnet(0.80),
        vad_scorer=lambda _w: 0.02,
    )
    events = detector.process_frames(frames)
    assert len(events) == 1
    assert events[0].detection_latency_ms < 350.0


def test_two_phase_minus_10ms_stride2_recovery_rescues_clap2() -> None:
    frames = _make_frames(1100, [300, 560], amplitude=0.70)
    seen_windows: list[np.ndarray] = []

    def stride2_flaky_yamnet(window: np.ndarray) -> np.ndarray:
        seen_windows.append(window.copy())
        call_idx = len(seen_windows)
        if call_idx == 1:
            # Clap #1 passes steady non-clap veto.
            return _scores(**{"58": 0.20})
        if call_idx == 2:
            # Clap #2 phase-0 misses threshold due to stride-2 alignment.
            return _scores(**{"58": 0.22})
        # Clap #2 phase-1 (-10 ms shift) rescues detection!
        return _scores(**{"58": 0.71, "56": 0.55})

    detector = ClapDetector(
        ClapConfig(),
        yamnet_scorer=stride2_flaky_yamnet,
        vad_scorer=lambda _w: 0.05,
    )
    events = detector.process_frames(frames)

    assert len(events) == 1
    evt = events[0]
    assert evt.phase_used == 1
    assert evt.clap_score == pytest.approx(0.71)
    assert evt.detection_latency_ms < 350.0
    assert len(seen_windows) == 3
    # Verify phase-1 is genuinely shifted -10 ms (160 samples) earlier than phase-0.
    phase0, phase1 = seen_windows[1], seen_windows[2]
    assert np.allclose(phase1[PHASE1_SHIFT_SAMPLES:], phase0[:-PHASE1_SHIFT_SAMPLES], atol=1e-5)


def test_slap_smack_461_excluded_while_competing_and_vad_veto() -> None:
    assert 461 not in COMPETING_VETO_INDICES
    frames = _make_frames(1100, [300, 560], amplitude=0.70)

    # 1. Co-activating 461 ("Slap, smack") at 0.85 must NOT veto a real clap.
    det_slap = ClapDetector(
        ClapConfig(),
        yamnet_scorer=lambda _w: _scores(**{"58": 0.72, "461": 0.85}),
        vad_scorer=lambda _w: 0.05,
    )
    slap_events = det_slap.process_frames(frames)
    assert len(slap_events) == 1
    assert slap_events[0].margin == pytest.approx(0.72)

    # 2. Competing classes MUST veto: Typing(378)=0.90, Knock(353)=0.70, Applause(62)=0.92.
    veto_cases = [
        ("typing", _scores(**{"58": 0.65, "378": 0.90}), 0.05),
        ("knock", _scores(**{"58": 0.65, "353": 0.70}), 0.05),
        ("applause", _scores(**{"58": 0.65, "62": 0.92}), 0.05),
        ("vad_speech", _scores(**{"58": 0.88}), 0.80),
    ]
    for label, score_vec, vad_val in veto_cases:
        det = ClapDetector(
            ClapConfig(),
            yamnet_scorer=lambda _w, s=score_vec: s,
            vad_scorer=lambda _w, v=vad_val: v,
        )
        assert det.process_frames(frames) == [], f"Expected veto for {label}"


def test_triple_clap_aborts_quiet_confirm_into_cooldown() -> None:
    # Triple-clap: 220 ms gap + 200 ms gap -> 3rd clap lands inside 220 ms QUIET_CONFIRM.
    frames = _make_frames(1600, [300, 520, 720], amplitude=0.75)
    states_seen: list[ClapState] = []

    detector = ClapDetector(
        ClapConfig(),
        yamnet_scorer=_make_clean_yamnet(0.85),
        vad_scorer=lambda _w: 0.02,
    )
    events = []
    for frame in frames:
        evt = detector.process_frame(frame)
        states_seen.append(detector.state)
        if evt is not None:
            events.append(evt)

    assert events == []
    assert ClapState.QUIET_CONFIRM in states_seen
    assert ClapState.COOLDOWN in states_seen


def test_continuous_applause_rejected_with_zero_fp() -> None:
    # Rhythmic bursts every 180 ms over 2.4 s (12 impulses).
    applause_times = list(range(300, 2400, 180))
    frames = _make_frames(2800, applause_times, amplitude=0.72)

    # Case A: Realistic YAMNet scoring Applause(62)=0.92 vetoes at Stage 2.
    det_yamnet = ClapDetector(
        ClapConfig(),
        yamnet_scorer=lambda _w: _scores(**{"58": 0.60, "62": 0.92}),
        vad_scorer=lambda _w: 0.05,
    )
    assert det_yamnet.process_frames(frames) == []

    # Case B: Worst-case adversarial YAMNet scoring Clapping=0.90 still has 0 FP via QUIET_CONFIRM.
    det_fsm = ClapDetector(
        ClapConfig(),
        yamnet_scorer=_make_clean_yamnet(0.90),
        vad_scorer=lambda _w: 0.05,
    )
    assert det_fsm.process_frames(frames) == []


@dataclass(frozen=True)
class _FakeNode:
    name: str
    shape: list[int | str | None]


class _FakeOrtSession:
    def __init__(self, inputs: list[_FakeNode], outputs: list[_FakeNode]) -> None:
        self._inputs = inputs
        self._outputs = outputs
        self.calls: list[tuple[list[str], dict[str, np.ndarray]]] = []

    def get_inputs(self) -> list[_FakeNode]:
        return self._inputs

    def get_outputs(self) -> list[_FakeNode]:
        return self._outputs

    def run(self, output_names: list[str], input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append((output_names, input_feed))
        scores = np.zeros((1, YAMNET_NUM_CLASSES), dtype=np.float32)
        scores[0, 58] = 0.88
        return [scores]


def test_yamnet_onnx_scorer_shape_and_scores_contract() -> None:
    # Must reject precomputed-mel [None, 96, 64] exports.
    mel_sess = _FakeOrtSession(
        inputs=[_FakeNode("mel", [None, 96, 64])],
        outputs=[_FakeNode("scores", [1, 521])],
    )
    with pytest.raises(ValueError, match=r"\[15600\]"):
        YamnetOnnxScorer(session=mel_sess)

    # Must reject models lacking named "scores" output.
    no_scores_sess = _FakeOrtSession(
        inputs=[_FakeNode("waveform", [15600])],
        outputs=[_FakeNode("embeddings", [1, 1024])],
    )
    with pytest.raises(ValueError, match="scores"):
        YamnetOnnxScorer(session=no_scores_sess)

    # Must accept [15600] input and query output "scores" by name (not embeddings at index 0).
    valid_sess = _FakeOrtSession(
        inputs=[_FakeNode("waveform", [15600])],
        outputs=[
            _FakeNode("embeddings", [1, 1024]),
            _FakeNode("log_mel_spectrogram", [96, 64]),
            _FakeNode("scores", [1, 521]),
        ],
    )
    scorer = YamnetOnnxScorer(session=valid_sess)
    wave = np.zeros(YAMNET_SAMPLES, dtype=np.float32)
    scores = scorer(wave)

    assert scores.shape == (YAMNET_NUM_CLASSES,)
    assert scores[58] == pytest.approx(0.88)
    assert len(valid_sess.calls) == 1
    out_names, feed = valid_sess.calls[0]
    assert out_names == ["scores"]
    assert list(feed.keys()) == ["waveform"]
    assert feed["waveform"].shape == (YAMNET_SAMPLES,)


def test_rejects_out_of_window_gaps_sustained_burst_low_freq_and_disabled() -> None:
    # Gap too short (100 ms < 150 ms) and too long (520 ms > 450 ms).
    for pair in ([300, 400], [300, 820]):
        det = ClapDetector(ClapConfig(), yamnet_scorer=_make_clean_yamnet(0.85))
        assert det.process_frames(_make_frames(1300, pair)) == []

    # Sustained 200 ms non-decaying broadband burst rejected by fast decay (<150 ms).
    rng = np.random.default_rng(7)
    total = SAMPLE_RATE * 2
    sig = rng.normal(0.0, 0.002, size=total)
    for start_ms in (300, 620):
        s = (start_ms * SAMPLE_RATE) // 1000
        e = s + (200 * SAMPLE_RATE) // 1000
        sig[s:e] += rng.normal(0.0, 0.25, size=e - s)
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16)
    sustained_frames = [pcm[i : i + FRAME_SAMPLES] for i in range(0, total, FRAME_SAMPLES)]
    det_decay = ClapDetector(ClapConfig(), yamnet_scorer=_make_clean_yamnet(0.90))
    assert det_decay.process_frames(sustained_frames) == []

    # Pure 150 Hz low-frequency thuds rejected by broadband HF ratio check.
    sig_thud = rng.normal(0.0, 0.001, size=total)
    t_burst = np.arange((40 * SAMPLE_RATE) // 1000) / SAMPLE_RATE
    thud = 0.75 * np.sin(2.0 * np.pi * 150.0 * t_burst) * np.exp(-t_burst / 0.02)
    for start_ms in (300, 560):
        s = (start_ms * SAMPLE_RATE) // 1000
        sig_thud[s : s + len(thud)] += thud
    pcm_thud = np.clip(np.round(sig_thud * 32767.0), -32768, 32767).astype(np.int16)
    thud_frames = [pcm_thud[i : i + FRAME_SAMPLES] for i in range(0, total, FRAME_SAMPLES)]
    det_thud = ClapDetector(ClapConfig(), yamnet_scorer=_make_clean_yamnet(0.90))
    assert det_thud.process_frames(thud_frames) == []

    # Disabled config emits nothing.
    det_off = ClapDetector(ClapConfig(enabled=False), yamnet_scorer=_make_clean_yamnet(0.90))
    assert det_off.process_frames(_make_frames(1100, [300, 560])) == []


def test_apply_mild_peak_agc_bounds() -> None:
    low = np.array([0.0, 0.05, -0.02], dtype=np.float32)
    assert float(np.max(np.abs(apply_mild_peak_agc(low)))) == pytest.approx(0.45, rel=1e-5)

    tiny = np.array([0.0, 0.01, -0.01], dtype=np.float32)
    assert float(np.max(np.abs(apply_mild_peak_agc(tiny)))) == pytest.approx(0.10, rel=1e-5)

    loud = np.array([0.0, 0.60, -0.30], dtype=np.float32)
    assert np.array_equal(apply_mild_peak_agc(loud), loud)
