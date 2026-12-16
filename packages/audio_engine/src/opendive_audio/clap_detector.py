"""Three-stage pure-NumPy DSP + 1D YAMNet ONNX double-clap detector and FSM (SPEC §3.1)."""

from __future__ import annotations

import importlib
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from opendive_protocol.config import ClapConfig

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 160
FRAME_MS = 10.0
RING_SAMPLES = 16_000
YAMNET_SAMPLES = 15_600
YAMNET_NUM_CLASSES = 521
POST_PEAK_WAIT_MS = 80.0
PHASE1_SHIFT_SAMPLES = 160  # -10 ms stride-2 recovery inside 16,000-sample ring

CLAP_TARGET_INDICES: tuple[int, ...] = (56, 57, 58)  # Hands, Finger snapping, Clapping
PRIMARY_CLAP_INDICES: tuple[int, int] = (56, 58)  # Hands, Clapping
STEADY_NON_CLAP_INDICES: tuple[int, ...] = (0, 62, 378, 379, 380)  # Speech, Applause, Typing/KB
STEADY_NON_CLAP_MAX_PROB = 0.35

# Verified AudioSet competing veto classes (HARD INVARIANT: 461 "Slap, smack" excluded).
COMPETING_VETO_INDICES: tuple[int, ...] = (
    0, 2, 3, 12, 13, 42, 44, 62, 63,
    348, 353, 354, 378, 379, 380,
    401, 432, 454, 460, 462, 464, 485,
)

_EPS = 1e-7
_MIN_FLOOR_RMS = 1e-4  # -80 dBFS floor bound
_MIN_HF_ENERGY_RATIO = 0.08
_STAGE1_REFRACTORY_MS = 50.0
_AGC_PEAK_CEIL = 0.25
_AGC_TARGET_PEAK = 0.45
_AGC_MAX_GAIN = 10.0

FloatArray = npt.NDArray[np.float32]
YamnetScorer = Callable[[FloatArray], FloatArray]
VadScorer = Callable[[FloatArray], float]


class ClapState(StrEnum):
    """Finite state machine states for Stage-3 double-clap detection."""

    IDLE = "IDLE"
    WAITING_CLAP2 = "WAITING_CLAP2"
    QUIET_CONFIRM = "QUIET_CONFIRM"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True, slots=True)
class ClapEvent:
    """Verified double-clap detection emitted after QUIET_CONFIRM completes."""

    triggered_at_ms: float
    clap1_ms: float
    clap2_ms: float
    detection_latency_ms: float
    clap_score: float
    margin: float
    phase_used: int  # 0 for 0 ms phase-0 slice, 1 for -10 ms phase-1 recovery


@dataclass(frozen=True, slots=True)
class Stage1Result:
    """Inline DSP telemetry returned for each processed 10 ms frame."""

    triggered: bool
    rising_edge_transient: bool
    rms_20ms_db: float
    prior_30ms_db: float
    noise_floor_db: float
    snr_db: float
    hf_ratio: float


@dataclass(slots=True)
class _PendingPeak:
    role: Literal["clap1", "clap2"]
    peak_ms: float
    eval_at_ms: float
    peak_rms_db: float


def _rms_to_db(rms: float) -> float:
    return 20.0 * math.log10(max(rms, _EPS))


def _normalize_frame(frame: npt.NDArray[Any]) -> FloatArray:
    """Convert a 10 ms (160-sample) int16 or float32 mono frame to 1-D float32 [-1, 1]."""
    arr = np.asarray(frame)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1 or arr.shape[0] != FRAME_SAMPLES:
        raise ValueError(f"Expected 1-D frame of {FRAME_SAMPLES} samples, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer):
        return (arr.astype(np.float32) * np.float32(1.0 / 32768.0)).astype(np.float32, copy=False)
    return np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0)


def apply_mild_peak_agc(window: FloatArray) -> FloatArray:
    """Apply mild double-talk peak AGC (peak < 0.25 -> 0.45, capped at 10x / +20 dB)."""
    peak = float(np.max(np.abs(window)))
    if 0.0 < peak < _AGC_PEAK_CEIL:
        scale = min(_AGC_TARGET_PEAK / peak, _AGC_MAX_GAIN)
        return np.clip(window * np.float32(scale), -1.0, 1.0).astype(np.float32, copy=False)
    return window.astype(np.float32, copy=False)


class AudioRingBuffer:
    """Pre-allocated 16,000-sample (1.0 s) circular float32 buffer with zero write allocs."""

    def __init__(self, capacity: int = RING_SAMPLES) -> None:
        if capacity < YAMNET_SAMPLES + PHASE1_SHIFT_SAMPLES:
            raise ValueError(f"Ring capacity {capacity} too small for 2-phase YAMNet slicing")
        self._buf: FloatArray = np.zeros(capacity, dtype=np.float32)
        self._capacity = capacity
        self._write_pos = 0

    def reset(self) -> None:
        self._buf.fill(0.0)
        self._write_pos = 0

    def push(self, frame: FloatArray) -> None:
        n = frame.shape[0]
        end = self._write_pos + n
        if end <= self._capacity:
            self._buf[self._write_pos : end] = frame
            self._write_pos = 0 if end == self._capacity else end
        else:
            first = self._capacity - self._write_pos
            self._buf[self._write_pos :] = frame[:first]
            rem = n - first
            self._buf[:rem] = frame[first:]
            self._write_pos = rem

    def snapshot(self, length: int = YAMNET_SAMPLES, offset_samples: int = 0) -> FloatArray:
        """Return contiguous chronological slice ending ``offset_samples`` before head."""
        if offset_samples < 0 or length <= 0 or offset_samples + length > self._capacity:
            raise ValueError(f"Invalid slice length={length}, offset={offset_samples} for cap={self._capacity}")
        ordered = np.concatenate((self._buf[self._write_pos :], self._buf[: self._write_pos]))
        end = self._capacity - offset_samples
        return np.ascontiguousarray(ordered[end - length : end], dtype=np.float32)


class YamnetOnnxScorer:
    """Pinned 1D [15600] YAMNet ONNX scorer enforcing strict I/O and ORT memory invariants."""

    def __init__(self, model_path: Path | str | None = None, *, session: Any | None = None) -> None:
        if session is None and model_path is None:
            raise ValueError("Either model_path or session must be provided to YamnetOnnxScorer")
        resolved: Any = session if session is not None else self._create_session(Path(model_path or ""))
        self._validate_session(resolved)
        self._session: Any = resolved

    @staticmethod
    def _create_session(model_path: Path) -> Any:
        ort = importlib.import_module("onnxruntime")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_cpu_mem_arena = False
        return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    @staticmethod
    def _validate_session(session: Any) -> None:
        inputs = list(session.get_inputs())
        if not inputs:
            raise ValueError("YAMNet ONNX session exposes no inputs")
        shape = list(inputs[0].shape)
        if shape != [YAMNET_SAMPLES]:
            raise ValueError(f"YAMNet ONNX input[0] must have 1D waveform shape [15600], got {shape}")
        output_names = [o.name for o in session.get_outputs()]
        if "scores" not in output_names:
            raise ValueError(f"YAMNet ONNX model missing required 'scores' output (found {output_names})")

    def __call__(self, waveform: FloatArray) -> FloatArray:
        arr = np.ascontiguousarray(waveform, dtype=np.float32)
        if arr.shape != (YAMNET_SAMPLES,):
            raise ValueError(f"YAMNet waveform must have shape ({YAMNET_SAMPLES},), got {arr.shape}")
        outputs = self._session.run(["scores"], {"waveform": arr})
        scores = np.asarray(outputs[0], dtype=np.float32)
        if scores.ndim == 2:
            scores = np.max(scores, axis=0)
        if scores.shape != (YAMNET_NUM_CLASSES,):
            raise ValueError(f"Expected YAMNet scores shape ({YAMNET_NUM_CLASSES},), got {scores.shape}")
        return scores


class Stage1ImpulseFilter:
    """Inline pure-NumPy (<0.002 ms) impulse pre-filter with adaptive noise floor."""

    def __init__(self, config: ClapConfig) -> None:
        self.config = config
        self._noise_floor_rms: float = _MIN_FLOOR_RMS
        self._msq_hist: deque[float] = deque([_MIN_FLOOR_RMS**2] * 4, maxlen=4)
        self.reset()

    @property
    def noise_floor_db(self) -> float:
        return _rms_to_db(self._noise_floor_rms)

    def reset(self) -> None:
        self._noise_floor_rms = _MIN_FLOOR_RMS
        self._initialized = False
        self._frame_count = 0
        self._elevated_streak = 0
        self._msq_hist = deque([_MIN_FLOOR_RMS**2] * 4, maxlen=4)
        self._last_trigger_ms = -1e9

    def process(self, frame: FloatArray, now_ms: float) -> Stage1Result:
        frame_energy = float(np.dot(frame, frame))
        frame_msq = frame_energy / FRAME_SAMPLES
        frame_rms = math.sqrt(frame_msq)

        if not self._initialized:
            init_rms = max(frame_rms, _MIN_FLOOR_RMS)
            self._noise_floor_rms = init_rms
            self._msq_hist = deque([init_rms**2] * 4, maxlen=4)
            self._initialized = True

        # 20 ms rolling RMS covers [t-1, t]; 30 ms prior RMS covers [t-4, t-3, t-2].
        rms_20ms_db = _rms_to_db(math.sqrt(0.5 * (self._msq_hist[-1] + frame_msq)))
        prior_30ms_db = _rms_to_db(math.sqrt((self._msq_hist[0] + self._msq_hist[1] + self._msq_hist[2]) / 3.0))
        frame_rms_db = _rms_to_db(frame_rms)
        floor_db = _rms_to_db(self._noise_floor_rms)
        snr_db = rms_20ms_db - floor_db

        # Pure-NumPy first-difference energy ratio (broadband HF proxy; rejects low thuds).
        diff = frame[1:] - frame[:-1]
        hf_ratio = float(np.dot(diff, diff)) / (frame_energy + 1e-12)

        edge_min = self.config.rising_edge_db
        rising_edge_ok = (rms_20ms_db - prior_30ms_db) >= edge_min and (frame_rms_db - prior_30ms_db) >= edge_min
        snr_ok = snr_db >= self.config.dsp_db_threshold
        rising_edge_transient = snr_ok and rising_edge_ok
        triggered = rising_edge_transient and hf_ratio >= _MIN_HF_ENERGY_RATIO and (now_ms - self._last_trigger_ms) >= _STAGE1_REFRACTORY_MS
        if triggered:
            self._last_trigger_ms = now_ms

        self._frame_count += 1
        self._update_noise_floor(frame_rms, snr_ok)
        self._msq_hist.append(frame_msq)
        return Stage1Result(triggered, rising_edge_transient, rms_20ms_db, prior_30ms_db, floor_db, snr_db, hf_ratio)

    def _update_noise_floor(self, frame_rms: float, is_impulse: bool) -> None:
        clamped = max(frame_rms, _MIN_FLOOR_RMS)
        if is_impulse:
            self._elevated_streak += 1
            return
        if clamped <= self._noise_floor_rms * 2.0:
            self._elevated_streak = 0
            alpha = 0.20 if self._frame_count <= 10 else 0.05
            self._noise_floor_rms = (1.0 - alpha) * self._noise_floor_rms + alpha * clamped
        else:
            self._elevated_streak += 1
            if self._elevated_streak > 30:  # Adapt slowly if ambient floor shifts >300 ms
                self._noise_floor_rms = 0.98 * self._noise_floor_rms + 0.02 * clamped


class ClapDetector:
    """Three-stage DSP + 1D YAMNet + Silero VAD double-clap detector and FSM."""

    def __init__(
        self,
        config: ClapConfig | None = None,
        *,
        yamnet_scorer: YamnetScorer,
        vad_scorer: VadScorer | None = None,
    ) -> None:
        self.config = config or ClapConfig()
        self._yamnet_scorer = yamnet_scorer
        self._vad_scorer = vad_scorer
        self._ring = AudioRingBuffer(RING_SAMPLES)
        self._stage1 = Stage1ImpulseFilter(self.config)
        excluded = frozenset(self.config.excluded_veto_classes) | {461}
        self._competing_indices: tuple[int, ...] = tuple(
            idx for idx in COMPETING_VETO_INDICES if idx not in excluded
        )
        self._state: ClapState = ClapState.IDLE
        self._pending: _PendingPeak | None = None
        self._clap2_score = self._clap2_margin = self._clap2_infer_ms = 0.0
        self._clap2_phase = 0
        self.reset()

    @property
    def state(self) -> ClapState:
        return self._state

    @property
    def noise_floor_db(self) -> float:
        return self._stage1.noise_floor_db

    def reset(self) -> None:
        self._ring.reset()
        self._stage1.reset()
        self._state = ClapState.IDLE
        self._stream_ms = 0.0
        self._pending = None
        self._clap1_ms = self._clap2_ms = self._quiet_until_ms = self._cooldown_until_ms = 0.0

    def process_frames(self, frames: list[npt.NDArray[Any]]) -> list[ClapEvent]:
        """Process a sequence of 10 ms frames and return all emitted ClapEvents."""
        return [evt for frame in frames if (evt := self.process_frame(frame)) is not None]

    def process_frame(
        self, frame: npt.NDArray[Any], timestamp_ms: float | None = None
    ) -> ClapEvent | None:
        """Ingest one 10 ms (160-sample) Branch-A frame and advance the 3-stage FSM."""
        f32 = _normalize_frame(frame)
        self._stream_ms = timestamp_ms if timestamp_ms is not None else self._stream_ms + FRAME_MS
        now_ms = self._stream_ms
        self._ring.push(f32)
        if not self.config.enabled:
            return None

        dsp = self._stage1.process(f32, now_ms)

        if self._state == ClapState.COOLDOWN:
            if now_ms < self._cooldown_until_ms:
                return None
            self._state = ClapState.IDLE

        if self._state == ClapState.QUIET_CONFIRM:
            return self._step_quiet_confirm(dsp, now_ms)

        if (
            self._state == ClapState.WAITING_CLAP2
            and self._pending is None
            and (now_ms - self._clap1_ms) > self.config.max_pair_gap_ms
        ):
            self._state = ClapState.IDLE

        if self._pending is not None:
            if (now_ms - self._pending.peak_ms) <= 20.0:
                self._pending.peak_rms_db = max(self._pending.peak_rms_db, dsp.rms_20ms_db)
            if now_ms >= self._pending.eval_at_ms:
                pending = self._pending
                self._pending = None
                self._evaluate_pending(pending, dsp.rms_20ms_db, now_ms)
            return None

        if dsp.triggered:
            self._handle_stage1_trigger(dsp, now_ms)
        return None

    def _step_quiet_confirm(self, dsp: Stage1Result, now_ms: float) -> ClapEvent | None:
        if dsp.rising_edge_transient:
            self._enter_cooldown(now_ms)
            return None
        if now_ms >= self._quiet_until_ms:
            latency = (now_ms - self._clap2_ms) + self._clap2_infer_ms
            event = ClapEvent(
                now_ms, self._clap1_ms, self._clap2_ms, latency,
                self._clap2_score, self._clap2_margin, self._clap2_phase,
            )
            self._enter_cooldown(now_ms)
            return event
        return None

    def _enter_cooldown(self, now_ms: float) -> None:
        self._state = ClapState.COOLDOWN
        self._pending = None
        self._cooldown_until_ms = now_ms + self.config.cooldown_ms

    def _handle_stage1_trigger(self, dsp: Stage1Result, now_ms: float) -> None:
        role: Literal["clap1", "clap2"] | None = None
        if self._state == ClapState.IDLE:
            role = "clap1"
        elif self._state == ClapState.WAITING_CLAP2:
            gap_ms = now_ms - self._clap1_ms
            if self.config.min_pair_gap_ms <= gap_ms <= self.config.max_pair_gap_ms:
                role = "clap2"
        if role is not None:
            self._pending = _PendingPeak(role, now_ms, now_ms + POST_PEAK_WAIT_MS, dsp.rms_20ms_db)

    def _maybe_expire_clap1(self, role: Literal["clap1", "clap2"], now_ms: float) -> None:
        if role == "clap2" and (now_ms - self._clap1_ms) > self.config.max_pair_gap_ms:
            self._state = ClapState.IDLE

    def _passes_fast_decay(self, peak_rms_db: float, tail_rms_db: float) -> bool:
        required_drop = 6.0 * (POST_PEAK_WAIT_MS / max(float(self.config.max_decay_ms), POST_PEAK_WAIT_MS))
        return (peak_rms_db - tail_rms_db) >= required_drop

    def _evaluate_pending(self, pending: _PendingPeak, tail_rms_db: float, now_ms: float) -> None:
        if not self._passes_fast_decay(pending.peak_rms_db, tail_rms_db):
            self._maybe_expire_clap1(pending.role, now_ms)
            return

        t0 = time.perf_counter()
        raw_phase0 = self._ring.snapshot(YAMNET_SAMPLES, offset_samples=0)
        vad_prob = float(self._vad_scorer(raw_phase0)) if self._vad_scorer is not None else 0.0
        if vad_prob > self.config.max_vad_prob_clap1:
            self._maybe_expire_clap1(pending.role, now_ms)
            return

        if pending.role == "clap1":
            scores = self._score_window(raw_phase0)
            if max(float(scores[i]) for i in STEADY_NON_CLAP_INDICES) <= STEADY_NON_CLAP_MAX_PROB:
                self._state = ClapState.WAITING_CLAP2
                self._clap1_ms = pending.peak_ms
            return

        # Clap #2: phase-0 evaluation with automatic -10 ms phase-1 stride-2 recovery.
        passed, clap_score, margin = self._check_clap2_scores(self._score_window(raw_phase0))
        phase_used = 0
        if not passed:
            raw_phase1 = self._ring.snapshot(YAMNET_SAMPLES, offset_samples=PHASE1_SHIFT_SAMPLES)
            passed, clap_score, margin = self._check_clap2_scores(self._score_window(raw_phase1))
            phase_used = 1

        infer_ms = (time.perf_counter() - t0) * 1000.0
        if passed:
            self._state = ClapState.QUIET_CONFIRM
            self._clap2_ms = pending.peak_ms
            self._quiet_until_ms = now_ms + self.config.quiet_window_ms
            self._clap2_score = clap_score
            self._clap2_margin = margin
            self._clap2_phase = phase_used
            self._clap2_infer_ms = infer_ms
        else:
            self._maybe_expire_clap1(pending.role, now_ms)

    def _score_window(self, raw_window: FloatArray) -> FloatArray:
        return np.asarray(self._yamnet_scorer(apply_mild_peak_agc(raw_window)), dtype=np.float32)

    def _check_clap2_scores(self, scores: FloatArray) -> tuple[bool, float, float]:
        clap_score = max(float(scores[PRIMARY_CLAP_INDICES[0]]), float(scores[PRIMARY_CLAP_INDICES[1]]))
        competing_max = max((float(scores[i]) for i in self._competing_indices), default=0.0)
        margin = clap_score - competing_max
        passed = clap_score >= self.config.min_clap_prob and margin >= self.config.contrastive_margin
        return passed, clap_score, margin
