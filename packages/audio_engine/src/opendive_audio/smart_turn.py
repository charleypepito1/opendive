"""Pure-NumPy Smart Turn v3.2 Whisper log-mel extractor and ONNX Runtime wrapper.

Gate S (S3) verified invariants:
- ZERO scipy, ZERO torch, ZERO transformers.
- Exact 128,000 samples (8.0 s @ 16 kHz), strictly RIGHT-ALIGNED:
  shorter audio is left-padded with zeros; longer audio keeps the right tail
  ``audio[-128000:]`` (NEVER right-padded).
- Zero-mean unit-variance normalization applied before STFT.
- 80-bin Slaney Whisper log-mel spectrogram (n_fft=400, hop_length=160,
  periodic Hann window, center reflect pad=200, drop last frame) -> ``(1, 80, 800)`` float32.
- ``smart-turn-v3.2-cpu.onnx`` output tensor ``logits`` is ALREADY sigmoid-activated
  in ``[0, 1]`` — return directly without applying sigmoid a second time.
"""

from __future__ import annotations

import importlib
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SAMPLE_RATE = 16000
MAX_SECONDS = 8
MAX_SAMPLES = SAMPLE_RATE * MAX_SECONDS  # 128,000 samples
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
N_FRAMES = 800

_SLANEY_F_SP = 200.0 / 3.0
_SLANEY_MIN_LOG_HZ = 1000.0
_SLANEY_MIN_LOG_MEL = _SLANEY_MIN_LOG_HZ / _SLANEY_F_SP
_SLANEY_LOGSTEP = float(np.log(6.4) / 27.0)
_NORM_EPS = 1e-7


@dataclass(frozen=True, slots=True)
class TurnPrediction:
    """End-of-turn classification output from Smart Turn v3.2."""

    complete: bool
    probability: float
    latency_ms: float


def default_smart_turn_path() -> Path:
    """Resolve default cached path for ``smart-turn-v3.2-cpu.onnx``."""
    env_dir = os.environ.get("OPENDIVE_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser() / "models" / "smart_turn" / "smart-turn-v3.2-cpu.onnx"
    return Path.home() / ".cache" / "opendive" / "models" / "smart_turn" / "smart-turn-v3.2-cpu.onnx"


def _hz_to_mel_slaney(freq_hz: float) -> float:
    if freq_hz < _SLANEY_MIN_LOG_HZ:
        return freq_hz / _SLANEY_F_SP
    return _SLANEY_MIN_LOG_MEL + float(np.log(freq_hz / _SLANEY_MIN_LOG_HZ)) / _SLANEY_LOGSTEP


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    freqs = mels * _SLANEY_F_SP
    log_mask = mels >= _SLANEY_MIN_LOG_MEL
    freqs[log_mask] = _SLANEY_MIN_LOG_HZ * np.exp(
        _SLANEY_LOGSTEP * (mels[log_mask] - _SLANEY_MIN_LOG_MEL)
    )
    return freqs


@lru_cache(maxsize=4)
def _whisper_mel_filters(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
) -> np.ndarray:
    """Build an 80-bin Slaney-normalized mel filterbank matching WhisperFeatureExtractor."""
    fmin = 0.0
    fmax = sample_rate / 2.0
    mel_points = np.linspace(_hz_to_mel_slaney(fmin), _hz_to_mel_slaney(fmax), n_mels + 2)
    hz_points = _mel_to_hz_slaney(mel_points)
    fft_freqs = np.linspace(0.0, fmax, n_fft // 2 + 1)

    fdiff = np.diff(hz_points)
    ramps = hz_points[:, None] - fft_freqs[None, :]

    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for idx in range(n_mels):
        lower = -ramps[idx] / fdiff[idx]
        upper = ramps[idx + 2] / fdiff[idx + 1]
        weights[idx] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (hz_points[2 : n_mels + 2] - hz_points[:n_mels])
    weights *= enorm[:, None]
    return weights


@lru_cache(maxsize=4)
def _periodic_hann_window(n_fft: int = N_FFT) -> np.ndarray:
    """Return a periodic Hann window matching PyTorch/Whisper STFT."""
    indices = np.arange(n_fft, dtype=np.float64)
    return 0.5 - 0.5 * np.cos((2.0 * np.pi * indices) / n_fft)


def truncate_and_right_align(
    audio_f32: np.ndarray,
    max_samples: int = MAX_SAMPLES,
) -> np.ndarray:
    """Return exact ``max_samples`` 1-D float32 audio, strictly right-aligned.

    Shorter clips are left-padded with zeros; longer clips keep only the trailing
    ``max_samples`` samples so recent turn-ending speech always sits at the right edge.
    """
    arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
    if arr.size >= max_samples:
        return np.ascontiguousarray(arr[-max_samples:], dtype=np.float32)
    pad_left = max_samples - arr.size
    return np.pad(arr, (pad_left, 0), mode="constant", constant_values=0.0).astype(np.float32)


def zero_mean_unit_var_norm(audio_f32: np.ndarray) -> np.ndarray:
    """Normalize waveform to zero mean and unit variance (matching WhisperFeatureExtractor)."""
    arr = np.asarray(audio_f32, dtype=np.float32)
    mean = float(np.mean(arr))
    var = float(np.var(arr))
    return ((arr - mean) / float(np.sqrt(var + _NORM_EPS))).astype(np.float32)


def extract_whisper_log_mel(
    audio_f32: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Compute pure-NumPy 80-bin Slaney Whisper log-mel features of shape ``(1, 80, 800)``."""
    if sample_rate <= 0:
        msg = f"sample_rate must be positive, got {sample_rate}"
        raise ValueError(msg)

    target_samples = sample_rate * MAX_SECONDS
    aligned = truncate_and_right_align(audio_f32, max_samples=target_samples)
    normed = zero_mean_unit_var_norm(aligned)

    pad = N_FFT // 2
    padded = np.pad(normed.astype(np.float64), (pad, pad), mode="reflect")
    frames = sliding_window_view(padded, N_FFT)[::HOP_LENGTH][:-1]

    window = _periodic_hann_window(N_FFT)
    stft = np.fft.rfft(frames * window, axis=-1)
    magnitudes = (stft.real**2 + stft.imag**2).T

    mel_filters = _whisper_mel_filters(sample_rate=sample_rate, n_fft=N_FFT, n_mels=N_MELS)
    mel_spec = mel_filters @ magnitudes

    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, float(np.max(log_spec)) - 8.0)
    log_spec = (log_spec + 4.0) / 4.0

    return np.ascontiguousarray(log_spec[np.newaxis, :, :], dtype=np.float32)


def _create_ort_session(
    model_path: Path,
    *,
    intra_op_threads: int = 1,
    inter_op_threads: int = 1,
    enable_cpu_mem_arena: bool = False,
) -> Any:
    if not model_path.is_file():
        msg = f"Smart Turn v3.2 ONNX model not found: {model_path}"
        raise FileNotFoundError(msg)
    ort = importlib.import_module("onnxruntime")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_threads
    opts.inter_op_num_threads = inter_op_threads
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = enable_cpu_mem_arena
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


class SmartTurnV3:
    """CPU-only Smart Turn v3.2 end-of-turn endpoint predictor."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        session: Any = None,
        intra_op_threads: int = 1,
        inter_op_threads: int = 1,
        enable_cpu_mem_arena: bool = False,
    ) -> None:
        if session is not None:
            self._session = session
        else:
            resolved = Path(model_path) if model_path is not None else default_smart_turn_path()
            self._session = _create_ort_session(
                resolved,
                intra_op_threads=intra_op_threads,
                inter_op_threads=inter_op_threads,
                enable_cpu_mem_arena=enable_cpu_mem_arena,
            )

        inputs = self._session.get_inputs() if hasattr(self._session, "get_inputs") else []
        self._input_name: str = str(inputs[0].name) if inputs else "input_features"

    @property
    def input_name(self) -> str:
        """Name of the ONNX feature input tensor."""
        return self._input_name

    def predict_endpoint(
        self,
        audio_f32: np.ndarray,
        threshold: float = 0.5,
    ) -> TurnPrediction:
        """Predict whether the user has finished their turn.

        IMPORTANT: ``smart-turn-v3.2-cpu.onnx`` already applies sigmoid internally,
        so ``logits`` is returned directly as a probability in ``[0, 1]``.
        """
        started = time.perf_counter()
        features = extract_whisper_log_mel(audio_f32, sample_rate=SAMPLE_RATE)
        outputs = self._session.run(None, {self._input_name: features})
        prob = float(np.asarray(outputs[0], dtype=np.float32).reshape(-1)[0])
        latency_ms = (time.perf_counter() - started) * 1000.0
        return TurnPrediction(
            complete=prob >= threshold,
            probability=prob,
            latency_ms=latency_ms,
        )


__all__ = [
    "HOP_LENGTH",
    "MAX_SAMPLES",
    "MAX_SECONDS",
    "N_FFT",
    "N_FRAMES",
    "N_MELS",
    "SAMPLE_RATE",
    "SmartTurnV3",
    "TurnPrediction",
    "default_smart_turn_path",
    "extract_whisper_log_mel",
    "truncate_and_right_align",
    "zero_mean_unit_var_norm",
]
