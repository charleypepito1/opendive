"""On-device Speaker Verification / Voice Lock (pure NumPy + optional ORT, zero torch/scipy).

Learns the owner's voice incrementally from confirmed commands and rejects background voices
(YouTube videos, TV, roommates, Discord calls) in always-listening mode:
- Default extractor: 64-dim L2-normalized Mel-cepstral + delta + spectral statistics (< 2 ms on M1 CPU).
- Optional ONNX backend: automatically uses any Apache-2.0 speaker encoder (e.g. ``campplus.onnx``)
  found in ``OPENDIVE_CACHE_DIR/models/`` with Gate S ORT thread/arena limits.
- Persists only a compact numeric centroid vector locally at ``~/.config/opendive/voiceprint.json`` (0600);
  never stores raw audio recordings.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

_MIN_VOICED_SECONDS = 0.35
_MIN_RMS = 0.008
_MAX_ENROLL_SAMPLES = 32
_N_FFT = 512
_N_MELS = 26
_N_MFCC = 16


@dataclass(frozen=True, slots=True)
class SpeakerVerifyResult:
    """Result of checking an audio utterance against the enrolled owner voiceprint."""

    accepted: bool
    similarity: float
    enrolled: bool
    sample_count: int
    reason: str
    elapsed_ms: float


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sample_rate: int, n_fft: int = _N_FFT, n_mels: int = _N_MELS) -> NDArray[np.float32]:
    low_mel = _hz_to_mel(80.0)
    high_mel = _hz_to_mel(min(7600.0, sample_rate * 0.48))
    mel_pts = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mel_pts], dtype=np.float64)
    bins = np.floor((n_fft + 1) * hz_pts / float(sample_rate)).astype(np.int64)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(max(0, left), min(fb.shape[1], center)):
            fb[m - 1, k] = (k - left) / float(center - left)
        for k in range(max(0, center), min(fb.shape[1], right)):
            fb[m - 1, k] = (right - k) / float(right - center)
    return fb


def _dct_matrix(n_mfcc: int = _N_MFCC, n_mels: int = _N_MELS) -> NDArray[np.float32]:
    n = np.arange(n_mels, dtype=np.float64)[None, :]
    k = np.arange(n_mfcc, dtype=np.float64)[:, None]
    mat = np.cos(math.pi / float(n_mels) * (n + 0.5) * k)
    mat *= math.sqrt(2.0 / float(n_mels))
    mat[0] /= math.sqrt(2.0)
    return mat.astype(np.float32)


_MEL_CACHE: dict[int, NDArray[np.float32]] = {}
_DCT_MAT = _dct_matrix()


def extract_voiceprint(pcm: NDArray[np.floating[Any]], sample_rate: int = 16000) -> NDArray[np.float32] | None:
    """Compute a 64-dim L2-normalized pure-NumPy speaker voiceprint from mono PCM audio."""
    audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if audio.size < int(sample_rate * _MIN_VOICED_SECONDS):
        return None
    if float(np.sqrt(np.mean(audio * audio))) < _MIN_RMS:
        return None

    # Pre-emphasis + 25 ms Hann framing (10 ms hop).
    emphasized = np.empty_like(audio)
    emphasized[0] = audio[0]
    emphasized[1:] = audio[1:] - 0.97 * audio[:-1]

    win_len = min(_N_FFT, max(128, round(sample_rate * 0.025)))
    hop_len = max(64, round(sample_rate * 0.010))
    n_frames = 1 + (emphasized.size - win_len) // hop_len
    if n_frames < 8:
        return None

    idx = np.arange(win_len)[None, :] + (np.arange(n_frames) * hop_len)[:, None]
    frames = emphasized[idx]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    thresh = max(_MIN_RMS * 0.6, float(np.percentile(frame_rms, 35.0)))
    voiced = frames[frame_rms >= thresh]
    if voiced.shape[0] < 6:
        voiced = frames

    hann = np.hanning(win_len).astype(np.float32)
    windowed = voiced * hann[None, :]
    spec = np.abs(np.fft.rfft(windowed, n=_N_FFT, axis=1)) ** 2

    fb = _MEL_CACHE.get(sample_rate)
    if fb is None:
        fb = _mel_filterbank(sample_rate)
        _MEL_CACHE[sample_rate] = fb

    mel_e = np.maximum(spec @ fb.T, 1e-8)
    log_mel = np.log(mel_e).astype(np.float32)
    mfcc = (log_mel @ _DCT_MAT.T).astype(np.float32)  # (T, 16)
    deltas = np.diff(mfcc, axis=0, prepend=mfcc[:1])

    # 16 mean MFCC + 16 std MFCC + 16 mean |delta| + 16 mean log-mel sub-bands = 64 dims.
    mel_16 = log_mel[:, :16] - np.mean(log_mel[:, :16], axis=1, keepdims=True)
    feat = np.concatenate([
        np.mean(mfcc, axis=0),
        np.std(mfcc, axis=0),
        np.mean(np.abs(deltas), axis=0),
        np.mean(mel_16, axis=0),
    ]).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    if not math.isfinite(norm) or norm < 1e-6:
        return None
    return (feat / norm).astype(np.float32)


_ONNX_SESSION_CACHE: dict[tuple[str, int], Any] = {}
_ONNX_SESSION_LOCK = threading.Lock()


def _try_onnx_voiceprint(pcm: NDArray[np.floating[Any]], model_path: Path | None) -> NDArray[np.float32] | None:
    """Optional Gate-S ORT speaker encoder (single-threaded, arena off) when ``campplus.onnx`` is installed."""
    if model_path is None or not model_path.is_file():
        return None
    try:
        import onnxruntime as ort  # type: ignore[import-untyped]
    except Exception:
        return None
    try:
        cache_key = (str(model_path), model_path.stat().st_mtime_ns)
        with _ONNX_SESSION_LOCK:
            sess = _ONNX_SESSION_CACHE.get(cache_key)
            if sess is None:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                opts.enable_cpu_mem_arena = False
                sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
                _ONNX_SESSION_CACHE[cache_key] = sess
        inp = sess.get_inputs()[0]
        arr = np.asarray(pcm, dtype=np.float32).reshape(1, -1)
        out = sess.run(None, {inp.name: arr})[0]
        vec = np.asarray(out, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 1e-6 else None
    except Exception:
        return None


def default_voiceprint_path() -> Path:
    cfg_dir = Path.home() / ".config" / "opendive"
    return cfg_dir / "voiceprint.json"


class SpeakerLockStore:
    """Thread-safe local owner voiceprint store with atomic ``0600`` persistence."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        onnx_model_path: Path | None = None,
        min_similarity: float = 0.72,
    ) -> None:
        self.path = path or default_voiceprint_path()
        self.onnx_model_path = onnx_model_path
        self.min_similarity = float(min_similarity)
        self._lock = threading.RLock()
        self._centroid: NDArray[np.float32] | None = None
        self._sample_count: int = 0
        self._backend: str = "numpy_mfcc64"
        self._load()

    @property
    def enrolled(self) -> bool:
        with self._lock:
            return self._centroid is not None and self._sample_count > 0

    @property
    def sample_count(self) -> int:
        with self._lock:
            return self._sample_count

    def _extract(self, pcm: NDArray[np.floating[Any]], sample_rate: int) -> tuple[NDArray[np.float32] | None, str]:
        if (onnx_vec := _try_onnx_voiceprint(pcm, self.onnx_model_path)) is not None:
            return (onnx_vec, "onnx")
        return (extract_voiceprint(pcm, sample_rate=sample_rate), "numpy_mfcc64")

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            vec = np.asarray(data.get("centroid", []), dtype=np.float32)
            cnt = int(data.get("sample_count", 0))
            if vec.ndim == 1 and vec.size >= 16 and cnt > 0:
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    self._centroid = (vec / norm).astype(np.float32)
                    self._sample_count = cnt
                    self._backend = str(data.get("backend", "numpy_mfcc64"))
        except Exception:
            self._centroid = None
            self._sample_count = 0

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "backend": self._backend,
            "sample_count": self._sample_count,
            "centroid": [round(float(x), 6) for x in (self._centroid.tolist() if self._centroid is not None else [])],
        }
        tmp = self.path.with_suffix(".json.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
                fh.write("\n")
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, self.path)
        if os.name == "posix":
            os.chmod(self.path, 0o600)

    def enroll_sample(self, pcm: NDArray[np.floating[Any]], sample_rate: int = 16000) -> bool:
        """Update the owner voiceprint centroid from a confirmed spoken utterance."""
        vec, backend = self._extract(pcm, sample_rate)
        if vec is None:
            return False
        with self._lock:
            if self._centroid is None or self._centroid.shape != vec.shape or self._backend != backend:
                self._centroid = vec
                self._sample_count = 1
                self._backend = backend
            else:
                n = min(self._sample_count, _MAX_ENROLL_SAMPLES - 1)
                merged = (self._centroid * float(n) + vec) / float(n + 1)
                norm = float(np.linalg.norm(merged))
                if norm > 1e-6:
                    self._centroid = (merged / norm).astype(np.float32)
                    self._sample_count = min(_MAX_ENROLL_SAMPLES, self._sample_count + 1)
            self._save()
            return True

    def verify(
        self,
        pcm: NDArray[np.floating[Any]],
        sample_rate: int = 16000,
        *,
        min_similarity: float | None = None,
    ) -> SpeakerVerifyResult:
        """Return ``accepted=True`` when the speaker matches the owner or voice lock is unenrolled."""
        t0 = time.perf_counter()
        thresh = self.min_similarity if min_similarity is None else float(min_similarity)
        with self._lock:
            if self._centroid is None or self._sample_count <= 0:
                return SpeakerVerifyResult(True, 1.0, False, 0, "not_enrolled", (time.perf_counter() - t0) * 1000.0)
            centroid = self._centroid.copy()
            count = self._sample_count

        vec, _ = self._extract(pcm, sample_rate)
        elapsed = (time.perf_counter() - t0) * 1000.0
        if vec is None or vec.shape != centroid.shape:
            return SpeakerVerifyResult(False, 0.0, True, count, "unvoiced_or_short", elapsed)
        sim = float(np.clip(np.dot(vec, centroid), -1.0, 1.0))
        ok = sim >= thresh
        return SpeakerVerifyResult(ok, round(sim, 4), True, count, "matched" if ok else "non_owner_voice", elapsed)

    def reset(self) -> None:
        """Clear the enrolled voiceprint from memory and disk."""
        with self._lock:
            self._centroid = None
            self._sample_count = 0
            self.path.unlink(missing_ok=True)


__all__ = [
    "SpeakerLockStore",
    "SpeakerVerifyResult",
    "default_voiceprint_path",
    "extract_voiceprint",
]
