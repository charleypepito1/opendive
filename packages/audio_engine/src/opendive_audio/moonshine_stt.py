"""Moonshine streaming `.ort` STT wrapper and optional user `.onnx` wake-word detector."""

from __future__ import annotations

import importlib
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from opendive_protocol.config import AudioConfig

SAMPLE_RATE = 16000
MoonshineArchName = Literal["small_streaming", "tiny_streaming"]
_ALLOWED_MOONSHINE_ARCHS: frozenset[str] = frozenset({"small_streaming", "tiny_streaming"})


def cache_models_root() -> Path:
    """Resolve the OpenDive cached models root respecting ``OPENDIVE_CACHE_DIR``."""
    env_dir = os.environ.get("OPENDIVE_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser() / "models"
    return Path.home() / ".cache" / "opendive" / "models"


def default_moonshine_model_dir(arch: MoonshineArchName = "small_streaming") -> Path:
    """Resolve default cached ``.ort`` directory for the pinned Moonshine streaming arch."""
    slug = "small-streaming-en" if arch == "small_streaming" else "tiny-streaming-en"
    return cache_models_root() / "moonshine" / slug


def chunk_to_float32(chunk: np.ndarray) -> np.ndarray:
    """Normalize a 1-D ``int16`` or ``float32`` chunk to contiguous ``float32`` in [-1, 1]."""
    arr = np.asarray(chunk)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D audio chunk, got shape {arr.shape}")
    if arr.dtype == np.int16:
        return np.ascontiguousarray(arr.astype(np.float32) / 32768.0, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def create_cpu_ort_session(
    model_path: Path,
    *,
    intra_op_threads: int = 1,
    inter_op_threads: int = 1,
    enable_cpu_mem_arena: bool = False,
) -> Any:
    """Create a single-threaded CPU ORT session obeying Gate-S arena/thread invariants."""
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model file not found: {model_path}")
    ort = importlib.import_module("onnxruntime")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_threads
    opts.inter_op_num_threads = inter_op_threads
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = enable_cpu_mem_arena
    return ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def validate_moonshine_model_dir(model_dir: Path) -> None:
    """Validate that a Moonshine directory contains ``.ort`` files and is not ``.onnx``-only."""
    if not model_dir.is_dir():
        raise ValueError(f"Moonshine model directory not found: {model_dir}")
    if not list(model_dir.glob("*.ort")):
        if list(model_dir.glob("*.onnx")):
            raise ValueError(
                f"Moonshine directory '{model_dir}' has .onnx files without required .ort files"
            )
        raise ValueError(f"Moonshine directory '{model_dir}' is missing required .ort model files")


def sanitize_keyterms(terms: Sequence[str]) -> list[str]:
    """Strip commas, collapse whitespace, and deduplicate keyterms for Moonshine."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in terms:
        norm = " ".join(raw.replace(",", " ").strip().split())
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            cleaned.append(norm)
    return cleaned


def _extract_transcript_text(transcript: Any) -> str:
    if transcript is None:
        return ""
    if isinstance(transcript, str):
        return transcript.strip()
    lines = getattr(transcript, "lines", None)
    if lines is not None:
        return " ".join(s for line in lines if (s := str(getattr(line, "text", "")).strip()))
    return str(transcript).strip()


class MoonshineTranscriberWrapper:
    """Wrapper around ``moonshine_voice.Transcriber`` pinned to ``SMALL_STREAMING`` / ``TINY_STREAMING``."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        *,
        audio_cfg: AudioConfig | None = None,
        arch: str | None = None,
        keyterm_boost: float | None = None,
        update_interval: float = 0.16,
        sample_rate: int = SAMPLE_RATE,
        backend: Any = None,
    ) -> None:
        cfg = audio_cfg or AudioConfig()
        resolved_arch = (arch or cfg.moonshine_arch).strip().lower()
        if resolved_arch not in _ALLOWED_MOONSHINE_ARCHS:
            raise ValueError(
                f"Unsupported Moonshine arch '{resolved_arch}'; "
                "expected 'small_streaming' or 'tiny_streaming'"
            )
        self.arch_name: MoonshineArchName = (
            "tiny_streaming" if resolved_arch == "tiny_streaming" else "small_streaming"
        )
        self.keyterm_boost = float(cfg.keyterm_boost if keyterm_boost is None else keyterm_boost)
        self.sample_rate = sample_rate
        self.options: dict[str, str] = {"keyterm_boost": str(self.keyterm_boost)}
        self._keyterms: list[str] = []
        self._stream_active = False

        resolved_dir = Path(model_dir) if model_dir is not None else None
        if resolved_dir is not None:
            validate_moonshine_model_dir(resolved_dir)

        if backend is not None:
            self._backend = backend
            self.model_arch: Any = self.arch_name
            return

        target_dir = resolved_dir or default_moonshine_model_dir(self.arch_name)
        validate_moonshine_model_dir(target_dir)
        mv = importlib.import_module("moonshine_voice")
        enum_arch = (
            mv.ModelArch.TINY_STREAMING
            if self.arch_name == "tiny_streaming"
            else mv.ModelArch.SMALL_STREAMING
        )
        self.model_arch = enum_arch
        self._backend = mv.Transcriber(
            model_path=str(target_dir),
            model_arch=enum_arch,
            update_interval=update_interval,
            options=dict(self.options),
        )

    @property
    def keyterms(self) -> tuple[str, ...]:
        return tuple(self._keyterms)

    def set_keyterms(self, terms: Sequence[str]) -> None:
        """Sanitize (stripping commas) and dynamically push keyterms to Moonshine."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            import threading

            lock = self._lock = threading.RLock()
        with lock:
            cleaned = sanitize_keyterms(terms)
            self._keyterms = cleaned
            if hasattr(self._backend, "set_keyterms"):
                self._backend.set_keyterms(cleaned)

    def start(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            import threading

            lock = self._lock = threading.RLock()
        with lock:
            if not self._stream_active and hasattr(self._backend, "start"):
                self._backend.start()
            self._stream_active = True

    def stop(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            import threading

            lock = self._lock = threading.RLock()
        with lock:
            if self._stream_active and hasattr(self._backend, "stop"):
                self._backend.stop()
            self._stream_active = False

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        """Stream float32 samples into ``Transcriber.add_audio(chunk, 16000)``."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            import threading

            lock = self._lock = threading.RLock()
        with lock:
            sr = self.sample_rate if sample_rate is None else sample_rate
            if not self._stream_active:
                self.start()
            self._backend.add_audio(chunk_to_float32(chunk).tolist(), sr)

    def get_partial_text(self) -> str:
        """Read current streaming partial transcript without stopping the active stream."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            import threading

            lock = self._lock = threading.RLock()
        with lock:
            if not self._stream_active or not hasattr(self._backend, "update_transcription"):
                return ""
            try:
                transcript = self._backend.update_transcription()
            except Exception:
                return ""
            return _extract_transcript_text(transcript)

    def finalize_stream(self) -> tuple[str, float]:
        """Pull final transcript, stop the stream, and return ``(text, stt_ms)``."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            import threading

            lock = self._lock = threading.RLock()
        with lock:
            started = time.perf_counter()
            transcript = self._backend.update_transcription()
            self.stop()
            return _extract_transcript_text(transcript), (time.perf_counter() - started) * 1000.0

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            import threading

            lock = self._lock = threading.RLock()
        with lock:
            self.stop()
            if hasattr(self._backend, "close"):
                self._backend.close()


class OptionalWakeWordDetector:
    """User-supplied custom ``.onnx`` wake-word detector (disabled by default; zero bundled weights)."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        threshold: float = 0.5,
        session: Any = None,
        enable_cpu_mem_arena: bool = False,
    ) -> None:
        self.threshold = threshold
        self._session: Any = None
        self._input_name = "input"
        if session is not None:
            self._session = session
        elif model_path is not None and str(model_path).strip():
            resolved = Path(model_path).expanduser()
            if resolved.suffix.lower() != ".onnx":
                raise ValueError(f"Wake-word model must be an .onnx file, got: {resolved}")
            self._session = create_cpu_ort_session(
                resolved,
                intra_op_threads=1,
                inter_op_threads=1,
                enable_cpu_mem_arena=enable_cpu_mem_arena,
            )
        if self._session is not None and hasattr(self._session, "get_inputs"):
            inputs = self._session.get_inputs()
            if inputs:
                self._input_name = str(inputs[0].name)

    @property
    def enabled(self) -> bool:
        return self._session is not None

    def process_chunk(self, chunk: np.ndarray) -> bool:
        """Score an audio chunk against the user wake-word model; returns ``False`` when unset."""
        if self._session is None:
            return False
        samples = chunk_to_float32(chunk)[np.newaxis, :]
        outputs = self._session.run(None, {self._input_name: samples})
        return float(np.asarray(outputs[0], dtype=np.float32).reshape(-1)[0]) >= self.threshold


__all__ = [
    "SAMPLE_RATE",
    "MoonshineArchName",
    "MoonshineTranscriberWrapper",
    "OptionalWakeWordDetector",
    "cache_models_root",
    "chunk_to_float32",
    "create_cpu_ort_session",
    "default_moonshine_model_dir",
    "sanitize_keyterms",
    "validate_moonshine_model_dir",
]
