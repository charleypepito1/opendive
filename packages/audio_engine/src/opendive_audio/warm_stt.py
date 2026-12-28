"""Warm local STT engines: bilingual ``whisper-server`` (MIT), optional ``Qwen3-ASR-0.6B`` (Apache-2.0), and Moonshine hybrid."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np

from opendive_audio import whisper_stt as _whisper_stt
from opendive_audio.moonshine_stt import (
    SAMPLE_RATE,
    MoonshineTranscriberWrapper,
    cache_models_root,
    chunk_to_float32,
    sanitize_keyterms,
)
from opendive_audio.whisper_stt import NOISE_ONLY_RE, build_whisper_initial_prompt

GpuBackend = Literal["auto", "cuda", "vulkan", "cpu"]
_VALID_GPU_BACKENDS: frozenset[str] = frozenset({"auto", "cuda", "vulkan", "cpu"})
_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
BILINGUAL_WHISPER_MODELS: tuple[str, ...] = (
    "ggml-large-v3-turbo-q5_0.bin", "ggml-large-v3-turbo-q8_0.bin", "ggml-large-v3-turbo.bin",
    "ggml-medium.bin", "ggml-small-q5_1.bin", "ggml-small.bin", "ggml-base-q5_1.bin", "ggml-base.bin",
)
ALLOWLISTED_STT_LICENSES: frozenset[str] = frozenset({"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"})
_DISALLOWED_MODEL_TOKENS: tuple[str, ...] = (
    "parakeet", "kyutai", "cc-by-4", "cc_by_4", "cc-by-nc", "noncommercial", "agpl", "gpl", "lgpl", "cpml",
)


def normalize_whisper_language(language: str | None) -> str:
    """Normalize language hint: ``auto``/``bilingual`` -> ``auto``; honor explicit ``en``/``fr``."""
    raw = (language or "").strip().lower()
    return "auto" if (not raw or raw in {"auto", "bilingual"}) else ("fr" if raw.startswith("fr") else ("en" if raw.startswith("en") else raw))


def is_allowlisted_stt_model_path(path: Path | str, *, license_spdx: str | None = None) -> bool:
    """Return True only when the model path & optional SPDX license satisfy MIT/Apache-2.0/BSD policy."""
    return (license_spdx is None or license_spdx in ALLOWLISTED_STT_LICENSES) and not any(tok in str(path).lower() for tok in _DISALLOWED_MODEL_TOKENS)


def find_whisper_server_binary(override: Path | None = None) -> Path | None:
    """Locate ``whisper-server`` across OpenDive, Homebrew (``/opt/homebrew/bin``, ``/usr/local/bin``), and PATH."""
    return _whisper_stt.find_whisper_server_binary(override=override)


def find_bilingual_whisper_model(
    search_dirs: Sequence[Path] | None = None, *, model_override: Path | None = None
) -> Path | None:
    """Prefer ``ggml-large-v3-turbo-q5_0.bin`` (MIT) for bilingual EN/fr-CA support."""
    if model_override is not None and model_override.is_file():
        if not is_allowlisted_stt_model_path(model_override, license_spdx="MIT"):
            raise ValueError(f"Disallowed STT model path: {model_override}")
        return model_override
    dirs = list(search_dirs) if search_dirs is not None else _whisper_stt._search_dirs()
    for mname in BILINGUAL_WHISPER_MODELS:
        for d in dirs:
            if (cand := d / mname).is_file() and not cand.name.lower().startswith("for-tests-") and is_allowlisted_stt_model_path(cand):
                return cand
    if search_dirs is None:
        _, fallback = _whisper_stt.find_whisper_cli_and_model()
        if fallback is not None and is_allowlisted_stt_model_path(fallback):
            return fallback
    return None


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _validate_non_silent(samples: np.ndarray, sample_rate: int) -> str | None:
    if samples.size < int(sample_rate * 0.12):
        return f"short_audio samples={samples.size}"
    return f"digital_silence_mic_permission samples={samples.size}" if float(np.max(np.abs(samples))) < 1e-6 else None


def encode_wav_bytes(samples_f32: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode peak-normalized float32 mono PCM into in-memory 16-bit WAV bytes."""
    arr = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    peak = float(np.max(np.abs(arr)))
    arr = np.clip(arr * min(10.0, 0.75 / peak), -1.0, 1.0) if 1e-4 < peak < 0.25 else np.clip(arr, -1.0, 1.0)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wf.writeframes((arr * 32767.0).astype(np.int16).tobytes())
    return buf.getvalue()


class _ChunkBufferMixin:
    _chunks: list[np.ndarray]
    last_debug: str

    def stop(self) -> None:
        self._chunks.clear()

    start_stream = stop

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        _ = sample_rate
        if (arr := chunk_to_float32(chunk)).size:
            self._chunks.append(arr)

    def feed_chunk(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        self.add_audio(chunk, sample_rate)

    def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
        raise NotImplementedError

    def finalize_stream(self) -> tuple[str, float]:
        if not self._chunks:
            self.last_debug = "empty_buffer"
            return ("", 0.0)
        audio = np.concatenate(self._chunks)
        self._chunks.clear()
        return self.transcribe_samples(audio)


class WarmWhisperServerTranscriber(_ChunkBufferMixin):
    """Persistent loopback ``whisper-server`` (127.0.0.1 only, bilingual ``language=auto`` default)."""

    def __init__(
        self, *, server_binary: Path | None = None, model_path: Path | None = None, base_url: str | None = None,
        language: str = "auto", gpu_backend: GpuBackend = "auto", timeout_s: float = 15.0,
        sample_rate: int = SAMPLE_RATE, http_client: httpx.Client | None = None,
    ) -> None:
        if gpu_backend not in _VALID_GPU_BACKENDS:
            raise ValueError(f"Unsupported gpu_backend={gpu_backend!r}; expected one of {sorted(_VALID_GPU_BACKENDS)}")
        self.server_binary = server_binary or find_whisper_server_binary()
        if model_path is not None and not is_allowlisted_stt_model_path(model_path, license_spdx="MIT"):
            raise ValueError(f"Disallowed Whisper model path: {model_path}")
        self.model_path = model_path if model_path is not None else find_bilingual_whisper_model()
        self.language = normalize_whisper_language(language)
        self.gpu_backend: GpuBackend = gpu_backend
        self.timeout_s, self.sample_rate = max(2.0, float(timeout_s)), sample_rate
        self._external_url = (base_url or os.environ.get("OPENDIVE_WHISPER_SERVER_URL", "")).strip()
        if self._external_url and not (
            self._external_url.startswith("http://127.0.0.1:") or self._external_url.startswith("http://localhost:")
        ):
            raise ValueError("WarmWhisperServerTranscriber strictly allows loopback 127.0.0.1 only")
        self._port: int | None = None
        self._proc: subprocess.Popen[Any] | None = None
        self._ready: bool = False
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._keyterms: list[str] = []
        self._focused_window: str | None = None
        self.last_debug: str = ""
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=self.timeout_s, follow_redirects=False, trust_env=False)

    @property
    def is_available(self) -> bool:
        return bool(self._external_url) or (
            self.server_binary is not None and self.server_binary.is_file()
            and self.model_path is not None and self.model_path.is_file()
        )

    @property
    def inference_url(self) -> str:
        if self._external_url:
            base = self._external_url.rstrip("/")
            return base if base.endswith("/inference") else f"{base}/inference"
        return f"http://127.0.0.1:{self._port}/inference" if self._port is not None else ""

    def build_server_argv(self, port: int) -> list[str]:
        """Build loopback ``whisper-server`` argv with language and GPU offload hints."""
        argv = [
            str(self.server_binary), "--host", "127.0.0.1", "--port", str(port),
            "-m", str(self.model_path), "-l", self.language, "-bo", "1", "-bs", "1", "-nf", "-nt",
        ]
        if self.gpu_backend == "cpu":
            argv.append("--no-gpu")
        elif self.gpu_backend in {"cuda", "vulkan"}:
            argv.append("--flash-attn")
        return argv

    def ensure_started(self, wait_s: float = 8.0) -> bool:
        """Start resident ``whisper-server`` on an ephemeral 127.0.0.1 port if not running."""
        if self._external_url:
            return True
        with self._lock:
            if self._ready and self._proc is not None and self._proc.poll() is None and self._port is not None:
                return True
            if self._proc is None or self._proc.poll() is not None or self._port is None:
                if self.server_binary is None or self.model_path is None:
                    return False
                self._ready, port = False, _pick_free_loopback_port()
                kwargs: dict[str, Any] = {
                    "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
                    "cwd": str(self.server_binary.parent),
                    **({"creationflags": _CREATE_NO_WINDOW} if sys.platform == "win32" else {"start_new_session": True}),
                }
                try:
                    self._proc = subprocess.Popen(self.build_server_argv(port), **kwargs)
                except OSError as exc:
                    self.last_debug = f"whisper_server_spawn_failed:{exc}"
                    return False
                self._port = port
        deadline, health_url = time.monotonic() + max(0.5, wait_s), f"http://127.0.0.1:{self._port}/"
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                self._ready, self.last_debug = False, f"whisper_server_exited:{self._proc.returncode}"
                return False
            with contextlib.suppress(Exception):
                if self._client.get(health_url, timeout=0.5).status_code < 500:
                    self._ready = True
                    return True
            time.sleep(0.1)
        self.last_debug = "whisper_server_startup_timeout"
        self.close()
        return False

    def set_keyterms(self, terms: Sequence[str]) -> None:
        self._keyterms = sanitize_keyterms(terms)[:40]

    def set_focused_window(self, title: str | None) -> None:
        self._focused_window = " ".join((title or "").strip().split()) or None

    def _signal_proc_group(self, proc: subprocess.Popen[Any], sig: int) -> bool:
        killpg = getattr(os, "killpg", None) if os.name == "posix" else None
        getpgid = getattr(os, "getpgid", None) if os.name == "posix" else None
        if not (callable(killpg) and callable(getpgid)):
            return False
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            killpg(getpgid(proc.pid), sig)
        return True

    def close(self) -> None:
        self._chunks.clear()
        with self._lock:
            proc, self._proc, self._port, self._ready = self._proc, None, None, False
        if proc is not None and proc.poll() is None:
            if not self._signal_proc_group(proc, signal.SIGTERM):
                with contextlib.suppress(OSError):
                    proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._signal_proc_group(proc, signal.SIGKILL)
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=1.0)
        if self._owns_client:
            with contextlib.suppress(Exception):
                self._client.close()

    def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
        """Transcribe an in-memory float32 buffer against resident ``whisper-server``."""
        started = time.perf_counter()
        if (err := _validate_non_silent(samples, self.sample_rate)) is not None:
            self.last_debug = err
            return ("", (time.perf_counter() - started) * 1000.0)
        if not self.ensure_started() or not (wav_bytes := encode_wav_bytes(samples, sample_rate=self.sample_rate)):
            return ("", (time.perf_counter() - started) * 1000.0)
        form_data: dict[str, str] = {"response_format": "json", "language": self.language, "temperature": "0.0", "no_context": "true"}
        if self._keyterms or self._focused_window:
            form_data["prompt"] = build_whisper_initial_prompt(self._keyterms, focused_window=self._focused_window)
        try:
            resp = self._client.post(
                self.inference_url, files={"file": ("clip.wav", wav_bytes, "audio/wav")}, data=form_data,
            )
            resp.raise_for_status()
            payload = resp.json()
            raw = str(payload.get("text") or "").strip() if isinstance(payload, dict) else ""
        except Exception as exc:
            self.last_debug = f"whisper_server_err:{exc}"
            return ("", (time.perf_counter() - started) * 1000.0)
        text, ms = " ".join(raw.split()), (time.perf_counter() - started) * 1000.0
        if not text or NOISE_ONLY_RE.match(text):
            self.last_debug = f"noise_filtered raw={raw!r}"
            return ("", ms)
        self.last_debug = f"ok warm_whisper lang={self.language} ms={ms:.0f} text={text!r}"
        return (text, ms)


class SherpaQwen3AsrTranscriber(_ChunkBufferMixin):
    """Optional Apache-2.0 ``Qwen3-ASR-0.6B`` adapter via lazily imported ``sherpa-onnx`` int8."""

    def __init__(
        self, *, model_dir: Path | str | None = None, license_spdx: str = "Apache-2.0",
        provider: Literal["cpu", "cuda", "auto"] = "cpu", num_threads: int = 1,
        sample_rate: int = SAMPLE_RATE, recognizer: Any | None = None,
    ) -> None:
        if license_spdx not in ALLOWLISTED_STT_LICENSES:
            raise ValueError(
                f"SherpaQwen3AsrTranscriber rejects non-allowlisted license {license_spdx!r} "
                f"(allowed: {sorted(ALLOWLISTED_STT_LICENSES)})"
            )
        resolved = Path(model_dir) if model_dir is not None else (cache_models_root() / "qwen3-asr-0.6b-int8")
        if not is_allowlisted_stt_model_path(resolved, license_spdx=license_spdx) or "qwen3" not in str(resolved).lower():
            raise ValueError(f"SherpaQwen3AsrTranscriber only allows Apache-2.0 Qwen3-ASR model paths, got: {resolved}")
        self.model_dir, self.license_spdx, self.provider = resolved, license_spdx, provider
        self.num_threads, self.sample_rate = max(1, int(num_threads)), sample_rate
        self._recognizer: Any | None = recognizer
        self._chunks: list[np.ndarray] = []
        self.last_debug: str = ""

    def is_available(self) -> bool:
        """Return True iff ``sherpa_onnx`` is importable (or injected) and int8 Qwen3-ASR files exist."""
        if self._recognizer is not None:
            return True
        if importlib.util.find_spec("sherpa_onnx") is None or not self.model_dir.is_dir():
            return False
        has_tokens = (self.model_dir / "tokens.txt").is_file() or any(self.model_dir.glob("*vocab*.json"))
        return has_tokens and (any(self.model_dir.glob("*int8*.onnx")) or any(self.model_dir.glob("*.onnx")))

    def _ensure_recognizer(self) -> Any | None:
        if self._recognizer is not None:
            return self._recognizer
        if not self.is_available():
            self.last_debug = "sherpa_qwen3_unavailable"
            return None
        try:
            sherpa = importlib.import_module("sherpa_onnx")
            onnx_files = sorted(self.model_dir.glob("*int8*.onnx")) or sorted(self.model_dir.glob("*.onnx"))
            factory = getattr(sherpa.OfflineRecognizer, "from_qwen3_asr", None) or sherpa.OfflineRecognizer.from_sense_voice
            self._recognizer = factory(
                model=str(onnx_files[0]), tokens=str(self.model_dir / "tokens.txt"),
                num_threads=self.num_threads, provider=self.provider,
            )
            return self._recognizer
        except Exception as exc:
            self.last_debug = f"sherpa_qwen3_init_err:{exc}"
            return None

    def set_keyterms(self, terms: Sequence[str]) -> None:
        _ = terms

    def close(self) -> None:
        self._chunks.clear()
        self._recognizer = None

    def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
        started = time.perf_counter()
        if (err := _validate_non_silent(samples, self.sample_rate)) is not None:
            self.last_debug = err
            return ("", (time.perf_counter() - started) * 1000.0)
        if (rec := self._ensure_recognizer()) is None:
            return ("", (time.perf_counter() - started) * 1000.0)
        try:
            stream = rec.create_stream()
            stream.accept_waveform(self.sample_rate, np.asarray(samples, dtype=np.float32))
            rec.decode_stream(stream)
            raw = str(getattr(getattr(stream, "result", None), "text", "") or "").strip()
        except Exception as exc:
            self.last_debug = f"sherpa_qwen3_err:{exc}"
            return ("", (time.perf_counter() - started) * 1000.0)
        text, ms = " ".join(raw.split()), (time.perf_counter() - started) * 1000.0
        if not text or NOISE_ONLY_RE.match(text):
            self.last_debug = f"noise_filtered raw={raw!r}"
            return ("", ms)
        self.last_debug = f"ok sherpa_qwen3 ms={ms:.0f} text={text!r}"
        return (text, ms)


class HybridStreamingTranscriber:
    """Combines Moonshine streaming partials (``<200 ms``) with an optional warm finalizer."""

    def __init__(
        self, streamer: MoonshineTranscriberWrapper, *, finalizer: Any | None = None, sample_rate: int = SAMPLE_RATE
    ) -> None:
        self.streamer, self.finalizer, self.sample_rate = streamer, finalizer, sample_rate
        self._raw_chunks: list[np.ndarray] = []
        self.last_debug: str = ""

    def set_keyterms(self, terms: Sequence[str]) -> None:
        self.streamer.set_keyterms(terms)
        if self.finalizer is not None and hasattr(self.finalizer, "set_keyterms"):
            self.finalizer.set_keyterms(terms)

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        if (arr := chunk_to_float32(chunk)).size == 0:
            return
        self.streamer.add_audio(arr, self.sample_rate if sample_rate is None else sample_rate)
        if self.finalizer is not None:
            self._raw_chunks.append(arr)

    def get_partial_text(self) -> str:
        return self.streamer.get_partial_text()

    def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
        """Transcribe a detached float32 buffer via the warm finalizer (or streamer fallback)."""
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return ("", 0.0)
        fn: Any = getattr(self.finalizer, "transcribe_samples", None) if self.finalizer is not None else None
        if callable(fn):
            fin_res: Any = fn(audio)
            if fin_res[0]:
                self.last_debug = f"hybrid_refined ms={float(fin_res[1]):.0f}"
                return (str(fin_res[0]), float(fin_res[1]))
        s_fn: Any = getattr(self.streamer, "transcribe_samples", None)
        if callable(s_fn):
            res: Any = s_fn(audio)
            return (str(res[0]), float(res[1]))
        self.streamer.stop()
        self.streamer.add_audio(audio, self.sample_rate)
        return self.streamer.finalize_stream()

    def finalize_stream(self) -> tuple[str, float]:
        started = time.perf_counter()
        moonshine_text, moonshine_ms = self.streamer.finalize_stream()
        chunks, self._raw_chunks = self._raw_chunks, []
        if self.finalizer is not None and chunks and hasattr(self.finalizer, "transcribe_samples"):
            refined, fin_ms = self.finalizer.transcribe_samples(np.concatenate(chunks))
            if refined:
                self.last_debug = f"hybrid_refined ms={fin_ms:.0f}"
                return (refined, fin_ms)
        self.last_debug = f"hybrid_moonshine ms={moonshine_ms:.0f}"
        return (moonshine_text, max(moonshine_ms, (time.perf_counter() - started) * 1000.0))

    def _teardown(self, method: str) -> None:
        self._raw_chunks.clear()
        getattr(self.streamer, method)()
        if self.finalizer is not None and hasattr(self.finalizer, method):
            getattr(self.finalizer, method)()

    def stop(self) -> None:
        self._teardown("stop")

    def close(self) -> None:
        self._teardown("close")


__all__ = [
    "ALLOWLISTED_STT_LICENSES", "BILINGUAL_WHISPER_MODELS", "GpuBackend", "HybridStreamingTranscriber",
    "SherpaQwen3AsrTranscriber", "WarmWhisperServerTranscriber", "encode_wav_bytes",
    "find_bilingual_whisper_model", "find_whisper_server_binary", "is_allowlisted_stt_model_path",
    "normalize_whisper_language",
]
