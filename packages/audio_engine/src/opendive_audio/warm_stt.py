"""Warm local STT engines: resident ``whisper-server`` (127.0.0.1) + Moonshine hybrid streamer.

Eliminates the 4-8 s cold ``whisper-cli.exe`` model reload by keeping ``whisper-server``
resident on loopback ``127.0.0.1`` (zero redirects, zero proxies, zero temp files on disk)
and pairing Moonshine v2 ``.ort`` streaming for ``< 200 ms`` live partial captions and
real-time ``"thank you"`` early turn cutoff.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from opendive_audio.moonshine_stt import (
    SAMPLE_RATE,
    MoonshineTranscriberWrapper,
    chunk_to_float32,
    sanitize_keyterms,
)
from opendive_audio.whisper_stt import (
    NOISE_ONLY_RE,
    _search_dirs,
    find_whisper_cli_and_model,
)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def find_whisper_server_binary(override: Path | None = None) -> Path | None:
    """Locate ``whisper-server.exe`` / ``whisper-server`` next to whisper-cli or on PATH."""
    if override is not None and override.is_file():
        return override
    names = ("whisper-server.exe", "whisper-server") if sys.platform == "win32" else ("whisper-server",)
    for d in _search_dirs():
        for name in names:
            cand = d / name
            if cand.is_file():
                return cand
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def encode_wav_bytes(samples_f32: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode peak-normalized float32 mono PCM into in-memory 16-bit WAV bytes."""
    arr = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    peak = float(np.max(np.abs(arr)))
    if 1e-4 < peak < 0.25:
        gain = min(10.0, 0.75 / peak)
        arr = np.clip(arr * gain, -1.0, 1.0)
    else:
        arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class WarmWhisperServerTranscriber:
    """Persistent loopback ``whisper-server`` (127.0.0.1 only, zero per-utterance reload)."""

    def __init__(
        self,
        *,
        server_binary: Path | None = None,
        model_path: Path | None = None,
        base_url: str | None = None,
        language: str = "en",
        timeout_s: float = 15.0,
        sample_rate: int = SAMPLE_RATE,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.server_binary = server_binary or find_whisper_server_binary()
        if model_path is None:
            _, found_model = find_whisper_cli_and_model()
            model_path = found_model
        self.model_path = model_path
        self.language = (language or "en").strip()
        self.timeout_s = max(2.0, float(timeout_s))
        self.sample_rate = sample_rate
        self._external_url = (base_url or os.environ.get("OPENDIVE_WHISPER_SERVER_URL", "")).strip()
        if self._external_url and not (
            self._external_url.startswith("http://127.0.0.1:")
            or self._external_url.startswith("http://localhost:")
        ):
            raise ValueError("WarmWhisperServerTranscriber strictly allows loopback 127.0.0.1 only")

        self._port: int | None = None
        self._proc: subprocess.Popen[Any] | None = None
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._keyterms: list[str] = []
        self.last_debug: str = ""
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=self.timeout_s,
            follow_redirects=False,
            trust_env=False,
        )

    @property
    def is_available(self) -> bool:
        return bool(self._external_url) or (
            self.server_binary is not None
            and self.server_binary.is_file()
            and self.model_path is not None
            and self.model_path.is_file()
        )

    @property
    def inference_url(self) -> str:
        if self._external_url:
            base = self._external_url.rstrip("/")
            return base if base.endswith("/inference") else f"{base}/inference"
        if self._port is None:
            return ""
        return f"http://127.0.0.1:{self._port}/inference"

    def ensure_started(self, wait_s: float = 8.0) -> bool:
        """Start resident ``whisper-server`` on an ephemeral 127.0.0.1 port if not running."""
        if self._external_url:
            return True
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._port is not None:
                return True
            if self.server_binary is None or self.model_path is None:
                return False
            port = _pick_free_loopback_port()
            argv = [
                str(self.server_binary),
                "--host", "127.0.0.1",
                "--port", str(port),
                "-m", str(self.model_path),
                "-l", self.language or "en",
            ]
            kwargs: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if sys.platform == "win32":
                kwargs["creationflags"] = _CREATE_NO_WINDOW
            else:
                kwargs["start_new_session"] = True
            try:
                self._proc = subprocess.Popen(argv, **kwargs)
            except OSError as exc:
                self.last_debug = f"whisper_server_spawn_failed:{exc}"
                return False
            self._port = port

        deadline = time.monotonic() + max(0.5, wait_s)
        health_url = f"http://127.0.0.1:{self._port}/"
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                self.last_debug = f"whisper_server_exited:{self._proc.returncode}"
                return False
            try:
                resp = self._client.get(health_url, timeout=0.5)
                if resp.status_code < 500:
                    return True
            except Exception:
                pass
            time.sleep(0.1)
        self.last_debug = "whisper_server_startup_timeout"
        return False

    def set_keyterms(self, terms: Sequence[str]) -> None:
        self._keyterms = sanitize_keyterms(terms)[:24]

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        _ = sample_rate
        arr = chunk_to_float32(chunk)
        if arr.size:
            self._chunks.append(arr)

    def stop(self) -> None:
        self._chunks.clear()

    def close(self) -> None:
        self._chunks.clear()
        with self._lock:
            proc = self._proc
            self._proc = None
            self._port = None
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
        if self._owns_client:
            with contextlib.suppress(Exception):
                self._client.close()

    def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
        """Transcribe an in-memory float32 buffer against resident ``whisper-server``."""
        started = time.perf_counter()
        if samples.size < int(self.sample_rate * 0.12):
            self.last_debug = f"short_audio samples={samples.size}"
            return ("", (time.perf_counter() - started) * 1000.0)
        if not self.ensure_started():
            return ("", (time.perf_counter() - started) * 1000.0)
        wav_bytes = encode_wav_bytes(samples, sample_rate=self.sample_rate)
        if not wav_bytes:
            return ("", (time.perf_counter() - started) * 1000.0)

        data: dict[str, str] = {"response_format": "json"}
        if self.language:
            data["language"] = self.language
        try:
            resp = self._client.post(
                self.inference_url,
                files={"file": ("clip.wav", wav_bytes, "audio/wav")},
                data=data,
            )
            resp.raise_for_status()
            payload = resp.json()
            raw = str(payload.get("text") or "").strip() if isinstance(payload, dict) else ""
        except Exception as exc:
            self.last_debug = f"whisper_server_err:{exc}"
            return ("", (time.perf_counter() - started) * 1000.0)

        text = " ".join(raw.split())
        if not text or NOISE_ONLY_RE.match(text):
            self.last_debug = f"noise_filtered raw={raw!r}"
            return ("", (time.perf_counter() - started) * 1000.0)
        ms = (time.perf_counter() - started) * 1000.0
        self.last_debug = f"ok warm_whisper ms={ms:.0f} text={text!r}"
        return (text, ms)

    def finalize_stream(self) -> tuple[str, float]:
        if not self._chunks:
            self.last_debug = "empty_buffer"
            return ("", 0.0)
        audio = np.concatenate(self._chunks)
        self._chunks.clear()
        return self.transcribe_samples(audio)


class HybridStreamingTranscriber:
    """Combines Moonshine streaming partials (``<200 ms``) with an optional warm finalizer.

    While speaking, ``get_partial_text()`` returns instant Moonshine streaming captions so
    the HUD displays words live and detects ``"thank you"`` in real time. On finalize, if
    a fast warm finalizer (e.g. resident ``whisper-server``) is configured, it refines the
    buffered utterance; otherwise Moonshine's already-warm transcript is returned in ~15 ms.
    """

    def __init__(
        self,
        streamer: MoonshineTranscriberWrapper,
        *,
        finalizer: Any | None = None,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.streamer = streamer
        self.finalizer = finalizer
        self.sample_rate = sample_rate
        self._raw_chunks: list[np.ndarray] = []
        self.last_debug: str = ""

    def set_keyterms(self, terms: Sequence[str]) -> None:
        self.streamer.set_keyterms(terms)
        if self.finalizer is not None and hasattr(self.finalizer, "set_keyterms"):
            self.finalizer.set_keyterms(terms)

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        sr = self.sample_rate if sample_rate is None else sample_rate
        arr = chunk_to_float32(chunk)
        if arr.size == 0:
            return
        self.streamer.add_audio(arr, sr)
        if self.finalizer is not None:
            self._raw_chunks.append(arr)

    def get_partial_text(self) -> str:
        """Read the current live Moonshine streaming caption without stopping the stream."""
        return self.streamer.get_partial_text()

    def finalize_stream(self) -> tuple[str, float]:
        """Finalize stream: use warm finalizer if configured, falling back to Moonshine."""
        started = time.perf_counter()
        moonshine_text, moonshine_ms = self.streamer.finalize_stream()
        chunks = self._raw_chunks
        self._raw_chunks = []

        if self.finalizer is not None and chunks:
            audio = np.concatenate(chunks)
            if hasattr(self.finalizer, "transcribe_samples"):
                refined, fin_ms = self.finalizer.transcribe_samples(audio)
                if refined:
                    self.last_debug = f"hybrid_refined ms={fin_ms:.0f}"
                    return (refined, fin_ms)
        total_ms = (time.perf_counter() - started) * 1000.0
        self.last_debug = f"hybrid_moonshine ms={moonshine_ms:.0f}"
        return (moonshine_text, max(moonshine_ms, total_ms))

    def stop(self) -> None:
        self._raw_chunks.clear()
        self.streamer.stop()
        if self.finalizer is not None and hasattr(self.finalizer, "stop"):
            self.finalizer.stop()

    def close(self) -> None:
        self._raw_chunks.clear()
        self.streamer.close()
        if self.finalizer is not None and hasattr(self.finalizer, "close"):
            self.finalizer.close()


__all__ = [
    "HybridStreamingTranscriber",
    "WarmWhisperServerTranscriber",
    "encode_wav_bytes",
    "find_whisper_server_binary",
]
