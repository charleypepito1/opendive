"""Local ``whisper.cpp`` (``whisper-cli``) STT backend — same high-accuracy engine as Switchboard.

Auto-discovers ``whisper-cli`` / ``whisper-cli.exe`` and GGML models (preferring
``ggml-large-v3-turbo-q5_0.bin`` -> ``ggml-small.en.bin`` -> ``ggml-base.en.bin``)
from OpenDive's cache, PATH, and existing local voice installs (such as Switchboard's
``%LOCALAPPDATA%\\Switchboard\\voice`` on Windows). Zero extra Python dependencies,
MIT-compatible, zero idle RAM between utterances.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from opendive_audio.moonshine_stt import (
    SAMPLE_RATE,
    cache_models_root,
    chunk_to_float32,
    sanitize_keyterms,
)

PREFERRED_WHISPER_MODELS: tuple[str, ...] = (
    "ggml-large-v3-turbo-q5_0.bin",
    "ggml-large-v3-turbo-q8_0.bin",
    "ggml-large-v3-turbo.bin",
    "ggml-small.en.bin",
    "ggml-small.bin",
    "ggml-base.en.bin",
    "ggml-base.bin",
)

NOISE_ONLY_RE = re.compile(
    r"^(?:\s*(?:\[(?:blank_audio|silence|music|applause|laughter|inaudible|no_speech|noise|\s*)\]"
    r"|\((?:silence|music|applause|laughter|inaudible|blank audio)\)"
    r"|you|thank you\.?|thanks for watching\.?)\s*)+$",
    re.IGNORECASE,
)


def _search_dirs() -> list[Path]:
    dirs: list[Path] = [cache_models_root() / "whisper"]
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            dirs.append(Path(local_app) / "Switchboard" / "voice")
            dirs.append(Path(local_app) / "whisper.cpp")
    elif sys.platform == "darwin":
        dirs.extend(
            (
                Path.home() / "Library" / "Application Support" / "Switchboard" / "voice",
                Path.home() / ".local" / "share" / "whisper",
                Path("/opt/homebrew/share/whisper-cpp"),
            )
        )
    else:
        dirs.append(Path.home() / ".local" / "share" / "whisper")
    return dirs


def find_whisper_cli_and_model(
    *,
    binary_override: Path | None = None,
    model_override: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate ``whisper-cli`` executable and best available GGML Whisper model."""
    exe_names = ("whisper-cli.exe", "whisper-cli", "main.exe") if sys.platform == "win32" else ("whisper-cli", "whisper-cpp")

    binary: Path | None = binary_override if (binary_override and binary_override.is_file()) else None
    if binary is None:
        for d in _search_dirs():
            for name in exe_names:
                cand = d / name
                if cand.is_file():
                    binary = cand
                    break
            if binary is not None:
                break
    if binary is None:
        for name in exe_names:
            found = shutil.which(name)
            if found:
                binary = Path(found)
                break

    model: Path | None = model_override if (model_override and model_override.is_file()) else None
    if model is None:
        for d in _search_dirs():
            if not d.is_dir():
                continue
            for mname in PREFERRED_WHISPER_MODELS:
                cand = d / mname
                if cand.is_file():
                    model = cand
                    break
            if model is None:
                any_ggml = sorted(d.glob("ggml-*.bin"))
                if any_ggml:
                    model = any_ggml[0]
            if model is not None:
                break
    return binary, model


def _write_wav_16k(path: Path, samples_f32: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    clipped = np.clip(samples_f32, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


class WhisperCppTranscriber:
    """Drop-in high-accuracy local ``whisper.cpp`` transcriber matching ``MoonshineTranscriberWrapper``."""

    def __init__(
        self,
        *,
        binary_path: Path,
        model_path: Path,
        language: str | None = "en",
        sample_rate: int = SAMPLE_RATE,
        timeout_s: float = 20.0,
    ) -> None:
        self.binary_path = Path(binary_path)
        self.model_path = Path(model_path)
        self.language = (language or "en").strip() or "en"
        self.sample_rate = sample_rate
        self.timeout_s = max(2.0, float(timeout_s))
        self._keyterms: list[str] = []
        self._chunks: list[np.ndarray] = []
        self.last_debug: str = ""

    @property
    def keyterms(self) -> tuple[str, ...]:
        return tuple(self._keyterms)

    def set_keyterms(self, terms: Sequence[str]) -> None:
        self._keyterms = sanitize_keyterms(terms)[:40]

    def start(self) -> None:
        self._chunks.clear()

    def stop(self) -> None:
        self._chunks.clear()

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        _ = sample_rate
        self._chunks.append(chunk_to_float32(chunk).copy())

    def finalize_stream(self) -> tuple[str, float]:
        if not self._chunks:
            return ("", 0.0)
        audio = np.concatenate(self._chunks)
        self._chunks.clear()
        if audio.size < int(self.sample_rate * 0.15):
            self.last_debug = f"too_short samples={audio.size}"
            return ("", 0.0)

        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio * audio)))
        dur_s = audio.size / float(self.sample_rate)
        if 0.002 < peak < 0.25:
            # Gently normalize quiet USB headset mics so Whisper hears speech cleanly.
            audio = np.clip(audio * (0.5 / peak), -1.0, 1.0)

        started = time.perf_counter()
        tmp_dir = Path(tempfile.mkdtemp(prefix="opendive-whisper-"))
        wav_path = tmp_dir / "clip.wav"
        try:
            _write_wav_16k(wav_path, audio, sample_rate=self.sample_rate)
            # Keep Whisper prompt clean (never dump dozens of random installed .exe names
            # into --prompt, which causes Whisper decoder hallucinations).
            cmd = [
                str(self.binary_path),
                "-m",
                str(self.model_path),
                "-f",
                str(wav_path),
                "--no-timestamps",
                "-np",
                "-l",
                self.language,
            ]

            kwargs: dict[str, object] = {
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": self.timeout_s,
                "check": False,
            }
            if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            proc = subprocess.run(cmd, **kwargs)  # type: ignore[call-overload]
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            raw_out = " ".join(line.strip() for line in proc.stdout.splitlines() if line.strip()).strip()
            raw_err = " ".join(line.strip() for line in proc.stderr.splitlines() if line.strip()).strip()
            self.last_debug = (
                f"rc={proc.returncode} dur={dur_s:.2f}s peak={peak:.4f} rms={rms:.4f} "
                f"ms={elapsed_ms:.0f} out={raw_out[:120]!r} err={raw_err[:160]!r}"
            )
            if proc.returncode != 0:
                return ("", elapsed_ms)
            if not raw_out or NOISE_ONLY_RE.match(raw_out):
                return ("", elapsed_ms)
            return (raw_out, elapsed_ms)
        except (OSError, subprocess.SubprocessError) as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.last_debug = f"exc={exc!r} dur={dur_s:.2f}s peak={peak:.4f}"
            return ("", elapsed_ms)
        finally:
            with contextlib.suppress(OSError):
                wav_path.unlink(missing_ok=True)
                tmp_dir.rmdir()

    def close(self) -> None:
        self.stop()


__all__ = [
    "NOISE_ONLY_RE",
    "PREFERRED_WHISPER_MODELS",
    "WhisperCppTranscriber",
    "find_whisper_cli_and_model",
]
