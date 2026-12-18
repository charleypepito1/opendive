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
from typing import Any

import numpy as np

from opendive_audio.moonshine_stt import (
    SAMPLE_RATE,
    cache_models_root,
    chunk_to_float32,
    sanitize_keyterms,
)

MIN_WHISPER_MODEL_BYTES: int = 5 * 1024 * 1024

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
    r"|\*[^*]{1,40}\*|♪[^♪]{0,40}♪"
    r"|you|bye\.?|thank you\.?|thanks for watching\.?)\s*)+$",
    re.IGNORECASE,
)


def _search_dirs() -> list[Path]:
    home = Path.home()
    dirs: list[Path] = [cache_models_root() / "whisper"]
    if sys.platform == "win32":
        if local_app := os.environ.get("LOCALAPPDATA", "").strip():
            dirs.extend((Path(local_app) / "Switchboard" / "voice", Path(local_app) / "whisper.cpp"))
        dirs.extend((home / ".cache" / "whisper", home / ".cache" / "whisper.cpp"))
    elif sys.platform == "darwin":
        dirs.extend((
            home / "Library" / "Application Support" / "Switchboard" / "voice",
            home / ".cache" / "whisper",
            home / ".cache" / "whisper.cpp",
            home / ".local" / "share" / "whisper",
            Path("/opt/homebrew/share/whisper.cpp"),
            Path("/usr/local/share/whisper.cpp"),
            Path("/opt/homebrew/bin"),
            Path("/usr/local/bin"),
        ))
    else:
        dirs.extend((home / ".cache" / "whisper", home / ".local" / "share" / "whisper", Path("/usr/local/bin"), Path("/usr/bin")))
    return dirs


def _is_valid_whisper_model_file(path: Path, *, min_model_bytes: int = MIN_WHISPER_MODEL_BYTES) -> bool:
    if not path.is_file():
        return False
    lower_name = path.name.lower()
    if lower_name.startswith("for-tests-") or "for-tests" in lower_name:
        return False
    if min_model_bytes > 0:
        try:
            return path.stat().st_size >= min_model_bytes
        except OSError:
            return False
    return True


def _find_binary_in_search_dirs(exe_names: Sequence[str], *, override: Path | None = None) -> Path | None:
    if override is not None and override.is_file():
        return override
    for d in _search_dirs():
        for name in exe_names:
            if (cand := d / name).is_file():
                return cand
    for name in exe_names:
        if found := shutil.which(name):
            return Path(found)
    return None


def find_whisper_server_binary(override: Path | None = None) -> Path | None:
    """Locate ``whisper-server`` / ``whisper-server.exe`` across OpenDive, Homebrew, Switchboard, and PATH."""
    names = ("whisper-server.exe", "whisper-server") if sys.platform == "win32" else ("whisper-server",)
    return _find_binary_in_search_dirs(names, override=override)


def find_whisper_cli_and_model(
    *, binary_override: Path | None = None, model_override: Path | None = None, min_model_bytes: int = MIN_WHISPER_MODEL_BYTES
) -> tuple[Path | None, Path | None]:
    """Locate ``whisper-cli`` executable and best available GGML Whisper model."""
    exe_names = ("whisper-cli.exe", "whisper-cli", "main.exe") if sys.platform == "win32" else ("whisper-cli", "whisper-cpp")
    binary = _find_binary_in_search_dirs(exe_names, override=binary_override)

    model: Path | None = model_override if (model_override and model_override.is_file()) else None
    if model is None:
        existing_dirs = [d for d in _search_dirs() if d.is_dir()]
        for mname in PREFERRED_WHISPER_MODELS:
            for d in existing_dirs:
                cand = d / mname
                if cand.is_file() and not cand.name.lower().startswith("for-tests-"):
                    model = cand
                    break
            if model is not None:
                break
        if model is None:
            for d in existing_dirs:
                any_ggml = [p for p in sorted(d.glob("ggml-*.bin")) if _is_valid_whisper_model_file(p, min_model_bytes=min_model_bytes)]
                if any_ggml:
                    model = any_ggml[0]
                    break
    return binary, model


def detect_whisper_installation(
    *, server_override: Path | None = None, binary_override: Path | None = None,
    model_override: Path | None = None, min_model_bytes: int = MIN_WHISPER_MODEL_BYTES,
) -> dict[str, Any]:
    """Inspect system-wide Whisper binary & GGML model availability."""
    server_binary = find_whisper_server_binary(override=server_override)
    cli_binary, model_path = find_whisper_cli_and_model(
        binary_override=binary_override, model_override=model_override, min_model_bytes=min_model_bytes
    )
    has_binary, has_model = (server_binary is not None or cli_binary is not None), (model_path is not None)
    return {
        "server_binary": server_binary,
        "cli_binary": cli_binary,
        "model_path": model_path,
        "model_name": model_path.name if model_path is not None else None,
        "has_binary": has_binary,
        "has_model": has_model,
        "ready": has_binary and has_model,
    }


def _write_wav_16k(path: Path, samples_f32: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    clipped = np.clip(samples_f32, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


_TOKEN_APPROX_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_NOISY_PROMPT_TERM_RE = re.compile(
    r"(?i)\b(?:manual|help|verifier|uninstall|readme|about|configure|administrative|"
    r"component\s+services|check\s+for\s+updates|web\s+site|changelog|recovery|"
    r"control\s+panel|command\s+prompt|character\s+map|computer\s+management)\b"
)
_MAX_PROMPT_KEYTERMS = 16


def _approx_whisper_tokens(text: str) -> int:
    return len(_TOKEN_APPROX_RE.findall(text))


def build_whisper_initial_prompt(
    keyterms: Sequence[str],
    *,
    focused_window: str | None = None,
    max_tokens: int = 180,
) -> str:
    """Build a punctuated bilingual sentence-framed Whisper ``initial_prompt`` (``<= max_tokens``)."""
    budget = max(16, int(max_tokens))
    parts: list[str] = ["Voice commands in English and français québécois."]
    win = " ".join((focused_window or "").replace("\n", " ").strip().split())[:64]
    if win:
        cand = f"Active window: {win}."
        if _approx_whisper_tokens(" ".join((*parts, cand))) <= budget:
            parts.append(cand)
    cleaned = [
        t for t in sanitize_keyterms(keyterms)
        if len(t) <= 32 and _NOISY_PROMPT_TERM_RE.search(t) is None
    ][:_MAX_PROMPT_KEYTERMS]
    if cleaned:
        prefix = " ".join(parts)
        chosen: list[str] = []
        for term in cleaned:
            trial = f"{prefix} Exact spellings: {', '.join((*chosen, term))}."
            if _approx_whisper_tokens(trial) <= budget:
                chosen.append(term)
            else:
                break
        if chosen:
            parts.append(f"Exact spellings: {', '.join(chosen)}.")
    return " ".join(parts)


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
        self._focused_window: str | None = None
        self._chunks: list[np.ndarray] = []
        self.last_debug: str = ""

    @property
    def keyterms(self) -> tuple[str, ...]:
        return tuple(self._keyterms)

    def set_keyterms(self, terms: Sequence[str]) -> None:
        self._keyterms = sanitize_keyterms(terms)[:40]

    def set_focused_window(self, title: str | None) -> None:
        self._focused_window = " ".join((title or "").strip().split()) or None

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
            cmd = [
                str(self.binary_path), "-m", str(self.model_path), "-f", str(wav_path),
                "--no-timestamps", "--max-context", "0", "-bo", "1", "-bs", "1", "-nf", "-np", "-l", self.language,
            ]
            if self._keyterms or self._focused_window:
                prompt = build_whisper_initial_prompt(self._keyterms, focused_window=self._focused_window)
                cmd.extend(("--prompt", prompt))
            kwargs: dict[str, object] = {
                "capture_output": True, "text": True, "encoding": "utf-8",
                "errors": "replace", "timeout": self.timeout_s, "check": False,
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
    "MIN_WHISPER_MODEL_BYTES",
    "NOISE_ONLY_RE",
    "PREFERRED_WHISPER_MODELS",
    "WhisperCppTranscriber",
    "build_whisper_initial_prompt",
    "detect_whisper_installation",
    "find_whisper_cli_and_model",
    "find_whisper_server_binary",
]
