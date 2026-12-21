"""Local ``whisper.cpp`` (``whisper-cli``) STT backend - same high-accuracy engine as Switchboard.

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
    "ggml-large-v3-turbo-q5_0.bin", "ggml-large-v3-turbo-q8_0.bin", "ggml-large-v3-turbo.bin",
    "ggml-small-q5_1.bin", "ggml-small.en.bin", "ggml-small.bin",
    "ggml-base-q5_1.bin", "ggml-base.en.bin", "ggml-base.bin",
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


def is_whisper_cuda_binary(path: Path | None) -> bool:
    """Return True when ``path`` sits alongside Windows CUDA runtime DLLs (``ggml-cuda.dll`` / ``cublas64*.dll``)."""
    if path is None or not path.is_file():
        return False
    parent = path.parent
    return any(parent.glob("*cuda*.dll")) or any(parent.glob("cublas64*.dll"))


def _find_binary_in_search_dirs(exe_names: Sequence[str], *, override: Path | None = None) -> Path | None:
    if override is not None and override.is_file():
        return override
    candidates: list[Path] = []
    for d in _search_dirs():
        for name in exe_names:
            if (cand := d / name).is_file():
                candidates.append(cand)
    for name in exe_names:
        if found := shutil.which(name):
            candidates.append(Path(found))
    if not candidates:
        return None
    if sys.platform == "win32":
        for cand in candidates:
            if is_whisper_cuda_binary(cand):
                return cand
    return candidates[0]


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
    r"control\s+panel|command\s+prompt|character\s+map|computer\s+management|"
    r"event\s+viewer|registry\s+editor|task\s+scheduler|resource\s+monitor|"
    r"performance\s+monitor|system\s+configuration|system\s+information|"
    r"disk\s+cleanup|defragment|windows\s+memory\s+diagnostic|odbc\s+data\s+sources|"
    r"iscsi\s+initiator|release\s+notes|documentation|license)\b"
)
_APP_SUFFIX_RE = re.compile(r"\.(?:app|exe)$", re.IGNORECASE)
_MAX_PROMPT_KEYTERMS = 16
MAX_FOREGROUND_PROMPT_TOKENS: int = 24
_FOREGROUND_APP_VOCAB: dict[str, tuple[str, ...]] = {
    "discord": ("channels", "mute", "deafen", "thread"),
    "slack": ("channels", "huddle", "thread", "DM"),
    "brave": ("tab", "bookmarks", "URL", "back"),
    "chrome": ("tab", "bookmarks", "URL", "DevTools"),
    "code": ("terminal", "explorer", "sidebar", "debug"),
    "vs code": ("terminal", "explorer", "sidebar", "debug"),
    "visual studio code": ("terminal", "explorer", "sidebar", "debug"),
    "spotify": ("playlist", "queue", "shuffle", "skip"),
    "linear": ("issue", "cycle", "inbox", "triage"),
    "notion": ("page", "sidebar", "database", "block"),
}


def _approx_whisper_tokens(text: str) -> int:
    return len(_TOKEN_APPROX_RE.findall(text))


def _clean_prompt_terms(terms: Sequence[str], *, limit: int) -> list[str]:
    return [
        t for t in sanitize_keyterms(terms)
        if len(t) <= 32 and _NOISY_PROMPT_TERM_RE.search(t) is None
    ][:limit]


def _clean_app_name(active_app: str) -> str:
    cleaned = _APP_SUFFIX_RE.sub("", " ".join((active_app or "").replace("\n", " ").split())).strip()
    if not cleaned or _NOISY_PROMPT_TERM_RE.search(cleaned) is not None:
        return ""
    return cleaned[:48]


def _fits_token_budget(text: str, budget: int) -> bool:
    return len(text.split()) <= budget and _approx_whisper_tokens(text) <= budget


def build_foreground_whisper_prompt(
    active_app: str,
    custom_terms: Sequence[str] = (),
    *,
    max_tokens: int = MAX_FOREGROUND_PROMPT_TOKENS,
) -> str:
    """Build a strictly ``< 25``-token foreground-app Whisper glossary (use with ``no_context=true``)."""
    budget = max(1, min(int(max_tokens), MAX_FOREGROUND_PROMPT_TOKENS))
    app = _clean_app_name(active_app)
    if app and not _fits_token_budget(app, budget):
        words = app.split()
        while words and not _fits_token_budget(" ".join(words), budget):
            words.pop()
        app = " ".join(words)

    candidates: list[str] = _clean_prompt_terms(custom_terms, limit=MAX_FOREGROUND_PROMPT_TOKENS)
    if app:
        candidates.extend(_FOREGROUND_APP_VOCAB.get(app.lower(), ()))

    seen: set[str] = {app.lower()} if app else set()
    chosen: list[str] = []
    for term in candidates:
        key = term.lower()
        if key in seen:
            continue
        joined = ", ".join((*chosen, term))
        trial = f"{app}: {joined}" if app else joined
        if _fits_token_budget(trial, budget):
            chosen.append(term)
            seen.add(key)
        else:
            break

    if app and chosen:
        return f"{app}: {', '.join(chosen)}"
    return app or ", ".join(chosen)


def build_whisper_initial_prompt(
    keyterms: Sequence[str],
    *,
    focused_window: str | None = None,
    foreground_app: str | None = None,
    max_tokens: int = 180,
) -> str:
    """Build a punctuated bilingual sentence-framed Whisper ``initial_prompt`` (``<= max_tokens``)."""
    if foreground_app and foreground_app.strip():
        return build_foreground_whisper_prompt(
            foreground_app,
            keyterms,
            max_tokens=min(int(max_tokens), MAX_FOREGROUND_PROMPT_TOKENS),
        )
    budget = max(16, int(max_tokens))
    parts: list[str] = ["Voice commands in English and français québécois."]
    win = " ".join((focused_window or "").replace("\n", " ").strip().split())[:64]
    if win:
        cand = f"Active window: {win}."
        if _approx_whisper_tokens(" ".join((*parts, cand))) <= budget:
            parts.append(cand)
    cleaned = _clean_prompt_terms(keyterms, limit=_MAX_PROMPT_KEYTERMS)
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
        foreground_app: str | None = None,
        max_prompt_tokens: int | None = None,
    ) -> None:
        self.binary_path = Path(binary_path)
        self.model_path = Path(model_path)
        self.language = (language or "en").strip() or "en"
        self.sample_rate = sample_rate
        self.timeout_s = max(2.0, float(timeout_s))
        self._keyterms: list[str] = []
        self._focused_window: str | None = None
        self._foreground_app: str | None = _clean_app_name(foreground_app or "") or None
        self._max_prompt_tokens: int | None = (
            max(1, int(max_prompt_tokens)) if max_prompt_tokens is not None else None
        )
        self._chunks: list[np.ndarray] = []
        self.last_debug: str = ""

    @property
    def keyterms(self) -> tuple[str, ...]:
        return tuple(self._keyterms)

    def set_keyterms(self, terms: Sequence[str]) -> None:
        self._keyterms = sanitize_keyterms(terms)[:40]

    def set_focused_window(self, title: str | None) -> None:
        self._focused_window = " ".join((title or "").strip().split()) or None

    def set_foreground_app(self, app_name: str | None) -> None:
        self._foreground_app = _clean_app_name(app_name or "") or None

    def start(self) -> None:
        self._chunks.clear()

    def stop(self) -> None:
        self._chunks.clear()

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        _ = sample_rate
        self._chunks.append(chunk_to_float32(chunk).copy())

    def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
        """Transcribe a detached float32 audio buffer via ``whisper-cli`` without mutating ``_chunks``."""
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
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
            if self._foreground_app:
                prompt = build_foreground_whisper_prompt(
                    self._foreground_app,
                    self._keyterms,
                    max_tokens=self._max_prompt_tokens or MAX_FOREGROUND_PROMPT_TOKENS,
                )
                if prompt:
                    cmd.extend(("--prompt", prompt))
            elif self._keyterms or self._focused_window:
                prompt = build_whisper_initial_prompt(
                    self._keyterms,
                    focused_window=self._focused_window,
                    max_tokens=self._max_prompt_tokens or 180,
                )
                if prompt:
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

    def finalize_stream(self) -> tuple[str, float]:
        if not self._chunks:
            return ("", 0.0)
        audio = np.concatenate(self._chunks)
        self._chunks.clear()
        return self.transcribe_samples(audio)

    def close(self) -> None:
        self.stop()


__all__ = [
    "MAX_FOREGROUND_PROMPT_TOKENS",
    "MIN_WHISPER_MODEL_BYTES",
    "NOISE_ONLY_RE",
    "PREFERRED_WHISPER_MODELS",
    "WhisperCppTranscriber",
    "build_foreground_whisper_prompt",
    "build_whisper_initial_prompt",
    "detect_whisper_installation",
    "find_whisper_cli_and_model",
    "find_whisper_server_binary",
]
