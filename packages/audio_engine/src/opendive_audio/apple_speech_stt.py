"""Apple native on-device streaming Speech Recognition backend (``SFSpeechRecognizer``)."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from opendive_audio.moonshine_stt import SAMPLE_RATE, chunk_to_float32, sanitize_keyterms
from opendive_audio.whisper_stt import NOISE_ONLY_RE

APPLE_SPEECH_BIN_ENV = "OPENDIVE_APPLE_SPEECH_BIN"
APPLE_CONTEXTUAL_STRINGS_MAX = 100
_HELPER_NAME = "opendive-apple-speech"
_AUDIO_CHUNK_SAMPLES = 4096
_TITLE_SPLIT_RE = re.compile(r"\s+(?:[-\u2013\u2014|\u00b7\u2022])\s+")

DEFAULT_CONTEXTUAL_PHRASES: tuple[str, ...] = (
    "x.com", "GitHub", "YouTube", "Brave", "Discord", "Linear", "Notion",
    "Slack", "VS Code", "OpenDive", "Reddit", "Gmail", "ChatGPT", "Claude",
    "Gemini", "Spotify", "Terminal", "Finder", "Chrome", "Firefox",
)
_CANONICAL_PHRASE_CASE: dict[str, str] = {p.lower(): p for p in DEFAULT_CONTEXTUAL_PHRASES}


def _extract_host_and_title(entry: Any) -> list[str]:
    """Extract normalized hostname and clean title stem from a tab/bookmark mapping or string."""
    out: list[str] = []
    url = str(entry.get("url") or "").strip() if isinstance(entry, Mapping) else (str(entry).strip() if "://" in str(entry) else "")
    title = str(entry.get("title") or entry.get("name") or "").strip() if isinstance(entry, Mapping) else ("" if url else str(entry).strip())
    if url:
        parsed = urlparse(url if "://" in url else f"https://{url}")
        host = (parsed.hostname or "").strip().lower().removeprefix("www.")
        if host and "." in host and len(host) <= 50:
            out.append(host)
            stem = host.split(".")[0]
            if len(stem) >= 3:
                out.append(_CANONICAL_PHRASE_CASE.get(stem, stem))
    if title:
        clean_title = " ".join(_TITLE_SPLIT_RE.split(title)[0].strip().split())
        if 2 <= len(clean_title) <= 48:
            out.append(clean_title)
    return out


def build_contextual_strings(
    installed_apps: Sequence[str] = (), open_tabs: Sequence[Any] = (),
    bookmarks: Sequence[Any] = (), extra: Sequence[str] = (),
    max_phrases: int = APPLE_CONTEXTUAL_STRINGS_MAX,
) -> list[str]:
    """Build deduplicated Apple ``SFSpeechRecognizer`` ``contextualStrings`` (capped at 100)."""
    if (cap := max(0, min(int(max_phrases), APPLE_CONTEXTUAL_STRINGS_MAX))) == 0:
        return []
    raw: list[str] = list(extra)
    for item in (*open_tabs, *bookmarks):
        raw.extend(_extract_host_and_title(item))
    for app in installed_apps:
        if cleaned := re.sub(r"\.(?:app|exe)$", "", str(app).strip(), flags=re.IGNORECASE):
            raw.append(cleaned)
    raw.extend(DEFAULT_CONTEXTUAL_PHRASES)
    return [t for t in sanitize_keyterms(raw) if len(t) <= 60][:cap]


def normalize_apple_speech_locale(language: str | None) -> str:
    """Map OpenDive ``stt_language`` hints to Apple speech locales (preserving regional ``en-XX``)."""
    raw = (language or "").strip().replace("_", "-")
    low = raw.lower()
    if not low or low in {"auto", "bilingual", "en", "en-us"}:
        return "en-US"
    if low.startswith("en-"):
        lang, _, region = raw.partition("-")
        return f"{lang.lower()}-{region.upper()}" if region else "en-US"
    if low in {"fr", "fr-ca"} or low.startswith("fr"):
        return "fr-CA"
    return raw if "-" in raw else "en-US"


def find_apple_speech_binary(override: Path | str | None = None) -> Path | None:
    """Locate the compiled ``opendive-apple-speech`` helper binary."""
    if override is not None and (cand := Path(override)).is_file():
        return cand
    if (env_val := os.environ.get(APPLE_SPEECH_BIN_ENV, "").strip()) and (cand := Path(env_val)).is_file():
        return cand
    for direct in (Path(sys.executable).resolve().parent / _HELPER_NAME, Path(sys.executable).resolve().parent.parent / "Resources" / _HELPER_NAME):
        if direct.is_file():
            return direct
    rels = (Path("apps/overlay-tauri/src-tauri/target/apple-speech") / _HELPER_NAME, Path("target/apple-speech") / _HELPER_NAME)
    for root in (Path(__file__).resolve().parent, Path.cwd()):
        for cand in (a / r for a in (root, *root.parents) for r in rels):
            if cand.is_file():
                return cand
    return Path(found) if (found := shutil.which(_HELPER_NAME)) else None


class AppleSpeechTranscriber:
    """Persistent macOS ``SFSpeechRecognizer`` streaming transcriber with graceful fallback."""

    prefer_stream_finalize: bool = True

    def __init__(
        self, *, binary_path: Path | str | None = None, language: str = "en-US",
        sample_rate: int = SAMPLE_RATE, fallback: Any | None = None,
        ready_timeout_s: float = 3.0, finalize_timeout_s: float = 1.1,
    ) -> None:
        self.binary_path = Path(binary_path) if binary_path is not None else find_apple_speech_binary()
        self.locale = self.language = normalize_apple_speech_locale(language)
        self.sample_rate, self.fallback = sample_rate, fallback
        self._ready_timeout_s, self._finalize_timeout_s = max(0.3, float(ready_timeout_s)), max(0.1, float(finalize_timeout_s))
        self.authorized = self.on_device = self._stream_active = self._stream_tried = False
        self.engine = ""
        self.last_debug = self._partial_text = ""
        self._keyterms: list[str] = []
        self._proc: subprocess.Popen[str] | None = None
        self._ready_event = threading.Event()
        self._proc_lock, self._state_lock, self._rpc_lock = threading.Lock(), threading.Lock(), threading.Lock()
        self._pending_finals: dict[str, tuple[threading.Event, list[tuple[str, float]]]] = {}
        self._chunks: list[np.ndarray] = []

    @property
    def is_available(self) -> bool:
        return self.binary_path is not None and self.binary_path.is_file()

    def _reset_stream(self) -> tuple[list[np.ndarray], bool]:
        with self._state_lock:
            chunks, self._chunks = self._chunks, []
            was_active, self._stream_active, self._stream_tried = self._stream_active, False, False
            self._partial_text = ""
        return chunks, was_active

    def ensure_started(self, wait_s: float | None = None) -> bool:
        """Spawn and warm the persistent Swift speech helper; reads its ``ready`` frame."""
        timeout = self._ready_timeout_s if wait_s is None else max(0.2, float(wait_s))
        with self._proc_lock:
            if self._proc is not None and self._proc.poll() is None and self._ready_event.is_set():
                return True
            self._terminate_proc_locked()
            if not self.is_available or self.binary_path is None:
                self.last_debug = "apple_speech_binary_missing"
                return False
            self._ready_event.clear()
            self.authorized = self.on_device = False
            argv = [sys.executable, "-u", str(self.binary_path)] if self.binary_path.suffix == ".py" else [str(self.binary_path)]
            try:
                proc = subprocess.Popen(
                    argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                    encoding="utf-8", errors="replace", bufsize=1, start_new_session=(sys.platform != "win32"),
                )
            except OSError as exc:
                self.last_debug = f"apple_speech_spawn_failed:{exc}"
                return False
            self._proc = proc
            threading.Thread(target=self._reader_loop, args=(proc,), name="opendive-apple-speech-io", daemon=True).start()
        if not self._ready_event.wait(timeout=timeout) or self._proc is None or self._proc.poll() is not None:
            with self._proc_lock:
                self._terminate_proc_locked()
            self.last_debug = "apple_speech_ready_timeout"
            return False
        self.last_debug = f"ready apple_speech engine={self.engine or 'unknown'} authorized={self.authorized} on_device={self.on_device}"
        return True

    def _reader_loop(self, proc: subprocess.Popen[str]) -> None:
        for raw_line in proc.stdout or ():
            with contextlib.suppress(json.JSONDecodeError):
                if not (line := raw_line.strip()) or not isinstance(msg := json.loads(line), dict):
                    continue
                if (mtype := msg.get("type")) == "ready":
                    self.authorized, self.on_device = bool(msg.get("authorized")), bool(msg.get("on_device"))
                    self.engine = str(msg.get("engine") or "sf_speech_recognizer")
                    self._ready_event.set()
                elif mtype == "partial" and (txt := str(msg.get("text") or "").strip()):
                    with self._state_lock:
                        self._partial_text = txt
                elif mtype == "final":
                    with self._state_lock:
                        if entry := self._pending_finals.pop(str(msg.get("id") or ""), None):
                            entry[1].append((str(msg.get("text") or "").strip(), float(msg.get("latency_ms") or 0.0)))
                            entry[0].set()
        self._ready_event.set()
        with self._state_lock:
            for ev, _box in self._pending_finals.values():
                ev.set()
            self._pending_finals.clear()

    def _send_cmd(self, payload: dict[str, Any]) -> bool:
        with self._proc_lock:
            if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
                return False
            try:
                self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
                self._proc.stdin.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                self._terminate_proc_locked()
                return False

    def _send_pcm_chunk(self, arr: np.ndarray, sample_rate: int) -> bool:
        b64 = base64.b64encode((np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()).decode("ascii")
        return self._send_cmd({"cmd": "audio", "pcm16_b64": b64, "sample_rate": int(sample_rate)})

    def _request_final(self, timeout_s: float | None = None) -> tuple[str, float, bool]:
        timeout = self._finalize_timeout_s if timeout_s is None else max(0.05, float(timeout_s))
        req_id, ev, box = uuid.uuid4().hex[:12], threading.Event(), []
        with self._state_lock:
            self._pending_finals[req_id] = (ev, box)
        if not self._send_cmd({"cmd": "finalize", "id": req_id}) or not ev.wait(timeout=timeout) or not box:
            with self._state_lock:
                self._pending_finals.pop(req_id, None)
            return ("", 0.0, False)
        return (box[0][0], box[0][1], True)

    def set_keyterms(self, terms: Sequence[str]) -> None:
        self._keyterms = sanitize_keyterms([*terms, *DEFAULT_CONTEXTUAL_PHRASES])[:APPLE_CONTEXTUAL_STRINGS_MAX]
        if callable(fn := getattr(self.fallback, "set_keyterms", None)):
            fn(self._keyterms)

    def update_context(
        self, *, installed_apps: Sequence[str] = (), open_tabs: Sequence[Any] = (),
        bookmarks: Sequence[Any] = (), extra: Sequence[str] = (),
    ) -> list[str]:
        """Rebuild and apply up to 100 contextual bias phrases from active desktop context."""
        phrases = build_contextual_strings(installed_apps, open_tabs, bookmarks, extra)
        self.set_keyterms(phrases)
        return phrases

    def _start_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"cmd": "start", "locale": self.locale}
        if self._keyterms:
            payload["contextual_strings"] = list(self._keyterms[:APPLE_CONTEXTUAL_STRINGS_MAX])
        return payload

    def get_partial_text(self) -> str:
        with self._state_lock:
            return self._partial_text

    def start_stream(self) -> None:
        self._reset_stream()
        with self._state_lock:
            self._stream_tried = True
        active = self.ensure_started() and self.authorized and self._send_cmd(self._start_payload())
        with self._state_lock:
            self._stream_active = active

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        if (arr := chunk_to_float32(chunk)).size == 0:
            return
        with self._state_lock:
            self._chunks.append(arr.copy())
            need_start = not self._stream_tried
            if need_start:
                self._stream_tried = True
            active = self._stream_active
        if need_start:
            active = self.ensure_started() and self.authorized and self._send_cmd(self._start_payload())
            with self._state_lock:
                self._stream_active = active
        if active and not self._send_pcm_chunk(arr, self.sample_rate if sample_rate is None else sample_rate):
            with self._state_lock:
                self._stream_active = False

    def _validate_audio(self, audio: np.ndarray) -> str | None:
        if audio.size < int(self.sample_rate * 0.12):
            return f"short_audio samples={audio.size}"
        return f"digital_silence_mic_permission samples={audio.size}" if float(np.max(np.abs(audio))) < 1e-6 else None

    def _run_fallback(self, audio: np.ndarray, started: float) -> tuple[str, float]:
        if self.fallback is None:
            return ("", (time.perf_counter() - started) * 1000.0)
        if callable(fn := getattr(self.fallback, "transcribe_samples", None)):
            res: Any = fn(audio)
            text, ms = res[0], res[1]
        else:
            getattr(self.fallback, "start_stream", lambda: None)()
            self.fallback.add_audio(audio, self.sample_rate)
            text, ms = self.fallback.finalize_stream()
        self.last_debug = f"fallback:{getattr(self.fallback, 'last_debug', '')}"
        return (str(text), float(ms))

    def _filter_or_fallback(
        self, raw: str, ok: bool, audio: np.ndarray, started: float, *, saved_partial: str = ""
    ) -> tuple[str, float]:
        ms, text = (time.perf_counter() - started) * 1000.0, " ".join(raw.split())
        if ok and text:
            if NOISE_ONLY_RE.match(text):
                self.last_debug = f"noise_filtered raw={raw!r}"
                return ("", ms)
            self.last_debug = f"ok apple_speech locale={self.locale} on_device={self.on_device} ms={ms:.0f} text={text!r}"
            return (text, ms)
        partial = " ".join(saved_partial.split())
        if partial and not NOISE_ONLY_RE.match(partial):
            self.last_debug = f"ok apple_speech_partial locale={self.locale} on_device={self.on_device} ms={ms:.0f} text={partial!r}"
            return (partial, ms)
        return self._run_fallback(audio, started)

    def finalize_stream(self) -> tuple[str, float]:
        started = time.perf_counter()
        saved_partial = " ".join(self.get_partial_text().split())
        chunks, was_active = self._reset_stream()
        audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        reason = "empty_buffer" if not chunks else self._validate_audio(audio)
        if reason is not None:
            if was_active:
                self._send_cmd({"cmd": "cancel"})
            self.last_debug = reason
            return ("", 0.0 if not chunks else (time.perf_counter() - started) * 1000.0)
        if was_active and self.authorized:
            has_usable_partial = bool(saved_partial) and not NOISE_ONLY_RE.match(saved_partial)
            timeout = min(self._finalize_timeout_s, 0.9) if has_usable_partial else self._finalize_timeout_s
            with self._rpc_lock:
                raw, _ms, ok = self._request_final(timeout_s=timeout)
            return self._filter_or_fallback(raw, ok, audio, started, saved_partial=saved_partial)
        return self._run_fallback(audio, started)

    def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
        started, arr = time.perf_counter(), chunk_to_float32(samples)
        if (reason := self._validate_audio(arr)) is not None:
            self.last_debug = reason
            return ("", (time.perf_counter() - started) * 1000.0)
        if self.ensure_started() and self.authorized:
            with self._rpc_lock:
                if self._send_cmd(self._start_payload()):
                    sent = all(self._send_pcm_chunk(arr[i : i + _AUDIO_CHUNK_SAMPLES], self.sample_rate) for i in range(0, arr.size, _AUDIO_CHUNK_SAMPLES))
                    raw, _ms, ok = self._request_final() if sent else ("", 0.0, False)
                    return self._filter_or_fallback(raw, ok, arr, started)
        return self._run_fallback(arr, started)

    def stop(self) -> None:
        if self._reset_stream()[1]:
            self._send_cmd({"cmd": "cancel"})
        if callable(fn := getattr(self.fallback, "stop", None)):
            fn()

    def _terminate_proc_locked(self) -> None:
        if (proc := self._proc) is None:
            return
        self._proc = None
        with contextlib.suppress(OSError, ValueError):
            if proc.stdin is not None:
                proc.stdin.close()
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=0.5)
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM) if sys.platform != "win32" else proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=0.3)
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=0.5)

    def close(self) -> None:
        self._reset_stream()
        with self._proc_lock:
            self._terminate_proc_locked()
        if callable(fn := getattr(self.fallback, "close", None)):
            fn()


DEFAULT_CUSTOM_LM_TEMPLATES: tuple[str, ...] = (
    "open <app>", "ouvre <app>", "switch to <app>", "passe à <app>", "close <app>", "ferme <app>",
)
_XSAMPA_SAFE_RE = re.compile(r"^[A-Za-z0-9 ~@`:\"'_\-.\\/{}&?^%$+=|<>()]+$")
_BUILTIN_XSAMPA: dict[str, tuple[str, ...]] = {
    "x.com": ("E k s d Q t k Q m", "i k s p w e~ k O m"), "github": ("g I t h V b", "g i t O b"),
    "discord": ("d I s k O: r d", "d i s k O R d"), "youtube": ("j u: t u: b", "j u t y b"),
    "linear": ("l I n i @ r", "l i n e a R"), "notion": ("n oU S @ n", "n O s j o~"),
    "slack": ("s l { k", "s l a k"), "opendive": ("oU p @ n d aI v", "O p E n d a j v"),
    "vs code": ("v i: E s k oU d", "v e E s k O d"),
}


def build_apple_custom_lm_spec(
    apps: Sequence[str], aliases: Sequence[Mapping[str, Any]] = (), *, locale: str = "en_US",
) -> dict[str, Any]:
    """Build an ``SFCustomLanguageModelData``-compatible JSON spec for idle macOS compilation."""
    norm_locale = normalize_apple_speech_locale(locale).replace("-", "_")
    cleaned_apps = sanitize_keyterms([re.sub(r"\.(?:app|exe)$", "", str(a).strip(), flags=re.IGNORECASE) for a in apps])
    phrase_map: dict[str, int] = {app: 3 for app in cleaned_apps}
    pron_map: dict[str, list[str]] = {}

    def _add_xsampa(grapheme: str, phonemes: Sequence[str]) -> None:
        bucket = pron_map.setdefault(grapheme, [])
        for raw_p in phonemes:
            if (p := " ".join(str(raw_p).strip().split())) and len(p) <= 96 and _XSAMPA_SAFE_RE.match(p) and p not in bucket:
                bucket.append(p)

    for app in cleaned_apps:
        if built := _BUILTIN_XSAMPA.get(app.lower()):
            _add_xsampa(app, built)
    for alias in aliases:
        target = str(alias.get("canonical_target") or alias.get("grapheme") or alias.get("target") or alias.get("phrase") or "").strip()
        if not target or len(target) > 60:
            continue
        raw_cnt = alias.get("count", 5)
        phrase_map[target] = max(phrase_map.get(target, 0), max(1, int(raw_cnt)) if isinstance(raw_cnt, (int, float)) else 5)
        if heard := str(alias.get("heard_phrase") or "").strip():
            phrase_map.setdefault(heard[:60], 2)
        raw_xs = alias.get("xsampa_pronunciations", alias.get("xsampa", alias.get("phonemes")))
        xs_list = [raw_xs] if isinstance(raw_xs, str) else (list(raw_xs) if isinstance(raw_xs, Sequence) else [])
        if xs_list := xs_list or list(_BUILTIN_XSAMPA.get(target.lower(), ())):
            _add_xsampa(target, xs_list)
    return {
        "version": 1, "locale": norm_locale, "templates": list(DEFAULT_CUSTOM_LM_TEMPLATES),
        "slots": {"app": cleaned_apps},
        "phrase_counts": [{"phrase": p, "count": c} for p, c in phrase_map.items()],
        "custom_pronunciations": [{"grapheme": g, "xsampa": ps} for g, ps in pron_map.items() if ps],
    }


def write_apple_custom_lm_spec(spec: Mapping[str, Any], path: Path | str) -> Path:
    """Atomically write an ``SFCustomLanguageModelData`` JSON spec via ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(spec), indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise
    return target


__all__ = [
    "APPLE_CONTEXTUAL_STRINGS_MAX", "APPLE_SPEECH_BIN_ENV", "DEFAULT_CONTEXTUAL_PHRASES",
    "DEFAULT_CUSTOM_LM_TEMPLATES", "AppleSpeechTranscriber", "build_apple_custom_lm_spec",
    "build_contextual_strings", "find_apple_speech_binary", "normalize_apple_speech_locale",
    "write_apple_custom_lm_spec",
]
