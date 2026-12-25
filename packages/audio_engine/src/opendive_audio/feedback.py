"""Zero-GPL resident earcon synthesizer and lazy-loaded Kokoro-82M int8 ONNX TTS."""

from __future__ import annotations

import gc
import os
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from opendive_protocol.config import AudioConfig

EarconKind = Literal["arm", "confirm", "unclear", "abort", "blindfold"]

KOKORO_SAMPLE_RATE = 24000
TARGET_SAMPLE_RATE = 16000
MAX_KOKORO_TOKENS = 510

# Target -18 dBFS peak amplitude in int16 scale (~4125) for gentle non-startling earcons.
_EARCON_PEAK_DBFS = -18.0
_EARCON_PEAK_INT16 = (10.0 ** (_EARCON_PEAK_DBFS / 20.0)) * 32767.0

# (frequency_hz, duration_ms, harmonic_weight) note sequences per earcon kind.
_EARCON_SPECS: dict[EarconKind, tuple[tuple[float, float, float], ...]] = {
    "arm": ((587.33, 45.0, 0.22), (880.00, 55.0, 0.18)),
    "confirm": ((783.99, 40.0, 0.25), (1046.50, 40.0, 0.15)),
    "unclear": ((523.25, 55.0, 0.20), (587.33, 60.0, 0.20)),
    "abort": ((523.25, 50.0, 0.20), (349.23, 65.0, 0.18)),
    "blindfold": ((440.00, 55.0, 0.15), (329.63, 70.0, 0.15)),
}

_EARCON_CACHE: dict[tuple[EarconKind, int], np.ndarray] = {}

# Official Kokoro-82M v1.0 (Apache-2.0) phoneme/punctuation token table (PAD = 0).
KOKORO_VOCAB: dict[str, int] = {
    ";": 1, ":": 2, ",": 3, ".": 4, "!": 5, "?": 6, "\u2014": 9, "\u2026": 10,
    '"': 11, "(": 12, ")": 13, "\u201c": 14, "\u201d": 15, " ": 16,
    "A": 24, "I": 25, "O": 31, "Q": 33, "S": 35, "T": 36, "W": 39, "Y": 41, "\u1d4a": 42,
    "a": 43, "b": 44, "c": 45, "d": 46, "e": 47, "f": 48, "h": 50, "i": 51, "j": 52,
    "k": 53, "l": 54, "m": 55, "n": 56, "o": 57, "p": 58, "q": 59, "r": 60, "s": 61,
    "t": 62, "u": 63, "v": 64, "w": 65, "x": 66, "y": 67, "z": 68,
    "\u0251": 69, "\u0250": 70, "\u0252": 71, "\u00e6": 72, "\u03b2": 75, "\u0254": 76,
    "\u0255": 77, "\u00e7": 78, "\u0256": 80, "\u00f0": 81, "\u02a4": 82, "\u0259": 83,
    "\u025a": 85, "\u025b": 86, "\u025c": 87, "\u025f": 90, "\u0261": 92, "\u0265": 99,
    "\u0268": 101, "\u026a": 102, "\u029d": 103, "\u026f": 110, "\u0270": 111, "\u014b": 112,
    "\u0273": 113, "\u0272": 114, "\u0274": 115, "\u00f8": 116, "\u0278": 118, "\u03b8": 119,
    "\u0153": 120, "\u0279": 123, "\u027e": 125, "\u027b": 126, "\u0281": 128, "\u027d": 129,
    "\u0282": 130, "\u0283": 131, "\u0288": 132, "\u02a7": 133, "\u028a": 135, "\u028b": 136,
    "\u028c": 138, "\u0263": 139, "\u0264": 140, "\u03c7": 142, "\u028e": 143, "\u0292": 147,
    "\u0294": 148, "\u02c8": 156, "\u02cc": 157, "\u02d0": 158, "\u02b0": 162, "\u02b2": 164,
    "\u2193": 169, "\u2192": 171, "\u2197": 172, "\u2198": 173, "\u1d7b": 177,
}

# Lightweight pure-Python digraph substitutions into Kokoro IPA symbols (zero GPL espeak).
_DIGRAPH_RULES: tuple[tuple[str, str], ...] = (
    ("tion", "\u0283\u0259n"),
    ("sion", "\u0292\u0259n"),
    ("ch", "\u02a7"),
    ("sh", "\u0283"),
    ("th", "\u03b8"),
    ("ng", "\u014b"),
    ("ph", "f"),
    ("ee", "i\u02d0"),
    ("oo", "u\u02d0"),
    ("ai", "A"),
    ("ay", "A"),
    ("ow", "O"),
    ("ou", "W"),
    ("oi", "Y"),
    ("oy", "Y"),
    ("er", "\u025a"),
    ("ar", "\u0251\u0279"),
    ("or", "\u0254\u0279"),
    ("ck", "k"),
    ("qu", "kw"),
    ("wh", "w"),
)

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_TOKEN_RE = re.compile(r"[a-z']+|[.,!?;:\-]+|\s+")

# Exact Misaki American English IPA for Kokoro-82M v1.0 (zero GPL espeak).
_PHRASE_IPA: dict[str, str] = {
    "on it.": "\u02c8\u0251n \u026at.",
    "on it": "\u02c8\u0251n \u026at",
    "got it.": "\u02c8\u0261\u0251\u027e\u026at.",
    "got it": "\u02c8\u0261\u0251\u027e\u026at",
    "sure.": "\u0283\u028a\u0279.",
    "sure": "\u0283\u028a\u0279",
    "checking.": "\u02c8\u02a7\u025bk\u026a\u014b.",
    "checking": "\u02c8\u02a7\u025bk\u026a\u014b",
    "done.": "d\u028cn.",
    "done": "d\u028cn",
    "here you go.": "h\u026a\u0279 ju \u0261O.",
    "here you go": "h\u026a\u0279 ju \u0261O",
    "confirm?": "k\u0259n\u02c8f\u025c\u0279m?",
    "confirm": "k\u0259n\u02c8f\u025c\u0279m",
}

_WORD_IPA: dict[str, str] = {
    "okay": "OkA", "ok": "OkA", "yes": "j\u025bs", "no": "nO", "sorry": "\u02c8s\u0251\u0279i",
    "ready": "\u02c8\u0279\u025bdi", "cancelled": "\u02c8k\u00e6ns\u0259ld", "stopped": "st\u0251pt",
    "paused": "p\u0254zd", "opening": "\u02c8Op\u0259n\u026a\u014b", "clicking": "\u02c8kl\u026ak\u026a\u014b",
    "scrolling": "\u02c8sk\u0279Ol\u026a\u014b", "please": "pli\u02d0z", "you": "ju", "the": "\u00f0\u0259",
    "to": "tu", "it": "\u026at", "is": "\u026az", "not": "n\u0251t", "here": "h\u026a\u0279",
    "there": "\u00f0\u025b\u0279", "go": "\u0261O", "on": "\u0251n", "got": "\u0261\u0251t",
    "sure": "\u0283\u028a\u0279", "done": "d\u028cn", "checking": "\u02c8\u02a7\u025bk\u026a\u014b",
    "confirm": "k\u0259n\u02c8f\u025c\u0279m",
}


class OnnxSessionProtocol(Protocol):
    """Minimal inference session protocol matching `onnxruntime.InferenceSession`."""

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, Any],
    ) -> Sequence[Any]: ...


SessionFactory = Callable[[Path, AudioConfig], OnnxSessionProtocol]
VoicesLoader = Callable[[Path], Mapping[str, np.ndarray]]


def _render_note(
    freq_hz: float,
    duration_ms: float,
    harmonic_weight: float,
    sample_rate: int,
) -> np.ndarray:
    n_samples = max(16, round(sample_rate * (duration_ms / 1000.0)))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    tone = np.sin(2.0 * np.pi * freq_hz * t) + harmonic_weight * np.sin(
        4.0 * np.pi * freq_hz * t
    )

    attack = max(4, min(n_samples // 4, round(sample_rate * 0.008)))
    release = max(4, min(n_samples // 2, round(sample_rate * 0.020)))
    env = np.ones(n_samples, dtype=np.float64)
    env[:attack] = 0.5 * (1.0 - np.cos(np.pi * np.arange(attack, dtype=np.float64) / attack))
    env[-release:] = 0.5 * (
        1.0 + np.cos(np.pi * np.arange(1, release + 1, dtype=np.float64) / release)
    )
    return tone * env


def synthesize_earcon(kind: EarconKind, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Synthesize a smooth -18 dBFS int16 earcon chime cached in < 1 MB RAM."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if kind not in _EARCON_SPECS:
        raise ValueError(f"Unknown earcon kind: {kind!r}")

    cache_key = (kind, sample_rate)
    cached = _EARCON_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    notes = _EARCON_SPECS[kind]
    gap_samples = max(1, round(sample_rate * 0.008))
    parts: list[np.ndarray] = []
    for idx, (freq_hz, duration_ms, harmonic) in enumerate(notes):
        if idx > 0:
            parts.append(np.zeros(gap_samples, dtype=np.float64))
        parts.append(_render_note(freq_hz, duration_ms, harmonic, sample_rate))

    wave = np.concatenate(parts)
    peak = float(np.max(np.abs(wave)))
    if peak > 0.0:
        wave = wave * (_EARCON_PEAK_INT16 / peak)
    pcm = np.clip(np.round(wave), -32768, 32767).astype(np.int16)
    pcm.setflags(write=False)
    _EARCON_CACHE[cache_key] = pcm
    return pcm.copy()


def earcon_cache_bytes() -> int:
    """Return total resident RAM bytes occupied by cached earcon waveforms."""
    return sum(arr.nbytes for arr in _EARCON_CACHE.values())


def _phonemize_fallback_word(word: str) -> str:
    phonemic = word.replace("'", "")
    for src, dst in _DIGRAPH_RULES:
        phonemic = phonemic.replace(src, dst)
    return phonemic.replace("g", "\u0261").replace("r", "\u0279")


def text_to_tokens(text: str, *, max_tokens: int = MAX_KOKORO_TOKENS) -> np.ndarray:
    """Convert text to Kokoro-82M v1.0 `int64` token IDs of shape `(1, seq_len)`."""
    cleaned = _WHITESPACE_RE.sub(" ", text.strip()).lower()
    if not cleaned:
        return np.array([[0, 0]], dtype=np.int64)

    if cleaned in _PHRASE_IPA:
        phonemic = _PHRASE_IPA[cleaned]
    else:
        parts: list[str] = []
        for piece in _WORD_TOKEN_RE.findall(cleaned):
            if piece in _WORD_IPA:
                parts.append(_WORD_IPA[piece])
            elif piece.isalpha() or "'" in piece:
                parts.append(_phonemize_fallback_word(piece))
            else:
                parts.append(" " if piece == "-" else piece)
        phonemic = "".join(parts)

    ids: list[int] = []
    for ch in phonemic:
        tok = KOKORO_VOCAB.get(ch)
        if tok is not None:
            ids.append(tok)
            if len(ids) >= max_tokens:
                break

    return np.array([[0, *ids, 0]], dtype=np.int64)


def resample_24k_to_16k_int16(
    audio_24k: np.ndarray,
    *,
    src_rate: int = KOKORO_SAMPLE_RATE,
    dst_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Resample float32 audio from 24 kHz to 16 kHz int16 via pure-NumPy linear interp."""
    src = np.asarray(audio_24k, dtype=np.float64).reshape(-1)
    if src.size == 0:
        return np.zeros(0, dtype=np.int16)
    if src_rate == dst_rate or src.size == 1:
        resampled = src
    else:
        dst_len = max(1, round((src.size * dst_rate) / float(src_rate)))
        src_positions = np.arange(src.size, dtype=np.float64)
        dst_positions = np.linspace(0.0, float(src.size - 1), dst_len, dtype=np.float64)
        resampled = np.interp(dst_positions, src_positions, src)
    clipped = np.clip(resampled, -1.0, 1.0)
    return np.ascontiguousarray(np.round(clipped * 32767.0), dtype=np.int16)


def _default_models_dir() -> Path:
    env_dir = os.environ.get("OPENDIVE_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser() / "models"
    return Path.home() / ".cache" / "opendive" / "models"


def build_ort_session_options(cfg: AudioConfig | None = None) -> Any:
    """Build mandatory single-thread, arena-disabled ORT SessionOptions (Gate S S3)."""
    import onnxruntime as ort

    active_cfg = cfg or AudioConfig()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = active_cfg.ort_intra_op_threads
    opts.inter_op_num_threads = active_cfg.ort_inter_op_threads
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = active_cfg.enable_cpu_mem_arena
    return opts


def _default_session_factory(model_path: Path, cfg: AudioConfig) -> OnnxSessionProtocol:
    import onnxruntime as ort

    if not model_path.is_file():
        raise FileNotFoundError(f"Kokoro ONNX model not found: {model_path}")
    opts = build_ort_session_options(cfg)
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _default_voices_loader(voices_path: Path) -> Mapping[str, np.ndarray]:
    if not voices_path.is_file():
        raise FileNotFoundError(f"Kokoro voices archive not found: {voices_path}")
    with np.load(str(voices_path), allow_pickle=False) as archive:
        return {name: np.asarray(archive[name], dtype=np.float32) for name in archive.files}


def _select_style_vector(voice_table: np.ndarray, token_count: int) -> np.ndarray:
    arr = np.asarray(voice_table, dtype=np.float32)
    if arr.ndim == 3:
        idx = min(max(token_count, 0), arr.shape[0] - 1)
        return np.ascontiguousarray(arr[idx].reshape(1, -1), dtype=np.float32)
    if arr.ndim == 2:
        idx = min(max(token_count, 0), arr.shape[0] - 1)
        return np.ascontiguousarray(arr[idx : idx + 1], dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr.reshape(1, -1), dtype=np.float32)
    raise ValueError(f"Unsupported Kokoro voice tensor shape: {arr.shape}")


class LazyKokoroTts:
    """Zero-GPL lazy-loaded Kokoro-82M int8 ONNX synthesizer with 60 s idle unload."""

    def __init__(
        self,
        cfg: AudioConfig | None = None,
        *,
        model_path: Path | str | None = None,
        voices_path: Path | str | None = None,
        default_voice: str = "af_heart",
        idle_timeout_s: float | None = None,
        session_factory: SessionFactory | None = None,
        voices_loader: VoicesLoader | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._cfg = cfg or AudioConfig()
        base_dir = _default_models_dir() / "kokoro"
        self.model_path: Path = (
            Path(model_path) if model_path is not None else base_dir / "kokoro-v1.0.int8.onnx"
        )
        self.voices_path: Path = (
            Path(voices_path) if voices_path is not None else base_dir / "voices-v1.0.bin"
        )
        self.default_voice: str = default_voice
        self.idle_timeout_s: float = (
            float(idle_timeout_s)
            if idle_timeout_s is not None
            else float(self._cfg.kokoro_unload_idle_s)
        )
        self._session_factory: SessionFactory = session_factory or _default_session_factory
        self._voices_loader: VoicesLoader = voices_loader or _default_voices_loader
        self._clock: Callable[[], float] = clock or time.monotonic

        self._lock = threading.Lock()
        self._session: OnnxSessionProtocol | None = None
        self._voices: Mapping[str, np.ndarray] | None = None
        self.last_used_monotonic: float | None = None
        self.load_count: int = 0
        self.unload_count: int = 0

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._session is not None and self._voices is not None

    def _ensure_loaded_locked(self) -> tuple[OnnxSessionProtocol, Mapping[str, np.ndarray]]:
        if self._session is None or self._voices is None:
            session = self._session_factory(self.model_path, self._cfg)
            voices = self._voices_loader(self.voices_path)
            if not voices:
                raise RuntimeError("Kokoro voices table is empty")
            self._session = session
            self._voices = voices
            self.load_count += 1
        return self._session, self._voices

    def _ensure_loaded(self) -> tuple[OnnxSessionProtocol, Mapping[str, np.ndarray]]:
        with self._lock:
            return self._ensure_loaded_locked()

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> np.ndarray:
        """Lazy-load Kokoro int8 ONNX, synthesize 24 kHz float32, and return 16 kHz int16."""
        if speed <= 0.0:
            raise ValueError(f"speed must be positive, got {speed}")
        with self._lock:
            session, voices = self._ensure_loaded_locked()
            tokens = text_to_tokens(text)
            inner_len = max(0, int(tokens.shape[1]) - 2)

            voice_key = voice or self.default_voice
            voice_table = voices[voice_key] if voice_key in voices else next(iter(voices.values()))
            style = _select_style_vector(voice_table, inner_len)
            speed_arr = np.array([float(speed)], dtype=np.float32)

            outputs = session.run(None, {"tokens": tokens, "style": style, "speed": speed_arr})
            if not outputs:
                raise RuntimeError("Kokoro ONNX session returned no output tensors")
            audio_24k = np.asarray(outputs[0], dtype=np.float32)
            self.last_used_monotonic = self._clock()
        return resample_24k_to_16k_int16(
            audio_24k,
            src_rate=KOKORO_SAMPLE_RATE,
            dst_rate=sample_rate,
        )

    def _unload_locked(self) -> bool:
        if self._session is None and self._voices is None:
            return False
        session = self._session
        voices = self._voices
        self._session = None
        self._voices = None
        del session, voices
        gc.collect()
        self.unload_count += 1
        return True

    def unload(self) -> bool:
        """Release ONNX session & voices and force GC to reclaim arena-free heap memory."""
        with self._lock:
            return self._unload_locked()

    def unload_if_idle(self, now: float | None = None) -> bool:
        """Unload Kokoro if idle for at least `idle_timeout_s` seconds (default 60 s)."""
        with self._lock:
            if self._session is None or self._voices is None or self.last_used_monotonic is None:
                return False
            current = self._clock() if now is None else now
            if (current - self.last_used_monotonic) >= self.idle_timeout_s:
                return self._unload_locked()
            return False
