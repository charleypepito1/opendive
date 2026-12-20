"""Zero-latency pre-cached Kokoro micro-acknowledgments with strict anti-annoyance restraint.

Pre-synthesizes a tiny set of calm, concise 1-2 word cues into RAM (< 200 KB total)
using Apache-2.0 ``LazyKokoroTts`` and immediately unloads the 88 MiB ONNX session so
resident memory stays minimal. Playback is non-blocking, cooldown-gated, Blindfold-aware,
and cuts off immediately on barge-in or ``Esc``.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from typing import Literal

import numpy as np

from opendive_audio.feedback import TARGET_SAMPLE_RATE, LazyKokoroTts

AckCategory = Literal["working", "done", "confirm"]
VoiceAckMode = Literal["brief", "text_only", "off"]
PlaybackFn = Callable[[np.ndarray, int], None]
StopPlaybackFn = Callable[[], None]

DEFAULT_ACK_PHRASES: dict[AckCategory, tuple[str, ...]] = {
    "working": ("On it.", "Got it.", "Sure.", "Checking."),
    "done": ("Done.", "Here you go."),
    "confirm": ("Confirm?",),
}

DEFAULT_COOLDOWN_S: float = 3.5
# Gentle -14 dBFS ceiling so micro-acks never startle over music or video.
_ACK_PEAK_INT16 = (10.0 ** (-14.0 / 20.0)) * 32767.0


def _normalize_ack_pcm(pcm: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak > _ACK_PEAK_INT16 and peak > 0.0:
        scaled = np.clip(np.round(arr.astype(np.float64) * (_ACK_PEAK_INT16 / peak)), -32768, 32767)
        arr = scaled.astype(np.int16)
    arr = np.ascontiguousarray(arr, dtype=np.int16)
    arr.setflags(write=False)
    return arr


def _default_play_pcm(pcm: np.ndarray, sample_rate: int) -> None:
    try:
        import sounddevice as sd

        sd.play(pcm, samplerate=sample_rate, blocking=False)
    except Exception:
        return


def _default_stop_pcm() -> None:
    try:
        import sounddevice as sd

        sd.stop()
    except Exception:
        return


class MicroAckPlayer:
    """Non-blocking, cooldown-gated player for pre-cached Kokoro micro-acks."""

    def __init__(
        self,
        *,
        tts: LazyKokoroTts | None = None,
        mode: VoiceAckMode = "brief",
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        sample_rate: int = TARGET_SAMPLE_RATE,
        play_fn: PlaybackFn | None = None,
        stop_fn: StopPlaybackFn | None = None,
        clock: Callable[[], float] | None = None,
        phrases: dict[AckCategory, tuple[str, ...]] | None = None,
    ) -> None:
        self._tts = tts
        self._mode: VoiceAckMode = mode
        self._cooldown_s = max(0.0, float(cooldown_s))
        self._sample_rate = int(sample_rate)
        self._play_fn: PlaybackFn = play_fn or _default_play_pcm
        self._stop_fn: StopPlaybackFn = stop_fn or _default_stop_pcm
        self._clock: Callable[[], float] = clock or time.monotonic
        self._phrases = phrases or DEFAULT_ACK_PHRASES
        self._lock = threading.Lock()
        self._cache: dict[str, np.ndarray] = {}
        self._cursor: dict[AckCategory, int] = {"working": 0, "done": 0, "confirm": 0}
        self._last_played_at: float = -1e9
        self._last_phrase: str | None = None
        self._warm_started: bool = False

    @property
    def mode(self) -> VoiceAckMode:
        return self._mode

    def set_mode(self, mode: VoiceAckMode) -> None:
        with self._lock:
            self._mode = mode
        if mode != "brief":
            self.stop()

    @property
    def cached_bytes(self) -> int:
        with self._lock:
            return sum(arr.nbytes for arr in self._cache.values())

    @property
    def cached_count(self) -> int:
        with self._lock:
            return len(self._cache)

    def warm_cache(self, *, unload_after: bool = True) -> int:
        """Synthesize all short micro-ack clips once into RAM, then unload Kokoro ORT weights."""
        tts = self._tts
        if tts is None:
            return 0
        built: dict[str, np.ndarray] = {}
        try:
            for pool in self._phrases.values():
                for phrase in pool:
                    if phrase in built:
                        continue
                    pcm = tts.synthesize(phrase, speed=1.08, sample_rate=self._sample_rate)
                    if pcm.size > 0:
                        built[phrase] = _normalize_ack_pcm(pcm)
        except Exception:
            # Missing Kokoro weights or runtime error degrades silently to HUD text only.
            pass
        finally:
            if unload_after:
                with contextlib.suppress(Exception):
                    tts.unload()
        if built:
            with self._lock:
                self._cache.update(built)
        return len(built)

    def warm_cache_async(self, *, unload_after: bool = True) -> None:
        """Warm micro-ack PCM cache on a daemon background thread (zero startup stall)."""
        with self._lock:
            if self._warm_started or self._tts is None:
                return
            self._warm_started = True
        threading.Thread(
            target=self.warm_cache,
            kwargs={"unload_after": unload_after},
            name="opendive-micro-ack-warm",
            daemon=True,
        ).start()

    def _pick_phrase(self, category: AckCategory) -> str | None:
        pool = self._phrases.get(category, ())
        if not pool:
            return None
        idx = self._cursor.get(category, 0) % len(pool)
        phrase = pool[idx]
        if len(pool) > 1 and phrase == self._last_phrase:
            idx = (idx + 1) % len(pool)
            phrase = pool[idx]
        self._cursor[category] = (idx + 1) % len(pool)
        return phrase

    def play(
        self,
        category: AckCategory,
        *,
        blindfold_active: bool = False,
        force: bool = False,
    ) -> str | None:
        """Play a pre-cached micro-ack in 0 ms when permitted by mode, cooldown, and Blindfold."""
        if blindfold_active:
            return None
        with self._lock:
            if self._mode != "brief":
                return None
            now = self._clock()
            if not force and (now - self._last_played_at) < self._cooldown_s:
                return None
            phrase = self._pick_phrase(category)
            if phrase is None:
                return None
            pcm = self._cache.get(phrase)
            if pcm is None or pcm.size == 0:
                return None
            self._last_played_at = now
            self._last_phrase = phrase
        try:
            self._play_fn(pcm, self._sample_rate)
        except Exception:
            return None
        return phrase

    def stop(self) -> None:
        """Immediately halt any active micro-ack playback (barge-in, Esc, or abort)."""
        with contextlib.suppress(Exception):
            self._stop_fn()


__all__ = [
    "DEFAULT_ACK_PHRASES",
    "DEFAULT_COOLDOWN_S",
    "AckCategory",
    "MicroAckPlayer",
    "VoiceAckMode",
]
