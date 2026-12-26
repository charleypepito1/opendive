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

from opendive_audio.feedback import (
    KOKORO_SAMPLE_RATE,
    TARGET_SAMPLE_RATE,
    LazyKokoroTts,
    resample_24k_to_16k_int16,
)

AckCategory = Literal["working", "done", "confirm"]
VoiceAckMode = Literal["brief", "text_only", "off"]
PlaybackFn = Callable[[np.ndarray, int], None]
DuplexPlaybackFn = Callable[[np.ndarray], bool]
StopPlaybackFn = Callable[[], None]

DEFAULT_ACK_PHRASES: dict[AckCategory, tuple[str, ...]] = {
    "working": ("On it.", "Got it.", "Sure.", "Checking."),
    "done": ("Done.", "Here you go."),
    "confirm": ("Confirm?",),
}

DEFAULT_COOLDOWN_S: float = 3.5
# Soft -16 dBFS ceiling so micro-acks sound warm and never startle over video or music.
_ACK_PEAK_INT16 = (10.0 ** (-16.0 / 20.0)) * 32767.0


def _normalize_ack_pcm(pcm: np.ndarray, *, sample_rate: int = KOKORO_SAMPLE_RATE) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak <= 0.0:
        return np.zeros(0, dtype=np.int16)

    # Trim Kokoro's ~400 ms leading and ~500 ms trailing dead silence for instant playback.
    active = np.flatnonzero(np.abs(arr) >= max(48.0, peak * 0.025))
    if active.size > 0:
        lead_pad = max(1, round(sample_rate * 0.018))
        tail_pad = max(1, round(sample_rate * 0.032))
        start = max(0, int(active[0]) - lead_pad)
        end = min(arr.size, int(active[-1]) + tail_pad)
        arr = arr[start:end]

    work = arr.astype(np.float64)
    if peak > _ACK_PEAK_INT16:
        work = work * (_ACK_PEAK_INT16 / peak)

    # Smooth 8 ms cosine fade-in and 16 ms cosine fade-out so clips never pop or click.
    n = work.size
    fade_in = min(n // 4, max(4, round(sample_rate * 0.008)))
    fade_out = min(n // 3, max(4, round(sample_rate * 0.016)))
    if fade_in > 1:
        work[:fade_in] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_in, dtype=np.float64) / fade_in))
    if fade_out > 1:
        work[-fade_out:] *= 0.5 * (
            1.0 + np.cos(np.pi * np.arange(1, fade_out + 1, dtype=np.float64) / fade_out)
        )

    out = np.ascontiguousarray(np.clip(np.round(work), -32768, 32767), dtype=np.int16)
    out.setflags(write=False)
    return out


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
        sample_rate: int = KOKORO_SAMPLE_RATE,
        play_fn: PlaybackFn | None = None,
        stop_fn: StopPlaybackFn | None = None,
        duplex_playback_fn: DuplexPlaybackFn | None = None,
        duplex_stop_fn: StopPlaybackFn | None = None,
        clock: Callable[[], float] | None = None,
        phrases: dict[AckCategory, tuple[str, ...]] | None = None,
    ) -> None:
        self._tts = tts
        self._mode: VoiceAckMode = mode
        self._cooldown_s = max(0.0, float(cooldown_s))
        self._sample_rate = int(sample_rate)
        self._play_fn: PlaybackFn = play_fn or _default_play_pcm
        self._stop_fn: StopPlaybackFn = stop_fn or _default_stop_pcm
        self._duplex_playback_fn: DuplexPlaybackFn | None = duplex_playback_fn
        self._duplex_stop_fn: StopPlaybackFn | None = duplex_stop_fn
        self._clock: Callable[[], float] = clock or time.monotonic
        self._phrases = phrases or DEFAULT_ACK_PHRASES
        self._lock = threading.Lock()
        self._cache: dict[str, np.ndarray] = {}
        self._cursor: dict[AckCategory, int] = {"working": 0, "done": 0, "confirm": 0}
        self._last_played_at: float = -1e9
        self._last_phrase: str | None = None
        self._warm_started: bool = False
        self._blindfold_active: bool = False

    @property
    def mode(self) -> VoiceAckMode:
        return self._mode

    @property
    def blindfold_active(self) -> bool:
        with self._lock:
            return self._blindfold_active

    def set_blindfold(self, active: bool) -> None:
        with self._lock:
            self._blindfold_active = bool(active)
        if active:
            self.stop()

    def set_mode(self, mode: VoiceAckMode) -> None:
        should_warm = False
        with self._lock:
            self._mode = mode
            if mode == "brief" and not self._cache and self._tts is not None:
                should_warm = True
        if mode != "brief":
            self.stop()
        elif should_warm:
            self.warm_cache_async(unload_after=True)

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
                    pcm = tts.synthesize(phrase, speed=1.0, sample_rate=self._sample_rate)
                    if pcm.size > 0:
                        trimmed = _normalize_ack_pcm(pcm, sample_rate=self._sample_rate)
                        if trimmed.size > 0:
                            built[phrase] = trimmed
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
        else:
            with self._lock:
                if not self._cache:
                    self._warm_started = False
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

    def _select_cached_phrase(self, category: AckCategory) -> tuple[str, np.ndarray] | None:
        pool = self._phrases.get(category, ())
        if not pool:
            return None
        idx = self._cursor.get(category, 0) % len(pool)
        phrase = pool[idx]
        if len(pool) > 1 and phrase == self._last_phrase:
            idx = (idx + 1) % len(pool)
            phrase = pool[idx]
        pcm = self._cache.get(phrase)
        if pcm is None or pcm.size == 0:
            return None
        self._cursor[category] = (idx + 1) % len(pool)
        return (phrase, pcm)

    def _to_16k_pcm(self, pcm: np.ndarray) -> np.ndarray:
        if self._sample_rate == TARGET_SAMPLE_RATE:
            return pcm
        return resample_24k_to_16k_int16(
            pcm.astype(np.float64) / 32767.0,
            src_rate=self._sample_rate,
            dst_rate=TARGET_SAMPLE_RATE,
        )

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
            if self._blindfold_active or self._mode != "brief":
                return None
            now = self._clock()
            if not force and (now - self._last_played_at) < self._cooldown_s:
                return None
            hit = self._select_cached_phrase(category)
            if hit is None:
                return None
            phrase, pcm = hit
            self._last_played_at = now
            self._last_phrase = phrase
            duplex_fn = self._duplex_playback_fn
        if duplex_fn is not None:
            routed = False
            with contextlib.suppress(Exception):
                routed = bool(duplex_fn(self._to_16k_pcm(pcm)))
            if routed:
                return phrase
        try:
            self._play_fn(pcm, self._sample_rate)
        except Exception:
            return None
        return phrase

    def speak_text(self, text: str, *, blindfold_active: bool = False) -> bool:
        """Synthesize and speak a short spoken response (e.g. voice Q&A / clue) via Kokoro + AEC3."""
        cleaned = " ".join((text or "").strip().split())
        if not cleaned or blindfold_active:
            return False
        with self._lock:
            if self._blindfold_active or self._mode == "off" or self._tts is None:
                return False
            tts = self._tts
            duplex_fn = self._duplex_playback_fn
        try:
            pcm = tts.synthesize(cleaned[:400], speed=1.0, sample_rate=self._sample_rate)
        except Exception:
            return False
        if pcm.size == 0:
            return False
        if duplex_fn is not None:
            routed = False
            with contextlib.suppress(Exception):
                routed = bool(duplex_fn(self._to_16k_pcm(pcm)))
            if routed:
                return True
        try:
            self._play_fn(pcm, self._sample_rate)
        except Exception:
            return False
        return True

    def speak_text_async(self, text: str, *, blindfold_active: bool = False) -> None:
        """Speak ``text`` on a non-blocking daemon thread so WS event dispatch never stalls."""
        cleaned = " ".join((text or "").strip().split())
        if not cleaned or blindfold_active:
            return
        with self._lock:
            if self._blindfold_active or self._mode == "off" or self._tts is None:
                return
        threading.Thread(
            target=self.speak_text,
            args=(cleaned,),
            kwargs={"blindfold_active": blindfold_active},
            name="opendive-tts-speak",
            daemon=True,
        ).start()

    def stop(self) -> None:
        """Immediately halt any active micro-ack playback (barge-in, Esc, or abort)."""
        if self._duplex_stop_fn is not None:
            with contextlib.suppress(Exception):
                self._duplex_stop_fn()
        with contextlib.suppress(Exception):
            self._stop_fn()


__all__ = [
    "DEFAULT_ACK_PHRASES",
    "DEFAULT_COOLDOWN_S",
    "AckCategory",
    "DuplexPlaybackFn",
    "MicroAckPlayer",
    "VoiceAckMode",
]
