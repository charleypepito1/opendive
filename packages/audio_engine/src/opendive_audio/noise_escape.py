"""Adaptive steady-noise escape tracker for hands-free voice endpointing.

Inspired by Freefall's pure-Python energy noise-escape rule (MIT License):
a steady sound below the utterance's peak speech level (e.g. PC fans or
gaming headset sidetone) is not silence to a VAD, so it can keep a turn
open until timeout. Once post-speech audio stays at least ``escape_db``
below the utterance's peak and within ``steady_db`` of a constant level
for ``escape_ms``, we close the turn cleanly and raise the noise floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def rms_dbfs(chunk: np.ndarray) -> float:
    """Compute RMS level in dBFS for a 1-D ``int16`` or ``float32`` PCM chunk."""
    arr = np.asarray(chunk)
    if arr.size == 0:
        return -120.0
    if arr.dtype == np.int16:
        f = arr.astype(np.float32) / 32768.0
    else:
        f = arr.astype(np.float32, copy=False)
    mean_sq = float(np.mean(f * f))
    if mean_sq <= 1e-12:
        return -120.0
    return 10.0 * math.log10(mean_sq)


@dataclass
class NoiseEscapeTracker:
    """Detect steady post-speech background noise (PC fans, AC hum) to end turns promptly."""

    sample_rate: int = 16000
    escape_ms: int = 750
    escape_db: float = 10.0
    steady_db: float = 6.0
    noise_floor_db: float = -60.0

    _peak_db: float = -120.0
    _steady_samples: int = 0
    _steady_lo: float = 0.0
    _steady_hi: float = 0.0

    def reset_utterance(self) -> None:
        """Reset per-utterance peak and steady-noise run counters."""
        self._peak_db = -120.0
        self._steady_samples = 0
        self._steady_lo = 0.0
        self._steady_hi = 0.0

    def observe_idle(self, chunk: np.ndarray) -> float:
        """Update ambient noise floor smoothly while no utterance is active."""
        db = rms_dbfs(chunk)
        if db < -25.0:
            self.noise_floor_db = 0.95 * self.noise_floor_db + 0.05 * db
        return db

    def observe_active(self, chunk: np.ndarray, *, speech_detected: bool) -> bool:
        """Track an active-utterance chunk; return True when steady noise should close the turn."""
        if self.escape_ms <= 0 or chunk.size == 0:
            return False
        samples = int(chunk.size)
        db = rms_dbfs(chunk)

        if speech_detected and db > self._peak_db:
            self._peak_db = db

        # Loud speech (within escape_db of peak) resets the steady-noise run.
        if self._peak_db <= -100.0 or db > self._peak_db - self.escape_db:
            self._steady_samples = 0
            return False

        if self._steady_samples == 0:
            self._steady_lo = db
            self._steady_hi = db
            self._steady_samples = samples
        else:
            lo = min(self._steady_lo, db)
            hi = max(self._steady_hi, db)
            if (hi - lo) <= self.steady_db:
                self._steady_lo = lo
                self._steady_hi = hi
                self._steady_samples += samples
            else:
                self._steady_lo = db
                self._steady_hi = db
                self._steady_samples = samples

        if self._steady_samples * 1000 >= self.escape_ms * self.sample_rate:
            self.noise_floor_db = max(self.noise_floor_db, self._steady_hi)
            return True
        return False


__all__ = ["NoiseEscapeTracker", "rms_dbfs"]
