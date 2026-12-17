"""Split pywebrtc-audio AEC3+HPF (Branch A) and NS+AGC2 (Branch B) audio bridge."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pywebrtc_audio

from opendive_protocol.config import AudioConfig

AecMode = Literal["webrtc", "chime_mute", "off"]

_EPS = 1e-12
_ACTIVE_FAR_RMS_THRESHOLD = 50.0  # ~ -56 dBFS in int16 scale
_ACTIVE_NEAR_RMS_THRESHOLD = 20.0  # avoid dividing silence by silence


@dataclass(frozen=True, slots=True)
class SplitAudioFrame:
    """Output frame split into clap-safe Branch A and speech-conditioned Branch B."""

    branch_a: np.ndarray
    branch_b: np.ndarray
    erle_db: float | None = None
    chime_muted: bool = False


def coerce_1d_int16(frame: np.ndarray, expected_len: int = 160, name: str = "frame") -> np.ndarray:
    """Strictly coerce `(N,)` or `(N, 1)` / `(1, N)` arrays into contiguous 1-D `int16`."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        if arr.shape == (expected_len, 1):
            arr = arr[:, 0]
        elif arr.shape == (1, expected_len):
            arr = arr[0, :]
        else:
            raise ValueError(
                f"{name} must have shape ({expected_len},) or ({expected_len}, 1); got {arr.shape}"
            )
    elif arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D or mono 2-D; got {arr.ndim}-D shape {arr.shape}")

    if arr.shape != (expected_len,):
        raise ValueError(f"{name} length mismatch: expected {expected_len}, got {arr.shape[0]}")

    return np.ascontiguousarray(arr, dtype=np.int16)


class SplitAecBridge:
    """Two-stage WebRTC audio bridge preserving clap impulses on Branch A.

    Stage 1 (pre-fork): AEC3 + high-pass filter ONLY (no NS, no AGC) -> Branch A.
    Stage 2 (Branch B only): WebRTC NS (level 1) + AGC2 -> speech VAD/turn/STT.
    """

    def __init__(
        self,
        cfg: AudioConfig | None = None,
        *,
        erle_window_frames: int = 50,
        min_erle_frames: int = 20,
        low_erle_threshold_db: float = 8.0,
        chime_tail_ms: int = 150,
        bypass_ns_for_stt: bool = False,
    ) -> None:
        self._cfg = cfg or AudioConfig()
        self.sample_rate: int = self._cfg.sample_rate
        self.blocksize: int = self._cfg.blocksize
        self.stream_delay_ms: int = self._cfg.stream_delay_ms
        self.aec_mode: AecMode = self._cfg.aec_mode
        self.bypass_ns_for_stt: bool = bool(bypass_ns_for_stt)

        self._low_erle_threshold_db = low_erle_threshold_db
        self._min_erle_frames = max(1, min_erle_frames)
        frame_ms = (1000.0 * self.blocksize) / float(self.sample_rate)
        self._chime_tail_frames = max(0, round(chime_tail_ms / frame_ms))
        self._chime_tail_remaining = 0

        self._zero_frame = np.zeros(self.blocksize, dtype=np.int16)
        self._zero_frame.setflags(write=False)

        self._erle_energies: deque[tuple[float, float]] = deque(maxlen=max(1, erle_window_frames))

        self._stage1 = pywebrtc_audio.AudioProcessor(
            sample_rate=self.sample_rate,
            num_channels=1,
            echo_cancellation=True,
            high_pass_filter=True,
            noise_suppression=False,
            auto_gain_control=False,
            stream_delay_ms=self.stream_delay_ms,
        )
        self._branch_b = pywebrtc_audio.AudioProcessor(
            sample_rate=self.sample_rate,
            num_channels=1,
            echo_cancellation=False,
            high_pass_filter=False,
            noise_suppression=True,
            auto_gain_control=True,
            ns_level=1,
        )

    @property
    def rolling_erle_db(self) -> float | None:
        """Rolling Echo Return Loss Enhancement (dB) over active far-end frames."""
        if not self._erle_energies:
            return None
        near_sum = sum(pair[0] for pair in self._erle_energies)
        aec_sum = sum(pair[1] for pair in self._erle_energies)
        return 10.0 * math.log10((near_sum + _EPS) / (aec_sum + _EPS))

    @property
    def active_erle_frame_count(self) -> int:
        """Number of active far-end frames currently in the rolling ERLE window."""
        return len(self._erle_energies)

    def recommend_chime_mute(self) -> bool:
        """Return True when sustained ERLE < 8.0 dB (e.g. split USB-mic + BT-speaker clocks)."""
        if len(self._erle_energies) < self._min_erle_frames:
            return False
        erle = self.rolling_erle_db
        return erle is not None and erle < self._low_erle_threshold_db

    def reset(self) -> None:
        """Reset WebRTC DSP filter states, ERLE telemetry, and chime mute tail."""
        self._stage1.reset()
        self._branch_b.reset()
        self._erle_energies.clear()
        self._chime_tail_remaining = 0

    def process(
        self,
        near: np.ndarray,
        far: np.ndarray | None = None,
        *,
        chime_active: bool = False,
    ) -> SplitAudioFrame:
        """Process one 10 ms mono frame pair into Branch A (clap) and Branch B (speech)."""
        near_1d = coerce_1d_int16(near, self.blocksize, name="near")
        far_1d = (
            self._zero_frame
            if far is None
            else coerce_1d_int16(far, self.blocksize, name="far")
        )

        if self.aec_mode == "off":
            return SplitAudioFrame(
                branch_a=near_1d.copy(),
                branch_b=near_1d.copy(),
                erle_db=None,
                chime_muted=False,
            )

        if self.aec_mode == "chime_mute":
            far_has_signal = chime_active or bool(np.any(far_1d))
            if far_has_signal:
                self._chime_tail_remaining = self._chime_tail_frames
                muted = np.zeros(self.blocksize, dtype=np.int16)
                return SplitAudioFrame(
                    branch_a=muted,
                    branch_b=muted.copy(),
                    erle_db=None,
                    chime_muted=True,
                )
            if self._chime_tail_remaining > 0:
                self._chime_tail_remaining -= 1
                muted = np.zeros(self.blocksize, dtype=np.int16)
                return SplitAudioFrame(
                    branch_a=muted,
                    branch_b=muted.copy(),
                    erle_db=None,
                    chime_muted=True,
                )
            branch_b_raw = self._branch_b.process(near_1d)
            branch_b_out = coerce_1d_int16(np.asarray(branch_b_raw), self.blocksize, name="branch_b")
            return SplitAudioFrame(
                branch_a=near_1d.copy(),
                branch_b=branch_b_out,
                erle_db=None,
                chime_muted=False,
            )

        # Default: aec_mode == "webrtc"
        far_active = chime_active or bool(np.any(far_1d))
        if self.bypass_ns_for_stt and not far_active:
            # Clean raw PCM pass-through when no speaker playback needs echo cancellation.
            return SplitAudioFrame(
                branch_a=near_1d.copy(),
                branch_b=near_1d.copy(),
                erle_db=None,
                chime_muted=False,
            )

        stage1_raw = self._stage1.process(near_1d, far_1d)
        branch_a_out = coerce_1d_int16(np.asarray(stage1_raw), self.blocksize, name="branch_a")

        if self.bypass_ns_for_stt:
            branch_b_out = branch_a_out.copy()
        else:
            branch_b_raw = self._branch_b.process(branch_a_out)
            branch_b_out = coerce_1d_int16(np.asarray(branch_b_raw), self.blocksize, name="branch_b")

        erle_db = self._update_erle(near_1d, far_1d, branch_a_out)
        return SplitAudioFrame(
            branch_a=branch_a_out,
            branch_b=branch_b_out,
            erle_db=erle_db,
            chime_muted=False,
        )

    def _update_erle(
        self,
        near_1d: np.ndarray,
        far_1d: np.ndarray,
        aec_1d: np.ndarray,
    ) -> float | None:
        far_f = far_1d.astype(np.float64)
        far_rms = math.sqrt(float(np.mean(far_f * far_f)))
        if far_rms < _ACTIVE_FAR_RMS_THRESHOLD:
            return None

        near_f = near_1d.astype(np.float64)
        near_power = float(np.mean(near_f * near_f))
        if math.sqrt(near_power) < _ACTIVE_NEAR_RMS_THRESHOLD:
            return None

        aec_f = aec_1d.astype(np.float64)
        aec_power = float(np.mean(aec_f * aec_f))
        self._erle_energies.append((near_power, aec_power))
        return 10.0 * math.log10((near_power + _EPS) / (aec_power + _EPS))
