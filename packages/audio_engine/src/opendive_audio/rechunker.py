"""Deterministic FIFO audio frame rechunker (160-sample 10 ms -> 512-sample VAD chunks)."""

from __future__ import annotations

import numpy as np

from opendive_audio.moonshine_stt import chunk_to_float32

DEFAULT_IN_CHUNK = 160
VAD_CHUNK_SAMPLES = 512


class FrameRechunker:
    """Deterministic FIFO rechunker converting 160-sample (10 ms) frames to 512-sample chunks."""

    def __init__(self, in_size: int = DEFAULT_IN_CHUNK, out_size: int = VAD_CHUNK_SAMPLES) -> None:
        if in_size <= 0 or out_size <= 0:
            raise ValueError(f"Chunk sizes must be positive, got {in_size} -> {out_size}")
        self.in_size = in_size
        self.out_size = out_size
        self._buffer: np.ndarray | None = None

    @property
    def pending_samples(self) -> int:
        return 0 if self._buffer is None else int(self._buffer.size)

    def reset(self) -> None:
        """Clear all buffered samples."""
        self._buffer = None

    def push(self, chunk: np.ndarray) -> list[np.ndarray]:
        """Push a 1-D ``int16`` or ``float32`` chunk and return all complete ``(out_size,)`` chunks."""
        arr = np.asarray(chunk)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        if arr.ndim != 1:
            raise ValueError(f"FrameRechunker expects 1-D audio chunks, got shape {arr.shape}")
        if arr.dtype not in (np.int16, np.float32):
            arr = arr.astype(np.float32)
        if arr.size == 0:
            return []

        if self._buffer is None or self._buffer.size == 0:
            combined = np.ascontiguousarray(arr)
        elif self._buffer.dtype != arr.dtype:
            combined = np.concatenate((chunk_to_float32(self._buffer), chunk_to_float32(arr)))
        else:
            combined = np.concatenate((self._buffer, arr))

        n_complete = combined.size // self.out_size
        if n_complete == 0:
            self._buffer = combined.copy()
            return []

        consumed = n_complete * self.out_size
        out = [combined[i : i + self.out_size].copy() for i in range(0, consumed, self.out_size)]
        rem = combined[consumed:]
        self._buffer = rem.copy() if rem.size > 0 else None
        return out


__all__ = ["DEFAULT_IN_CHUNK", "VAD_CHUNK_SAMPLES", "FrameRechunker"]
