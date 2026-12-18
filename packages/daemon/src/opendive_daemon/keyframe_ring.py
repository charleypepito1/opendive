"""Event-driven, RAM-only mutable JPEG keyframe ring buffer with 8x8 Grid-Cell MAD dedup.

All visual history stays strictly in process RAM inside mutable ``bytearray`` buffers
so ``purge_blindfold()`` and ring eviction zero sensitive pixels in-place immediately.
"""

from __future__ import annotations

import io
import logging
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

logger = logging.getLogger(__name__)

RING_CAPACITY_MAC = 6
RING_CAPACITY_WIN = 8
KEYFRAME_MAX_DIM = 1280
JPEG_QUALITY = 74
GRID_GLOBAL_MAD = 2.5
GRID_MAX_CELL = 12.0
GRID_MULTI_CELL_THRESH = 8.0
GRID_MULTI_CELL_MIN_COUNT = 2

KeyframeObserver = Callable[["KeyframeEntry"], None]


def _default_capacity(platform: str | None = None) -> int:
    plat = sys.platform if platform is None else platform
    return RING_CAPACITY_WIN if plat.startswith("win") else RING_CAPACITY_MAC


def fast_sig_32x32(image: Image.Image) -> NDArray[np.int16]:
    """Compute a 32x32 grayscale perceptual signature (~0.16 ms on 1080p/1600p)."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    coarse = rgb.resize((128, 128), Image.Resampling.NEAREST)
    pooled = coarse.convert("L").resize((32, 32), Image.Resampling.BOX)
    return np.array(pooled, dtype=np.int16, copy=True)


def grid_cell_mad(sig_new: NDArray[np.int16], sig_prev: NDArray[np.int16]) -> tuple[float, float, int]:
    """Compute global MAD, max 8x8 grid-cell MAD, and hot-cell count across two 32x32 sigs."""
    diff = np.abs(sig_new - sig_prev)
    global_mad = float(diff.mean())
    cells = diff.reshape(8, 4, 8, 4).mean(axis=(1, 3))
    return global_mad, float(cells.max()), int((cells >= GRID_MULTI_CELL_THRESH).sum())


def should_accept_frame(sig_new: NDArray[np.int16], sig_prev: NDArray[np.int16] | None) -> tuple[bool, float, float]:
    """Return ``(accepted, global_mad, max_cell_mad)`` for a candidate keyframe signature."""
    if sig_prev is None:
        return True, 255.0, 255.0
    global_mad, max_cell, hot_cells = grid_cell_mad(sig_new, sig_prev)
    accepted = (
        global_mad >= GRID_GLOBAL_MAD
        or max_cell >= GRID_MAX_CELL
        or (hot_cells >= GRID_MULTI_CELL_MIN_COUNT and max_cell >= GRID_MULTI_CELL_THRESH)
    )
    return accepted, global_mad, max_cell


def encode_keyframe_jpeg(
    image: Image.Image, *, max_dim: int = KEYFRAME_MAX_DIM, quality: int = JPEG_QUALITY
) -> tuple[bytearray, tuple[int, int]]:
    """Downscale ``image`` preserving aspect ratio and encode to mutable JPEG 4:2:0 bytes."""
    w, h = image.size
    work = image
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        work = work.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
    if work.mode != "RGB":
        work = work.convert("RGB")
    out_size = (work.width, work.height)
    buf = io.BytesIO()
    try:
        work.save(buf, format="JPEG", quality=quality, subsampling=2)
        payload = bytearray(buf.getvalue())
    finally:
        buf.close()
    return payload, out_size


@dataclass(slots=True)
class KeyframeEntry:
    """Single compressed keyframe held exclusively in RAM with DPI projection metadata."""

    timestamp: float
    trigger_event: str
    app_id: str
    window_id: str
    window_title: str
    etld_plus_1: str
    jpeg_buf: bytearray
    sig_32: NDArray[np.int16]
    logical_bounds: tuple[float, float, float, float]
    stored_size: tuple[int, int]
    global_mad: float = 0.0
    max_cell_mad: float = 0.0
    mog_marks: list[Any] | None = None
    dom_summary: str | None = None

    def scale_factors(self) -> tuple[float, float]:
        """Return ``(scale_x, scale_y)`` mapping logical OS points to stored JPEG pixels."""
        _, _, log_w, log_h = self.logical_bounds
        stored_w, stored_h = self.stored_size
        sx = (stored_w / log_w) if log_w > 0.0 and stored_w > 0 else 1.0
        sy = (stored_h / log_h) if log_h > 0.0 and stored_h > 0 else 1.0
        return sx, sy

    def to_logical(self, px_x: float, px_y: float) -> tuple[float, float]:
        """Project stored JPEG pixel coordinates ``(px_x, px_y)`` into logical OS coordinates."""
        origin_x, origin_y, _, _ = self.logical_bounds
        sx, sy = self.scale_factors()
        return origin_x + (px_x / sx), origin_y + (px_y / sy)

    def zero_in_place(self) -> None:
        """Overwrite JPEG bytes and perceptual signature with zeroes in-place."""
        if self.jpeg_buf:
            self.jpeg_buf[:] = b"\x00" * len(self.jpeg_buf)
        self.sig_32.fill(0)
        self.mog_marks = None
        self.dom_summary = None


class KeyframeRingBuffer:
    """Thread-safe RAM-only ring buffer of settled, Grid-MAD-deduplicated desktop keyframes."""

    def __init__(
        self, *, capacity: int | None = None, max_dim: int = KEYFRAME_MAX_DIM, jpeg_quality: int = JPEG_QUALITY
    ) -> None:
        cap = _default_capacity() if capacity is None else int(capacity)
        if cap < 1:
            raise ValueError(f"capacity must be >= 1, got {cap}")
        if max_dim < 64:
            raise ValueError(f"max_dim must be >= 64, got {max_dim}")
        if not (1 <= jpeg_quality <= 100):
            raise ValueError(f"jpeg_quality must be in [1, 100], got {jpeg_quality}")
        self._capacity = cap
        self._max_dim = max_dim
        self._jpeg_quality = jpeg_quality
        self._lock = threading.RLock()
        self._ring: deque[KeyframeEntry] = deque()
        self._observers: list[KeyframeObserver] = []

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def max_dim(self) -> int:
        return self._max_dim

    @property
    def jpeg_quality(self) -> int:
        return self._jpeg_quality

    def __len__(self) -> int:
        with self._lock:
            return len(self._ring)

    def push(
        self,
        image: Image.Image,
        *,
        trigger_event: str,
        app_id: str = "",
        window_id: str = "",
        window_title: str = "",
        etld_plus_1: str = "",
        logical_bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        timestamp: float | None = None,
        force: bool = False,
    ) -> KeyframeEntry | None:
        """Deduplicate and store ``image`` as a mutable JPEG keyframe; return entry or None."""
        sig_new = fast_sig_32x32(image)
        with self._lock:
            prev_sig = self._ring[-1].sig_32 if self._ring else None
            accepted, g_mad, m_cell = should_accept_frame(sig_new, prev_sig)
            if not accepted and not force:
                return None
            jpeg_buf, stored_size = encode_keyframe_jpeg(
                image, max_dim=self._max_dim, quality=self._jpeg_quality
            )
            entry = KeyframeEntry(
                timestamp=time.monotonic() if timestamp is None else float(timestamp),
                trigger_event=trigger_event,
                app_id=app_id,
                window_id=window_id,
                window_title=window_title,
                etld_plus_1=etld_plus_1,
                jpeg_buf=jpeg_buf,
                sig_32=sig_new,
                logical_bounds=logical_bounds,
                stored_size=stored_size,
                global_mad=g_mad,
                max_cell_mad=m_cell,
            )
            while len(self._ring) >= self._capacity:
                self._ring.popleft().zero_in_place()
            self._ring.append(entry)
            observers = list(self._observers)

        for observer in observers:
            try:
                observer(entry)
            except Exception:
                logger.exception("Keyframe observer failed for trigger=%s", trigger_event)
        return entry

    def push_live(
        self,
        image: Image.Image,
        *,
        trigger_event: str = "live_capture",
        app_id: str = "",
        window_id: str = "",
        window_title: str = "",
        etld_plus_1: str = "",
        logical_bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        timestamp: float | None = None,
    ) -> KeyframeEntry:
        """Unconditionally store a live speech-onset capture into the ring (``force=True``)."""
        entry = self.push(
            image,
            trigger_event=trigger_event,
            app_id=app_id,
            window_id=window_id,
            window_title=window_title,
            etld_plus_1=etld_plus_1,
            logical_bounds=logical_bounds,
            timestamp=timestamp,
            force=True,
        )
        assert entry is not None
        return entry

    def latest(self) -> KeyframeEntry | None:
        """Return the most recently stored keyframe, or None when empty."""
        with self._lock:
            return self._ring[-1] if self._ring else None

    def entries(self) -> list[KeyframeEntry]:
        """Return a chronological snapshot (oldest -> newest) of stored keyframes."""
        with self._lock:
            return list(self._ring)

    def ram_bytes(self) -> int:
        """Return exact RAM footprint in bytes of all stored JPEG buffers and 32x32 signatures."""
        with self._lock:
            return sum(len(entry.jpeg_buf) + entry.sig_32.nbytes for entry in self._ring)

    def purge_blindfold(self) -> int:
        """Zero every stored JPEG buffer and signature in-place, clear the ring, and return count."""
        with self._lock:
            count = len(self._ring)
            for entry in self._ring:
                entry.zero_in_place()
            self._ring.clear()
            return count

    def select_temporal_window(
        self, *, max_frames: int = 3, max_lookback_s: float = 30.0, now_ts: float | None = None
    ) -> list[KeyframeEntry]:
        """Return up to ``max_frames`` distinct chronological frames within ``max_lookback_s``."""
        if max_frames <= 0:
            return []
        with self._lock:
            snapshot = list(self._ring)
        if not snapshot:
            return []
        ref_ts = time.monotonic() if now_ts is None else float(now_ts)
        recent = [e for e in snapshot if e.timestamp >= ref_ts - max_lookback_s]
        recent.sort(key=lambda e: e.timestamp)
        return recent[-max_frames:]

    def add_observer(self, cb: KeyframeObserver) -> None:
        """Register an observer notified after each accepted keyframe."""
        with self._lock:
            if cb not in self._observers:
                self._observers.append(cb)

    def remove_observer(self, cb: KeyframeObserver) -> None:
        """Unregister a previously added observer (no-op if absent)."""
        with self._lock:
            if cb in self._observers:
                self._observers.remove(cb)


__all__ = [
    "GRID_GLOBAL_MAD",
    "GRID_MAX_CELL",
    "GRID_MULTI_CELL_MIN_COUNT",
    "GRID_MULTI_CELL_THRESH",
    "JPEG_QUALITY",
    "KEYFRAME_MAX_DIM",
    "RING_CAPACITY_MAC",
    "RING_CAPACITY_WIN",
    "KeyframeEntry",
    "KeyframeObserver",
    "KeyframeRingBuffer",
    "encode_keyframe_jpeg",
    "fast_sig_32x32",
    "grid_cell_mad",
    "should_accept_frame",
]
