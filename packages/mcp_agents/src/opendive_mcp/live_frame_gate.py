"""Smart frame-gating front-end between KeyframeRingBuffer and GeminiLiveClient."""

from __future__ import annotations

import asyncio
import inspect
import io
import logging
import math
import time
from collections.abc import Callable
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

LIVE_MAX_WIDTH = 1024
LIVE_MAX_HEIGHT = 576
LIVE_JPEG_QUALITY = 70
LIVE_MAX_BYTES = 192 * 1024
LIVE_MIN_INTERVAL_S = 1.0
_MIN_FALLBACK_QUALITY = 25


def _extract_entry_jpeg(entry: Any) -> bytes:
    if isinstance(entry, (bytes, bytearray)):
        return bytes(entry)
    for attr in ("jpeg_buf", "jpeg_bytes"):
        raw = getattr(entry, attr, None)
        if raw is not None:
            return bytes(raw)
    return b""


def _encode_bounded_live_jpeg(
    image: Image.Image, *, max_width: int, max_height: int, quality: int, max_bytes: int = LIVE_MAX_BYTES
) -> bytes:
    """Downscale ``image`` in RAM to ``<= max_width x max_height`` and cap size ``<= max_bytes``."""
    work = image if image.mode == "RGB" else image.convert("RGB")
    w, h = work.size
    if w > max_width or h > max_height:
        scale = min(max_width / float(w), max_height / float(h))
        work = work.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)

    q = max(1, min(100, int(quality)))
    while True:
        with io.BytesIO() as out:
            work.save(out, format="JPEG", quality=q, subsampling=2)
            encoded = out.getvalue()
        if len(encoded) <= max_bytes:
            return encoded
        if q > _MIN_FALLBACK_QUALITY:
            q = max(_MIN_FALLBACK_QUALITY, q - 8)
            continue
        cur_w, cur_h = work.size
        if cur_w <= 64 or cur_h <= 64:
            return encoded
        work = work.resize((max(64, round(cur_w * 0.8)), max(64, round(cur_h * 0.8))), Image.Resampling.BILINEAR)


class LiveFrameGate:
    """Rate-capped, Blindfold-safe observer pushing settled keyframes to Gemini Live."""

    def __init__(
        self,
        send_video_fn: Callable[[bytes], Any],
        *,
        enabled: bool = False,
        min_interval_s: float = LIVE_MIN_INTERVAL_S,
        max_width: int = LIVE_MAX_WIDTH,
        max_height: int = LIVE_MAX_HEIGHT,
        jpeg_quality: int = LIVE_JPEG_QUALITY,
        blindfold_fn: Callable[[Any], bool] | None = None,
        redactor_fn: Callable[[Image.Image], Image.Image | None] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._send_video_fn = send_video_fn
        self.enabled = bool(enabled)
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.max_width = max(1, int(max_width))
        self.max_height = max(1, int(max_height))
        self.jpeg_quality = max(1, min(100, int(jpeg_quality)))
        self._blindfold_fn = blindfold_fn
        self._redactor_fn = redactor_fn
        self._clock_fn = clock_fn
        self._last_sent_ts: float = -math.inf
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self.sent_count = self.dropped_disabled = self.dropped_blindfold = self.dropped_rate_cap = 0

    def _is_blindfolded(self, entry: Any) -> bool:
        if self._blindfold_fn is None:
            return False
        try:
            return bool(self._blindfold_fn(entry))
        except Exception:
            logger.exception("LiveFrameGate blindfold_fn failed; failing closed")
            return True

    async def maybe_push_entry(self, entry: Any) -> bool:
        """Gate, optionally redact, downscale in RAM, and push one accepted keyframe."""
        if not self.enabled:
            self.dropped_disabled += 1
            return False

        raw_bytes = _extract_entry_jpeg(entry)
        if not raw_bytes:
            return False

        redacted_img: Image.Image | None = None
        if self._is_blindfolded(entry):
            if self._redactor_fn is None:
                self.dropped_blindfold += 1
                return False
            try:
                with io.BytesIO(raw_bytes) as src, Image.open(src) as decoded:
                    rgb = decoded.convert("RGB")
                redacted_img = self._redactor_fn(rgb)
            except Exception:
                logger.exception("LiveFrameGate redactor_fn failed; failing closed")
                self.dropped_blindfold += 1
                return False
            if redacted_img is None:
                self.dropped_blindfold += 1
                return False

        now = float(self._clock_fn())
        if (now - self._last_sent_ts) < self.min_interval_s:
            self.dropped_rate_cap += 1
            return False

        if redacted_img is not None:
            jpeg_bytes = _encode_bounded_live_jpeg(
                redacted_img, max_width=self.max_width, max_height=self.max_height, quality=self.jpeg_quality
            )
        else:
            with io.BytesIO(raw_bytes) as src, Image.open(src) as decoded:
                jpeg_bytes = _encode_bounded_live_jpeg(
                    decoded, max_width=self.max_width, max_height=self.max_height, quality=self.jpeg_quality
                )

        send_res = self._send_video_fn(jpeg_bytes)
        if inspect.isawaitable(send_res):
            send_res = await send_res
        if send_res is False:
            return False

        self._last_sent_ts = now
        self.sent_count += 1
        return True

    def make_ring_observer(self, loop: asyncio.AbstractEventLoop | None = None) -> Callable[[Any], None]:
        """Build a sync observer callback for ``KeyframeRingBuffer.add_observer(...)``."""

        def _on_keyframe(entry: Any) -> None:
            if not self.enabled:
                self.dropped_disabled += 1
                return
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            target_loop = loop or running_loop
            if target_loop is None or target_loop.is_closed():
                return
            if running_loop is target_loop:
                task = target_loop.create_task(self.maybe_push_entry(entry))
                self._pending_tasks.add(task)
                task.add_done_callback(self._pending_tasks.discard)
            else:
                asyncio.run_coroutine_threadsafe(self.maybe_push_entry(entry), target_loop)

        return _on_keyframe


__all__ = [
    "LIVE_JPEG_QUALITY", "LIVE_MAX_BYTES", "LIVE_MAX_HEIGHT",
    "LIVE_MAX_WIDTH", "LIVE_MIN_INTERVAL_S", "LiveFrameGate",
]
