"""Speculative trigger-time screenshot prefetch buffer (RAM-only, privacy-gated)."""

from __future__ import annotations

import contextlib
import io
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PIL import Image

from opendive_mcp.vision_helpers import (
    annotate_letterbox_for_vlm,
    image_to_jpeg_bytes,
    mask_outside_window,
)
from opendive_mcp.vision_tier3 import (
    CapturedWindow,
    LetterboxTransform,
    image_to_png_bytes,
    letterbox_pad_image,
)
from opendive_os.win_native_rpc import WinNativeRpcClient
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


@dataclass(frozen=True, slots=True)
class PrefetchedVisualFrame:
    """Pre-captured, masked, letterboxed, annotated, and encoded frame held strictly in RAM."""

    captured: CapturedWindow
    base_img: Image.Image
    transform: LetterboxTransform
    frame_bytes: bytes
    image_mime: str
    captured_at: float
    app_name: str = ""


def capture_via_win_rpc(
    rpc: WinNativeRpcClient | None,
    config: OpenDiveConfig,
) -> CapturedWindow | None:
    """Capture the foreground window via Windows native WGC RPC when available."""
    if rpc is None:
        return None
    with contextlib.suppress(Exception):
        res = rpc.capture_window(
            max_dim=config.vision.jpeg_max_edge,
            jpeg_quality=config.vision.jpeg_quality / 100.0,
        )
        if not res.ok or not res.jpeg_bytes:
            return None
        with Image.open(io.BytesIO(res.jpeg_bytes)) as loaded:
            rgb_img = loaded.convert("RGB")
        scale, b = max(0.1, float(res.dpi_scale or 1.0)), res.bounds
        if b is not None and b.width > 0 and rgb_img.width > 0:
            scale = rgb_img.width / float(b.width)
        bounds = (
            ScreenRect(
                x=float(b.x),
                y=float(b.y),
                width=float(b.width),
                height=float(b.height),
                display_scale=scale,
            )
            if b is not None and b.width > 0 and b.height > 0
            else ScreenRect(
                x=0.0,
                y=0.0,
                width=float(res.width or rgb_img.width),
                height=float(res.height or rgb_img.height),
                display_scale=scale,
            )
        )
        return CapturedWindow(image=rgb_img, window_bounds=bounds, backend="rust_wgc")
    return None


def prepare_visual_frame(
    captured: CapturedWindow,
    config: OpenDiveConfig,
    *,
    app_name: str = "",
    visual_redactor: Any | None = None,
) -> PrefetchedVisualFrame:
    """Mask, redact, letterbox, annotate, and encode ``captured`` in RAM for Step 1 planning."""
    base_img = (
        mask_outside_window(captured.image, captured.window_bounds)
        if config.safety.scoped_app
        else captured.image
    )
    if visual_redactor is not None and getattr(visual_redactor, "ready", False):
        red = visual_redactor.redact_image(base_img)
        if red.applied:
            base_img = red.image
    padded, transform = letterbox_pad_image(
        base_img,
        canvas_size=config.vision.letterbox_size,
        window_bounds=captured.window_bounds,
    )
    annotated = annotate_letterbox_for_vlm(padded, transform)
    if config.vision.prefer_jpeg:
        frame_bytes = image_to_jpeg_bytes(
            annotated,
            max_edge=config.vision.jpeg_max_edge,
            quality=config.vision.jpeg_quality,
        )
        image_mime = "image/jpeg"
    else:
        frame_bytes = image_to_png_bytes(annotated)
        image_mime = "image/png"
    return PrefetchedVisualFrame(
        captured=captured,
        base_img=base_img,
        transform=transform,
        frame_bytes=frame_bytes,
        image_mime=image_mime,
        captured_at=time.monotonic(),
        app_name=app_name,
    )


class SpeculativeCaptureBuffer:
    """Single-slot thread-safe buffer prefetching a visual frame at trigger onset."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._generation = 0
        self._frame: PrefetchedVisualFrame | None = None
        self._done_event: threading.Event | None = None

    def start_prefetch(
        self,
        capture_fn: Callable[[], CapturedWindow],
        config: OpenDiveConfig,
        *,
        app_name: str = "",
        visual_redactor: Any | None = None,
    ) -> None:
        """Kick off a non-blocking background capture, superseding any older frame or job."""
        done = threading.Event()
        with self._lock:
            self._generation += 1
            gen = self._generation
            self._frame = None
            self._done_event = done

        def _worker() -> None:
            try:
                captured = capture_fn()
                prepared = prepare_visual_frame(
                    captured, config, app_name=app_name, visual_redactor=visual_redactor
                )
                with self._lock:
                    if self._generation == gen:
                        self._frame = prepared
            except Exception:
                pass
            finally:
                done.set()

        threading.Thread(target=_worker, name="opendive-spec-capture", daemon=True).start()

    def consume_fresh(
        self,
        *,
        max_age_s: float = 8.0,
        wait_s: float = 0.6,
    ) -> PrefetchedVisualFrame | None:
        """Wait briefly for an in-flight prefetch, then pop and return it iff still fresh."""
        with self._lock:
            done = self._done_event
        if done is not None and not done.is_set() and wait_s > 0.0:
            done.wait(timeout=wait_s)
        with self._lock:
            frame = self._frame
            self._frame = None
            if self._done_event is done:
                self._done_event = None
                if done is not None and not done.is_set():
                    self._generation += 1
        if frame is None:
            return None
        if max_age_s <= 0.0 or (self._clock() - frame.captured_at) > max_age_s:
            return None
        return frame

    def clear(self) -> None:
        """Discard any cached or in-flight speculative frame immediately."""
        with self._lock:
            self._generation += 1
            self._frame = None
            self._done_event = None


__all__ = [
    "PrefetchedVisualFrame",
    "SpeculativeCaptureBuffer",
    "capture_via_win_rpc",
    "prepare_visual_frame",
]
