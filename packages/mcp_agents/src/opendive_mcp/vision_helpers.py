"""Active-session Vision helpers: ChangeGate (96x60 MAD diffing) & Private Mode blackout mask."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from opendive_protocol.events import ScreenRect

THUMBNAIL_SIZE: tuple[int, int] = (96, 60)
DEFAULT_DIFF_THRESHOLD: float = 1.5
DEFAULT_HEARTBEAT_S: float = 2.0


@dataclass(frozen=True, slots=True)
class ChangeGateDecision:
    """Whether an active Tier-3 visual frame changed enough to warrant a new VLM call."""

    changed: bool
    diff_score: float
    reason: str


class ChangeGate:
    """96x60 grayscale MAD diff gate used strictly inside active Tier-3 vision loops.

    Skips redundant VLM calls while UI animations settle or screens stay static,
    while forcing a refresh whenever ``heartbeat_s`` elapses.
    """

    def __init__(
        self,
        *,
        diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
        heartbeat_s: float = DEFAULT_HEARTBEAT_S,
    ) -> None:
        self.diff_threshold = max(0.0, float(diff_threshold))
        self.heartbeat_s = max(0.1, float(heartbeat_s))
        self._last_thumb: np.ndarray | None = None
        self._last_accept_ts: float = 0.0

    def reset(self) -> None:
        self._last_thumb = None
        self._last_accept_ts = 0.0

    @staticmethod
    def _thumbnail(img: Image.Image) -> np.ndarray:
        gray = img.convert("L").resize(THUMBNAIL_SIZE, Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32)

    def check(self, img: Image.Image, *, now_s: float | None = None) -> ChangeGateDecision:
        now = time.monotonic() if now_s is None else now_s
        thumb = self._thumbnail(img)
        if self._last_thumb is None:
            self._last_thumb = thumb
            self._last_accept_ts = now
            return ChangeGateDecision(changed=True, diff_score=255.0, reason="first_frame")

        diff = float(np.mean(np.abs(thumb - self._last_thumb)))
        if diff > self.diff_threshold:
            self._last_thumb = thumb
            self._last_accept_ts = now
            return ChangeGateDecision(changed=True, diff_score=round(diff, 3), reason="visual_change")
        if (now - self._last_accept_ts) >= self.heartbeat_s:
            self._last_thumb = thumb
            self._last_accept_ts = now
            return ChangeGateDecision(changed=True, diff_score=round(diff, 3), reason="heartbeat")
        return ChangeGateDecision(changed=False, diff_score=round(diff, 3), reason="static_frame")


def mask_outside_window(
    full_image: Image.Image,
    allowed_rect: ScreenRect,
    *,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
) -> Image.Image:
    """Single-App Private Mode blackout mask: paint everything outside ``allowed_rect`` solid black."""
    rgb = full_image.convert("RGB")
    masked = Image.new("RGB", rgb.size, (0, 0, 0))
    scale = allowed_rect.display_scale
    left = max(0, round((allowed_rect.x - origin_x) * scale))
    top = max(0, round((allowed_rect.y - origin_y) * scale))
    right = min(rgb.width, round((allowed_rect.x - origin_x + allowed_rect.width) * scale))
    bottom = min(rgb.height, round((allowed_rect.y - origin_y + allowed_rect.height) * scale))
    if right > left and bottom > top:
        crop = rgb.crop((left, top, right, bottom))
        masked.paste(crop, (left, top))
    else:
        ImageDraw.Draw(masked).rectangle([0, 0, rgb.width, rgb.height], fill=(0, 0, 0))
    return masked


def image_to_jpeg_bytes(
    image: Image.Image,
    *,
    max_edge: int = 1280,
    quality: int = 80,
) -> bytes:
    """Downscale to ``max_edge`` (preserving aspect ratio) and encode as in-memory JPEG."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if max_edge > 0 and longest > max_edge:
        scale = max_edge / float(longest)
        rgb = rgb.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))),
            Image.Resampling.BILINEAR,
        )
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=max(40, min(95, int(quality))), optimize=True)
    return buf.getvalue()


__all__ = [
    "DEFAULT_DIFF_THRESHOLD",
    "DEFAULT_HEARTBEAT_S",
    "THUMBNAIL_SIZE",
    "ChangeGate",
    "ChangeGateDecision",
    "image_to_jpeg_bytes",
    "mask_outside_window",
]
