"""Active-session Vision helpers: global + ROI ChangeGate & Private Mode blackout mask."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from opendive_mcp.vision_tier3 import LetterboxTransform
from opendive_protocol.events import ScreenRect

THUMBNAIL_SIZE: tuple[int, int] = (96, 60)
DEFAULT_DIFF_THRESHOLD: float = 1.5
DEFAULT_HEARTBEAT_S: float = 2.0
DEFAULT_ROI_SIZE: int = 128
DEFAULT_ROI_MAD_THRESHOLD: float = 1.5
DEFAULT_ROI_PIXEL_DELTA: float = 12.0
DEFAULT_ROI_MAX_DELTA: float = 20.0
DEFAULT_ROI_MIN_PIXELS: int = 8
DEFAULT_ROI_CHANGED_FRACTION: float = 0.001
LETTERBOX_SLATE_RGB: tuple[int, int, int] = (54, 56, 66)
LETTERBOX_CYAN_RGB: tuple[int, int, int] = (0, 229, 255)
LETTERBOX_TICK_RGB: tuple[int, int, int] = (118, 128, 144)


@dataclass(frozen=True, slots=True)
class RoiDiffMetrics:
    """Native-resolution local ROI diff measurements around a target focus point."""

    changed: bool
    roi_mad: float
    roi_max_delta: float
    changed_pixels: int
    changed_fraction: float
    roi_box: tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class ChangeGateDecision:
    """Whether an active Tier-3 visual frame changed enough to warrant a new VLM call."""

    changed: bool
    diff_score: float
    reason: str
    global_diff_score: float = 0.0
    roi_diff_score: float | None = None
    roi_max_delta: float | None = None
    roi_changed_fraction: float | None = None
    roi_changed_pixels: int = 0


def resolve_focus_pixel(
    focus_xy: tuple[float, float],
    image_size: tuple[int, int],
    *,
    window_bounds: ScreenRect | None = None,
) -> tuple[float, float]:
    """Resolve logical or native ``(x, y)`` focus coordinates into native image pixels."""
    width, height = image_size
    if window_bounds is not None:
        scale = window_bounds.display_scale or 1.0
        px = (focus_xy[0] - window_bounds.x) * scale
        py = (focus_xy[1] - window_bounds.y) * scale
    else:
        px, py = float(focus_xy[0]), float(focus_xy[1])
    return (
        min(max(px, 0.0), float(max(0, width - 1))),
        min(max(py, 0.0), float(max(0, height - 1))),
    )


def compute_roi_diff(
    before_gray: np.ndarray,
    after_gray: np.ndarray,
    focus_xy: tuple[float, float],
    *,
    roi_size: int = DEFAULT_ROI_SIZE,
    window_bounds: ScreenRect | None = None,
    mad_threshold: float = DEFAULT_ROI_MAD_THRESHOLD,
    pixel_delta_threshold: float = DEFAULT_ROI_PIXEL_DELTA,
    max_delta_threshold: float = DEFAULT_ROI_MAX_DELTA,
    min_changed_pixels: int = DEFAULT_ROI_MIN_PIXELS,
    changed_fraction_threshold: float = DEFAULT_ROI_CHANGED_FRACTION,
) -> RoiDiffMetrics:
    """Compute native-resolution grayscale ROI diff centered around ``focus_xy``."""
    if before_gray.shape != after_gray.shape:
        h, w = after_gray.shape[:2]
        return RoiDiffMetrics(
            changed=True,
            roi_mad=255.0,
            roi_max_delta=255.0,
            changed_pixels=int(after_gray.size),
            changed_fraction=1.0,
            roi_box=(0, 0, int(w), int(h)),
        )

    height, width = int(after_gray.shape[0]), int(after_gray.shape[1])
    if height <= 0 or width <= 0:
        return RoiDiffMetrics(False, 0.0, 0.0, 0, 0.0, (0, 0, 0, 0))

    px, py = resolve_focus_pixel(focus_xy, (width, height), window_bounds=window_bounds)
    size = max(1, int(roi_size))
    crop_w = min(size, width)
    crop_h = min(size, height)
    left = round(min(max(px - (crop_w / 2.0), 0.0), float(width - crop_w)))
    top = round(min(max(py - (crop_h / 2.0), 0.0), float(height - crop_h)))
    right = left + crop_w
    bottom = top + crop_h

    before_crop = before_gray[top:bottom, left:right].astype(np.float32)
    after_crop = after_gray[top:bottom, left:right].astype(np.float32)
    abs_diff = np.abs(after_crop - before_crop)

    roi_mad = float(np.mean(abs_diff))
    roi_max_delta = float(np.max(abs_diff))
    changed_pixels = int(np.count_nonzero(abs_diff >= pixel_delta_threshold))
    changed_fraction = changed_pixels / float(max(1, abs_diff.size))

    changed = (roi_max_delta >= pixel_delta_threshold) and (
        roi_mad >= mad_threshold
        or (changed_pixels >= min_changed_pixels and roi_max_delta >= max_delta_threshold)
        or changed_fraction >= changed_fraction_threshold
    )
    return RoiDiffMetrics(
        changed=changed,
        roi_mad=round(roi_mad, 3),
        roi_max_delta=round(roi_max_delta, 3),
        changed_pixels=changed_pixels,
        changed_fraction=round(changed_fraction, 6),
        roi_box=(left, top, right, bottom),
    )


class ChangeGate:
    """Global 96x60 MAD + native-resolution ROI diff gate for active Tier-3 vision loops.

    Detects both whole-screen transitions and small localized UI changes (checkboxes,
    focus rings, carets) around ``focus_xy`` that 96x60 downscaling averages away.
    """

    def __init__(
        self,
        *,
        diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
        heartbeat_s: float = DEFAULT_HEARTBEAT_S,
        roi_mad_threshold: float = DEFAULT_ROI_MAD_THRESHOLD,
        roi_pixel_delta: float = DEFAULT_ROI_PIXEL_DELTA,
        roi_max_delta: float = DEFAULT_ROI_MAX_DELTA,
        roi_min_pixels: int = DEFAULT_ROI_MIN_PIXELS,
        roi_changed_fraction: float = DEFAULT_ROI_CHANGED_FRACTION,
    ) -> None:
        self.diff_threshold = max(0.0, float(diff_threshold))
        self.heartbeat_s = max(0.1, float(heartbeat_s))
        self.roi_mad_threshold = max(0.0, float(roi_mad_threshold))
        self.roi_pixel_delta = max(1.0, float(roi_pixel_delta))
        self.roi_max_delta = max(1.0, float(roi_max_delta))
        self.roi_min_pixels = max(1, int(roi_min_pixels))
        self.roi_changed_fraction = max(0.0, float(roi_changed_fraction))
        self._last_thumb: np.ndarray | None = None
        self._last_gray: np.ndarray | None = None
        self._last_accept_ts: float = 0.0

    def reset(self) -> None:
        self._last_thumb = None
        self._last_gray = None
        self._last_accept_ts = 0.0

    @staticmethod
    def _gray_and_thumb(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        gray_img = img.convert("L")
        gray_u8 = np.asarray(gray_img, dtype=np.uint8)
        thumb_img = gray_img.resize(THUMBNAIL_SIZE, Image.Resampling.BILINEAR)
        return (gray_u8, np.asarray(thumb_img, dtype=np.float32))

    @staticmethod
    def _thumbnail(img: Image.Image) -> np.ndarray:
        gray = img.convert("L").resize(THUMBNAIL_SIZE, Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32)

    def check(
        self,
        img: Image.Image,
        *,
        now_s: float | None = None,
        focus_xy: tuple[float, float] | None = None,
        roi_size: int = DEFAULT_ROI_SIZE,
        window_bounds: ScreenRect | None = None,
    ) -> ChangeGateDecision:
        now = time.monotonic() if now_s is None else now_s
        gray_u8, thumb = self._gray_and_thumb(img)
        if self._last_thumb is None or self._last_gray is None:
            self._last_thumb = thumb
            self._last_gray = gray_u8
            self._last_accept_ts = now
            return ChangeGateDecision(
                changed=True,
                diff_score=255.0,
                reason="first_frame",
                global_diff_score=255.0,
            )

        size_changed = self._last_gray.shape != gray_u8.shape
        diff = float(np.mean(np.abs(thumb - self._last_thumb)))
        global_score = round(diff, 3)

        roi: RoiDiffMetrics | None = None
        if focus_xy is not None:
            roi = compute_roi_diff(
                self._last_gray,
                gray_u8,
                focus_xy,
                roi_size=roi_size,
                window_bounds=window_bounds,
                mad_threshold=self.roi_mad_threshold,
                pixel_delta_threshold=self.roi_pixel_delta,
                max_delta_threshold=self.roi_max_delta,
                min_changed_pixels=self.roi_min_pixels,
                changed_fraction_threshold=self.roi_changed_fraction,
            )

        roi_score = roi.roi_mad if roi is not None else None
        roi_max = roi.roi_max_delta if roi is not None else None
        roi_frac = roi.changed_fraction if roi is not None else None
        roi_px = roi.changed_pixels if roi is not None else 0

        if diff > self.diff_threshold:
            self._last_thumb = thumb
            self._last_gray = gray_u8
            self._last_accept_ts = now
            return ChangeGateDecision(
                changed=True,
                diff_score=global_score,
                reason="visual_change",
                global_diff_score=global_score,
                roi_diff_score=roi_score,
                roi_max_delta=roi_max,
                roi_changed_fraction=roi_frac,
                roi_changed_pixels=roi_px,
            )
        if size_changed:
            self._last_thumb = thumb
            self._last_gray = gray_u8
            self._last_accept_ts = now
            return ChangeGateDecision(
                changed=True,
                diff_score=max(global_score, 255.0),
                reason="frame_size_changed",
                global_diff_score=global_score,
                roi_diff_score=roi_score,
                roi_max_delta=roi_max,
                roi_changed_fraction=roi_frac,
                roi_changed_pixels=roi_px,
            )
        if roi is not None and roi.changed:
            self._last_thumb = thumb
            self._last_gray = gray_u8
            self._last_accept_ts = now
            return ChangeGateDecision(
                changed=True,
                diff_score=round(max(diff, roi.roi_mad), 3),
                reason="roi_visual_change",
                global_diff_score=global_score,
                roi_diff_score=roi_score,
                roi_max_delta=roi_max,
                roi_changed_fraction=roi_frac,
                roi_changed_pixels=roi_px,
            )
        if (now - self._last_accept_ts) >= self.heartbeat_s:
            self._last_thumb = thumb
            self._last_gray = gray_u8
            self._last_accept_ts = now
            return ChangeGateDecision(
                changed=True,
                diff_score=global_score,
                reason="heartbeat",
                global_diff_score=global_score,
                roi_diff_score=roi_score,
                roi_max_delta=roi_max,
                roi_changed_fraction=roi_frac,
                roi_changed_pixels=roi_px,
            )
        return ChangeGateDecision(
            changed=False,
            diff_score=global_score,
            reason="static_frame",
            global_diff_score=global_score,
            roi_diff_score=roi_score,
            roi_max_delta=roi_max,
            roi_changed_fraction=roi_frac,
            roi_changed_pixels=roi_px,
        )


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
    max_edge: int = 1024,
    quality: int = 74,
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


def annotate_letterbox_for_vlm(
    padded: Image.Image,
    transform: LetterboxTransform,
) -> Image.Image:
    """Paint high-contrast slate bars, cyan content borders, and 100-unit ticks strictly in padding.

    Zero real screen pixels inside ``[pad_x, pad_y, pad_x + content_w, pad_y + content_h)``
    are modified. Square canvases without padding bars are returned unchanged.
    """
    w, h = padded.size
    pad_x = max(0, round(transform.pad_x))
    pad_y = max(0, round(transform.pad_y))
    if pad_x == 0 and pad_y == 0:
        return padded

    content_w = max(1, round(transform.orig_width * transform.scale))
    content_h = max(1, round(transform.orig_height * transform.scale))
    left = min(w, pad_x)
    top = min(h, pad_y)
    right = min(w, pad_x + content_w)
    bottom = min(h, pad_y + content_h)
    if left <= 0 and top <= 0 and right >= w and bottom >= h:
        return padded

    rgb = padded.convert("RGB")
    out = Image.new("RGB", (w, h), LETTERBOX_SLATE_RGB)
    if right > left and bottom > top:
        out.paste(rgb.crop((left, top, right, bottom)), (left, top))

    draw = ImageDraw.Draw(out)
    bx0, bx1 = max(0, left - 2), min(w - 1, right + 1)
    by0, by1 = max(0, top - 2), min(h - 1, bottom + 1)
    if top > 0:
        draw.rectangle((bx0, max(0, top - 2), bx1, top - 1), fill=LETTERBOX_CYAN_RGB)
    if bottom < h:
        draw.rectangle((bx0, bottom, bx1, min(h - 1, bottom + 1)), fill=LETTERBOX_CYAN_RGB)
    if left >= 2:
        draw.rectangle((left - 2, by0, left - 1, by1), fill=LETTERBOX_CYAN_RGB)
    if w - right >= 2:
        draw.rectangle((right, by0, right + 1, by1), fill=LETTERBOX_CYAN_RGB)

    if top >= 6 or (h - bottom) >= 6:
        top_tick = min(10, max(0, top - 4))
        bot_tick = min(10, max(0, (h - bottom) - 4))
        for n in range(100, 1000, 100):
            tx = min(w - 1, max(0, round((n / 1000.0) * w)))
            if top_tick > 0:
                draw.line(((tx, top - 2 - top_tick), (tx, top - 3)), fill=LETTERBOX_TICK_RGB)
            if bot_tick > 0:
                draw.line(((tx, bottom + 2), (tx, bottom + 1 + bot_tick)), fill=LETTERBOX_TICK_RGB)

    if left >= 16 or (w - right) >= 16:
        left_tick = min(10, max(0, left - 4))
        right_tick = min(10, max(0, (w - right) - 4))
        for n in range(100, 1000, 100):
            ty = min(h - 1, max(0, round((n / 1000.0) * h)))
            if left >= 16 and left_tick > 0:
                draw.line(((left - 2 - left_tick, ty), (left - 3, ty)), fill=LETTERBOX_TICK_RGB)
            if (w - right) >= 16 and right_tick > 0:
                draw.line(((right + 2, ty), (right + 1 + right_tick, ty)), fill=LETTERBOX_TICK_RGB)

    return out


__all__ = [
    "DEFAULT_DIFF_THRESHOLD",
    "DEFAULT_HEARTBEAT_S",
    "DEFAULT_ROI_CHANGED_FRACTION",
    "DEFAULT_ROI_MAD_THRESHOLD",
    "DEFAULT_ROI_MAX_DELTA",
    "DEFAULT_ROI_MIN_PIXELS",
    "DEFAULT_ROI_PIXEL_DELTA",
    "DEFAULT_ROI_SIZE",
    "LETTERBOX_CYAN_RGB",
    "LETTERBOX_SLATE_RGB",
    "LETTERBOX_TICK_RGB",
    "THUMBNAIL_SIZE",
    "ChangeGate",
    "ChangeGateDecision",
    "RoiDiffMetrics",
    "annotate_letterbox_for_vlm",
    "compute_roi_diff",
    "image_to_jpeg_bytes",
    "mask_outside_window",
    "resolve_focus_pixel",
]
