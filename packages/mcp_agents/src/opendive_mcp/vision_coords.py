"""Pure geometry, 1024x1024 letterboxing, coordinate unmapping, and 2x2 quadrant recrop helpers."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from opendive_protocol.events import ScreenPoint, ScreenRect

SMALL_TARGET_ZOOM_THRESHOLD_PX = 32.0
DEFAULT_CONTENT_BOUNDS_EPSILON = 1e-3


class OutOfContentBoundsError(ValueError):
    """Raised when a normalized VLM point lands inside letterbox padding outside content bounds."""

    reason_code: str = "out_of_content_bounds"

    def __init__(
        self,
        message: str,
        *,
        norm_x: float,
        norm_y: float,
        crop_x: float,
        crop_y: float,
        orig_width: int,
        orig_height: int,
    ) -> None:
        super().__init__(message)
        self.norm_x, self.norm_y = float(norm_x), float(norm_y)
        self.crop_x, self.crop_y = float(crop_x), float(crop_y)
        self.orig_width, self.orig_height = int(orig_width), int(orig_height)


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    """Affine transform between an active-window crop and its square letterboxed canvas."""

    orig_width: int
    orig_height: int
    canvas_size: int
    scale: float
    pad_x: float
    pad_y: float
    window_origin_x: float = 0.0
    window_origin_y: float = 0.0
    display_scale: float = 1.0


def letterbox_pad_image(
    img: Image.Image,
    canvas_size: int = 1024,
    *,
    window_bounds: ScreenRect | None = None,
) -> tuple[Image.Image, LetterboxTransform]:
    """Pad an active-window crop onto a black square ``canvas_size x canvas_size`` canvas."""
    if canvas_size <= 0:
        raise ValueError(f"canvas_size must be positive, got {canvas_size}")
    orig_w, orig_h = img.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got {orig_w}x{orig_h}")

    rgb = img.convert("RGB")
    scale = min(canvas_size / orig_w, canvas_size / orig_h)
    new_w, new_h = max(1, round(orig_w * scale)), max(1, round(orig_h * scale))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    pad_x, pad_y = (canvas_size - new_w) // 2, (canvas_size - new_h) // 2
    canvas = Image.new("RGB", (canvas_size, canvas_size), (0, 0, 0))
    canvas.paste(resized, (pad_x, pad_y))
    transform = LetterboxTransform(
        orig_width=orig_w,
        orig_height=orig_h,
        canvas_size=canvas_size,
        scale=scale,
        pad_x=float(pad_x),
        pad_y=float(pad_y),
        window_origin_x=window_bounds.x if window_bounds is not None else 0.0,
        window_origin_y=window_bounds.y if window_bounds is not None else 0.0,
        display_scale=window_bounds.display_scale if window_bounds is not None else 1.0,
    )
    return (canvas, transform)


def content_bounds_normalized(transform: LetterboxTransform) -> tuple[float, float, float, float]:
    """Return ``(min_nx, min_ny, max_nx, max_ny)`` of real content inside ``[0, 1000]`` space."""
    inv = 1000.0 / float(transform.canvas_size)
    return (
        transform.pad_x * inv,
        transform.pad_y * inv,
        (transform.pad_x + transform.orig_width * transform.scale) * inv,
        (transform.pad_y + transform.orig_height * transform.scale) * inv,
    )


def is_within_content_bounds(
    norm_x: float,
    norm_y: float,
    transform: LetterboxTransform,
    *,
    epsilon: float = DEFAULT_CONTENT_BOUNDS_EPSILON,
) -> bool:
    """Return True iff ``(norm_x, norm_y)`` lies within the non-padded letterbox content rect."""
    min_nx, min_ny, max_nx, max_ny = content_bounds_normalized(transform)
    tol = max(0.0, float(epsilon))
    return (min_nx - tol <= norm_x <= max_nx + tol) and (min_ny - tol <= norm_y <= max_ny + tol)


def unmap_normalized_point(
    norm_x: float,
    norm_y: float,
    transform: LetterboxTransform,
    *,
    strict_content_bounds: bool = True,
    epsilon: float = DEFAULT_CONTENT_BOUNDS_EPSILON,
) -> ScreenPoint:
    """Convert ``[0, 1000]`` VLM normalized coords to exact logical OS points.

    When ``strict_content_bounds=True`` (default), points landing in letterbox padding raise
    ``OutOfContentBoundsError`` instead of clamping onto the window edge.
    """
    canvas_x = (norm_x / 1000.0) * transform.canvas_size
    canvas_y = (norm_y / 1000.0) * transform.canvas_size
    raw_crop_x = (canvas_x - transform.pad_x) / transform.scale
    raw_crop_y = (canvas_y - transform.pad_y) / transform.scale

    if strict_content_bounds and not is_within_content_bounds(norm_x, norm_y, transform, epsilon=epsilon):
        raise OutOfContentBoundsError(
            f"Normalized point ({norm_x:.2f}, {norm_y:.2f}) falls outside letterbox content bounds",
            norm_x=norm_x,
            norm_y=norm_y,
            crop_x=raw_crop_x,
            crop_y=raw_crop_y,
            orig_width=transform.orig_width,
            orig_height=transform.orig_height,
        )

    crop_x = min(max(raw_crop_x, 0.0), float(transform.orig_width))
    crop_y = min(max(raw_crop_y, 0.0), float(transform.orig_height))
    return ScreenPoint(
        x=transform.window_origin_x + (crop_x / transform.display_scale),
        y=transform.window_origin_y + (crop_y / transform.display_scale),
    )


def map_logical_point_to_normalized(point: ScreenPoint, transform: LetterboxTransform) -> tuple[float, float]:
    """Invert ``unmap_normalized_point``: map a logical OS point to ``[0, 1000]`` canvas coords."""
    crop_x = (point.x - transform.window_origin_x) * transform.display_scale
    crop_y = (point.y - transform.window_origin_y) * transform.display_scale
    canvas_x = (crop_x * transform.scale) + transform.pad_x
    canvas_y = (crop_y * transform.scale) + transform.pad_y
    return (
        min(max((canvas_x / transform.canvas_size) * 1000.0, 0.0), 1000.0),
        min(max((canvas_y / transform.canvas_size) * 1000.0, 0.0), 1000.0),
    )


def should_zoom_crop(
    target_bounds: ScreenRect | None,
    *,
    threshold_px: float = SMALL_TARGET_ZOOM_THRESHOLD_PX,
    zoom_enabled: bool = True,
) -> bool:
    """Return True when a target is smaller than ``threshold_px`` and zoom crop is enabled."""
    if not zoom_enabled or target_bounds is None:
        return False
    return target_bounds.width < threshold_px or target_bounds.height < threshold_px


def crop_zoom_quadrant(
    img: Image.Image,
    norm_x: float,
    norm_y: float,
    transform: LetterboxTransform,
) -> tuple[Image.Image, LetterboxTransform]:
    """Produce a 2x2 zoom crop centered around ``(norm_x, norm_y)`` and re-letterbox it."""
    orig_w, orig_h = img.size
    canvas_x = (min(max(norm_x, 0.0), 1000.0) / 1000.0) * transform.canvas_size
    canvas_y = (min(max(norm_y, 0.0), 1000.0) / 1000.0) * transform.canvas_size
    center_x = min(max((canvas_x - transform.pad_x) / transform.scale, 0.0), float(orig_w))
    center_y = min(max((canvas_y - transform.pad_y) / transform.scale, 0.0), float(orig_h))

    zoom_w, zoom_h = max(1, orig_w // 2), max(1, orig_h // 2)
    left = round(min(max(center_x - (zoom_w / 2.0), 0.0), float(orig_w - zoom_w)))
    top = round(min(max(center_y - (zoom_h / 2.0), 0.0), float(orig_h - zoom_h)))
    cropped = img.crop((left, top, left + zoom_w, top + zoom_h))
    sub_bounds = ScreenRect(
        x=transform.window_origin_x + (left / transform.display_scale),
        y=transform.window_origin_y + (top / transform.display_scale),
        width=zoom_w / transform.display_scale,
        height=zoom_h / transform.display_scale,
        display_scale=transform.display_scale,
    )
    return letterbox_pad_image(cropped, canvas_size=transform.canvas_size, window_bounds=sub_bounds)


__all__ = [
    "DEFAULT_CONTENT_BOUNDS_EPSILON",
    "SMALL_TARGET_ZOOM_THRESHOLD_PX",
    "LetterboxTransform",
    "OutOfContentBoundsError",
    "content_bounds_normalized",
    "crop_zoom_quadrant",
    "is_within_content_bounds",
    "letterbox_pad_image",
    "map_logical_point_to_normalized",
    "should_zoom_crop",
    "unmap_normalized_point",
]
