"""Local zero-mutation zoom crop and coordinate unmapping on retained RAM screenshots."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from PIL import Image

from opendive_mcp import vision_helpers as _vh
from opendive_mcp import vision_tier3 as _vt
from opendive_protocol.events import ScreenRect

DEFAULT_ZOOM_SPAN_PX = 320
MIN_ZOOM_SPAN_PX = 140
MAX_ZOOM_SPAN_PX = 960


def build_local_zoom_frame(
    base_img: Image.Image,
    *,
    norm_x: float,
    norm_y: float,
    end_x: float | None,
    end_y: float | None,
    active_transform: _vt.LetterboxTransform,
    window_bounds: ScreenRect,
    canvas_size: int,
    encode_fn: Callable[[Image.Image], tuple[bytes, str]],
) -> tuple[bytes, str, _vt.LetterboxTransform, str]:
    """Crop and upscale a region of the retained RAM screenshot without touching the OS."""
    img_w, img_h = max(1, base_img.width), max(1, base_img.height)
    scale_x = img_w / max(1.0, float(window_bounds.width))
    scale_y = img_h / max(1.0, float(window_bounds.height))

    pt1 = _vt.unmap_normalized_point(norm_x, norm_y, active_transform, strict_content_bounds=False)
    px1 = (pt1.x - float(window_bounds.x)) * scale_x
    py1 = (pt1.y - float(window_bounds.y)) * scale_y

    if end_x is not None and end_y is not None:
        pt2 = _vt.unmap_normalized_point(end_x, end_y, active_transform, strict_content_bounds=False)
        px2 = (pt2.x - float(window_bounds.x)) * scale_x
        py2 = (pt2.y - float(window_bounds.y)) * scale_y
        left_f, right_f = min(px1, px2), max(px1, px2)
        top_f, bottom_f = min(py1, py2), max(py1, py2)
        pad_x = max(40.0, (right_f - left_f) * 0.25)
        pad_y = max(40.0, (bottom_f - top_f) * 0.25)
        span_w = max(MIN_ZOOM_SPAN_PX, min(MAX_ZOOM_SPAN_PX, round((right_f - left_f) + 2.0 * pad_x)))
        span_h = max(MIN_ZOOM_SPAN_PX, min(MAX_ZOOM_SPAN_PX, round((bottom_f - top_f) + 2.0 * pad_y)))
        cx, cy = (left_f + right_f) * 0.5, (top_f + bottom_f) * 0.5
    else:
        span_w = min(img_w, DEFAULT_ZOOM_SPAN_PX)
        span_h = min(img_h, DEFAULT_ZOOM_SPAN_PX)
        cx, cy = px1, py1

    left = max(0, min(img_w - span_w, round(cx - span_w * 0.5)))
    top = max(0, min(img_h - span_h, round(cy - span_h * 0.5)))
    right = min(img_w, left + span_w)
    bottom = min(img_h, top + span_h)

    crop = base_img.crop((left, top, right, bottom))
    crop_bounds = ScreenRect(
        x=float(window_bounds.x) + left / scale_x,
        y=float(window_bounds.y) + top / scale_y,
        width=max(1.0, (right - left) / scale_x),
        height=max(1.0, (bottom - top) / scale_y),
        display_scale=window_bounds.display_scale,
    )
    padded, zoom_transform = _vt.letterbox_pad_image(crop, canvas_size=canvas_size, window_bounds=crop_bounds)
    frame_bytes, mime = encode_fn(_vh.annotate_letterbox_for_vlm(padded, zoom_transform))
    note = (
        f"[LOCAL ZOOM crop ({left},{top})-({right},{bottom}) of {img_w}x{img_h}: "
        "click exact target center on this enlarged crop; do NOT emit zoom again]"
    )
    return (frame_bytes, mime, zoom_transform, note)


async def resolve_local_zoom_step(
    *,
    goal: str,
    step: Any,
    base_img: Image.Image,
    active_transform: _vt.LetterboxTransform,
    window_bounds: ScreenRect,
    canvas_size: int,
    encode_fn: Callable[[Image.Image], tuple[bytes, str]],
    plan_fn: Callable[..., Awaitable[Any]],
    history: list[str],
    active_app: str | None,
) -> tuple[Any, _vt.LetterboxTransform]:
    """Execute one local zero-mutation ``zoom`` crop and re-plan directly on the enlarged crop."""
    nx = 500.0 if step.x is None else float(step.x)
    ny = 500.0 if step.y is None else float(step.y)
    z_bytes, z_mime, z_transform, z_note = build_local_zoom_frame(
        base_img,
        norm_x=nx,
        norm_y=ny,
        end_x=step.end_x,
        end_y=step.end_y,
        active_transform=active_transform,
        window_bounds=window_bounds,
        canvas_size=canvas_size,
        encode_fn=encode_fn,
    )
    outcome = await plan_fn(
        goal,
        frame_bytes=z_bytes,
        history=[*history, z_note],
        active_app=active_app,
        image_mime=z_mime,
        transform=z_transform,
        media_resolution="high",
    )
    return (outcome.step, z_transform)


async def handle_zoom_action(
    *,
    goal: str,
    step: Any,
    zoom_used: int,
    base_img: Image.Image,
    active_transform: _vt.LetterboxTransform,
    window_bounds: ScreenRect,
    canvas_size: int,
    encode_fn: Callable[[Image.Image], tuple[bytes, str]],
    plan_fn: Callable[..., Awaitable[Any]],
    history: list[str],
    rendered_history: list[str],
    active_app: str | None,
) -> tuple[Any | None, _vt.LetterboxTransform, int, str | None]:
    """Run one bounded local zoom crop; return ``(next_step, transform, zoom_used, error_msg)``."""
    if zoom_used >= 1:
        history.append("[LOCAL ZOOM rejected: already zoomed this step]")
        return (None, active_transform, zoom_used, None)
    try:
        next_step, next_tx = await resolve_local_zoom_step(
            goal=goal, step=step, base_img=base_img, active_transform=active_transform,
            window_bounds=window_bounds, canvas_size=canvas_size, encode_fn=encode_fn,
            plan_fn=plan_fn, history=rendered_history, active_app=active_app,
        )
    except Exception as exc:
        return (None, active_transform, zoom_used + 1, f"Visual planner failed during zoom: {exc}")
    if getattr(next_step, "action", None) == "zoom":
        history.append("[LOCAL ZOOM rejected: nested zoom]")
        return (None, next_tx, zoom_used + 1, None)
    return (next_step, next_tx, zoom_used + 1, None)
