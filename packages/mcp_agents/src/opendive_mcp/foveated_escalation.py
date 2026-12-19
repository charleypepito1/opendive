"""3-Level Adaptive Escalation Payload, Native 448x448 Foveated Cropping, and G-Buffer context."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from PIL import Image

from opendive_mcp.vision_tier3 import LetterboxTransform, letterbox_pad_image
from opendive_protocol.events import ScreenRect

EscalationLevel = Literal["level0_semantic", "level1_foveated", "level2_global"]

AX_COVERAGE_DEFICIT_THRESHOLD = 0.15
DEFAULT_FOVEATED_SIZE = 448
MAX_GBUFFER_CONTEXT_CHARS = 2800
_OPEN_WINDOWS_BUDGET_CHARS = 600

VISUAL_DESIGN_APP_HINTS: tuple[str, ...] = (
    "figma", "blender", "photoshop", "illustrator", "powerpoint", "keynote",
    "premiere", "davinci", "obs", "geforce", "steam", "unity", "unreal",
)

_OBS_HINT_RE = re.compile(r"(?:^|[^a-z])obs(?:$|[^a-z]|project|studio)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class EscalationDecision:
    """Adaptive grounding level selected for the current desktop action step."""

    level: EscalationLevel
    reason: str
    candidate_boxes: tuple[tuple[float, float, float, float], ...] = ()
    ax_coverage_ratio: float = 1.0
    crop_size: int = DEFAULT_FOVEATED_SIZE


def _matches_visual_design_app(active_app: str) -> bool:
    app_lower = active_app.strip().lower()
    if not app_lower:
        return False
    for hint in VISUAL_DESIGN_APP_HINTS:
        if hint == "obs":
            if _OBS_HINT_RE.search(app_lower) is not None:
                return True
        elif hint in app_lower:
            return True
    return False


def select_escalation_level(
    *,
    direct_hit_status: str,
    ax_coverage_ratio: float,
    active_app: str = "",
    candidate_boxes: Sequence[tuple[float, float, float, float]] = (),
    force_visual: bool = False,
) -> EscalationDecision:
    """Select Level 0 (semantic), Level 1 (448x448 foveated crop), or Level 2 (global visual)."""
    status = direct_hit_status.strip().lower()
    cov = float(ax_coverage_ratio)
    boxes = tuple((float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in candidate_boxes)

    if status == "hit" and not force_visual:
        level, reason = "level0_semantic", "direct_semantic_hit"
    elif status == "ambiguous" and boxes:
        level, reason = "level1_foveated", "ambiguous_candidates_crop"
    elif cov < AX_COVERAGE_DEFICIT_THRESHOLD:
        level, reason = "level2_global", "ax_coverage_deficit"
    elif _matches_visual_design_app(active_app):
        level, reason = "level2_global", "visual_dense_app"
    elif boxes:
        level, reason = "level1_foveated", "candidate_roi_crop"
    else:
        level, reason = "level2_global", "general_visual_planning"

    return EscalationDecision(
        level=level, reason=reason, candidate_boxes=boxes, ax_coverage_ratio=cov
    )


def _resolve_crop_span(low: float, high: float, *, min_span: int, limit: int) -> tuple[int, int]:
    """Clamp and expand a 1-D pixel interval to at least ``min_span`` inside ``[0, limit]``."""
    target_min = min(limit, max(1, min_span))
    if (high - low) <= float(target_min):
        center = (low + high) / 2.0
        low = center - (target_min / 2.0)
        high = center + (target_min / 2.0)
        if low < 0.0:
            high = min(float(limit), high - low)
            low = 0.0
        if high > limit:
            low = max(0.0, low - (high - limit))
        start = max(0, min(round(low), limit - target_min))
        return (start, start + target_min)

    clamped_low = max(0.0, min(low, float(limit - 1)))
    clamped_high = max(clamped_low + 1.0, min(high, float(limit)))
    start = max(0, min(math.floor(clamped_low), limit - 1))
    end = max(start + 1, min(math.ceil(clamped_high), limit))
    if (end - start) < target_min:
        start = max(0, min(start, limit - target_min))
        end = start + target_min
    return (start, end)


def build_foveated_crop(
    base_img: Image.Image,
    candidate_boxes: Sequence[tuple[float, float, float, float]],
    *,
    window_bounds: ScreenRect | None = None,
    crop_size: int = DEFAULT_FOVEATED_SIZE,
    padding_px: int = 48,
) -> tuple[Image.Image, LetterboxTransform]:
    """Build a native ``crop_size x crop_size`` foveated ROI crop with exact global transform.

    ``candidate_boxes`` are ``(x, y, width, height)`` tuples in logical screen coordinates.
    The returned ``LetterboxTransform`` lets ``unmap_normalized_point(..., strict_content_bounds=True)``
    map any VLM ``[0..1000]`` prediction on the crop directly back to global logical screen points.
    """
    if crop_size <= 0:
        raise ValueError(f"crop_size must be positive, got {crop_size}")
    if padding_px < 0:
        raise ValueError(f"padding_px must be non-negative, got {padding_px}")
    img_w, img_h = base_img.size
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got {img_w}x{img_h}")

    origin_x = window_bounds.x if window_bounds is not None else 0.0
    origin_y = window_bounds.y if window_bounds is not None else 0.0
    display_scale = window_bounds.display_scale if window_bounds is not None else 1.0

    if not candidate_boxes:
        full_bounds = ScreenRect(
            x=origin_x,
            y=origin_y,
            width=img_w / display_scale,
            height=img_h / display_scale,
            display_scale=display_scale,
        )
        return letterbox_pad_image(base_img, canvas_size=crop_size, window_bounds=full_bounds)

    px_lefts: list[float] = []
    px_tops: list[float] = []
    px_rights: list[float] = []
    px_bottoms: list[float] = []
    for bx, by, bw, bh in candidate_boxes:
        x1 = (float(bx) - origin_x) * display_scale
        y1 = (float(by) - origin_y) * display_scale
        x2 = (float(bx) + max(0.0, float(bw)) - origin_x) * display_scale
        y2 = (float(by) + max(0.0, float(bh)) - origin_y) * display_scale
        px_lefts.append(x1)
        px_tops.append(y1)
        px_rights.append(x2)
        px_bottoms.append(y2)

    pad = float(padding_px)
    left, right = _resolve_crop_span(min(px_lefts) - pad, max(px_rights) + pad, min_span=crop_size, limit=img_w)
    top, bottom = _resolve_crop_span(min(px_tops) - pad, max(px_bottoms) + pad, min_span=crop_size, limit=img_h)

    cropped = base_img.crop((left, top, right, bottom))
    crop_logical_bounds = ScreenRect(
        x=origin_x + (left / display_scale),
        y=origin_y + (top / display_scale),
        width=(right - left) / display_scale,
        height=(bottom - top) / display_scale,
        display_scale=display_scale,
    )
    return letterbox_pad_image(cropped, canvas_size=crop_size, window_bounds=crop_logical_bounds)


def _clip_section(text: str, max_chars: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    suffix = "\n...[truncated]"
    if max_chars <= len(suffix):
        return cleaned[: max(0, max_chars)]
    return cleaned[: max_chars - len(suffix)].rstrip() + suffix


def build_gbuffer_prompt_context(
    *,
    scene_summary: str,
    open_windows_text: str = "",
    ax_coverage_ratio: float = 1.0,
    escalation_level: EscalationLevel = "level2_global",
    max_chars: int = MAX_GBUFFER_CONTEXT_CHARS,
) -> str:
    """Combine open windows, Desktop G-Buffer summary, and coverage metadata for ``ax_text``.

    Returned text is bounded to ``<= max_chars`` (default 2800) and intentionally NOT wrapped
    in ``<untrusted_ui_state>`` so ``VisualPlannerClient.plan_visual_step`` applies Spotlighting
    exactly once.
    """
    if max_chars <= 0:
        return ""
    clamped_cov = min(max(float(ax_coverage_ratio), 0.0), 1.0)
    header = f"Escalation: {escalation_level} | AX coverage: {clamped_cov * 100.0:.0f}%"
    sections: list[str] = [header]
    remaining = max_chars - len(header)

    win_clean = open_windows_text.strip()
    if win_clean and remaining > 24:
        win_prefix = "\nOpen windows:\n"
        win_budget = min(_OPEN_WINDOWS_BUDGET_CHARS, remaining - len(win_prefix))
        if win_budget > 0:
            win_body = _clip_section(win_clean, win_budget)
            block = f"{win_prefix}{win_body}"
            sections.append(block)
            remaining -= len(block)

    summary_clean = scene_summary.strip()
    if summary_clean and remaining > 28:
        sum_prefix = "\nDesktop G-Buffer:\n"
        sum_budget = remaining - len(sum_prefix)
        if sum_budget > 0:
            sum_body = _clip_section(summary_clean, sum_budget)
            sections.append(f"{sum_prefix}{sum_body}")

    combined = "".join(sections)
    if len(combined) > max_chars:
        return _clip_section(combined, max_chars)
    return combined


__all__ = [
    "AX_COVERAGE_DEFICIT_THRESHOLD", "DEFAULT_FOVEATED_SIZE", "MAX_GBUFFER_CONTEXT_CHARS",
    "VISUAL_DESIGN_APP_HINTS", "EscalationDecision", "EscalationLevel",
    "build_foveated_crop", "build_gbuffer_prompt_context", "select_escalation_level",
]
