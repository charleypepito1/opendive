"""Pre-Click 64x64 Pixel Stencil Guard and frame quiescence gate (100% RAM-only)."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from opendive_protocol.events import ScreenRect

STENCIL_PATCH_SIZE = 64
DEFAULT_MAX_L1_DRIFT = 0.12
QUIESCENCE_DRIFT_THRESHOLD = 0.015


@dataclass(frozen=True, slots=True)
class StencilVerification:
    """Outcome of comparing pre-click and live 64x64 grayscale pixel stencils."""

    passed: bool
    l1_drift: float
    max_delta: float
    patch_size: int
    elapsed_ms: float
    reason: str


def _logical_to_image_xy(
    image: Image.Image,
    logical_xy: tuple[float, float],
    window_bounds: ScreenRect | None,
) -> tuple[float, float]:
    """Map logical screen coordinates into ``image`` physical pixel coordinates."""
    lx, ly = float(logical_xy[0]), float(logical_xy[1])
    if window_bounds is None:
        return (lx, ly)
    if window_bounds.width > 0.0 and window_bounds.height > 0.0:
        scale_x = image.width / window_bounds.width
        scale_y = image.height / window_bounds.height
    else:
        scale_x = scale_y = float(window_bounds.display_scale)
    return ((lx - window_bounds.x) * scale_x, (ly - window_bounds.y) * scale_y)


def capture_patch_64(
    image: Image.Image,
    logical_xy: tuple[float, float],
    *,
    window_bounds: ScreenRect | None = None,
    patch_size: int = STENCIL_PATCH_SIZE,
) -> NDArray[np.uint8]:
    """Extract a ``patch_size x patch_size`` grayscale ``uint8`` patch around ``logical_xy`` in RAM."""
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    img_w, img_h = image.size
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got {img_w}x{img_h}")

    cx, cy = _logical_to_image_xy(image, logical_xy, window_bounds)
    cx = min(max(cx, 0.0), float(img_w))
    cy = min(max(cy, 0.0), float(img_h))

    if img_w >= patch_size:
        left = max(0, min(round(cx - (patch_size / 2.0)), img_w - patch_size))
        right = left + patch_size
    else:
        left, right = 0, img_w

    if img_h >= patch_size:
        top = max(0, min(round(cy - (patch_size / 2.0)), img_h - patch_size))
        bottom = top + patch_size
    else:
        top, bottom = 0, img_h

    # Crop before grayscale conversion so only the small patch (4096 px) is converted.
    cropped = image.crop((left, top, right, bottom))
    gray = cropped if cropped.mode == "L" else cropped.convert("L")
    arr = np.array(gray, dtype=np.uint8, copy=True)

    if arr.shape == (patch_size, patch_size):
        return arr

    padded = np.zeros((patch_size, patch_size), dtype=np.uint8)
    padded[: arr.shape[0], : arr.shape[1]] = arr
    return padded


def compare_stencil(
    before_patch: NDArray[np.uint8],
    after_patch: NDArray[np.uint8],
    *,
    max_l1_drift: float = DEFAULT_MAX_L1_DRIFT,
) -> StencilVerification:
    """Compute normalized L1 drift and max pixel delta between two grayscale stencils."""
    t0 = time.perf_counter()
    if max_l1_drift < 0.0:
        raise ValueError(f"max_l1_drift must be non-negative, got {max_l1_drift}")
    if before_patch.size == 0 or after_patch.size == 0:
        raise ValueError("Stencil patches must be non-empty")
    if before_patch.shape != after_patch.shape:
        raise ValueError(
            f"Stencil patch shapes must match, got {before_patch.shape} vs {after_patch.shape}"
        )

    diff = np.abs(before_patch.astype(np.int16) - after_patch.astype(np.int16))
    l1_drift = float(diff.mean()) / 255.0
    max_delta = float(diff.max()) / 255.0
    passed = l1_drift <= max_l1_drift
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return StencilVerification(
        passed=passed,
        l1_drift=l1_drift,
        max_delta=max_delta,
        patch_size=int(before_patch.shape[0]),
        elapsed_ms=elapsed_ms,
        reason="stencil_ok" if passed else "stencil_drifted",
    )


def verify_pre_click_stencil(
    before_img: Image.Image,
    after_img: Image.Image,
    logical_xy: tuple[float, float],
    *,
    window_bounds: ScreenRect | None = None,
    before_bounds: ScreenRect | None = None,
    after_bounds: ScreenRect | None = None,
    max_l1_drift: float = DEFAULT_MAX_L1_DRIFT,
    patch_size: int = STENCIL_PATCH_SIZE,
) -> StencilVerification:
    """Verify the 64x64 pixel neighborhood around ``logical_xy`` has not drifted before clicking."""
    t0 = time.perf_counter()
    if before_bounds is not None and after_bounds is not None and (
        abs(after_bounds.x - before_bounds.x) > 4.0
        or abs(after_bounds.y - before_bounds.y) > 4.0
        or abs(after_bounds.width - before_bounds.width) > 4.0
        or abs(after_bounds.height - before_bounds.height) > 4.0
    ):
        return StencilVerification(
            passed=False,
            l1_drift=1.0,
            max_delta=1.0,
            patch_size=patch_size,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            reason="window_moved",
        )
    eff_before = before_bounds if before_bounds is not None else window_bounds
    eff_after = after_bounds if after_bounds is not None else window_bounds
    before_patch = capture_patch_64(
        before_img, logical_xy, window_bounds=eff_before, patch_size=patch_size
    )
    after_patch = capture_patch_64(
        after_img, logical_xy, window_bounds=eff_after, patch_size=patch_size
    )
    result = compare_stencil(before_patch, after_patch, max_l1_drift=max_l1_drift)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return StencilVerification(
        passed=result.passed,
        l1_drift=result.l1_drift,
        max_delta=result.max_delta,
        patch_size=result.patch_size,
        elapsed_ms=elapsed_ms,
        reason=result.reason,
    )


def is_frame_quiescent(
    recent_mads: Sequence[float],
    *,
    min_frames: int = 3,
    max_l1_drift: float = QUIESCENCE_DRIFT_THRESHOLD,
) -> bool:
    """Return True when the latest ``min_frames`` consecutive MADs stay ``<= max_l1_drift``.

    Values are interpreted as normalized ``[0, 1]`` L1 drift unless any finite entry in
    ``recent_mads`` exceeds ``1.0``, in which case the sequence is auto-normalized by ``/ 255.0``.
    """
    if min_frames <= 0:
        raise ValueError(f"min_frames must be positive, got {min_frames}")
    if max_l1_drift < 0.0:
        raise ValueError(f"max_l1_drift must be non-negative, got {max_l1_drift}")
    if len(recent_mads) < min_frames:
        return False

    raw_vals = [float(v) for v in recent_mads]
    tail = raw_vals[-min_frames:]
    if any((not math.isfinite(v)) or v < 0.0 for v in tail):
        return False

    scale = 255.0 if any(math.isfinite(v) and v > 1.0 for v in raw_vals) else 1.0
    return all((v / scale) <= max_l1_drift for v in tail)


__all__ = [
    "DEFAULT_MAX_L1_DRIFT",
    "QUIESCENCE_DRIFT_THRESHOLD",
    "STENCIL_PATCH_SIZE",
    "StencilVerification",
    "capture_patch_64",
    "compare_stencil",
    "is_frame_quiescent",
    "verify_pre_click_stencil",
]
