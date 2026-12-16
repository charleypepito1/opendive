"""Tier-3A/3B Vision grounding: ScreenCaptureKit-first capture, 1024x1024 letterbox, 2x2 zoom, and 2-strike budget-capped frontier burst."""

from __future__ import annotations

import importlib
import io
import json
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from opendive_protocol.config import VisionConfig
from opendive_protocol.events import ScreenPoint, ScreenRect

SMALL_TARGET_ZOOM_THRESHOLD_PX = 32.0
FRONTIER_WINDOW_MAXLEN = 3


class ScreenCaptureError(RuntimeError):
    """Raised when no valid RAM-only screen capture backend is available."""


@dataclass(frozen=True, slots=True)
class CapturedWindow:
    """In-memory active-window screenshot with logical bounds and backend metadata."""

    image: Image.Image
    window_bounds: ScreenRect
    backend: str
    saved_path: Path | None = None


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


@dataclass(frozen=True, slots=True)
class FrontierBurstDecision:
    """Authorization decision for Tier-3B frontier VLM escalation."""

    allowed: bool
    reason: str
    strikes: int
    remaining_budget_usd: float
    window_screenshots: tuple[bytes, ...]


def _coerce_pil_image(raw: object) -> Image.Image:
    if isinstance(raw, Image.Image):
        return raw.convert("RGB")
    if isinstance(raw, (bytes, bytearray)):
        with Image.open(io.BytesIO(raw)) as loaded:
            return loaded.convert("RGB")
    msg = f"Unsupported capture output type: {type(raw).__name__}"
    raise ScreenCaptureError(msg)


def _capture_via_fastgrab(
    fastgrab_fn: Callable[[ScreenRect | None], bytes | Image.Image] | None,
    window_bounds: ScreenRect | None,
) -> Image.Image | None:
    if fastgrab_fn is not None:
        return _coerce_pil_image(fastgrab_fn(window_bounds))
    try:
        mod = importlib.import_module("fastgrab")
    except ImportError:
        return None
    capture = getattr(mod, "capture_window", None) or getattr(mod, "capture", None)
    if not callable(capture):
        return None
    return _coerce_pil_image(capture(window_bounds))


def _capture_via_mss(
    mss_module: Any | None,
    window_bounds: ScreenRect | None,
) -> Image.Image:
    mod = mss_module
    if mod is None:
        try:
            mod = importlib.import_module("mss")
        except ImportError as exc:
            msg = "mss screen capture backend is not installed on this platform"
            raise ScreenCaptureError(msg) from exc

    with mod.mss() as sct:
        if window_bounds is not None and window_bounds.width > 0 and window_bounds.height > 0:
            region = {
                "left": round(window_bounds.x),
                "top": round(window_bounds.y),
                "width": round(window_bounds.width * window_bounds.display_scale),
                "height": round(window_bounds.height * window_bounds.display_scale),
            }
        else:
            monitors = getattr(sct, "monitors", [])
            region = monitors[1] if len(monitors) > 1 else monitors[0]
        shot = sct.grab(region)
        if isinstance(shot, Image.Image):
            return shot.convert("RGB")
        if hasattr(shot, "size") and hasattr(shot, "rgb"):
            return Image.frombytes("RGB", shot.size, shot.rgb)
        if hasattr(shot, "size") and hasattr(shot, "bgra"):
            return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        msg = "Unsupported mss capture frame object"
        raise ScreenCaptureError(msg)


def _capture_via_pil_imagegrab(window_bounds: ScreenRect | None) -> Image.Image:
    """In-memory Windows/Linux screenshot via Pillow's built-in ``ImageGrab`` (zero extra deps)."""
    try:
        from PIL import ImageGrab
    except ImportError as exc:
        raise ScreenCaptureError("PIL.ImageGrab is unavailable on this platform") from exc
    try:
        if window_bounds is not None and window_bounds.width > 0 and window_bounds.height > 0:
            scale = window_bounds.display_scale or 1.0
            left = round(window_bounds.x)
            top = round(window_bounds.y)
            right = left + max(1, round(window_bounds.width * scale))
            bottom = top + max(1, round(window_bounds.height * scale))
            shot = ImageGrab.grab(bbox=(left, top, right, bottom), all_screens=True)
        else:
            shot = ImageGrab.grab()
        return shot.convert("RGB")
    except Exception as exc:
        raise ScreenCaptureError(f"PIL.ImageGrab screen capture failed: {exc}") from exc


def capture_active_window_ram(
    window_bounds: ScreenRect | None = None,
    *,
    platform: str | None = None,
    ocu_capture_fn: Callable[[ScreenRect | None], bytes | Image.Image] | None = None,
    fastgrab_fn: Callable[[ScreenRect | None], bytes | Image.Image] | None = None,
    mss_module: Any | None = None,
    save_debug_artifacts: bool = False,
    debug_dir: Path | None = None,
) -> CapturedWindow:
    """Capture the active window strictly in RAM using ScreenCaptureKit-first selection.

    On macOS (``darwin``), ``mss`` is NEVER imported or invoked; only ScreenCaptureKit
    via ``ocu`` capture callback or ``fastgrab`` is permitted.
    """
    target_platform = (platform or sys.platform).lower()
    image: Image.Image | None = None
    backend = ""

    if target_platform == "darwin":
        if ocu_capture_fn is not None:
            image = _coerce_pil_image(ocu_capture_fn(window_bounds))
            backend = "screencapturekit_ocu"
        else:
            fg_img = _capture_via_fastgrab(fastgrab_fn, window_bounds)
            if fg_img is not None:
                image = fg_img
                backend = "screencapturekit_fastgrab"
        if image is None:
            msg = (
                "ScreenCaptureKit capture unavailable on macOS: provide an ocu capture callback "
                "or install fastgrab (mss is forbidden on darwin)."
            )
            raise ScreenCaptureError(msg)
    else:
        if ocu_capture_fn is not None:
            image = _coerce_pil_image(ocu_capture_fn(window_bounds))
            backend = "ocu_capture"
        else:
            try:
                image = _capture_via_mss(mss_module, window_bounds)
                backend = "mss"
            except ScreenCaptureError:
                if mss_module is not None:
                    raise
                image = _capture_via_pil_imagegrab(window_bounds)
                backend = "pil_imagegrab"

    resolved_bounds = window_bounds or ScreenRect(
        x=0.0, y=0.0, width=float(image.width), height=float(image.height), display_scale=1.0
    )

    saved_path: Path | None = None
    if save_debug_artifacts and debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        saved_path = debug_dir / f"opendive_capture_{time.time_ns()}.png"
        image.save(saved_path, format="PNG")

    return CapturedWindow(
        image=image,
        window_bounds=resolved_bounds,
        backend=backend,
        saved_path=saved_path,
    )


def image_to_png_bytes(img: Image.Image) -> bytes:
    """Encode a PIL Image to in-memory PNG bytes without touching disk."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def letterbox_pad_image(
    img: Image.Image,
    canvas_size: int = 1024,
    *,
    window_bounds: ScreenRect | None = None,
) -> tuple[Image.Image, LetterboxTransform]:
    """Pad an active-window crop onto a black square ``canvas_size x canvas_size`` canvas.

    Preserves aspect ratio and records the exact transform needed to invert VLM
    ``[0, 1000]`` normalized coordinates back to logical OS screen points.
    """
    if canvas_size <= 0:
        msg = f"canvas_size must be positive, got {canvas_size}"
        raise ValueError(msg)
    orig_w, orig_h = img.size
    if orig_w <= 0 or orig_h <= 0:
        msg = f"Image dimensions must be positive, got {orig_w}x{orig_h}"
        raise ValueError(msg)

    rgb = img.convert("RGB")
    scale = min(canvas_size / orig_w, canvas_size / orig_h)
    new_w = max(1, round(orig_w * scale))
    new_h = max(1, round(orig_h * scale))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

    pad_x = (canvas_size - new_w) // 2
    pad_y = (canvas_size - new_h) // 2
    canvas = Image.new("RGB", (canvas_size, canvas_size), (0, 0, 0))
    canvas.paste(resized, (pad_x, pad_y))

    origin_x = window_bounds.x if window_bounds is not None else 0.0
    origin_y = window_bounds.y if window_bounds is not None else 0.0
    display_scale = window_bounds.display_scale if window_bounds is not None else 1.0

    transform = LetterboxTransform(
        orig_width=orig_w,
        orig_height=orig_h,
        canvas_size=canvas_size,
        scale=scale,
        pad_x=float(pad_x),
        pad_y=float(pad_y),
        window_origin_x=origin_x,
        window_origin_y=origin_y,
        display_scale=display_scale,
    )
    return (canvas, transform)


def unmap_normalized_point(
    norm_x: float,
    norm_y: float,
    transform: LetterboxTransform,
) -> ScreenPoint:
    """Convert ``[0, 1000]`` VLM normalized coordinates to exact logical OS screen points."""
    clamped_nx = min(max(norm_x, 0.0), 1000.0)
    clamped_ny = min(max(norm_y, 0.0), 1000.0)

    canvas_x = (clamped_nx / 1000.0) * transform.canvas_size
    canvas_y = (clamped_ny / 1000.0) * transform.canvas_size

    crop_x = (canvas_x - transform.pad_x) / transform.scale
    crop_y = (canvas_y - transform.pad_y) / transform.scale

    crop_x = min(max(crop_x, 0.0), float(transform.orig_width))
    crop_y = min(max(crop_y, 0.0), float(transform.orig_height))

    logical_x = transform.window_origin_x + (crop_x / transform.display_scale)
    logical_y = transform.window_origin_y + (crop_y / transform.display_scale)
    return ScreenPoint(x=logical_x, y=logical_y)


def map_logical_point_to_normalized(
    point: ScreenPoint,
    transform: LetterboxTransform,
) -> tuple[float, float]:
    """Invert ``unmap_normalized_point``: map a logical OS point to ``[0, 1000]`` canvas coords."""
    crop_x = (point.x - transform.window_origin_x) * transform.display_scale
    crop_y = (point.y - transform.window_origin_y) * transform.display_scale
    canvas_x = (crop_x * transform.scale) + transform.pad_x
    canvas_y = (crop_y * transform.scale) + transform.pad_y
    norm_x = (canvas_x / transform.canvas_size) * 1000.0
    norm_y = (canvas_y / transform.canvas_size) * 1000.0
    return (min(max(norm_x, 0.0), 1000.0), min(max(norm_y, 0.0), 1000.0))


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
    """Produce a 2x2 zoom crop centered around ``(norm_x, norm_y)`` and re-letterbox it.

    The returned ``LetterboxTransform`` maps refined ``[0, 1000]`` coordinates directly
    back to global logical OS screen points via ``unmap_normalized_point``.
    """
    orig_w, orig_h = img.size
    clamped_nx = min(max(norm_x, 0.0), 1000.0)
    clamped_ny = min(max(norm_y, 0.0), 1000.0)

    canvas_x = (clamped_nx / 1000.0) * transform.canvas_size
    canvas_y = (clamped_ny / 1000.0) * transform.canvas_size
    center_x = min(max((canvas_x - transform.pad_x) / transform.scale, 0.0), float(orig_w))
    center_y = min(max((canvas_y - transform.pad_y) / transform.scale, 0.0), float(orig_h))

    zoom_w = max(1, orig_w // 2)
    zoom_h = max(1, orig_h // 2)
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


class FrontierBurstBudget:
    """Tier-3B 2-strike frontier burst guard with strict monthly USD cap and 3-shot window."""

    def __init__(
        self,
        vision_cfg: VisionConfig | None = None,
        *,
        ledger_path: Path | None = None,
        month_fn: Callable[[], str] | None = None,
    ) -> None:
        self.config = vision_cfg or VisionConfig()
        self.ledger_path = ledger_path
        self._month_fn = month_fn or (lambda: datetime.now(UTC).strftime("%Y-%m"))
        self._current_month: str = self._month_fn()
        self._spent_usd: float = 0.0
        self._strikes: int = 0
        self.screenshot_window: deque[bytes] = deque(maxlen=FRONTIER_WINDOW_MAXLEN)
        self._load_ledger()

    def _roll_month_if_needed(self) -> None:
        month = self._month_fn()
        if month != self._current_month:
            self._current_month = month
            self._spent_usd = 0.0
            self._save_ledger()

    def _load_ledger(self) -> None:
        if self.ledger_path is None or not self.ledger_path.exists():
            return
        try:
            raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(raw, dict) and raw.get("month") == self._current_month:
            spent = raw.get("spent_usd", 0.0)
            if isinstance(spent, (int, float)) and spent >= 0.0:
                self._spent_usd = float(spent)

    def _save_ledger(self) -> None:
        if self.ledger_path is None:
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"month": self._current_month, "spent_usd": round(self._spent_usd, 6)}
        self.ledger_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @property
    def monthly_cap_usd(self) -> float:
        return self.config.frontier_burst_monthly_cap_usd

    @property
    def strikes(self) -> int:
        return self._strikes

    @property
    def spent_usd(self) -> float:
        self._roll_month_if_needed()
        return self._spent_usd

    @property
    def remaining_budget_usd(self) -> float:
        self._roll_month_if_needed()
        return max(0.0, self.monthly_cap_usd - self._spent_usd)

    def record_strike(self, screenshot_bytes: bytes | None = None) -> int:
        """Record a Tier-3A grounding failure and append its screenshot to the 3-shot window."""
        self._strikes += 1
        if screenshot_bytes is not None:
            self.screenshot_window.append(bytes(screenshot_bytes))
        return self._strikes

    def reset_strikes(self) -> None:
        """Reset consecutive Tier-3A strikes and clear the sliding screenshot window."""
        self._strikes = 0
        self.screenshot_window.clear()

    def can_escalate(self, estimated_cost_usd: float = 0.0) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` for Tier-3B frontier burst escalation."""
        if estimated_cost_usd < 0.0:
            msg = f"estimated_cost_usd must be non-negative, got {estimated_cost_usd}"
            raise ValueError(msg)
        self._roll_month_if_needed()

        if self.monthly_cap_usd <= 0.0:
            return (False, "frontier_burst_disabled_zero_cap")
        if self._strikes < self.config.frontier_burst_strikes:
            return (
                False,
                f"insufficient_strikes:{self._strikes}/{self.config.frontier_burst_strikes}",
            )
        if self._spent_usd >= self.monthly_cap_usd or (
            self._spent_usd + estimated_cost_usd > self.monthly_cap_usd + 1e-12
        ):
            return (False, "monthly_budget_exhausted")
        return (True, "allowed")

    def try_authorize_burst(self, estimated_cost_usd: float = 0.0) -> FrontierBurstDecision:
        """Evaluate escalation eligibility and snapshot the 3-screenshot sliding window."""
        allowed, reason = self.can_escalate(estimated_cost_usd=estimated_cost_usd)
        return FrontierBurstDecision(
            allowed=allowed,
            reason=reason,
            strikes=self._strikes,
            remaining_budget_usd=self.remaining_budget_usd,
            window_screenshots=tuple(self.screenshot_window) if allowed else (),
        )

    def record_spend(self, cost_usd: float) -> float:
        """Record incurred frontier burst spend and persist to ledger if configured."""
        if cost_usd < 0.0:
            msg = f"cost_usd must be non-negative, got {cost_usd}"
            raise ValueError(msg)
        self._roll_month_if_needed()
        self._spent_usd = round(self._spent_usd + cost_usd, 6)
        self._save_ledger()
        return self._spent_usd
