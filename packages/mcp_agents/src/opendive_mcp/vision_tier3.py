"""Tier-3A/3B Vision grounding: ScreenCaptureKit-first capture, 1024x1024 letterbox, 2x2 zoom, and 2-strike budget-capped frontier burst."""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from opendive_mcp.vision_coords import (
    DEFAULT_CONTENT_BOUNDS_EPSILON,
    SMALL_TARGET_ZOOM_THRESHOLD_PX,
    LetterboxTransform,
    OutOfContentBoundsError,
    content_bounds_normalized,
    crop_zoom_quadrant,
    is_within_content_bounds,
    letterbox_pad_image,
    map_logical_point_to_normalized,
    should_zoom_crop,
    unmap_normalized_point,
)
from opendive_protocol.config import VisionConfig
from opendive_protocol.events import ScreenRect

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
    raise ScreenCaptureError(f"Unsupported capture output type: {type(raw).__name__}")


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
    return _coerce_pil_image(capture(window_bounds)) if callable(capture) else None


def _capture_via_mss(mss_module: Any | None, window_bounds: ScreenRect | None) -> Image.Image:
    mod = mss_module
    if mod is None:
        try:
            mod = importlib.import_module("mss")
        except ImportError as exc:
            raise ScreenCaptureError("mss screen capture backend is not installed on this platform") from exc
    with mod.mss() as sct:
        if window_bounds is not None and window_bounds.width > 0 and window_bounds.height > 0:
            scale = window_bounds.display_scale or 1.0
            region = {
                "left": round(window_bounds.x * scale), "top": round(window_bounds.y * scale),
                "width": round(window_bounds.width * scale),
                "height": round(window_bounds.height * scale),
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
        raise ScreenCaptureError("Unsupported mss capture frame object")


def _capture_via_pil_imagegrab(window_bounds: ScreenRect | None) -> Image.Image:
    """In-memory Windows/Linux screenshot via Pillow's built-in ``ImageGrab``."""
    try:
        from PIL import ImageGrab
    except ImportError as exc:
        raise ScreenCaptureError("PIL.ImageGrab is unavailable on this platform") from exc
    try:
        if window_bounds is not None and window_bounds.width > 0 and window_bounds.height > 0:
            scale = window_bounds.display_scale or 1.0
            left, top = round(window_bounds.x * scale), round(window_bounds.y * scale)
            bbox = (left, top, left + max(1, round(window_bounds.width * scale)), top + max(1, round(window_bounds.height * scale)))
            shot = ImageGrab.grab(bbox=bbox, all_screens=True)
        else:
            shot = ImageGrab.grab()
        return shot.convert("RGB")
    except Exception as exc:
        raise ScreenCaptureError(f"PIL.ImageGrab screen capture failed: {exc}") from exc


def _capture_via_macos_screencapture(window_bounds: ScreenRect | None) -> Image.Image | None:
    """Native macOS fallback via Apple's /usr/sbin/screencapture with honest TCC preflight."""
    try:
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
        if not bool(cg.CGPreflightScreenCaptureAccess()):
            with contextlib.suppress(Exception):
                cg.CGRequestScreenCaptureAccess.restype = ctypes.c_bool
                cg.CGRequestScreenCaptureAccess()
            raise ScreenCaptureError(
                "Screen Recording permission is off - enable OpenDive in "
                "System Settings → Privacy & Security → Screen & System Audio Recording, then reopen OpenDive."
            )
    except ScreenCaptureError:
        raise
    except Exception:
        pass
    fd, tmp_path = tempfile.mkstemp(suffix=".jpg", prefix="od_cap_")
    os.close(fd)
    try:
        os.chmod(tmp_path, 0o600)
        res = subprocess.run(["/usr/sbin/screencapture", "-x", "-t", "jpg", tmp_path], capture_output=True, text=True, timeout=5)
        if res.returncode != 0 or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) == 0:
            raise ScreenCaptureError(
                "Screen Recording permission is off - enable OpenDive in "
                "System Settings → Privacy & Security → Screen & System Audio Recording, then reopen OpenDive."
            )
        with Image.open(tmp_path) as im:
            img = im.convert("RGB")
    finally:
        if os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
    if window_bounds is not None and window_bounds.width > 0 and window_bounds.height > 0:
        s = max(1.0, float(window_bounds.display_scale))
        x1, y1 = max(0, int(window_bounds.x * s)), max(0, int(window_bounds.y * s))
        x2, y2 = min(img.width, int((window_bounds.x + window_bounds.width) * s)), min(img.height, int((window_bounds.y + window_bounds.height) * s))
        if x2 > x1 and y2 > y1:
            return img.crop((x1, y1, x2, y2))
    return img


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
    """Capture the active window strictly in RAM using ScreenCaptureKit-first selection."""
    target_platform = (platform or sys.platform).lower()
    image: Image.Image | None = None
    backend = ""
    if target_platform == "darwin":
        if ocu_capture_fn is not None:
            image, backend = _coerce_pil_image(ocu_capture_fn(window_bounds)), "screencapturekit_ocu"
        elif (fg_img := _capture_via_fastgrab(fastgrab_fn, window_bounds)) is not None:
            image, backend = fg_img, "screencapturekit_fastgrab"
        elif (
            platform is None
            and sys.platform == "darwin"
            and (sc_img := _capture_via_macos_screencapture(window_bounds)) is not None
        ):
            image, backend = sc_img, "macos_screencapture"
        if image is None:
            raise ScreenCaptureError(
                "ScreenCaptureKit capture unavailable on macOS: provide an ocu capture callback "
                "or install fastgrab (mss is forbidden on darwin)."
            )
    elif ocu_capture_fn is not None:
        image, backend = _coerce_pil_image(ocu_capture_fn(window_bounds)), "ocu_capture"
    else:
        try:
            image, backend = _capture_via_mss(mss_module, window_bounds), "mss"
        except ScreenCaptureError:
            if mss_module is not None:
                raise
            image, backend = _capture_via_pil_imagegrab(window_bounds), "pil_imagegrab"

    resolved_bounds = window_bounds or ScreenRect(
        x=0.0, y=0.0, width=float(image.width), height=float(image.height), display_scale=1.0
    )
    saved_path: Path | None = None
    if save_debug_artifacts and debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        saved_path = debug_dir / f"opendive_capture_{time.time_ns()}.png"
        image.save(saved_path, format="PNG")
    return CapturedWindow(image=image, window_bounds=resolved_bounds, backend=backend, saved_path=saved_path)


def image_to_png_bytes(img: Image.Image) -> bytes:
    """Encode a PIL Image to in-memory PNG bytes without touching disk."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FrontierBurstBudget:
    """Tier-3B 2-strike frontier burst guard with strict monthly USD cap and 3-shot window."""

    def __init__(
        self, vision_cfg: VisionConfig | None = None, *,
        ledger_path: Path | None = None, month_fn: Callable[[], str] | None = None,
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
            self._current_month, self._spent_usd = month, 0.0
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
            raise ValueError(f"estimated_cost_usd must be non-negative, got {estimated_cost_usd}")
        self._roll_month_if_needed()
        if self.monthly_cap_usd <= 0.0:
            return (False, "frontier_burst_disabled_zero_cap")
        if self._strikes < self.config.frontier_burst_strikes:
            return (False, f"insufficient_strikes:{self._strikes}/{self.config.frontier_burst_strikes}")
        if self._spent_usd >= self.monthly_cap_usd or self._spent_usd + estimated_cost_usd > self.monthly_cap_usd + 1e-12:
            return (False, "monthly_budget_exhausted")
        return (True, "allowed")

    def try_authorize_burst(self, estimated_cost_usd: float = 0.0) -> FrontierBurstDecision:
        """Evaluate escalation eligibility and snapshot the 3-screenshot sliding window."""
        allowed, reason = self.can_escalate(estimated_cost_usd=estimated_cost_usd)
        return FrontierBurstDecision(
            allowed=allowed, reason=reason, strikes=self._strikes,
            remaining_budget_usd=self.remaining_budget_usd,
            window_screenshots=tuple(self.screenshot_window) if allowed else (),
        )

    def record_spend(self, cost_usd: float) -> float:
        """Record incurred frontier burst spend and persist to ledger if configured."""
        if cost_usd < 0.0:
            raise ValueError(f"cost_usd must be non-negative, got {cost_usd}")
        self._roll_month_if_needed()
        self._spent_usd = round(self._spent_usd + cost_usd, 6)
        self._save_ledger()
        return self._spent_usd


__all__ = [
    "DEFAULT_CONTENT_BOUNDS_EPSILON", "FRONTIER_WINDOW_MAXLEN", "SMALL_TARGET_ZOOM_THRESHOLD_PX",
    "CapturedWindow", "FrontierBurstBudget", "FrontierBurstDecision", "LetterboxTransform",
    "OutOfContentBoundsError", "ScreenCaptureError", "capture_active_window_ram",
    "content_bounds_normalized", "crop_zoom_quadrant", "image_to_png_bytes",
    "is_within_content_bounds", "letterbox_pad_image", "map_logical_point_to_normalized",
    "should_zoom_crop", "unmap_normalized_point",
]
