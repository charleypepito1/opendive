"""Self-abort-proof physical mouse override, passive 2xEsc guard, and macOS TCC helpers.

Gate S invariants enforced here:
- OpenDive synthetic pointer events are stamped with ``OPENDIVE_SYNTHETIC_EVENT_TAG``
  (``0x4F444956``, ASCII ``"ODIV"``) and configured with a ``0.0 s`` local-event
  suppression interval so our own clicks neither self-abort nor trigger macOS's
  0.25 s physical input suppression window.
- Windows low-level mouse hooks ignore ``LLMHF_INJECTED`` (bit 0) events.
- Passive ``2xEsc`` uses listen-only tap semantics (``kCGEventTapOptionListenOnly``)
  and never swallows Escape for other applications.
- macOS Input Monitoring is probed explicitly via ``CGPreflightListenEventAccess()``
  rather than inferring permission from ``CGEventTapCreate``.
"""

from __future__ import annotations

import ctypes
import math
import sys
import threading
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any, Literal

from opendive_protocol.config import SafetyConfig
from opendive_protocol.events import AbortRequestEvent

OPENDIVE_SYNTHETIC_EVENT_TAG: int = 0x4F444956  # ASCII "ODIV"
LLMHF_INJECTED: int = 0x00000001  # Windows WH_MOUSE_LL bit 0
LLMHF_LOWER_IL_INJECTED: int = 0x00000002  # Windows WH_MOUSE_LL bit 1
LLKHF_LOWER_IL_INJECTED: int = 0x00000002  # Windows WH_KEYBOARD_LL bit 1
LLKHF_INJECTED: int = 0x00000010  # Windows WH_KEYBOARD_LL injected flag
CG_EVENT_SOURCE_STATE_PRIVATE: int = -1  # macOS kCGEventSourceStatePrivate
CG_EVENT_TAP_OPTION_LISTEN_ONLY: int = 1  # macOS kCGEventTapOptionListenOnly

DEFAULT_MOUSE_OVERRIDE_PX: int = 40
DEFAULT_CORNER_ABORT_PX: int = 12
DEFAULT_DOUBLE_ESC_WINDOW_MS: int = 400
DEFAULT_ANCHOR_STALE_MS: float = 350.0
DEFAULT_ESC_KEYCODES: frozenset[int] = frozenset({53, 27})  # macOS kVK_Escape=53, Win VK_ESCAPE=27

AbortReason = Literal["mouse_override", "double_esc", "corner_abort"]
AbortCallback = Callable[[AbortReason], None]

_CORE_GRAPHICS_PATH = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
_APP_SERVICES_PATH = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"


@dataclass(frozen=True, slots=True)
class MouseEventSample:
    """Normalized pointer sample from macOS CGEventTap or Windows WH_MOUSE_LL."""

    x: float
    y: float
    timestamp_ms: float
    is_injected: bool = False
    event_source_user_data: int = 0
    source_state_id: int | None = None


@dataclass(frozen=True, slots=True)
class KeyEventSample:
    """Normalized key-down sample for passive listen-only 2xEsc detection."""

    keycode: int
    timestamp_ms: float
    is_injected: bool = False


def is_windows_injected_mouse_flags(flags: int) -> bool:
    """Return True when Windows ``MSLLHOOKSTRUCT.flags`` marks an injected mouse event."""
    return bool(flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED))


def is_windows_injected_key_flags(flags: int) -> bool:
    """Return True when Windows ``KBDLLHOOKSTRUCT.flags`` marks an injected key event."""
    return bool(flags & (LLKHF_INJECTED | LLKHF_LOWER_IL_INJECTED))


def is_synthetic_mouse_event(
    sample: MouseEventSample,
    *,
    synthetic_tag: int = OPENDIVE_SYNTHETIC_EVENT_TAG,
) -> bool:
    """Return True if a mouse event was injected or originated from OpenDive's synthetic source."""
    if sample.is_injected:
        return True
    if sample.event_source_user_data == synthetic_tag:
        return True
    return sample.source_state_id == CG_EVENT_SOURCE_STATE_PRIVATE


def make_abort_event(reason: AbortReason) -> AbortRequestEvent:
    """Build a protocol-valid ``AbortRequestEvent`` for a physical override kill switch."""
    return AbortRequestEvent(reason=reason)


class PhysicalOverrideGuard:
    """Thread-safe guard detecting physical mouse override and passive ``2xEsc`` while executing.

    Active ONLY during ``DaemonState.EXECUTING`` (``active=True``). Synthetic events tagged
    with ``OPENDIVE_SYNTHETIC_EVENT_TAG``, private CGEventSource state, or ``is_injected=True``
    are always ignored so OpenDive never self-aborts.
    """

    def __init__(
        self,
        on_abort: AbortCallback,
        *,
        mouse_override_px: float = DEFAULT_MOUSE_OVERRIDE_PX,
        double_esc_window_ms: float = DEFAULT_DOUBLE_ESC_WINDOW_MS,
        synthetic_tag: int = OPENDIVE_SYNTHETIC_EVENT_TAG,
        esc_keycodes: Collection[int] = DEFAULT_ESC_KEYCODES,
        corner_abort_enabled: bool = True,
        corner_abort_px: float = DEFAULT_CORNER_ABORT_PX,
        corner_only_mode: bool = False,
    ) -> None:
        if mouse_override_px <= 0:
            raise ValueError("mouse_override_px must be positive")
        if double_esc_window_ms <= 0:
            raise ValueError("double_esc_window_ms must be positive")
        self._on_abort = on_abort
        self._mouse_override_px = float(mouse_override_px)
        self._double_esc_window_ms = float(double_esc_window_ms)
        self._synthetic_tag = int(synthetic_tag)
        self._esc_keycodes = frozenset(esc_keycodes)
        self._corner_abort_enabled = bool(corner_abort_enabled)
        self._corner_abort_px = max(2.0, float(corner_abort_px))
        self._corner_only_mode = bool(corner_only_mode)
        self._lock = threading.RLock()
        self._active = False
        self._triggered = False
        self._abort_reason: AbortReason | None = None
        self._anchor_xy: tuple[float, float] | None = None
        self._last_physical_ms: float | None = None
        self._last_esc_ms: float | None = None
        self._mouse_grace_until_ms: float = 0.0
        self._ignored_zone: tuple[float, float, float, float] | None = None
        self._ignored_synthetic_count = 0
        self._last_trigger_latency_ms: float | None = None

    @classmethod
    def from_config(
        cls,
        safety: SafetyConfig,
        on_abort: AbortCallback,
        *,
        double_esc_window_ms: float = DEFAULT_DOUBLE_ESC_WINDOW_MS,
    ) -> PhysicalOverrideGuard:
        """Instantiate a guard from ``SafetyConfig.mouse_override_px``."""
        return cls(
            on_abort=on_abort,
            mouse_override_px=safety.mouse_override_px,
            double_esc_window_ms=double_esc_window_ms,
            corner_abort_enabled=safety.corner_abort_enabled,
            corner_abort_px=safety.corner_abort_px,
        )

    @property
    def active(self) -> bool:
        """Whether the guard is currently armed (``DaemonState.EXECUTING``)."""
        with self._lock:
            return self._active

    @active.setter
    def active(self, value: bool) -> None:
        self.set_active(value)

    @property
    def tap_option(self) -> int:
        """macOS CGEventTap option constant (always passive listen-only, never swallows keys)."""
        return CG_EVENT_TAP_OPTION_LISTEN_ONLY

    @property
    def mouse_override_px(self) -> float:
        return self._mouse_override_px

    @property
    def double_esc_window_ms(self) -> float:
        return self._double_esc_window_ms

    @property
    def ignored_synthetic_count(self) -> int:
        with self._lock:
            return self._ignored_synthetic_count

    @property
    def abort_reason(self) -> AbortReason | None:
        with self._lock:
            return self._abort_reason

    @property
    def last_trigger_latency_ms(self) -> float | None:
        with self._lock:
            return self._last_trigger_latency_ms

    def set_active(
        self,
        active: bool,
        *,
        anchor: tuple[float, float] | None = None,
        grace_ms: float = 0.0,
    ) -> None:
        """Arm or disarm the guard and reset per-execution tracking state."""
        with self._lock:
            self._active = bool(active)
            self._anchor_xy = (float(anchor[0]), float(anchor[1])) if (active and anchor) else None
            self._last_physical_ms = None
            self._last_esc_ms = None
            self._mouse_grace_until_ms = (
                time.monotonic() * 1000.0 + float(grace_ms) if (active and grace_ms > 0.0) else 0.0
            )
            if active:
                self._triggered = False
                self._abort_reason = None
                self._last_trigger_latency_ms = None

    def activate(
        self,
        *,
        anchor: tuple[float, float] | None = None,
        grace_ms: float = 0.0,
    ) -> None:
        """Enable physical override & passive ``2xEsc`` detection for an execution run."""
        self.set_active(True, anchor=anchor, grace_ms=grace_ms)

    def deactivate(self) -> None:
        """Disable detection outside ``DaemonState.EXECUTING``."""
        self.set_active(False)

    def reset(self) -> None:
        """Clear anchor, escape state, and trigger flags without changing ``active``."""
        with self._lock:
            self._anchor_xy = None
            self._last_physical_ms = None
            self._last_esc_ms = None
            self._triggered = False
            self._abort_reason = None
            self._last_trigger_latency_ms = None

    @property
    def ignored_zone(self) -> tuple[float, float, float, float] | None:
        """Optional `(x_min, y_min, x_max, y_max)` user co-work region where mouse motion will not abort."""
        with self._lock:
            return self._ignored_zone

    def set_ignored_zone(self, zone: tuple[float, float, float, float] | None) -> None:
        """Set or clear a split-screen user co-work zone immune to ``mouse_override`` aborts."""
        with self._lock:
            if zone is None:
                self._ignored_zone = None
            else:
                x0, y0, x1, y1 = (float(zone[0]), float(zone[1]), float(zone[2]), float(zone[3]))
                self._ignored_zone = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    def set_corner_only_mode(self, enabled: bool) -> None:
        """Allow free mouse motion (e.g. co-work Wordle) while keeping top-left (0,0) corner fling + 2xEsc armed."""
        with self._lock:
            self._corner_only_mode = bool(enabled)
            self._anchor_xy = None
            self._last_physical_ms = None

    @property
    def corner_only_mode(self) -> bool:
        with self._lock:
            return self._corner_only_mode

    def handle_mouse_event(self, sample: MouseEventSample) -> bool:
        """Process one pointer sample; return True iff ``corner_abort`` or ``mouse_override`` fired."""
        t0 = time.perf_counter()
        fire_reason: AbortReason | None = None
        with self._lock:
            if not self._active or self._triggered:
                return False
            if is_synthetic_mouse_event(sample, synthetic_tag=self._synthetic_tag):
                self._ignored_synthetic_count += 1
                self._anchor_xy = (sample.x, sample.y)
                self._last_physical_ms = None
                return False
            # Top-left corner fling (0, 0) ALWAYS aborts immediately, even in co-work / free-mouse mode.
            if (
                self._corner_abort_enabled
                and 0.0 <= sample.x <= self._corner_abort_px
                and 0.0 <= sample.y <= self._corner_abort_px
            ):
                self._triggered = True
                self._active = False
                self._abort_reason = "corner_abort"
                self._anchor_xy = None
                self._last_physical_ms = None
                self._last_esc_ms = None
                fire_reason = "corner_abort"
            elif self._corner_only_mode:
                return False
            elif self._ignored_zone is not None:
                zx0, zy0, zx1, zy1 = self._ignored_zone
                if zx0 <= sample.x <= zx1 and zy0 <= sample.y <= zy1:
                    self._anchor_xy = None
                    self._last_physical_ms = None
                    return False
            if fire_reason is None:
                # Grace window after clicking Approve/Resume so releasing the mouse does not self-abort.
                if self._mouse_grace_until_ms > 0.0 and (time.monotonic() * 1000.0) < self._mouse_grace_until_ms:
                    self._anchor_xy = (sample.x, sample.y)
                    self._last_physical_ms = sample.timestamp_ms
                    return False
                if self._anchor_xy is None or (
                    self._last_physical_ms is not None
                    and (sample.timestamp_ms - self._last_physical_ms) > DEFAULT_ANCHOR_STALE_MS
                ):
                    self._anchor_xy = (sample.x, sample.y)
                    self._last_physical_ms = sample.timestamp_ms
                    return False
                self._last_physical_ms = sample.timestamp_ms
                distance = math.hypot(sample.x - self._anchor_xy[0], sample.y - self._anchor_xy[1])
                if distance > self._mouse_override_px:
                    self._triggered = True
                    self._active = False
                    self._abort_reason = "mouse_override"
                    self._anchor_xy = None
                    self._last_physical_ms = None
                    self._last_esc_ms = None
                    fire_reason = "mouse_override"

        if fire_reason is not None:
            self._on_abort(fire_reason)
            with self._lock:
                self._last_trigger_latency_ms = (time.perf_counter() - t0) * 1000.0
            return True
        return False

    def handle_key_event(self, sample: KeyEventSample) -> bool:
        """Process one passive key-down sample; return True iff ``double_esc`` abort fired.

        Listen-only: callers MUST never suppress/swallow Escape for other apps.
        """
        t0 = time.perf_counter()
        should_abort = False
        with self._lock:
            if not self._active or self._triggered:
                return False
            if sample.is_injected:
                self._ignored_synthetic_count += 1
                return False
            if sample.keycode not in self._esc_keycodes:
                return False
            if self._last_esc_ms is not None:
                delta_ms = sample.timestamp_ms - self._last_esc_ms
                if 0.0 <= delta_ms <= self._double_esc_window_ms:
                    self._triggered = True
                    self._active = False
                    self._abort_reason = "double_esc"
                    self._anchor_xy = None
                    self._last_esc_ms = None
                    should_abort = True
                else:
                    self._last_esc_ms = sample.timestamp_ms
            else:
                self._last_esc_ms = sample.timestamp_ms

        if should_abort:
            self._on_abort("double_esc")
            with self._lock:
                self._last_trigger_latency_ms = (time.perf_counter() - t0) * 1000.0
            return True
        return False


# ---------------------------------------------------------------------------
# macOS 26 TCC Permission Probes & 0.25 s Suppression Prevention Helpers
# ---------------------------------------------------------------------------


def _call_macos_bool_probe(framework_path: str, symbol: str) -> bool | None:
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL(framework_path)
        func = getattr(lib, symbol)
        func.argtypes = []
        func.restype = ctypes.c_bool
        return bool(func())
    except (OSError, AttributeError):
        return None


def check_macos_input_monitoring() -> bool | None:
    """Probe macOS Input Monitoring TCC via ``CGPreflightListenEventAccess()``.

    Returns ``None`` on non-macOS hosts. Never relies on ``CGEventTapCreate`` alone,
    which silently drops key events on macOS 26 when Input Monitoring is missing.
    """
    return _call_macos_bool_probe(_CORE_GRAPHICS_PATH, "CGPreflightListenEventAccess")


def check_macos_accessibility() -> bool | None:
    """Probe macOS Accessibility TCC via ``AXIsProcessTrusted()``."""
    return _call_macos_bool_probe(_APP_SERVICES_PATH, "AXIsProcessTrusted")


def check_macos_screen_recording() -> bool | None:
    """Probe macOS Screen Recording TCC via ``CGPreflightScreenCaptureAccess()``."""
    return _call_macos_bool_probe(_CORE_GRAPHICS_PATH, "CGPreflightScreenCaptureAccess")


def macos_synthetic_event_source_config(
    tag: int = OPENDIVE_SYNTHETIC_EVENT_TAG,
) -> dict[str, Any]:
    """Return the required macOS Quartz event-source config to avoid 0.25 s suppression.

    Setting ``CGEventSourceSetLocalEventsSuppressionInterval(source, 0.0)`` prevents
    macOS from suppressing physical human mouse/keyboard events for 250 ms after
    synthetic clicks, while ``eventSourceUserData = OPENDIVE_SYNTHETIC_EVENT_TAG``
    identifies OpenDive's own synthetic events so ``PhysicalOverrideGuard`` ignores them.
    """
    tag_ascii = (tag & 0xFFFFFFFF).to_bytes(4, "big").decode("ascii", errors="replace")
    return {
        "event_source_state_id": CG_EVENT_SOURCE_STATE_PRIVATE,
        "local_events_suppression_interval_s": 0.0,
        "event_source_user_data": int(tag),
        "event_source_user_data_ascii": tag_ascii,
        "tap_option": "kCGEventTapOptionListenOnly",
        "tap_option_value": CG_EVENT_TAP_OPTION_LISTEN_ONLY,
    }


def configure_macos_synthetic_event_source(
    source_ref: int | ctypes.c_void_p | None = None,
    *,
    tag: int = OPENDIVE_SYNTHETIC_EVENT_TAG,
) -> dict[str, Any]:
    """Apply ``suppression_interval=0.0`` and ``OPENDIVE_SYNTHETIC_EVENT_TAG`` to a CGEventSource.

    Safe to call on non-macOS hosts or with ``source_ref=None`` (returns config with
    ``applied=False``). When given a live ``CGEventSourceRef`` on macOS, invokes
    ``CGEventSourceSetLocalEventsSuppressionInterval(source, 0.0)`` and
    ``CGEventSourceSetUserData(source, tag)``.
    """
    cfg = macos_synthetic_event_source_config(tag=tag)
    ptr_val = source_ref.value if isinstance(source_ref, ctypes.c_void_p) else source_ref
    if sys.platform != "darwin" or not ptr_val:
        cfg["applied"] = False
        return cfg

    try:
        cg = ctypes.CDLL(_CORE_GRAPHICS_PATH)
        set_suppress = cg.CGEventSourceSetLocalEventsSuppressionInterval
        set_suppress.argtypes = [ctypes.c_void_p, ctypes.c_double]
        set_suppress.restype = None

        set_user_data = cg.CGEventSourceSetUserData
        set_user_data.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        set_user_data.restype = None

        c_src = ctypes.c_void_p(int(ptr_val))
        set_suppress(c_src, 0.0)
        set_user_data(c_src, int(tag))
        cfg["applied"] = True
    except (OSError, AttributeError):
        cfg["applied"] = False
    return cfg
