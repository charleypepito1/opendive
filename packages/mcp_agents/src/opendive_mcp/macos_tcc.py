"""macOS TCC permission probes and Quartz 0.0 s suppression helpers."""

from __future__ import annotations

import ctypes
import sys
from typing import Any

OPENDIVE_SYNTHETIC_EVENT_TAG: int = 0x4F444956
CG_EVENT_SOURCE_STATE_PRIVATE: int = -1
CG_EVENT_TAP_OPTION_LISTEN_ONLY: int = 1

_CORE_GRAPHICS_PATH = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
_APP_SERVICES_PATH = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"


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
    """Probe macOS Input Monitoring TCC via ``CGPreflightListenEventAccess()``."""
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
    """Return the required macOS Quartz event-source config to avoid 0.25 s suppression."""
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
    """Apply ``suppression_interval=0.0`` and ``OPENDIVE_SYNTHETIC_EVENT_TAG`` to a CGEventSource."""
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
