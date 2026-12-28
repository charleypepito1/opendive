"""Shared macOS Quartz CGEvent source, tagging, and modifier-release helpers."""

from __future__ import annotations

import ctypes
from typing import Any

OPENDIVE_EVENT_TAG: int = 0x4F444956  # ASCII "ODIV"
CG_EVENT_SOURCE_STATE_PRIVATE: int = -1
CG_EVENT_SOURCE_STATE_COMBINED_SESSION: int = 0
CG_EVENT_SOURCE_USER_DATA_FIELD: int = 42
CG_HID_EVENT_TAP: int = 0

_CORE_GRAPHICS_PATH = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
_CORE_FOUNDATION_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"

_MODIFIER_FLAG_TO_KEYCODES: tuple[tuple[int, tuple[int, ...]], ...] = (
    (0x00020000, (56, 60)),  # Shift
    (0x00040000, (59, 62)),  # Control
    (0x00080000, (58, 61)),  # Option/Alt
    (0x00100000, (55, 54)),  # Command
)


def bind_c_func(lib: Any, name: str, argtypes: list[Any], restype: Any = None) -> Any:
    """Resolve ``lib.<name>`` and configure ctypes signatures when ``lib`` is a real ``CDLL``."""
    fn = getattr(lib, name)
    if isinstance(lib, ctypes.CDLL):
        fn.argtypes = argtypes
        fn.restype = restype
    return fn


def held_macos_modifier_keycodes(flags: int) -> list[int]:
    """Return macOS virtual keycodes for all modifier keys currently held in ``flags``."""
    held: list[int] = []
    for mask, keycodes in _MODIFIER_FLAG_TO_KEYCODES:
        if flags & mask:
            held.extend(keycodes)
    return held


def make_macos_event_source(*, cg: Any | None = None, tag: int = OPENDIVE_EVENT_TAG) -> Any:
    """Create a private macOS ``CGEventSource`` with 0.0s suppression and ``0x4F444956`` userData."""
    lib = cg if cg is not None else ctypes.CDLL(_CORE_GRAPHICS_PATH)
    create_src = bind_c_func(lib, "CGEventSourceCreate", [ctypes.c_int32], ctypes.c_void_p)
    set_suppress = bind_c_func(lib, "CGEventSourceSetLocalEventsSuppressionInterval", [ctypes.c_void_p, ctypes.c_double])
    set_user_data = bind_c_func(lib, "CGEventSourceSetUserData", [ctypes.c_void_p, ctypes.c_int64])
    src = create_src(CG_EVENT_SOURCE_STATE_PRIVATE)
    if src:
        set_suppress(src, 0.0)
        set_user_data(src, int(tag))
    return src


def stamp_macos_event(ev: Any, *, cg: Any | None = None, tag: int = OPENDIVE_EVENT_TAG) -> None:
    """Explicitly stamp ``kCGEventSourceUserData = 0x4F444956`` on a Quartz ``CGEvent``."""
    if not ev:
        return
    lib = cg if cg is not None else ctypes.CDLL(_CORE_GRAPHICS_PATH)
    set_field = bind_c_func(lib, "CGEventSetIntegerValueField", [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64])
    set_field(ev, CG_EVENT_SOURCE_USER_DATA_FIELD, int(tag))


def release_macos_modifiers(
    src: Any, *, cg: Any | None = None, cf: Any | None = None, flags_override: int | None = None, tag: int = OPENDIVE_EVENT_TAG,
) -> list[int]:
    """Release any currently held macOS modifier keys using a tagged private ``CGEventSource``."""
    lib_cg = cg if cg is not None else ctypes.CDLL(_CORE_GRAPHICS_PATH)
    lib_cf = cf if cf is not None else ctypes.CDLL(_CORE_FOUNDATION_PATH)
    flags = (
        int(bind_c_func(lib_cg, "CGEventSourceFlagsState", [ctypes.c_int32], ctypes.c_uint64)(CG_EVENT_SOURCE_STATE_COMBINED_SESSION))
        if flags_override is None
        else int(flags_override)
    )
    keycodes = held_macos_modifier_keycodes(flags)
    if not keycodes:
        return []
    create_kb = bind_c_func(lib_cg, "CGEventCreateKeyboardEvent", [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool], ctypes.c_void_p)
    set_flags = bind_c_func(lib_cg, "CGEventSetFlags", [ctypes.c_void_p, ctypes.c_uint64])
    post = bind_c_func(lib_cg, "CGEventPost", [ctypes.c_uint32, ctypes.c_void_p])
    release = bind_c_func(lib_cf, "CFRelease", [ctypes.c_void_p])
    for vk in keycodes:
        if ev := create_kb(src, vk, False):
            set_flags(ev, 0)
            stamp_macos_event(ev, cg=lib_cg, tag=tag)
            post(CG_HID_EVENT_TAP, ev)
            release(ev)
    return keycodes
