"""macOS non-clobbering Tier 3A (AX direct) -> Tier 3B (CGEvent Unicode) text injection.

Never touches ``pbcopy``/``pbpaste`` or ``NSPasteboard`` automatically:
- Tier 3A checks ``AXUIElementIsAttributeSettable`` and writes ``AXSelectedText`` (caret
  insert/replace) or ``AXValue`` (replace mode), enabling ``AXManualAccessibility = true``
  once per Electron PID, verifying via readback, and redacting ``AXSecureTextField``.
- Tier 3B falls back to ``CGEventKeyboardSetUnicodeString`` chunked at ``<= 16`` UTF-16
  code units (<20-unit truncation limit, never splitting surrogates) with a private
  ``CGEventSource`` (0.0s suppression, ``0x4F444956`` userData), modifier release, and 2.5 ms yield.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from opendive_os.base import AdapterResult

OPENDIVE_EVENT_TAG: int = 0x4F444956  # ASCII "ODIV"
CG_EVENT_SOURCE_STATE_PRIVATE: int = -1
CG_EVENT_SOURCE_STATE_COMBINED_SESSION: int = 0
CG_EVENT_SOURCE_USER_DATA_FIELD: int = 42
CG_HID_EVENT_TAP: int = 0
MAX_MACOS_UTF16_UNITS: int = 16
DEFAULT_CHUNK_DELAY_S: float = 0.0025
AX_MESSAGING_TIMEOUT_S: float = 0.25

_CORE_GRAPHICS_PATH = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
_CORE_FOUNDATION_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
_APP_SERVICES_PATH = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
_CF_STRING_ENCODING_UTF8: int = 0x08000100

_MODIFIER_FLAG_TO_KEYCODES: tuple[tuple[int, tuple[int, ...]], ...] = (
    (0x00020000, (56, 60)),  # Shift: kVK_Shift, kVK_RightShift
    (0x00040000, (59, 62)),  # Control: kVK_Control, kVK_RightControl
    (0x00080000, (58, 61)),  # Option/Alt: kVK_Option, kVK_RightOption
    (0x00100000, (55, 54)),  # Command: kVK_Command, kVK_RightCommand
)

_ELECTRON_APP_NAMES: frozenset[str] = frozenset({
    "code", "code helper", "cursor", "discord", "electron", "figma", "linear",
    "microsoft teams", "notion", "obsidian", "slack", "spotify", "visual studio code", "whatsapp",
})
_BROWSER_APP_NAMES: frozenset[str] = frozenset({
    "arc", "brave", "brave browser", "chrome", "chromium", "firefox",
    "google chrome", "microsoft edge", "opera", "safari", "vivaldi", "zen", "zen browser",
})
_ELECTRON_AX_ENABLED_PIDS: set[int] = set()


@dataclass(frozen=True, slots=True)
class FocusedAXContext:
    """Metadata for the currently focused macOS AX element."""

    element: Any
    pid: int = 0
    role: str = ""
    subrole: str = ""
    is_secure: bool = False
    electron_enabled: bool = False
    browser_input: bool = False


class MacOSAXBackend(Protocol):
    def is_trusted(self) -> bool: ...
    def get_focused_context(self) -> FocusedAXContext | None: ...
    def is_attribute_settable(self, element: Any, attr_name: str) -> bool: ...
    def get_string_attribute(self, element: Any, attr_name: str) -> str | None: ...
    def set_string_attribute(self, element: Any, attr_name: str, value: str) -> bool: ...
    def release_element(self, element: Any) -> None: ...


class MacOSCGEventBackend(Protocol):
    def send_unicode_chunks(
        self,
        chunks: Sequence[tuple[str, tuple[int, ...]]],
        *,
        chunk_delay_s: float = DEFAULT_CHUNK_DELAY_S,
    ) -> bool: ...


def bind_c_func(lib: Any, name: str, argtypes: list[Any], restype: Any = None) -> Any:
    """Resolve ``lib.<name>`` and configure ctypes signatures when ``lib`` is a real ``CDLL``."""
    fn = getattr(lib, name)
    if isinstance(lib, ctypes.CDLL):
        fn.argtypes = argtypes
        fn.restype = restype
    return fn


def is_browser_process(app_name: str = "", exe_path: str = "") -> bool:
    """Return True if a process belongs to a web browser whose search/URL fields need real keyboard events."""
    norm = app_name.strip().lower()
    if norm in _BROWSER_APP_NAMES or any(norm.startswith(f"{name} ") for name in _BROWSER_APP_NAMES):
        return True
    if exe_path:
        low_exe = exe_path.lower()
        return any(f"/{name}.app/" in low_exe for name in _BROWSER_APP_NAMES)
    return False


def is_electron_process(app_name: str = "", exe_path: str = "") -> bool:
    """Return True if a process name or bundle path corresponds to an Electron application."""
    norm = app_name.strip().lower()
    if norm in _ELECTRON_APP_NAMES or any(norm.startswith(f"{name} ") for name in _ELECTRON_APP_NAMES):
        return True
    if exe_path:
        for parent in Path(exe_path).parents:
            if parent.name.endswith(".app"):
                return (parent / "Contents" / "Frameworks" / "Electron Framework.framework").exists()
    return False


def chunk_macos_utf16(
    text: str,
    max_units: int = MAX_MACOS_UTF16_UNITS,
) -> list[tuple[str, tuple[int, ...]]]:
    """Chunk ``text`` into ``<= max_units`` UTF-16 code units (<20) without splitting surrogates."""
    if max_units < 2 or max_units >= 20:
        raise ValueError("max_units must be between 2 and 19 (macOS silently truncates at 20)")
    if not text:
        return []

    chunks: list[tuple[str, tuple[int, ...]]] = []
    chars: list[str] = []
    units: list[int] = []
    for ch in text:
        raw = ch.encode("utf-16-le")
        ch_units = tuple(int.from_bytes(raw[i : i + 2], "little") for i in range(0, len(raw), 2))
        if len(units) + len(ch_units) > max_units and chars:
            chunks.append(("".join(chars), tuple(units)))
            chars, units = [ch], list(ch_units)
        else:
            chars.append(ch)
            units.extend(ch_units)
    if chars:
        chunks.append(("".join(chars), tuple(units)))
    return chunks


def held_macos_modifier_keycodes(flags: int) -> list[int]:
    """Return macOS virtual keycodes for all modifier keys currently held in ``flags``."""
    held: list[int] = []
    for mask, keycodes in _MODIFIER_FLAG_TO_KEYCODES:
        if flags & mask:
            held.extend(keycodes)
    return held


def verify_ax_readback(
    *, text: str, before_val: str | None, after_val: str | None, replace: bool, is_secure: bool,
) -> tuple[bool, str, bool]:
    """Evaluate AX readback after writing ``text`` -> ``(accepted, status, should_fallback)``."""
    if is_secure:
        if after_val is None:
            return True, "redacted", False
        if replace:
            if len(after_val) == len(text):
                return True, "redacted_length_verified", False
            return (False, "redacted_unchanged", True) if before_val is not None and len(after_val) == len(before_val) else (True, "redacted", False)
        if before_val is not None and len(after_val) == len(before_val):
            return False, "redacted_unchanged", True
        return (True, "redacted_length_verified", False) if len(after_val) >= len(text) else (True, "redacted", False)
    if after_val is None:
        # Electron/Chromium contenteditable fields (Discord Slate.js, Slack, web chat) often return
        # kAXErrorSuccess on AXSelectedText while inserting zero characters and returning no AXValue.
        return False, "readback_missing", True
    if replace:
        if after_val == text:
            return True, "verified", False
        return (False, "unchanged", True) if before_val is not None and after_val == before_val else (True, "partial_change", False)
    if before_val is not None and after_val == before_val:
        return False, "unchanged", True
    return (True, "verified", False) if text in after_val else (True, "partial_change", False)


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


class _LiveMacOSAXBackend:
    """Direct ctypes macOS ApplicationServices AX backend (zero PyObjC dependency)."""

    _cf: Any
    _ax: Any

    def __init__(self) -> None:
        if sys.platform != "darwin":
            raise RuntimeError("macOS AX backend is only available on darwin")
        self._cf = ctypes.CDLL(_CORE_FOUNDATION_PATH)
        self._ax = ctypes.CDLL(_APP_SERVICES_PATH)
        cf, ax = self._cf, self._ax
        bind_c_func(cf, "CFStringCreateWithBytes", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32, ctypes.c_bool], ctypes.c_void_p)
        bind_c_func(cf, "CFStringGetLength", [ctypes.c_void_p], ctypes.c_long)
        bind_c_func(cf, "CFStringGetMaximumSizeForEncoding", [ctypes.c_long, ctypes.c_uint32], ctypes.c_long)
        bind_c_func(cf, "CFStringGetCString", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32], ctypes.c_bool)
        bind_c_func(cf, "CFGetTypeID", [ctypes.c_void_p], ctypes.c_ulong)
        bind_c_func(cf, "CFStringGetTypeID", [], ctypes.c_ulong)
        bind_c_func(cf, "CFRelease", [ctypes.c_void_p])
        bind_c_func(ax, "AXIsProcessTrusted", [], ctypes.c_bool)
        bind_c_func(ax, "AXUIElementCreateSystemWide", [], ctypes.c_void_p)
        bind_c_func(ax, "AXUIElementGetPid", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)], ctypes.c_int32)
        bind_c_func(ax, "AXUIElementCopyAttributeValue", [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int32)
        bind_c_func(ax, "AXUIElementIsAttributeSettable", [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_bool)], ctypes.c_int32)
        bind_c_func(ax, "AXUIElementSetAttributeValue", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int32)
        bind_c_func(ax, "AXUIElementSetMessagingTimeout", [ctypes.c_void_p, ctypes.c_float], ctypes.c_int32)

    def _set_timeout(self, element: Any, timeout_s: float = AX_MESSAGING_TIMEOUT_S) -> None:
        if element:
            with contextlib.suppress(Exception):
                self._ax.AXUIElementSetMessagingTimeout(element, ctypes.c_float(timeout_s))

    def _cfstr(self, value: str) -> Any:
        raw = value.encode("utf-8")
        return self._cf.CFStringCreateWithBytes(None, raw, len(raw), _CF_STRING_ENCODING_UTF8, False)

    def _from_cfstr(self, ref: Any) -> str | None:
        if not ref or int(self._cf.CFGetTypeID(ref)) != int(self._cf.CFStringGetTypeID()):
            return None
        length = int(self._cf.CFStringGetLength(ref))
        max_bytes = max(1, int(self._cf.CFStringGetMaximumSizeForEncoding(length, _CF_STRING_ENCODING_UTF8)) + 1)
        buf = ctypes.create_string_buffer(max_bytes)
        if not self._cf.CFStringGetCString(ref, buf, max_bytes, _CF_STRING_ENCODING_UTF8):
            return None
        return buf.value.decode("utf-8", errors="replace")

    def is_trusted(self) -> bool:
        return bool(self._ax.AXIsProcessTrusted())

    def _maybe_enable_electron_ax(self, app_el: Any, pid: int) -> bool:
        if not pid or pid in _ELECTRON_AX_ENABLED_PIDS:
            return pid in _ELECTRON_AX_ENABLED_PIDS
        app_name, exe_path = "", ""
        with contextlib.suppress(Exception):
            import psutil

            proc = psutil.Process(pid)
            app_name, exe_path = proc.name(), proc.exe()
        if not is_electron_process(app_name, exe_path):
            return False
        attr_ref = self._cfstr("AXManualAccessibility")
        try:
            k_true = ctypes.c_void_p.in_dll(self._cf, "kCFBooleanTrue")
            if int(self._ax.AXUIElementSetAttributeValue(app_el, attr_ref, k_true)) == 0:
                if len(_ELECTRON_AX_ENABLED_PIDS) >= 256:
                    _ELECTRON_AX_ENABLED_PIDS.clear()
                _ELECTRON_AX_ENABLED_PIDS.add(pid)
                return True
        finally:
            if attr_ref:
                self._cf.CFRelease(attr_ref)
        return False

    def get_focused_context(self) -> FocusedAXContext | None:
        sys_wide = self._ax.AXUIElementCreateSystemWide()
        if not sys_wide:
            return None
        self._set_timeout(sys_wide)
        app_el, focused = ctypes.c_void_p(0), ctypes.c_void_p(0)
        attr_app, attr_el = self._cfstr("AXFocusedApplication"), self._cfstr("AXFocusedUIElement")
        try:
            pid, electron_enabled, browser_input = 0, False, False
            if self._ax.AXUIElementCopyAttributeValue(sys_wide, attr_app, ctypes.byref(app_el)) == 0 and app_el.value:
                self._set_timeout(app_el.value)
                c_pid = ctypes.c_int32(0)
                if self._ax.AXUIElementGetPid(app_el, ctypes.byref(c_pid)) == 0:
                    pid = int(c_pid.value)
                    electron_enabled = self._maybe_enable_electron_ax(app_el, pid)
                    with contextlib.suppress(Exception):
                        import psutil

                        proc = psutil.Process(pid)
                        browser_input = is_browser_process(proc.name(), proc.exe())
                if self._ax.AXUIElementCopyAttributeValue(app_el, attr_el, ctypes.byref(focused)) != 0:
                    focused = ctypes.c_void_p(0)
            if not focused.value and (
                self._ax.AXUIElementCopyAttributeValue(sys_wide, attr_el, ctypes.byref(focused)) != 0 or not focused.value
            ):
                return None
            self._set_timeout(focused.value)
            role = self.get_string_attribute(focused, "AXRole") or ""
            subrole = self.get_string_attribute(focused, "AXSubrole") or ""
            return FocusedAXContext(
                element=ctypes.c_void_p(focused.value),
                pid=pid,
                role=role,
                subrole=subrole,
                is_secure=(role == "AXSecureTextField" or subrole == "AXSecureTextField"),
                electron_enabled=electron_enabled,
                browser_input=browser_input,
            )
        finally:
            for ref in (attr_app, attr_el, app_el.value, sys_wide):
                if ref:
                    self._cf.CFRelease(ref)

    def is_attribute_settable(self, element: Any, attr_name: str) -> bool:
        attr_ref, settable = self._cfstr(attr_name), ctypes.c_bool(False)
        try:
            return int(self._ax.AXUIElementIsAttributeSettable(element, attr_ref, ctypes.byref(settable))) == 0 and bool(settable.value)
        finally:
            if attr_ref:
                self._cf.CFRelease(attr_ref)

    def get_string_attribute(self, element: Any, attr_name: str) -> str | None:
        attr_ref, val_ref = self._cfstr(attr_name), ctypes.c_void_p(0)
        try:
            if int(self._ax.AXUIElementCopyAttributeValue(element, attr_ref, ctypes.byref(val_ref))) != 0 or not val_ref.value:
                return None
            return self._from_cfstr(val_ref)
        finally:
            if val_ref.value:
                self._cf.CFRelease(val_ref)
            if attr_ref:
                self._cf.CFRelease(attr_ref)

    def set_string_attribute(self, element: Any, attr_name: str, value: str) -> bool:
        attr_ref, val_ref = self._cfstr(attr_name), self._cfstr(value)
        try:
            return int(self._ax.AXUIElementSetAttributeValue(element, attr_ref, val_ref)) == 0
        finally:
            if val_ref:
                self._cf.CFRelease(val_ref)
            if attr_ref:
                self._cf.CFRelease(attr_ref)

    def release_element(self, element: Any) -> None:
        if element:
            self._cf.CFRelease(element)


class _LiveMacOSCGEventBackend:
    """Direct ctypes macOS CoreGraphics ``CGEventKeyboardSetUnicodeString`` sender."""

    def send_unicode_chunks(
        self,
        chunks: Sequence[tuple[str, tuple[int, ...]]],
        *,
        chunk_delay_s: float = DEFAULT_CHUNK_DELAY_S,
    ) -> bool:
        if sys.platform != "darwin":
            raise RuntimeError("macOS CGEvent backend is only available on darwin")
        if not chunks:
            return True
        cg, cf = ctypes.CDLL(_CORE_GRAPHICS_PATH), ctypes.CDLL(_CORE_FOUNDATION_PATH)
        create_kb = bind_c_func(cg, "CGEventCreateKeyboardEvent", [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool], ctypes.c_void_p)
        set_unicode = bind_c_func(cg, "CGEventKeyboardSetUnicodeString", [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_uint16)])
        set_flags = bind_c_func(cg, "CGEventSetFlags", [ctypes.c_void_p, ctypes.c_uint64])
        post = bind_c_func(cg, "CGEventPost", [ctypes.c_uint32, ctypes.c_void_p])
        release = bind_c_func(cf, "CFRelease", [ctypes.c_void_p])

        src = make_macos_event_source(cg=cg, tag=OPENDIVE_EVENT_TAG)
        if not src:
            return False
        try:
            release_macos_modifiers(src, cg=cg, cf=cf, tag=OPENDIVE_EVENT_TAG)
            for idx, (_chunk_str, utf16_units) in enumerate(chunks):
                buf = (ctypes.c_uint16 * len(utf16_units))(*utf16_units)
                ev_d, ev_u = create_kb(src, 0, True), create_kb(src, 0, False)
                try:
                    if not ev_d or not ev_u:
                        return False
                    for ev in (ev_d, ev_u):
                        set_flags(ev, 0)
                        stamp_macos_event(ev, cg=cg, tag=OPENDIVE_EVENT_TAG)
                        set_unicode(ev, len(utf16_units), buf)
                        post(CG_HID_EVENT_TAP, ev)
                finally:
                    if ev_d:
                        release(ev_d)
                    if ev_u:
                        release(ev_u)
                if chunk_delay_s > 0.0 and idx + 1 < len(chunks):
                    time.sleep(chunk_delay_s)
            return True
        finally:
            release(src)


def _is_opendive_pid(pid: int) -> bool:
    if not pid:
        return False
    if pid == os.getpid():
        return True
    with contextlib.suppress(Exception):
        import psutil

        name = psutil.Process(pid).name().lower()
        return "opendive" in name
    return False


def inject_text_macos(
    text: str,
    *,
    replace: bool = False,
    ax_backend: MacOSAXBackend | None = None,
    cgevent_backend: MacOSCGEventBackend | None = None,
    chunk_delay_s: float = DEFAULT_CHUNK_DELAY_S,
    skip_ax: bool = False,
) -> AdapterResult:
    """Inject text on macOS via Tier 3A (AX direct) -> Tier 3B (CGEvent Unicode), never clobbering clipboard."""
    if not text:
        return AdapterResult(ok=True, message="No text to inject", data={"length": 0})
    try:
        ax = ax_backend if ax_backend is not None else _LiveMacOSAXBackend()
        cg_sender = cgevent_backend if cgevent_backend is not None else _LiveMacOSCGEventBackend()
    except Exception as exc:
        return AdapterResult(ok=False, code="backend_unavailable", message=f"macOS text input unavailable: {exc}")
    if not ax.is_trusted():
        return AdapterResult(ok=False, code="permission_denied", message="Accessibility permission required for macOS text injection", data={"reason_code": "no_permission"})

    focused = None if skip_ax else ax.get_focused_context()
    if focused is not None and ax_backend is None and _is_opendive_pid(focused.pid):
        ax.release_element(focused.element)
        focused = None
        with contextlib.suppress(Exception):
            from opendive_os.native_actions import restore_non_hud_focus

            if restore_non_hud_focus():
                focused = ax.get_focused_context()
    is_secure = focused.is_secure if focused is not None else False
    before_val: str | None = None
    try:
        if focused is not None and not ((focused.electron_enabled or focused.browser_input) and not replace):
            attr = "AXValue" if replace else "AXSelectedText"
            before_val = ax.get_string_attribute(focused.element, "AXValue")
            if ax.is_attribute_settable(focused.element, attr) and ax.set_string_attribute(focused.element, attr, text):
                after_val = ax.get_string_attribute(focused.element, "AXValue")
                accepted, readback, should_fallback = verify_ax_readback(text=text, before_val=before_val, after_val=after_val, replace=replace, is_secure=is_secure)
                if accepted and not should_fallback:
                    return AdapterResult(ok=True, message="Text injected", data={"length": len(text), "tier": "3a_ax", "attribute": attr, "readback": readback, "value_redacted": is_secure})

        chunks = chunk_macos_utf16(text, max_units=MAX_MACOS_UTF16_UNITS)
        if not cg_sender.send_unicode_chunks(chunks, chunk_delay_s=chunk_delay_s):
            return AdapterResult(ok=False, code="inject_failed", message="macOS CGEvent Unicode injection failed")

        readback_status = "redacted" if is_secure else "readback_missing"
        if focused is not None:
            after_val = ax.get_string_attribute(focused.element, "AXValue")
            _, readback_status, _ = verify_ax_readback(text=text, before_val=before_val, after_val=after_val, replace=replace, is_secure=is_secure)
        return AdapterResult(ok=True, message="Text injected", data={"length": len(text), "tier": "3b_cgevent", "chunks": len(chunks), "readback": readback_status, "value_redacted": is_secure})
    finally:
        if focused is not None:
            ax.release_element(focused.element)
