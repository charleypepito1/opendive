"""macOS CoreAudio ctypes helpers for transport detection and sample-rate change watching."""

from __future__ import annotations

import contextlib
import ctypes
import struct
import sys
import threading
from typing import Any


def _fourcc(tag: bytes) -> int:
    return int(struct.unpack(">I", tag)[0])


_CA_SYSTEM_OBJECT, _CA_SCOPE_GLOBAL = 1, _fourcc(b"glob")
_CA_DEFAULT_INPUT, _CA_NOMINAL_RATE = _fourcc(b"dIn "), _fourcc(b"nsrt")
_CA_TRANSPORT, _CA_DEVICES, _CA_DEVICE_NAME = _fourcc(b"tran"), _fourcc(b"dev#"), _fourcc(b"lnam")


class _AudioObjectPropertyAddress(ctypes.Structure):
    _fields_ = [("mSelector", ctypes.c_uint32), ("mScope", ctypes.c_uint32), ("mElement", ctypes.c_uint32)]


_LISTENER_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(_AudioObjectPropertyAddress), ctypes.c_void_p
)


def _ca_addr(selector: int) -> _AudioObjectPropertyAddress:
    return _AudioObjectPropertyAddress(selector, _CA_SCOPE_GLOBAL, 0)


def _ca_get(ca: Any, obj_id: int, selector: int, out_obj: Any) -> bool:
    addr, size = _ca_addr(selector), ctypes.c_uint32(ctypes.sizeof(out_obj))
    return ca.AudioObjectGetPropertyData(obj_id, ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(out_obj)) == 0


def _load_coreaudio() -> Any | None:
    if sys.platform != "darwin":
        return None
    with contextlib.suppress(OSError):
        ca = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        ap, u32, u32p, vp = (
            ctypes.POINTER(_AudioObjectPropertyAddress),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        )
        for fn, args in (
            ("AudioObjectGetPropertyDataSize", [u32, ap, u32, vp, u32p]),
            ("AudioObjectGetPropertyData", [u32, ap, u32, vp, u32p, vp]),
            ("AudioObjectAddPropertyListener", [u32, ap, _LISTENER_CB_TYPE, vp]),
            ("AudioObjectRemovePropertyListener", [u32, ap, _LISTENER_CB_TYPE, vp]),
        ):
            sym = getattr(ca, fn)
            sym.argtypes, sym.restype = args, ctypes.c_int32
        return ca
    return None


def _coreaudio_transport_by_name() -> dict[str, str]:
    """Best-effort macOS CoreAudio lookup mapping device names to 4-char transport tags."""
    if (ca := _load_coreaudio()) is None:
        return {}
    try:
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        cf.CFStringGetCString.restype, cf.CFRelease.argtypes = ctypes.c_bool, [ctypes.c_void_p]
        addr, byte_size = _ca_addr(_CA_DEVICES), ctypes.c_uint32(0)
        if ca.AudioObjectGetPropertyDataSize(_CA_SYSTEM_OBJECT, ctypes.byref(addr), 0, None, ctypes.byref(byte_size)) != 0:
            return {}
        count = byte_size.value // ctypes.sizeof(ctypes.c_uint32)
        dev_ids = (ctypes.c_uint32 * count)()
        if count == 0 or not _ca_get(ca, _CA_SYSTEM_OBJECT, _CA_DEVICES, dev_ids):
            return {}
        result: dict[str, str] = {}
        for dev_id in dev_ids:
            cf_name, tr_val = ctypes.c_void_p(0), ctypes.c_uint32(0)
            if not _ca_get(ca, dev_id, _CA_DEVICE_NAME, cf_name) or not cf_name.value:
                continue
            buf = ctypes.create_string_buffer(256)
            ok = cf.CFStringGetCString(cf_name, buf, len(buf), 0x08000100)
            cf.CFRelease(cf_name)
            if ok and _ca_get(ca, dev_id, _CA_TRANSPORT, tr_val):
                tag = struct.pack(">I", tr_val.value).decode("ascii", errors="ignore").strip().lower()
                if tag:
                    result[buf.value.decode("utf-8", errors="ignore")] = tag
        return result
    except Exception:
        return {}


class CoreAudioRateWatcher:
    """macOS CoreAudio listener for nominal sample-rate & default-input changes.

    Thread-safety invariant: C callback ONLY calls `changed_event.set()`.
    NEVER closes/reopens PortAudio on the CoreAudio thread. No-op on non-darwin.
    """

    def __init__(self, *, event: threading.Event | None = None, device_id: int | None = None) -> None:
        self.changed_event: threading.Event = event if event is not None else threading.Event()
        self._explicit_device_id, self._coreaudio, self._callback_ref = device_id, None, None
        self._registrations: list[tuple[int, _AudioObjectPropertyAddress]] = []
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> bool:
        """Register CoreAudio property listeners on macOS; no-op elsewhere."""
        if self._running or (ca := _load_coreaudio()) is None:
            return False
        ev = self.changed_event
        cb = _LISTENER_CB_TYPE(lambda _o, _n, _a, _c: (ev.set(), 0)[1])
        regs: list[tuple[int, _AudioObjectPropertyAddress]] = []
        default_in = _ca_addr(_CA_DEFAULT_INPUT)
        if ca.AudioObjectAddPropertyListener(_CA_SYSTEM_OBJECT, ctypes.byref(default_in), cb, None) == 0:
            regs.append((_CA_SYSTEM_OBJECT, default_in))
        target_dev_id = self._explicit_device_id
        if target_dev_id is None:
            dev_id = ctypes.c_uint32(0)
            if _ca_get(ca, _CA_SYSTEM_OBJECT, _CA_DEFAULT_INPUT, dev_id) and dev_id.value != 0:
                target_dev_id = int(dev_id.value)
        if target_dev_id is not None:
            rate_addr = _ca_addr(_CA_NOMINAL_RATE)
            if ca.AudioObjectAddPropertyListener(target_dev_id, ctypes.byref(rate_addr), cb, None) == 0:
                regs.append((target_dev_id, rate_addr))
        if not regs:
            return False
        self._coreaudio, self._callback_ref, self._registrations, self._running = ca, cb, regs, True
        return True

    def stop(self) -> None:
        """Unregister CoreAudio listeners cleanly."""
        if not self._running:
            return
        if self._coreaudio is not None and self._callback_ref is not None:
            for obj_id, addr in self._registrations:
                with contextlib.suppress(Exception):
                    self._coreaudio.AudioObjectRemovePropertyListener(obj_id, ctypes.byref(addr), self._callback_ref, None)
        self._registrations, self._callback_ref, self._coreaudio, self._running = [], None, None, False


__all__ = ["CoreAudioRateWatcher", "_coreaudio_transport_by_name"]
