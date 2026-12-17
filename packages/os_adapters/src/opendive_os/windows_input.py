"""Windows 11 non-clobbering Win32 SendInput Unicode injection and UIPI token guard.

Pure-Python ``ctypes`` implementation (zero third-party dependencies):
- Encodes BMP characters (including Québec French accents/ligatures) as UTF-16 ``KEYEVENTF_UNICODE`` pairs.
- Decomposes supplementary Unicode code points (U+10000..U+10FFFF) into surrogate pairs in the
  verified 4-event order ``[high_down, low_down, high_up, low_up]`` within one ``SendInput`` batch.
- Chunks at ``<= 64`` UTF-16 code units per ``SendInput`` call without ever splitting a surrogate pair.
- Stamps ``dwExtraInfo = 0x4F444956`` (``OPENDIVE_EVENT_TAG``) on every ``KEYBDINPUT``.
- Releases held modifiers via ``GetAsyncKeyState`` before injecting text.
- Pre-checks process token integrity levels (UIPI) before calling ``SendInput``, failing cleanly
  with ``UipiPermissionError`` (``no_permission``) when targeting a higher-integrity window.
"""

from __future__ import annotations

import ctypes
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

OPENDIVE_EVENT_TAG: int = 0x4F444956  # ASCII "ODIV"
INPUT_KEYBOARD: int = 1
KEYEVENTF_KEYUP: int = 0x0002
KEYEVENTF_UNICODE: int = 0x0004
MAX_UTF16_CHUNK_UNITS: int = 64

ERROR_ACCESS_DENIED: int = 5
PROCESS_QUERY_LIMITED_INFORMATION: int = 0x1000
TOKEN_QUERY: int = 0x0008
TOKEN_INTEGRITY_LEVEL: int = 25

SECURITY_MANDATORY_UNTRUSTED_RID: int = 0x0000
SECURITY_MANDATORY_LOW_RID: int = 0x1000
SECURITY_MANDATORY_MEDIUM_RID: int = 0x2000
SECURITY_MANDATORY_MEDIUM_PLUS_RID: int = 0x2100
SECURITY_MANDATORY_HIGH_RID: int = 0x3000
SECURITY_MANDATORY_SYSTEM_RID: int = 0x4000

_MODIFIER_VK_GROUPS: tuple[tuple[int, int, int], ...] = (
    (0x10, 0xA0, 0xA1),  # Shift: VK_SHIFT, VK_LSHIFT, VK_RSHIFT
    (0x11, 0xA2, 0xA3),  # Ctrl:  VK_CONTROL, VK_LCONTROL, VK_RCONTROL
    (0x12, 0xA4, 0xA5),  # Alt:   VK_MENU, VK_LMENU, VK_RMENU
)
_WIN_MODIFIER_VKS: tuple[int, ...] = (0x5B, 0x5C)  # VK_LWIN, VK_RWIN

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_int32),
        ("dy", ctypes.c_int32),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("union",)
    _fields_ = [("type", ctypes.c_uint32), ("union", _INPUT_UNION)]


class _SID_AND_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", ctypes.c_uint32)]


class _TOKEN_MANDATORY_LABEL(ctypes.Structure):
    _fields_ = [("Label", _SID_AND_ATTRIBUTES)]


class UipiPermissionError(PermissionError):
    """Raised when UIPI blocks input injection into a higher-integrity target window."""

    def __init__(
        self,
        message: str,
        *,
        caller_il: int | None = None,
        target_il: int | None = None,
        target_pid: int | None = None,
    ) -> None:
        super().__init__(message)
        self.winerror = ERROR_ACCESS_DENIED
        self.code = "no_permission"
        self.caller_il = caller_il
        self.target_il = target_il
        self.target_pid = target_pid


@dataclass(frozen=True, slots=True)
class UipiCheckResult:
    """Result of comparing caller vs target Windows process token integrity levels."""

    allowed: bool
    caller_il: int | None
    target_il: int | None
    target_pid: int | None = None
    reason: str = "ok"


@dataclass(frozen=True, slots=True)
class KeybdInputSpec:
    """Cross-platform representation of one Win32 ``KEYBDINPUT`` event."""

    w_vk: int
    w_scan: int
    dw_flags: int
    dw_extra_info: int = OPENDIVE_EVENT_TAG


def compare_integrity_levels(
    caller_il: int | None,
    target_il: int | None,
    *,
    target_pid: int | None = None,
) -> UipiCheckResult:
    """Return ``allowed=False`` (``no_permission``) when target IL exceeds caller IL."""
    if caller_il is not None and target_il is not None and target_il > caller_il:
        return UipiCheckResult(
            allowed=False,
            caller_il=caller_il,
            target_il=target_il,
            target_pid=target_pid,
            reason="no_permission",
        )
    return UipiCheckResult(
        allowed=True,
        caller_il=caller_il,
        target_il=target_il,
        target_pid=target_pid,
        reason="ok",
    )


def chunk_utf16_text(text: str, max_units: int = MAX_UTF16_CHUNK_UNITS) -> list[str]:
    """Split ``text`` into chunks of ``<= max_units`` UTF-16 code units without splitting surrogates."""
    if max_units < 2:
        raise ValueError("max_units must be >= 2 to fit UTF-16 surrogate pairs")
    if not text:
        return []

    chunks: list[str] = []
    buf: list[str] = []
    units = 0
    for ch in text:
        need = 2 if ord(ch) > 0xFFFF else 1
        if units + need > max_units and buf:
            chunks.append("".join(buf))
            buf = [ch]
            units = need
        else:
            buf.append(ch)
            units += need
    if buf:
        chunks.append("".join(buf))
    return chunks


def build_unicode_keybd_events(
    text: str,
    *,
    extra_info: int = OPENDIVE_EVENT_TAG,
) -> list[KeybdInputSpec]:
    """Build Win32 ``KEYEVENTF_UNICODE`` events for ``text`` preserving surrogate 4-event order."""
    events: list[KeybdInputSpec] = []
    for ch in text:
        raw = ch.encode("utf-16-le")
        if len(raw) == 2:
            unit = int.from_bytes(raw, "little")
            events.append(KeybdInputSpec(0, unit, KEYEVENTF_UNICODE, extra_info))
            events.append(KeybdInputSpec(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, extra_info))
        else:
            high = int.from_bytes(raw[0:2], "little")
            low = int.from_bytes(raw[2:4], "little")
            events.append(KeybdInputSpec(0, high, KEYEVENTF_UNICODE, extra_info))
            events.append(KeybdInputSpec(0, low, KEYEVENTF_UNICODE, extra_info))
            events.append(KeybdInputSpec(0, high, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, extra_info))
            events.append(KeybdInputSpec(0, low, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, extra_info))
    return events


def build_unicode_batches(
    text: str,
    *,
    max_units: int = MAX_UTF16_CHUNK_UNITS,
    extra_info: int = OPENDIVE_EVENT_TAG,
) -> list[list[KeybdInputSpec]]:
    """Chunk ``text`` at ``<= max_units`` UTF-16 units and return per-batch ``KEYBDINPUT`` lists."""
    return [
        build_unicode_keybd_events(chunk, extra_info=extra_info)
        for chunk in chunk_utf16_text(text, max_units=max_units)
    ]


def collect_held_modifier_vks(get_async_key_state: Callable[[int], int]) -> list[int]:
    """Return all currently held Shift/Ctrl/Alt/Win virtual-key codes."""
    held: list[int] = []
    for generic_vk, left_vk, right_vk in _MODIFIER_VK_GROUPS:
        left_down = bool(get_async_key_state(left_vk) & 0x8000)
        right_down = bool(get_async_key_state(right_vk) & 0x8000)
        if left_down:
            held.append(left_vk)
        if right_down:
            held.append(right_vk)
        if not left_down and not right_down and bool(get_async_key_state(generic_vk) & 0x8000):
            held.append(generic_vk)
    for win_vk in _WIN_MODIFIER_VKS:
        if bool(get_async_key_state(win_vk) & 0x8000):
            held.append(win_vk)
    return held


def build_modifier_release_events(
    held_vks: Sequence[int],
    *,
    extra_info: int = OPENDIVE_EVENT_TAG,
) -> list[KeybdInputSpec]:
    """Build key-up ``KeybdInputSpec`` entries stamped with ``extra_info`` for held modifiers."""
    return [KeybdInputSpec(int(vk), 0, KEYEVENTF_KEYUP, extra_info) for vk in held_vks]


def _get_win_last_error() -> int:
    fn: Any = getattr(ctypes, "get_last_error", None)
    return int(fn()) if fn is not None else 0


def _win_dll(name: str) -> Any:
    win_dll_cls = getattr(ctypes, "WinDLL", None)
    if win_dll_cls is None:
        raise RuntimeError(f"Win32 {name} API is only available on Windows")
    return win_dll_cls(name, use_last_error=True)


def get_foreground_pid_win32() -> int:
    """Return the PID owning the foreground window on Windows, or ``0`` if unavailable."""
    user32 = _win_dll("user32")
    hwnd = int(user32.GetForegroundWindow())
    if not hwnd:
        return 0
    pid = ctypes.c_uint32(0)
    user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
    return int(pid.value)


def get_process_integrity_level_win32(pid: int | None = None) -> int | None:
    """Query the Win32 process token mandatory integrity level RID via ``GetTokenInformation``."""
    kernel32 = _win_dll("kernel32")
    advapi32 = _win_dll("advapi32")

    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_bool

    advapi32.OpenProcessToken.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    advapi32.OpenProcessToken.restype = ctypes.c_bool
    advapi32.GetTokenInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    advapi32.GetTokenInformation.restype = ctypes.c_bool
    advapi32.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
    advapi32.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
    advapi32.GetSidSubAuthority.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    advapi32.GetSidSubAuthority.restype = ctypes.POINTER(ctypes.c_uint32)

    close_proc = False
    if pid is None:
        proc_handle = kernel32.GetCurrentProcess()
    else:
        proc_handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        close_proc = True
        if not proc_handle:
            if _get_win_last_error() == ERROR_ACCESS_DENIED:
                raise UipiPermissionError(
                    f"no_permission: UIPI OpenProcess access denied for PID {pid}",
                    target_pid=pid,
                )
            return None

    token_handle = ctypes.c_void_p(0)
    try:
        if not advapi32.OpenProcessToken(proc_handle, TOKEN_QUERY, ctypes.byref(token_handle)):
            if _get_win_last_error() == ERROR_ACCESS_DENIED:
                raise UipiPermissionError(
                    f"no_permission: UIPI OpenProcessToken access denied for PID {pid}",
                    target_pid=pid,
                )
            return None

        needed = ctypes.c_uint32(0)
        advapi32.GetTokenInformation(token_handle, TOKEN_INTEGRITY_LEVEL, None, 0, ctypes.byref(needed))
        if needed.value == 0:
            return None

        buf = ctypes.create_string_buffer(needed.value)
        if not advapi32.GetTokenInformation(token_handle, TOKEN_INTEGRITY_LEVEL, buf, needed.value, ctypes.byref(needed)):
            return None

        label = ctypes.cast(buf, ctypes.POINTER(_TOKEN_MANDATORY_LABEL)).contents
        count_ptr = advapi32.GetSidSubAuthorityCount(label.Label.Sid)
        if not count_ptr or count_ptr.contents.value == 0:
            return None
        rid_ptr = advapi32.GetSidSubAuthority(label.Label.Sid, int(count_ptr.contents.value) - 1)
        return int(rid_ptr.contents.value) if rid_ptr else None
    finally:
        if token_handle.value:
            kernel32.CloseHandle(token_handle)
        if close_proc and proc_handle:
            kernel32.CloseHandle(proc_handle)


def check_foreground_uipi(
    *,
    get_fg_pid: Callable[[], int] | None = None,
    get_il: Callable[[int | None], int | None] | None = None,
    current_pid: int | None = None,
) -> UipiCheckResult:
    """Compare caller IL vs foreground window PID IL and raise ``UipiPermissionError`` if blocked."""
    fg_pid_fn = get_fg_pid or get_foreground_pid_win32
    il_fn = get_il or get_process_integrity_level_win32
    my_pid = os.getpid() if current_pid is None else current_pid

    target_pid = fg_pid_fn()
    if not target_pid or target_pid == my_pid:
        return UipiCheckResult(allowed=True, caller_il=None, target_il=None, target_pid=target_pid or None)

    caller_il = il_fn(None)
    target_il = il_fn(target_pid)
    res = compare_integrity_levels(caller_il, target_il, target_pid=target_pid)
    if not res.allowed:
        raise UipiPermissionError(
            f"no_permission: UIPI blocked input to elevated PID {target_pid} "
            f"(target_il={target_il:#x} > caller_il={caller_il:#x})",
            caller_il=caller_il,
            target_il=target_il,
            target_pid=target_pid,
        )
    return res


def send_keybd_events_win32(events: Sequence[KeybdInputSpec]) -> int:
    """Submit a single atomic ``INPUT[]`` keyboard batch to Win32 ``SendInput``."""
    if not events:
        return 0
    user32 = _win_dll("user32")
    user32.SendInput.argtypes = [ctypes.c_uint32, ctypes.POINTER(_INPUT), ctypes.c_int]
    user32.SendInput.restype = ctypes.c_uint32

    arr = (_INPUT * len(events))()
    for idx, spec in enumerate(events):
        arr[idx].type = INPUT_KEYBOARD
        arr[idx].ki.wVk = spec.w_vk
        arr[idx].ki.wScan = spec.w_scan
        arr[idx].ki.dwFlags = spec.dw_flags
        arr[idx].ki.time = 0
        arr[idx].ki.dwExtraInfo = spec.dw_extra_info
    return int(user32.SendInput(len(events), arr, ctypes.sizeof(_INPUT)))


def release_all_modifiers(
    *,
    get_async_key_state: Callable[[int], int] | None = None,
    send_events: Callable[[Sequence[KeybdInputSpec]], int] | None = None,
    extra_info: int = OPENDIVE_EVENT_TAG,
) -> list[int]:
    """Release any currently held Shift/Ctrl/Alt/Win modifier keys before sending Unicode input."""
    if get_async_key_state is None:
        user32 = _win_dll("user32")
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short
        def _win_key_state(vk: int) -> int:
            return int(user32.GetAsyncKeyState(vk))

        key_state_fn: Callable[[int], int] = _win_key_state
    else:
        key_state_fn = get_async_key_state

    held_vks = collect_held_modifier_vks(key_state_fn)
    if not held_vks:
        return []
    release_specs = build_modifier_release_events(held_vks, extra_info=extra_info)
    sender = send_events or send_keybd_events_win32
    sender(release_specs)
    return held_vks


def send_unicode_text_win32(
    text: str,
    *,
    check_uipi_fn: Callable[[], UipiCheckResult] | None = None,
    get_async_key_state_fn: Callable[[int], int] | None = None,
    send_events_fn: Callable[[Sequence[KeybdInputSpec]], int] | None = None,
    max_units: int = MAX_UTF16_CHUNK_UNITS,
    chunk_delay_s: float = 0.0,
) -> bool:
    """Inject Unicode text via Win32 ``SendInput`` after UIPI pre-check and modifier release."""
    if not text:
        return True

    (check_uipi_fn or check_foreground_uipi)()
    release_all_modifiers(
        get_async_key_state=get_async_key_state_fn,
        send_events=send_events_fn,
    )

    sender = send_events_fn or send_keybd_events_win32
    batches = build_unicode_batches(text, max_units=max_units, extra_info=OPENDIVE_EVENT_TAG)
    for idx, batch in enumerate(batches):
        sent = int(sender(batch))
        if sent != len(batch):
            return False
        if chunk_delay_s > 0.0 and idx + 1 < len(batches):
            time.sleep(chunk_delay_s)
    return True
