"""Windows OSAdapter implementation with UIPI elevation guard and injectable backends."""

from __future__ import annotations

import ctypes
import errno
import os
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

from opendive_os import windows_apps
from opendive_os.base import (
    ActiveWindowInfo,
    AdapterResult,
    AppEntry,
    MediaCommand,
    VolumeCommand,
    WindowCommand,
)
from opendive_os.windows_input import UipiPermissionError, send_unicode_text_win32

ERROR_ACCESS_DENIED = 5
ERROR_ELEVATION_REQUIRED = 740
HRESULT_E_ACCESSDENIED = -2147024891
SW_MAXIMIZE, SW_MINIMIZE, SW_RESTORE, WM_CLOSE = 3, 6, 9, 0x0010
VK_MEDIA_NEXT_TRACK, VK_MEDIA_PREV_TRACK, VK_MEDIA_STOP, VK_MEDIA_PLAY_PAUSE = 0xB0, 0xB1, 0xB2, 0xB3
_VOLUME_STEP_PCT = 5
_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})

_MEDIA_VK_MAP: dict[MediaCommand, int] = {
    MediaCommand.PLAY: VK_MEDIA_PLAY_PAUSE, MediaCommand.PAUSE: VK_MEDIA_PLAY_PAUSE,
    MediaCommand.TOGGLE: VK_MEDIA_PLAY_PAUSE, MediaCommand.NEXT: VK_MEDIA_NEXT_TRACK,
    MediaCommand.PREVIOUS: VK_MEDIA_PREV_TRACK, MediaCommand.STOP: VK_MEDIA_STOP,
}
_NIRCMD_VOL_ARGS: dict[VolumeCommand, tuple[str, ...]] = {
    VolumeCommand.MUTE: ("mutesysvolume", "1"), VolumeCommand.UNMUTE: ("mutesysvolume", "0"),
    VolumeCommand.TOGGLE_MUTE: ("mutesysvolume", "2"), VolumeCommand.UP: ("changesysvolume", "3277"),
    VolumeCommand.DOWN: ("changesysvolume", "-3277"),
}
_PS_VOL_SENDKEYS: dict[VolumeCommand, int] = {VolumeCommand.MUTE: 173, VolumeCommand.UNMUTE: 173, VolumeCommand.TOGGLE_MUTE: 173, VolumeCommand.UP: 175, VolumeCommand.DOWN: 174}


@dataclass(frozen=True, slots=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


class CommandRunner(Protocol):
    def __call__(self, argv: Sequence[str], *, input_text: str | None = None, timeout: float = 5.0) -> CommandResult: ...


class Win32Backend(Protocol):
    def get_foreground_window(self) -> int: ...
    def get_window_text(self, hwnd: int) -> str: ...
    def get_window_process_name(self, hwnd: int) -> str: ...
    def find_window(self, query: str, *, min_rank: int = 1) -> int | None: ...
    def set_foreground_window(self, hwnd: int) -> bool: ...
    def show_window(self, hwnd: int, cmd_show: int) -> bool: ...
    def close_window(self, hwnd: int) -> bool: ...
    def move_window_tile(self, hwnd: int, side: Literal["left", "right"]) -> bool: ...
    def send_virtual_key(self, vk_code: int) -> bool: ...
    def send_unicode_text(self, text: str) -> bool: ...
    def clipboard_get_text(self) -> str | None: ...
    def clipboard_set_text(self, text: str) -> bool: ...


class PycawBackend(Protocol):
    def get_volume_scalar(self) -> float: ...
    def set_volume_scalar(self, level: float) -> None: ...
    def get_mute(self) -> bool: ...
    def set_mute(self, muted: bool) -> None: ...


def _default_runner(argv: Sequence[str], *, input_text: str | None = None, timeout: float = 5.0) -> CommandResult:
    extra: dict[str, Any] = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)} if os.name == "nt" else {}
    proc = subprocess.run(list(argv), input=input_text, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False, **extra)
    return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


def _default_startfile(target: str) -> None:
    startfile = getattr(os, "startfile", None)
    if startfile is None:
        raise RuntimeError("os.startfile is only available on Windows")
    startfile(target)


def is_elevation_error(exc: BaseException) -> bool:
    """Return True when an exception indicates Windows UIPI / UAC elevation denial."""
    if isinstance(exc, PermissionError):
        return True
    if not isinstance(exc, OSError):
        return False
    return (
        getattr(exc, "winerror", None) in (ERROR_ELEVATION_REQUIRED, ERROR_ACCESS_DENIED, HRESULT_E_ACCESSDENIED)
        or exc.errno in (errno.EACCES, errno.EPERM)
    )


def _uipi_or_error(action: str, exc: BaseException, fallback_code: str) -> AdapterResult:
    if is_elevation_error(exc):
        data: dict[str, object] = {"action": action, "winerror": getattr(exc, "winerror", None), "reason_code": "no_permission"}
        if isinstance(exc, UipiPermissionError):
            data.update({"caller_il": exc.caller_il, "target_il": exc.target_il, "target_pid": exc.target_pid})
        return AdapterResult(ok=False, code="elevation_required", message=f"Elevated (UIPI/UAC) privileges required for {action}: {exc}", data=data)
    return AdapterResult(ok=False, code=fallback_code, message=f"{action} failed: {exc}")


def _validate_http_url(url: str) -> tuple[str | None, str | None]:
    cleaned = url.strip()
    if not cleaned or any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        return None, "URL must be a non-empty single-line http/https URL"
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES or not parsed.netloc:
        return None, f"Disallowed URL scheme or missing host: {parsed.scheme or '<none>'}"
    return cleaned, None


class _LazyWin32Backend:
    """Lazy ctypes.windll.user32 backend; safely constructible on non-Windows hosts."""

    def _user32(self) -> Any:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            raise RuntimeError("Win32 user32 API is only available on Windows")
        u = windll.user32
        if not getattr(self, "_user32_configured", False):
            # Bind 64-bit HWND signatures so handles >= 0x80000000 never truncate to signed c_int.
            u.GetForegroundWindow.restype = ctypes.c_void_p
            u.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
            u.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
            u.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
            u.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
            u.IsZoomed.argtypes = [ctypes.c_void_p]
            u.IsIconic.argtypes = [ctypes.c_void_p]
            u.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
            u.MoveWindow.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_bool]
            self._user32_configured = True
        return u

    def get_foreground_window(self) -> int:
        return int(self._user32().GetForegroundWindow())

    def get_window_text(self, hwnd: int) -> str:
        user32 = self._user32()
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value

    def get_window_process_name(self, hwnd: int) -> str:
        pid = ctypes.c_ulong(0)
        self._user32().GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return ""
        try:
            import psutil

            return psutil.Process(pid.value).name()
        except Exception:
            return ""

    def find_window(self, query: str, *, min_rank: int = 1) -> int | None:
        if getattr(ctypes, "WINFUNCTYPE", None) is None:
            return None
        return windows_apps.find_matching_window(self._user32(), query, self.get_window_text, self.get_window_process_name, min_rank=min_rank)

    def list_open_windows(self) -> list[str]:
        if getattr(ctypes, "WINFUNCTYPE", None) is None:
            return []
        return windows_apps.list_visible_windows(self._user32(), self.get_window_text, self.get_window_process_name)

    def set_foreground_window(self, hwnd: int) -> bool:
        return windows_apps.force_foreground_window(self._user32(), hwnd)

    def show_window(self, hwnd: int, cmd_show: int) -> bool:
        u = self._user32()
        area = windows_apps.window_work_area(u, hwnd) if cmd_show == SW_MAXIMIZE else None
        u.ShowWindow(hwnd, cmd_show)  # Native maximize preserves the user's restore rectangle.
        if area is not None:
            return bool(u.IsZoomed(hwnd)) and windows_apps.window_in_work_area(u, hwnd, area)
        return bool(u.IsIconic(hwnd)) == (cmd_show == SW_MINIMIZE)

    def close_window(self, hwnd: int) -> bool:
        return bool(self._user32().PostMessageW(hwnd, WM_CLOSE, 0, 0))

    def move_window_tile(self, hwnd: int, side: Literal["left", "right"]) -> bool:
        u = self._user32()
        area = windows_apps.window_work_area(u, hwnd)
        mid = (area.left + area.right) // 2
        left, right = (area.left, mid) if side == "left" else (mid, area.right)
        if right <= left or area.bottom <= area.top:
            return False
        if u.IsIconic(hwnd) or u.IsZoomed(hwnd):
            u.ShowWindow(hwnd, SW_RESTORE)
        return bool(u.MoveWindow(hwnd, left, area.top, right - left, area.bottom - area.top, True))

    def send_virtual_key(self, vk_code: int) -> bool:
        u = self._user32()
        u.keybd_event(vk_code, 0, 0, 0)
        u.keybd_event(vk_code, 0, 2, 0)
        return True

    def send_unicode_text(self, text: str) -> bool:
        return send_unicode_text_win32(text)

    def clipboard_get_text(self) -> str | None:
        return None

    def clipboard_set_text(self, text: str) -> bool:
        return False


class _LazyPycawBackend:
    """Lazy pycaw CoreAudio wrapper; raises ImportError when pycaw is not installed."""

    def _endpoint(self) -> Any:
        from comtypes import CLSCTX_ALL  # type: ignore[import-not-found]
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume  # type: ignore[import-not-found]

        interface = AudioUtilities.GetSpeakers().Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        return ctypes.cast(interface, ctypes.POINTER(IAudioEndpointVolume))

    def get_volume_scalar(self) -> float:
        return float(self._endpoint().GetMasterVolumeLevelScalar())

    def set_volume_scalar(self, level: float) -> None:
        self._endpoint().SetMasterVolumeLevelScalar(float(level), None)

    def get_mute(self) -> bool:
        return bool(self._endpoint().GetMute())

    def set_mute(self, muted: bool) -> None:
        self._endpoint().SetMute(int(muted), None)


class WindowsAdapter:
    """Cross-platform testable Windows OSAdapter with explicit UIPI elevation guard."""

    os_name: Literal["windows"] = "windows"

    def __init__(
        self, *, runner: CommandRunner | None = None, startfile_fn: Callable[[str], None] | None = None,
        win32_backend: Win32Backend | None = None, pycaw_backend: PycawBackend | None = None,
        app_dirs: Sequence[Path | str] | None = None, env: Mapping[str, str] | None = None,
        which_fn: Callable[[str], str | None] | None = None,
    ) -> None:
        self._runner: CommandRunner = runner or _default_runner
        self._startfile: Callable[[str], None] = startfile_fn or _default_startfile
        self._win32: Win32Backend = win32_backend or _LazyWin32Backend()
        self._pycaw: PycawBackend = pycaw_backend or _LazyPycawBackend()
        self._env: Mapping[str, str] = env if env is not None else os.environ
        self._which: Callable[[str], str | None] = which_fn or shutil.which
        self._app_dirs: tuple[Path, ...] | None = tuple(Path(p) for p in app_dirs) if app_dirs is not None else None

    def _run_pwsh_action(
        self, action: str, fail_code: str, script: str, ok_message: str, *, input_text: str | None = None, extra: dict[str, object] | None = None, capture_stdout_key: str | None = None
    ) -> AdapterResult:
        pwsh = self._which("powershell") or "powershell"
        try:
            res = self._runner([pwsh, "-NoProfile", "-NonInteractive", "-Command", script], input_text=input_text)
        except Exception as exc:
            return _uipi_or_error(action, exc, fail_code)
        if res.returncode != 0:
            return AdapterResult(ok=False, code=fail_code, message=res.stderr.strip() or f"{action} PowerShell failed")
        data: dict[str, object] = {"backend": "powershell", **(extra or {})}
        if capture_stdout_key is not None:
            data[capture_stdout_key] = res.stdout
        return AdapterResult(ok=True, message=ok_message, data=data)

    def detect_session_type(self) -> str:
        session = self._env.get("SESSIONNAME", "").strip()
        if session.upper().startswith("RDP-"):
            return "rdp"
        return "service" if session.lower() == "services" else "desktop"

    def get_active_window(self) -> ActiveWindowInfo:
        session = self.detect_session_type()
        try:
            if hwnd := self._win32.get_foreground_window():
                return ActiveWindowInfo(os_name=self.os_name, session_type=session, app_name=self._win32.get_window_process_name(hwnd), window_title=self._win32.get_window_text(hwnd))
        except Exception:
            pass
        return ActiveWindowInfo(os_name=self.os_name, session_type=session)

    def list_installed_apps(self) -> list[AppEntry]:
        return windows_apps.discover_windows_apps(env=self._env, app_dirs=self._app_dirs)

    def list_open_windows(self) -> list[str]:
        fn = getattr(self._win32, "list_open_windows", None)
        if not callable(fn):
            return []
        try:
            res = fn()
            return [str(x) for x in res] if isinstance(res, list) else []
        except Exception:
            return []

    def open_url(self, url: str) -> AdapterResult:
        cleaned, error = _validate_http_url(url)
        if error or cleaned is None:
            return AdapterResult(ok=False, code="invalid_url", message=error or "Invalid URL")
        try:
            self._startfile(cleaned)
        except Exception as exc:
            return _uipi_or_error("open_url", exc, "launch_failed")
        return AdapterResult(ok=True, message=f"Opened URL: {cleaned}", data={"url": cleaned})

    def open_app(self, app_name_or_path: str) -> AdapterResult:
        query = app_name_or_path.strip()
        if not query:
            return AdapterResult(ok=False, code="invalid_target", message="Application name is empty")
        target, matched_name = query, ""
        if not Path(query).exists():
            needle, compact = query.lower(), query.lower().replace(" ", "")
            installed = self.list_installed_apps()
            match = next((e for e in installed if e.name.lower() == needle or needle in e.aliases), None)
            if match is None and len(compact) >= 3:
                match = next((e for e in installed if needle in e.name.lower() or compact in e.name.lower().replace(" ", "")), None)
            if match is not None:
                target, matched_name = match.path, match.name
        try:
            target_exe = target if target.lower().endswith(".exe") else ""
            for win_q in windows_apps.normalize_app_window_queries(query, matched_name, target_exe):
                if (existing_hwnd := windows_apps.call_find_window(self._win32, win_q, min_rank=4)) is not None:
                    focused = self._win32.set_foreground_window(existing_hwnd)
                    label = matched_name or win_q
                    msg = f"Focused {label}" if focused else f"{label} is already running"
                    return AdapterResult(ok=True, message=msg, data={"hwnd": existing_hwnd, "reused": True, "focused": focused})
            self._startfile(target)
        except FileNotFoundError:
            return AdapterResult(ok=False, code="app_not_found", message=f"App not found: {query}")
        except Exception as exc:
            return _uipi_or_error("open_app", exc, "launch_failed")
        return AdapterResult(ok=True, message=f"Opened app: {query}", data={"target": target})

    def focus_app(self, app_name: str) -> AdapterResult:
        query = app_name.strip()
        if not query:
            return AdapterResult(ok=False, code="invalid_target", message="App name is empty")
        try:
            hwnd = self._win32.find_window(query)
            if hwnd is None:
                return AdapterResult(ok=False, code="window_not_found", message=f"Window not found: {query}")
            ok = self._win32.set_foreground_window(hwnd)
        except Exception as exc:
            return _uipi_or_error("focus_app", exc, "backend_error")
        if not ok:
            return AdapterResult(ok=False, code="focus_failed", message=f"Could not focus window: {query}")
        return AdapterResult(ok=True, message=f"Focused {query}", data={"hwnd": hwnd})

    def media_control(self, command: MediaCommand) -> AdapterResult:
        vk_code = _MEDIA_VK_MAP[command]
        try:
            ok = self._win32.send_virtual_key(vk_code)
        except Exception as exc:
            return _uipi_or_error("media_control", exc, "backend_error")
        if not ok:
            return AdapterResult(ok=False, code="media_failed", message=f"VK {vk_code:#x} rejected")
        return AdapterResult(ok=True, message=f"Sent media {command.value}", data={"command": command.value, "vk_code": vk_code})

    def volume_control(self, command: VolumeCommand, level: int | None = None) -> AdapterResult:
        clamped: int | None = None
        if command is VolumeCommand.SET:
            if level is None:
                return AdapterResult(ok=False, code="invalid_argument", message="Volume level is required for SET")
            clamped = max(0, min(100, int(level)))
        try:
            return self._volume_via_pycaw(command, clamped)
        except Exception as exc:
            if is_elevation_error(exc):
                return _uipi_or_error("volume_control", exc, "volume_failed")
            return self._volume_via_fallback(command, clamped)

    def _volume_via_pycaw(self, command: VolumeCommand, clamped: int | None) -> AdapterResult:
        if command in (VolumeCommand.MUTE, VolumeCommand.UNMUTE, VolumeCommand.TOGGLE_MUTE):
            muted = True if command is VolumeCommand.MUTE else (False if command is VolumeCommand.UNMUTE else not self._pycaw.get_mute())
            self._pycaw.set_mute(muted)
            return AdapterResult(ok=True, message=f"Set mute={muted}", data={"backend": "pycaw", "muted": muted})
        if command is VolumeCommand.SET and clamped is not None:
            self._pycaw.set_volume_scalar(clamped / 100.0)
            return AdapterResult(ok=True, message=f"Set volume to {clamped}%", data={"backend": "pycaw", "level": clamped})
        delta = _VOLUME_STEP_PCT if command is VolumeCommand.UP else -_VOLUME_STEP_PCT
        new_pct = max(0, min(100, round(self._pycaw.get_volume_scalar() * 100) + delta))
        self._pycaw.set_volume_scalar(new_pct / 100.0)
        return AdapterResult(ok=True, message=f"Adjusted volume to {new_pct}%", data={"backend": "pycaw", "level": new_pct})

    def _volume_via_fallback(self, command: VolumeCommand, clamped: int | None) -> AdapterResult:
        if nircmd := self._which("nircmd"):
            args = _NIRCMD_VOL_ARGS.get(command) or ("setsysvolume", str(round((clamped or 0) * 65535 / 100)))
            try:
                res = self._runner([nircmd, *args])
            except Exception as exc:
                if is_elevation_error(exc):
                    return _uipi_or_error("volume_control", exc, "volume_failed")
            else:
                if res.returncode == 0:
                    return AdapterResult(ok=True, message=f"Volume {command.value} via nircmd", data={"backend": "nircmd", "level": clamped})
        vk_char = _PS_VOL_SENDKEYS.get(command)
        if vk_char is None:
            return AdapterResult(ok=False, code="volume_set_unavailable", message="Absolute volume SET requires pycaw or nircmd on Windows")
        ps_cmd = f"(New-Object -ComObject WScript.Shell).SendKeys([char]{vk_char})"
        return self._run_pwsh_action("volume_control", "volume_failed", ps_cmd, f"Volume {command.value} via PowerShell", extra={"level": clamped})

    def window_manage(self, command: WindowCommand, target: str | None = None) -> AdapterResult:
        try:
            hwnd = self._win32.find_window(target) if target else self._win32.get_foreground_window()
            if not hwnd:
                return AdapterResult(ok=False, code="window_not_found", message=f"Target window not found: {target or 'active'}")
            ok = (
                self._win32.set_foreground_window(hwnd) if command is WindowCommand.FOCUS
                else self._win32.show_window(hwnd, SW_MINIMIZE) if command is WindowCommand.MINIMIZE
                else self._win32.show_window(hwnd, SW_MAXIMIZE) if command is WindowCommand.MAXIMIZE
                else self._win32.move_window_tile(hwnd, "left") if command is WindowCommand.TILE_LEFT
                else self._win32.move_window_tile(hwnd, "right") if command is WindowCommand.TILE_RIGHT
                else self._win32.close_window(hwnd)
            )
        except Exception as exc:
            return _uipi_or_error("window_manage", exc, "backend_error")
        if not ok:
            return AdapterResult(ok=False, code="window_action_failed", message=f"Window {command.value} failed")
        return AdapterResult(ok=True, message=f"Executed {command.value}", data={"hwnd": hwnd, "command": command.value})

    def clipboard_read(self) -> AdapterResult:
        try:
            if (text := self._win32.clipboard_get_text()) is not None:
                return AdapterResult(ok=True, message="Read clipboard", data={"text": text, "backend": "win32"})
        except Exception as exc:
            if is_elevation_error(exc):
                return _uipi_or_error("clipboard_read", exc, "clipboard_failed")
        script = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; Get-Clipboard -Raw"
        return self._run_pwsh_action("clipboard_read", "clipboard_failed", script, "Read clipboard", capture_stdout_key="text")

    def clipboard_write(self, text: str) -> AdapterResult:
        try:
            if self._win32.clipboard_set_text(text):
                return AdapterResult(ok=True, message="Wrote clipboard", data={"length": len(text), "backend": "win32"})
        except Exception as exc:
            if is_elevation_error(exc):
                return _uipi_or_error("clipboard_write", exc, "clipboard_failed")
        script = "[Console]::InputEncoding=[System.Text.Encoding]::UTF8; $t=[Console]::In.ReadToEnd(); Set-Clipboard -Value $t"
        return self._run_pwsh_action("clipboard_write", "clipboard_failed", script, "Wrote clipboard", input_text=text, extra={"length": len(text)})

    def inject_text(self, text: str) -> AdapterResult:
        if not text:
            return AdapterResult(ok=True, message="No text to inject", data={"length": 0})
        try:
            ok = self._win32.send_unicode_text(text)
        except Exception as exc:
            return _uipi_or_error("inject_text", exc, "backend_unavailable")
        if not ok:
            return AdapterResult(ok=False, code="inject_failed", message="Win32 SendInput rejected text")
        return AdapterResult(ok=True, message=f"Injected {len(text)} character(s)", data={"length": len(text)})
