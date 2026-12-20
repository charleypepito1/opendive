"""Windows app discovery, visible window matching and monitor work areas."""

from __future__ import annotations

import contextlib
import ctypes
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from opendive_os.base import AppEntry

_WIN_DPI_AWARE_DONE = False


def _per_monitor_aware(user32: Any) -> bool | None:
    """A manifest or a thread override may already have selected the DPI context."""
    with contextlib.suppress(AttributeError, OSError):
        user32.GetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        user32.GetAwarenessFromDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        context = user32.GetThreadDpiAwarenessContext()
        return user32.GetAwarenessFromDpiAwarenessContext(context) == 2
    return None


def ensure_windows_dpi_aware() -> bool:
    """Prefer PerMonitorV2 and cache successful setup only on systems without a context query."""
    global _WIN_DPI_AWARE_DONE
    windll = getattr(ctypes, "windll", None)
    if sys.platform != "win32" or windll is None:
        return False
    user32 = windll.user32
    aware = _per_monitor_aware(user32)
    if aware or (aware is None and _WIN_DPI_AWARE_DONE):
        return True
    enabled = False
    with contextlib.suppress(AttributeError, OSError):
        enabled = bool(user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)))  # PerMonitorV2
    if not enabled:
        with contextlib.suppress(AttributeError, OSError):
            enabled = windll.shcore.SetProcessDpiAwareness(2) == 0
    if aware is not None:
        return _per_monitor_aware(user32) is True
    if not enabled:
        with contextlib.suppress(AttributeError, OSError):
            enabled = bool(user32.SetProcessDPIAware())
    _WIN_DPI_AWARE_DONE = enabled
    return enabled


def _record_entry(seen: dict[str, AppEntry], item: Path) -> None:
    name = item.stem.strip()
    key = name.lower()
    if name and key not in seen:
        seen[key] = AppEntry(name=name, path=str(item), aliases=(key,))


def _scan_dir_entries(directory: Path, *, recursive: bool, seen: dict[str, AppEntry]) -> None:
    if not directory.is_dir():
        return
    try:
        candidates = sorted(directory.rglob("*") if recursive else directory.iterdir())
    except OSError:
        return
    for item in candidates:
        if item.is_file() and item.suffix.lower() in {".lnk", ".exe"}:
            _record_entry(seen, item)


def _scan_localappdata_squirrel(local_root: Path, seen: dict[str, AppEntry]) -> None:
    """Discover Squirrel/Electron apps (Discord, Slack, Postman, etc.) under ``%LOCALAPPDATA%``."""
    if not local_root.is_dir():
        return
    with contextlib.suppress(OSError):
        for child in sorted(local_root.iterdir()):
            if not child.is_dir():
                continue
            key = child.name.strip().lower()
            if not key or key in seen:
                continue
            if (child / "Update.exe").is_file():
                exes = sorted(child.glob("app-*/*.exe"), reverse=True)
                preferred = next((p for p in exes if p.stem.lower() == key), None) or (exes[0] if exes else None)
                if preferred is not None:
                    _record_entry(seen, preferred)


_WIN_INBOX_APPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Paint", "mspaint.exe", ("paint", "ms paint", "mspaint", "microsoft paint")),
    ("Notepad", "notepad.exe", ("notepad", "note pad")),
    ("Calculator", "calc.exe", ("calculator", "calc")),
    ("Snipping Tool", "snippingtool.exe", ("snipping tool", "screenshot tool")),
    ("Task Manager", "taskmgr.exe", ("task manager", "taskmgr")),
    ("File Explorer", "explorer.exe", ("file explorer", "explorer", "files")),
    ("Settings", "ms-settings:", ("settings", "windows settings")),
)


def _add_windows_inbox_apps(env: Mapping[str, str], seen: dict[str, AppEntry]) -> None:
    """Register standard Windows 11 inbox apps (Paint/Notepad/Calc/etc.) absent from Start Menu .lnk."""
    if sys.platform != "win32":
        return
    sys32 = Path(env.get("SystemRoot") or env.get("WINDIR") or r"C:\Windows") / "System32"
    winapps = Path(local) / "Microsoft" / "WindowsApps" if (local := env.get("LOCALAPPDATA")) else None
    for display_name, exe_name, aliases in _WIN_INBOX_APPS:
        key = display_name.lower()
        if key in seen:
            continue
        target = exe_name
        if not exe_name.endswith(":"):
            for folder in (winapps, sys32):
                if folder is not None and (cand := folder / exe_name).is_file():
                    target = str(cand)
                    break
        seen[key] = AppEntry(name=display_name, path=target, aliases=aliases)


def discover_windows_apps(
    *,
    env: Mapping[str, str],
    app_dirs: Sequence[Path] | None,
) -> list[AppEntry]:
    """Scan Windows Start Menu (and Desktop / LOCALAPPDATA Squirrel apps when using default dirs)."""
    seen: dict[str, AppEntry] = {}
    if app_dirs is not None:
        for directory in app_dirs:
            _scan_dir_entries(directory, recursive=True, seen=seen)
        return sorted(seen.values(), key=lambda entry: entry.name.lower())

    start_dirs = tuple(
        dict.fromkeys(
            Path(root) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
            for key in ("ProgramData", "PROGRAMDATA", "APPDATA")
            if (root := env.get(key))
        )
    )
    for directory in start_dirs:
        _scan_dir_entries(directory, recursive=True, seen=seen)

    for key in ("USERPROFILE", "PUBLIC"):
        if root := env.get(key):
            _scan_dir_entries(Path(root) / "Desktop", recursive=False, seen=seen)

    if local := env.get("LOCALAPPDATA"):
        _scan_localappdata_squirrel(Path(local), seen)

    _add_windows_inbox_apps(env, seen)

    return sorted(seen.values(), key=lambda entry: entry.name.lower())


_APP_PROCESSES = {
    "obs": ("obs64", "obs32"),
    "obsstudio": ("obs64", "obs32", "obs"),
    "bravebrowser": ("brave",),
    "googlechrome": ("chrome",),
    "microsoftedge": ("msedge",),
    "visualstudiocode": ("code",),
    "paint": ("mspaint", "paint"),
    "mspaint": ("mspaint", "paint"),
    "notepad": ("notepad",),
    "calculator": ("calculatorapp", "calc"),
}


def _window_match_rank(needle: str, title: str, proc: str) -> int:
    """Prefer executable identity and known app names, then exact titles, then loose matches."""
    compact = needle.replace(" ", "")
    stem = proc.removesuffix(".exe").replace(" ", "")
    if stem and (stem == compact.removesuffix(".exe") or stem in _APP_PROCESSES.get(compact, ())):
        return 4
    if title.strip() == needle:
        return 3
    if needle in title or needle in proc or (len(compact) >= 3 and (compact in stem or compact in title.replace(" ", ""))):
        return 2
    # A single word of a multi-word query is weaker than a full title substring.
    parts = [p for p in needle.split() if len(p) >= 3 and p not in {"the", "app", "window", "browser", "studio"}]
    return int(any(stem.startswith(p) for p in parts))


def _window_matches_query(needle: str, title: str, proc: str) -> bool:
    return _window_match_rank(needle.lower(), title.lower(), proc.lower()) > 0


def find_matching_window(user32: Any, query: str, get_text: Callable[[int], str], get_proc: Callable[[int], str]) -> int | None:
    """Keep the frontmost window at the best rank, stopping only on an identity match."""
    needle = query.strip().lower()
    winfunctype = getattr(ctypes, "WINFUNCTYPE", None)
    if not needle or winfunctype is None:
        return None
    best_hwnd: int | None = None
    best_rank = 0

    @winfunctype(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        nonlocal best_rank, best_hwnd
        if not user32.IsWindowVisible(hwnd):
            return True
        rank = _window_match_rank(needle, get_text(hwnd).lower(), get_proc(hwnd).lower())
        if rank > best_rank:
            best_rank, best_hwnd = rank, int(hwnd)
        return rank < 4

    user32.EnumWindows(_enum_cb, 0)
    return best_hwnd


class _Rect(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int32) for name in ("left", "top", "right", "bottom")]


class _MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32), ("rcMonitor", _Rect),
        ("rcWork", _Rect), ("dwFlags", ctypes.c_uint32),
    ]


def window_work_area(user32: Any, hwnd: int) -> _Rect:
    """Read signed desktop bounds, falling back to the primary work area and then screen."""
    with contextlib.suppress(AttributeError, OSError):
        monitor_from_window = user32.MonitorFromWindow
        if hasattr(monitor_from_window, "restype"):
            # Both HWND and HMONITOR are pointer-sized, including on 64-bit Python.
            monitor_from_window.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            monitor_from_window.restype = ctypes.c_void_p
            user32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        monitor = monitor_from_window(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        info = _MonitorInfo(cbSize=ctypes.sizeof(_MonitorInfo))
        if monitor and user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            area = info.rcWork
            if area.right > area.left and area.bottom > area.top:
                return area
    with contextlib.suppress(AttributeError, OSError):
        area = _Rect()
        ok = user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(area), 0)  # SPI_GETWORKAREA
        if ok and area.right > area.left and area.bottom > area.top:
            return area
    return _Rect(0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))


def window_in_work_area(user32: Any, hwnd: int, area: _Rect) -> bool:
    """Allow maximized borders outside the work area while checking the window's center."""
    rect = _Rect()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return False
    x, y = (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
    return area.left <= x < area.right and area.top <= y < area.bottom


def list_visible_windows(user32: Any, get_text: Callable[[int], str], get_proc: Callable[[int], str], *, limit: int = 16) -> list[str]:
    """List up to ``limit`` visible top-level Win32 desktop windows (excluding OpenDive overlays)."""
    winfunctype = getattr(ctypes, "WINFUNCTYPE", None)
    if winfunctype is None:
        return []
    items: list[str] = []
    seen: set[str] = set()

    @winfunctype(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        if len(items) >= limit or not user32.IsWindowVisible(hwnd):
            return len(items) < limit
        title = get_text(hwnd).strip()
        if not title or "opendive" in title.lower():
            return True
        proc = get_proc(hwnd).strip()
        entry = f"{title[:70]} ({proc})" if proc else title[:70]
        if (key := entry.lower()) not in seen:
            seen.add(key)
            items.append(entry)
        return True

    user32.EnumWindows(_enum_cb, 0)
    return items


__all__ = [
    "discover_windows_apps", "ensure_windows_dpi_aware", "find_matching_window",
    "list_visible_windows", "window_in_work_area", "window_work_area",
]
