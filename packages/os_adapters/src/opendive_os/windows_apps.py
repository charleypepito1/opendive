"""Windows app discovery, visible window matching and monitor work areas."""

from __future__ import annotations

import contextlib
import ctypes
import inspect
import re
import sys
import threading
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


_APP_EXT_RE = re.compile(r"\.(?:lnk|exe)$", re.IGNORECASE)
_TRAILING_PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")
_SW_RESTORE = 9


def _strip_app_qualifiers(text: str) -> str:
    """Strip file path, ``.lnk``/``.exe`` suffixes, and trailing parenthetical qualifiers like ``(64bit)``."""
    raw = text.strip()
    if not raw:
        return ""
    if "\\" in raw or "/" in raw:
        raw = re.split(r"[\\/]", raw)[-1].strip()
    stem = _APP_EXT_RE.sub("", raw).strip()
    cleaned = stem
    while True:
        next_val = _TRAILING_PAREN_RE.sub("", cleaned).strip()
        if next_val == cleaned or not next_val:
            break
        cleaned = next_val
    return cleaned or stem


def normalize_app_window_queries(query: str, matched_name: str = "", *extra: str) -> list[str]:
    """Return ordered, deduplicated window-match queries stripped of path, extensions, and ``(64bit)`` tags."""
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        item = val.strip()
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            candidates.append(item)

    for raw in (query, matched_name, *extra):
        text = (raw or "").strip()
        if not text:
            continue
        base = re.split(r"[\\/]", text)[-1].strip() if ("\\" in text or "/" in text) else text
        stem = _APP_EXT_RE.sub("", base).strip()
        stripped = _strip_app_qualifiers(text)
        _add(stripped)
        _add(stem)
        if "\\" not in text and "/" not in text:
            _add(text)
    return candidates


_FG_SIGNATURES: tuple[tuple[str, list[Any], Any], ...] = (
    ("GetForegroundWindow", [], ctypes.c_void_p),
    ("IsIconic", [ctypes.c_void_p], ctypes.c_int),
    ("ShowWindow", [ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
    ("SetForegroundWindow", [ctypes.c_void_p], ctypes.c_int),
    ("BringWindowToTop", [ctypes.c_void_p], ctypes.c_int),
    ("GetWindowThreadProcessId", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_uint32),
    ("AttachThreadInput", [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int], ctypes.c_int),
)


def force_foreground_window(user32: Any, hwnd: int, *, kernel32: Any | None = None) -> bool:
    """Bring ``hwnd`` to the foreground using ``ShowWindow(SW_RESTORE)`` and ``AttachThreadInput`` fallback."""
    for name, argtypes, restype in _FG_SIGNATURES:
        fn = getattr(user32, name, None)
        if fn is not None and hasattr(fn, "restype"):
            fn.argtypes, fn.restype = argtypes, restype
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, _SW_RESTORE)
    if user32.SetForegroundWindow(hwnd):
        return True
    fg_hwnd = 0
    with contextlib.suppress(AttributeError, OSError):
        fg_hwnd = int(user32.GetForegroundWindow() or 0)
    k32 = kernel32 if kernel32 is not None else getattr(getattr(ctypes, "windll", None), "kernel32", None)
    if k32 is not None and hasattr(k32, "GetCurrentThreadId"):
        cur_tid = int(k32.GetCurrentThreadId())
    elif hasattr(user32, "GetCurrentThreadId"):
        cur_tid = int(user32.GetCurrentThreadId())
    else:
        cur_tid = threading.get_ident() & 0xFFFFFFFF
    fg_tid = 0
    with contextlib.suppress(AttributeError, OSError):
        if fg_hwnd:
            fg_tid = int(user32.GetWindowThreadProcessId(fg_hwnd, None))
    attached = False
    if cur_tid and fg_tid and cur_tid != fg_tid:
        with contextlib.suppress(AttributeError, OSError):
            attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
    try:
        with contextlib.suppress(AttributeError, OSError):
            user32.BringWindowToTop(hwnd)
        return bool(user32.SetForegroundWindow(hwnd))
    finally:
        if attached:
            with contextlib.suppress(AttributeError, OSError):
                user32.AttachThreadInput(cur_tid, fg_tid, False)


def _window_match_rank(needle: str, title: str, proc: str) -> int:
    """Prefer executable identity and known app names, then exact titles, then loose matches."""
    clean_needle = _strip_app_qualifiers(needle).lower()
    low_title = title.lower()
    low_proc = proc.lower()
    compact = clean_needle.replace(" ", "")
    stem = low_proc.removesuffix(".exe").replace(" ", "")
    if stem and (stem == compact.removesuffix(".exe") or stem in _APP_PROCESSES.get(compact, ())):
        return 4
    if low_title.strip() == clean_needle:
        return 3
    if clean_needle in low_title or clean_needle in low_proc or (len(compact) >= 3 and (compact in stem or compact in low_title.replace(" ", ""))):
        return 2
    # A single word of a multi-word query is weaker than a full title substring.
    parts = [p for p in clean_needle.split() if len(p) >= 3 and p not in {"the", "app", "window", "browser", "studio"}]
    return int(any(stem.startswith(p) for p in parts))


def _window_matches_query(needle: str, title: str, proc: str) -> bool:
    return _window_match_rank(needle.lower(), title.lower(), proc.lower()) > 0


def find_matching_window(
    user32: Any, query: str, get_text: Callable[[int], str], get_proc: Callable[[int], str], *, min_rank: int = 1
) -> int | None:
    """Keep the frontmost window at the best rank >= ``min_rank``, stopping only on an identity match."""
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
        if rank >= min_rank and rank > best_rank:
            best_rank, best_hwnd = rank, int(hwnd)
        return rank < 4

    user32.EnumWindows(_enum_cb, 0)
    return best_hwnd


def call_find_window(win32: Any, query: str, *, min_rank: int = 1) -> int | None:
    """Invoke ``win32.find_window`` passing ``min_rank`` when supported by the backend."""
    fn = win32.find_window
    try:
        params = inspect.signature(fn).parameters
        accepts = "min_rank" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        accepts = False
    return fn(query, min_rank=min_rank) if accepts else fn(query)


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int32), ("y", ctypes.c_int32)]


class _Rect(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int32) for name in ("left", "top", "right", "bottom")]


class _MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32), ("rcMonitor", _Rect),
        ("rcWork", _Rect), ("dwFlags", ctypes.c_uint32),
    ]


def monitor_rect_for_point(
    x: float,
    y: float,
    *,
    user32: Any | None = None,
    shcore: Any | None = None,
) -> tuple[float, float, float, float, float] | None:
    """Return ``(left, top, width, height, dpi_scale)`` for the monitor containing ``(x, y)``."""
    windll = getattr(ctypes, "windll", None)
    u32 = user32 if user32 is not None else (windll.user32 if sys.platform == "win32" and windll is not None else None)
    if u32 is None:
        return None
    with contextlib.suppress(AttributeError, OSError):
        mon_from_pt = u32.MonitorFromPoint
        if hasattr(mon_from_pt, "restype"):
            mon_from_pt.argtypes = [_Point, ctypes.c_uint32]
            mon_from_pt.restype = ctypes.c_void_p
            u32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        hmon = mon_from_pt(_Point(round(float(x)), round(float(y))), 2)  # MONITOR_DEFAULTTONEAREST
        if not hmon:
            return None
        info = _MonitorInfo(cbSize=ctypes.sizeof(_MonitorInfo))
        if not u32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            return None
        rc = info.rcMonitor
        mw, mh = float(rc.right - rc.left), float(rc.bottom - rc.top)
        if mw < 320.0 or mh < 240.0:
            return None
        scale = 1.0
        sc = shcore if shcore is not None else (getattr(windll, "shcore", None) if windll is not None else None)
        if sc is not None:
            with contextlib.suppress(AttributeError, OSError):
                dpi_fn = sc.GetDpiForMonitor
                if hasattr(dpi_fn, "restype"):
                    dpi_fn.argtypes = [
                        ctypes.c_void_p, ctypes.c_uint32,
                        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
                    ]
                dpi_x, dpi_y = ctypes.c_uint32(96), ctypes.c_uint32(96)
                if dpi_fn(hmon, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y)) == 0 and dpi_x.value > 0:
                    scale = max(0.5, float(dpi_x.value) / 96.0)
        return (float(rc.left), float(rc.top), mw, mh, scale)
    return None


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
    "call_find_window", "discover_windows_apps", "ensure_windows_dpi_aware", "find_matching_window",
    "force_foreground_window", "list_visible_windows", "monitor_rect_for_point",
    "normalize_app_window_queries", "window_in_work_area", "window_work_area",
]
