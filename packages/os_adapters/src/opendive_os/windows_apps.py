"""Windows Start Menu, Desktop, and Squirrel/LOCALAPPDATA app discovery helpers."""

from __future__ import annotations

import contextlib
import ctypes
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from opendive_os.base import AppEntry

_WIN_DPI_AWARE_DONE = False


def ensure_windows_dpi_aware() -> bool:
    """Opt Python into PerMonitorV2 DPI awareness on Windows so SetCursorPos matches WGC physical coords."""
    global _WIN_DPI_AWARE_DONE
    if sys.platform != "win32":
        return False
    if _WIN_DPI_AWARE_DONE:
        return True
    _WIN_DPI_AWARE_DONE = True
    with contextlib.suppress(Exception):
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        fn = getattr(user32, "SetProcessDpiAwarenessContext", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_bool
            if fn(ctypes.c_void_p(-4)):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
                return True
    with contextlib.suppress(Exception):
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:  # type: ignore[attr-defined]
            return True
    with contextlib.suppress(Exception):
        return bool(ctypes.windll.user32.SetProcessDPIAware())  # type: ignore[attr-defined]
    return False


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

    return sorted(seen.values(), key=lambda entry: entry.name.lower())


def _window_matches_query(needle: str, title: str, proc: str) -> bool:
    """Return True when a visible window title or process matches ``needle`` (e.g. 'OBS Studio' -> obs64.exe)."""
    compact = needle.replace(" ", "")
    if needle in title or needle in proc:
        return True
    if len(compact) >= 3 and (compact in title.replace(" ", "") or compact in proc.replace(" ", "")):
        return True
    parts = [p for p in needle.split() if len(p) >= 3 and p not in {"the", "app", "window", "browser", "studio"}]
    if parts:
        proc_stem = proc.removesuffix(".exe")
        if any(proc_stem.startswith(p) for p in parts):
            return True
    return False


def find_matching_window(user32: Any, query: str, get_text: Callable[[int], str], get_proc: Callable[[int], str]) -> int | None:
    """Find a visible top-level Win32 window matching ``query`` by substring, space-stripped, or process stem."""
    needle = query.strip().lower()
    winfunctype = getattr(ctypes, "WINFUNCTYPE", None)
    if not needle or winfunctype is None:
        return None
    matched: list[int] = []

    @winfunctype(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        if _window_matches_query(needle, get_text(hwnd).lower(), get_proc(hwnd).lower()):
            matched.append(int(hwnd))
            return False
        return True

    user32.EnumWindows(_enum_cb, 0)
    return matched[0] if matched else None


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


__all__ = ["discover_windows_apps", "ensure_windows_dpi_aware", "find_matching_window", "list_visible_windows"]
