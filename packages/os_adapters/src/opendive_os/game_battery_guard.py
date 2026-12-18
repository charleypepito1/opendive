"""Cross-platform fullscreen game & low-battery guard for OpenDive v3.6 visual memory."""

from __future__ import annotations

import ctypes
import os
import plistlib
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

QUNS_BUSY = 2
QUNS_RUNNING_D3D_FULL_SCREEN = 3
LOW_BATTERY_PAUSE_PCT = 20
BATTERY_CACHE_TTL_S = 60.0

NON_GAME_FULLSCREEN_ALLOWLIST: frozenset[str] = frozenset({
    "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "vivaldi.exe", "arc.exe",
    "explorer.exe", "code.exe", "windowsterminal.exe", "obsidian.exe",
    "discord.exe", "slack.exe", "powerpnt.exe",
})
MACOS_VIDEO_PLAYER_ALLOWLIST: frozenset[str] = frozenset({"io.mpv", "com.colliderli.iina", "org.videolan.vlc"})


@dataclass(frozen=True)
class PauseVerdict:
    paused: bool
    reason: Literal["ok", "paused_game", "paused_battery"]
    detail: str = ""


@dataclass(frozen=True)
class WinForegroundSnapshot:
    hwnd: int
    exe_name: str
    window_rect: tuple[int, int, int, int]
    monitor_rect: tuple[int, int, int, int]
    is_maximized: bool = False


@dataclass(frozen=True)
class MacForegroundSnapshot:
    bundle_id: str
    bundle_path: str
    is_fullscreen: bool = False
    info_plist: dict[str, Any] | None = None


def _is_test_mode() -> bool:
    return os.environ.get("OPENDIVE_TEST_MODE") == "1"


def _rects_cover_monitor(w: tuple[int, int, int, int], m: tuple[int, int, int, int]) -> bool:
    return m[2] > m[0] and m[3] > m[1] and w[0] <= m[0] and w[1] <= m[1] and w[2] >= m[2] and w[3] >= m[3]


def _probe_win_quns() -> int | None:
    if _is_test_mode() or sys.platform != "win32":
        return None
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        state = ctypes.c_int(0)
        return int(state.value) if int(windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))) == 0 else None
    except Exception:
        return None


def _probe_win_foreground() -> WinForegroundSnapshot | None:
    if _is_test_mode() or sys.platform != "win32":
        return None
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        user32, kernel32 = windll.user32, windll.kernel32
        hwnd = int(user32.GetForegroundWindow())
        if not hwnd:
            return None

        class _Rect(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        class _MonInfo(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("rcMonitor", _Rect), ("rcWork", _Rect), ("dwFlags", ctypes.c_uint)]

        wr, mi = _Rect(), _MonInfo(cbSize=ctypes.sizeof(_MonInfo))
        hmon = user32.MonitorFromWindow(hwnd, 2)
        if not (user32.GetWindowRect(hwnd, ctypes.byref(wr)) and hmon and user32.GetMonitorInfoW(hmon, ctypes.byref(mi))):
            return None
        pid, exe = ctypes.c_ulong(0), ""
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc = kernel32.OpenProcess(0x1000, False, pid.value) if pid.value else 0
        if proc:
            try:
                buf, sz = ctypes.create_unicode_buffer(512), ctypes.c_ulong(512)
                if kernel32.QueryFullProcessImageNameW(proc, 0, buf, ctypes.byref(sz)):
                    exe = buf.value.replace("\\", "/").rsplit("/", 1)[-1]
            finally:
                kernel32.CloseHandle(proc)
        mr = mi.rcMonitor
        return WinForegroundSnapshot(
            hwnd=hwnd, exe_name=exe, is_maximized=bool(user32.IsZoomed(hwnd)),
            window_rect=(int(wr.left), int(wr.top), int(wr.right), int(wr.bottom)),
            monitor_rect=(int(mr.left), int(mr.top), int(mr.right), int(mr.bottom)),
        )
    except Exception:
        return None


def _load_mac_info_plist(bundle_path: str) -> dict[str, Any]:
    if not bundle_path:
        return {}
    try:
        with (Path(bundle_path) / "Contents" / "Info.plist").open("rb") as fh:
            data = plistlib.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _probe_mac_foreground() -> MacForegroundSnapshot | None:
    if _is_test_mode() or sys.platform != "darwin":
        return None
    return None


def _probe_mac_power_iokit() -> tuple[str, int] | None:
    if _is_test_mode() or sys.platform != "darwin":
        return None
    cf: Any = None
    refs: list[Any] = []
    try:
        iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        vp = ctypes.c_void_p
        for fn, args, res in (
            (iokit.IOPSCopyPowerSourcesInfo, [], vp), (iokit.IOPSCopyPowerSourcesList, [vp], vp),
            (iokit.IOPSGetPowerSourceDescription, [vp, vp], vp), (cf.CFArrayGetCount, [vp], ctypes.c_long),
            (cf.CFArrayGetValueAtIndex, [vp, ctypes.c_long], vp), (cf.CFDictionaryGetValue, [vp, vp], vp),
            (cf.CFStringCreateWithCString, [vp, ctypes.c_char_p, ctypes.c_uint32], vp),
            (cf.CFStringGetCString, [vp, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32], ctypes.c_bool),
            (cf.CFNumberGetValue, [vp, ctypes.c_long, vp], ctypes.c_bool), (cf.CFRelease, [vp], None),
        ):
            fn.argtypes, fn.restype = args, res
        info = iokit.IOPSCopyPowerSourcesInfo()
        if not info:
            return None
        refs.append(info)
        sources = iokit.IOPSCopyPowerSourcesList(info)
        if not sources:
            return None
        refs.append(sources)
        if cf.CFArrayGetCount(sources) <= 0:
            return None
        desc = iokit.IOPSGetPowerSourceDescription(info, cf.CFArrayGetValueAtIndex(sources, 0))
        if not desc:
            return None
        k_state = cf.CFStringCreateWithCString(None, b"Power Source State", 0x08000100)
        k_cap = cf.CFStringCreateWithCString(None, b"Current Capacity", 0x08000100)
        refs.extend(r for r in (k_state, k_cap) if r)
        v_state, v_cap = cf.CFDictionaryGetValue(desc, k_state), cf.CFDictionaryGetValue(desc, k_cap)
        buf, cap = ctypes.create_string_buffer(128), ctypes.c_int(0)
        if not (v_state and v_cap and cf.CFStringGetCString(v_state, buf, 128, 0x08000100) and cf.CFNumberGetValue(v_cap, 3, ctypes.byref(cap))):
            return None
        return (buf.value.decode("utf-8", errors="ignore"), int(cap.value))
    except Exception:
        return None
    finally:
        if cf is not None:
            for ref in reversed(refs):
                cf.CFRelease(ref)


def _is_macos_game_plist(plist: dict[str, Any]) -> bool:
    cat = str(plist.get("LSApplicationCategoryType", "") or "").strip().lower()
    return cat.startswith("public.app-category.games") or cat.endswith("-games") or plist.get("LSSupportsGameMode") is True or plist.get("GCSupportsGameMode") is True


class GameAndBatteryGuard:
    """Two-factor fullscreen game guard (Win11 + macOS 26) and 60s-cached macOS battery guard."""

    def __init__(
        self, *, pause_in_games: bool = True, low_battery_pct: int = LOW_BATTERY_PAUSE_PCT,
        battery_cache_ttl_s: float = BATTERY_CACHE_TTL_S, clock_fn: Callable[[], float] = time.monotonic,
        win_quns_fn: Callable[[], int | None] | None = None,
        win_fg_fn: Callable[[], WinForegroundSnapshot | None] | None = None,
        mac_fg_fn: Callable[[], MacForegroundSnapshot | None] | None = None,
        mac_plist_fn: Callable[[str], dict[str, Any]] | None = None,
        mac_power_fn: Callable[[], tuple[str, int] | None] | None = None,
    ) -> None:
        self.pause_in_games, self.low_battery_pct, self.battery_cache_ttl_s = bool(pause_in_games), int(low_battery_pct), float(battery_cache_ttl_s)
        self._clock_fn, self._win_quns_fn, self._win_fg_fn = clock_fn, win_quns_fn, win_fg_fn
        self._mac_fg_fn, self._mac_plist_fn, self._mac_power_fn = mac_fg_fn, mac_plist_fn, mac_power_fn
        self._plist_cache: dict[str, dict[str, Any]] = {}
        self._battery_cache_ts: float | None = None
        self._battery_cache_val: tuple[str, int] | None = None

    def _check_windows_game(self) -> PauseVerdict:
        if not self.pause_in_games:
            return PauseVerdict(False, "ok")
        quns = self._win_quns_fn() if self._win_quns_fn is not None else _probe_win_quns()
        fg = self._win_fg_fn() if self._win_fg_fn is not None else _probe_win_foreground()
        if fg is None:
            return PauseVerdict(False, "ok")
        exe = fg.exe_name.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
        if exe in NON_GAME_FULLSCREEN_ALLOWLIST:
            return PauseVerdict(False, "ok")
        is_d3d = quns == QUNS_RUNNING_D3D_FULL_SCREEN
        if is_d3d or ((not fg.is_maximized) and _rects_cover_monitor(fg.window_rect, fg.monitor_rect)):
            return PauseVerdict(True, "paused_game", f"{exe or 'unknown'}:{'d3d' if is_d3d else 'borderless'}_fullscreen")
        return PauseVerdict(False, "ok")

    def _get_mac_plist(self, fg: MacForegroundSnapshot) -> dict[str, Any]:
        if fg.info_plist is not None:
            return fg.info_plist
        if fg.bundle_path and fg.bundle_path in self._plist_cache:
            return self._plist_cache[fg.bundle_path]
        data = (self._mac_plist_fn or _load_mac_info_plist)(fg.bundle_path) if fg.bundle_path else {}
        if fg.bundle_path:
            self._plist_cache[fg.bundle_path] = data
        return data

    def _check_macos_game(self) -> PauseVerdict:
        if not self.pause_in_games:
            return PauseVerdict(False, "ok")
        fg = self._mac_fg_fn() if self._mac_fg_fn is not None else _probe_mac_foreground()
        if fg is None or not fg.is_fullscreen:
            return PauseVerdict(False, "ok")
        bid = fg.bundle_id.strip().lower()
        if bid in MACOS_VIDEO_PLAYER_ALLOWLIST or not _is_macos_game_plist(self._get_mac_plist(fg)):
            return PauseVerdict(False, "ok")
        return PauseVerdict(True, "paused_game", f"{bid or fg.bundle_path}:macos_game")

    def _check_macos_battery(self) -> PauseVerdict:
        if self.low_battery_pct <= 0:
            return PauseVerdict(False, "ok")
        now = self._clock_fn()
        if self._battery_cache_ts is None or (now - self._battery_cache_ts) >= self.battery_cache_ttl_s:
            self._battery_cache_val = (self._mac_power_fn or _probe_mac_power_iokit)()
            self._battery_cache_ts = now
        if self._battery_cache_val is None:
            return PauseVerdict(False, "ok")
        state, capacity = self._battery_cache_val
        if state == "Battery Power" and capacity < self.low_battery_pct:
            return PauseVerdict(True, "paused_battery", f"battery_{capacity}pct")
        return PauseVerdict(False, "ok")

    def should_pause(self, *, platform_override: str | None = None) -> PauseVerdict:
        plat = (platform_override or sys.platform).lower()
        if plat.startswith("win"):
            return self._check_windows_game()
        if plat == "darwin":
            game_verdict = self._check_macos_game()
            return game_verdict if game_verdict.paused else self._check_macos_battery()
        return PauseVerdict(False, "ok")
