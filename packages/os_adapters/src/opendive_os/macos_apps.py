"""macOS AppKit/CoreGraphics running-app activation and bundle discovery helpers."""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import os
import plistlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from xml.parsers.expat import ExpatError

_KNOWN_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "brave browser": ("brave",),
    "visual studio code": ("vscode", "code", "vs code"),
    "google chrome": ("chrome",),
    "microsoft edge": ("edge",),
    "microsoft word": ("word",),
    "microsoft excel": ("excel",),
    "microsoft powerpoint": ("powerpoint",),
    "microsoft teams": ("teams",),
    "system settings": ("settings", "preferences", "system preferences", "control panel"),
    "activity monitor": ("activity", "task manager"),
    "notes": ("notepad", "note pad", "apple notes"),
    "textedit": ("notepad", "note pad", "text editor"),
    "terminal": ("command prompt", "cmd", "powershell"),
    "screenshot": ("snipping tool",),
    "sublime text": ("sublime",),
    "intellij idea": ("intellij", "idea"),
    "android studio": ("android",),
    "docker desktop": ("docker",),
    "iterm": ("iterm2",),
    "iterm2": ("iterm",),
    "1password": ("onepassword",),
}

_REVERSE_MACOS_APP_ALIASES: dict[str, str] = {
    alias.lower(): canonical.title()
    for canonical, aliases in _KNOWN_APP_ALIASES.items()
    for alias in aliases
}
_REVERSE_MACOS_APP_ALIASES.update({
    "vscode": "Visual Studio Code",
    "code": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "notepad": "Notes",
    "note pad": "Notes",
    "textedit": "TextEdit",
    "iterm": "iTerm",
    "iterm2": "iTerm",
    "1password": "1Password",
    "onepassword": "1Password",
})


def _resolve_macos_app_name(target: str) -> str:
    if "/" in target or target.startswith("~"):
        return target
    return _REVERSE_MACOS_APP_ALIASES.get(target.strip().lower(), target)


def _derive_aliases(display_name: str, bundle_stem: str, bundle_name: str | None) -> tuple[str, ...]:
    """Build deduplicated lowercase aliases for a macOS application bundle."""
    canonical = display_name.strip().lower()
    candidates: list[str] = list(_KNOWN_APP_ALIASES.get(canonical, ()))
    for suffix in (" browser", " desktop"):
        if canonical.endswith(suffix) and (trimmed := canonical[: -len(suffix)].strip()):
            candidates.append(trimmed)
    if canonical.startswith("google ") and (trimmed := canonical[len("google ") :].strip()):
        candidates.append(trimmed)
    for extra in (bundle_stem, bundle_name):
        if extra and (norm_extra := extra.strip().lower()) and norm_extra != canonical:
            candidates.append(norm_extra)
    seen: set[str] = {canonical}
    aliases: list[str] = []
    for candidate in candidates:
        norm = candidate.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            aliases.append(norm)
    return tuple(aliases)


def _default_app_dirs() -> tuple[Path, ...]:
    return (Path("/Applications"), Path("/System/Applications"), Path("/System/Applications/Utilities"), Path.home() / "Applications")


def _read_bundle_plist(bundle_path: str) -> tuple[str | None, str | None, str | None]:
    """Return ``(bundle_id, display_name, bundle_name)`` from ``Contents/Info.plist``."""
    plist_path = os.path.join(bundle_path, "Contents", "Info.plist")
    try:
        with open(plist_path, "rb") as handle:
            raw_plist = plistlib.loads(handle.read())
    except (OSError, plistlib.InvalidFileException, ExpatError, ValueError):
        return None, None, None
    if not isinstance(raw_plist, dict):
        return None, None, None

    def _clean(key: str) -> str | None:
        val = raw_plist.get(key)
        return val.strip() if isinstance(val, str) and val.strip() else None

    return _clean("CFBundleIdentifier"), _clean("CFBundleDisplayName"), _clean("CFBundleName")


def resolve_default_browser_bundle_id(home: Path | None = None) -> str:
    """Resolve macOS default ``https`` browser bundle ID from LaunchServices."""
    plist_path = (
        (home or Path.home())
        / "Library/Preferences/com.apple.LaunchServices/com.apple.launchservices.secure.plist"
    )
    try:
        raw = plistlib.loads(plist_path.read_bytes())
        handlers = raw.get("LSHandlers", ()) if isinstance(raw, dict) else ()
        for scheme in ("https", "http"):
            for handler in handlers:
                if not isinstance(handler, dict):
                    continue
                if str(handler.get("LSHandlerURLScheme", "")).lower() == scheme:
                    role = handler.get("LSHandlerRoleAll")
                    if isinstance(role, str) and role.strip():
                        return role.strip()
    except (OSError, plistlib.InvalidFileException, ExpatError, ValueError):
        pass
    return "com.apple.Safari"


def _load_objc_runtime() -> tuple[Any, Any, Any] | None:
    if sys.platform != "darwin":
        return None
    try:
        lib_path = ctypes.util.find_library("objc")
        if not lib_path:
            return None
        objc = ctypes.cdll.LoadLibrary(lib_path)
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/AppKit.framework/AppKit")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        return (objc, lambda s: objc.objc_getClass(s.encode()), lambda s: objc.sel_registerName(s.encode()))
    except OSError:
        return None


def frontmost_macos_app_name() -> str:
    """Return the live frontmost macOS app name via zero-TCC AppKit ``NSWorkspace``."""
    rt = _load_objc_runtime()
    if rt is None:
        return ""
    objc, cls, sel = rt
    try:
        msg_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        ws = msg_id(cls("NSWorkspace"), sel("sharedWorkspace"))
        front = msg_id(ws, sel("frontmostApplication")) if ws else None
        ns_name = msg_id(front, sel("localizedName")) if front else None
        raw = msg_cstr(ns_name, sel("UTF8String")) if ns_name else None
        return raw.decode("utf-8", "ignore").strip() if raw else ""
    except Exception:
        return ""


def list_running_macos_apps() -> list[str]:
    """Return GUI macOS apps with visible windows (frontmost first) via zero-TCC AppKit + CGWindowList."""
    if sys.platform != "darwin" or (rt := _load_objc_runtime()) is None:
        return []
    objc, cls, sel = rt
    try:
        msg_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_ulong = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_int = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_idx = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(("objc_msgSend", objc))
        msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        ws = msg_id(cls("NSWorkspace"), sel("sharedWorkspace"))
        apps = msg_id(ws, sel("runningApplications")) if ws else None
        if not apps:
            return []
        vis_pids = macos_visible_window_pids()
        front = frontmost_macos_app_name()
        names: list[str] = []
        seen: set[str] = set()
        if front and "opendive" not in front.lower():
            names.append(front)
            seen.add(front.lower())
        for i in range(int(msg_ulong(apps, sel("count")))):
            app = msg_idx(apps, sel("objectAtIndex:"), i)
            if not app or int(msg_long(app, sel("activationPolicy"))) != 0:
                continue
            pid = int(msg_int(app, sel("processIdentifier")))
            if vis_pids and pid not in vis_pids:
                continue
            ns_name = msg_id(app, sel("localizedName"))
            name = (msg_cstr(ns_name, sel("UTF8String")) or b"").decode("utf-8", "ignore").strip() if ns_name else ""
            if name and "opendive" not in name.lower() and name.lower() not in seen:
                seen.add(name.lower())
                names.append(name)
        return names
    except Exception:
        return []


def macos_visible_window_pids() -> set[int]:
    """Return PIDs owning at least one visible layer-0 desktop window (zero TCC)."""
    if sys.platform != "darwin":
        return set()
    try:
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cg.CGWindowListCopyWindowInfo.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        cg.CGWindowListCopyWindowInfo.restype = ctypes.c_void_p
        cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
        cf.CFArrayGetCount.restype = ctypes.c_long
        cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
        cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
        cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cf.CFDictionaryGetValue.restype = ctypes.c_void_p
        cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        cf.CFNumberGetValue.restype = ctypes.c_bool
        cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        k_pid = cf.CFStringCreateWithCString(None, b"kCGWindowOwnerPID", 0x08000100)
        k_layer = cf.CFStringCreateWithCString(None, b"kCGWindowLayer", 0x08000100)
        arr = cg.CGWindowListCopyWindowInfo(17, 0)
        pids: set[int] = set()
        if arr:
            for i in range(int(cf.CFArrayGetCount(arr))):
                d = cf.CFArrayGetValueAtIndex(arr, i)
                p_ref, l_ref = cf.CFDictionaryGetValue(d, k_pid), cf.CFDictionaryGetValue(d, k_layer)
                pv, lv = ctypes.c_int32(0), ctypes.c_int32(0)
                if p_ref and l_ref and cf.CFNumberGetValue(p_ref, 3, ctypes.byref(pv)) and cf.CFNumberGetValue(l_ref, 3, ctypes.byref(lv)) and lv.value == 0:
                    pids.add(int(pv.value))
            cf.CFRelease(arr)
        if k_pid:
            cf.CFRelease(k_pid)
        if k_layer:
            cf.CFRelease(k_layer)
        return pids
    except Exception:
        return set()


def _app_name_word_match(want_l: str, name_l: str) -> bool:
    """Match running app names on word/prefix boundaries so 'Maps' never matches 'Google Maps' or 'Chrome'->'Home'."""
    if not want_l or not name_l:
        return False
    if len(want_l) >= 3 and (name_l.startswith(want_l + " ") or re.search(rf"\b{re.escape(want_l)}\b", name_l)):
        return True
    return len(name_l) >= 4 and (len(name_l) / max(1, len(want_l))) >= 0.6 and bool(re.search(rf"\b{re.escape(name_l)}\b", want_l))


def activate_macos_running_app(
    *, bundle_id: str | None = None, app_name: str | None = None, require_visible_window: bool = False
) -> str | None:
    """Case-insensitively unhide and activate a regular GUI macOS app via zero-TCC AppKit."""
    rt = _load_objc_runtime()
    if rt is None:
        return None
    want_bid = (bundle_id or "").strip().lower()
    want_name = (app_name or "").strip()
    if want_name.lower().endswith(".app"):
        want_name = Path(want_name).stem
    want_name_l = want_name.lower()
    if not want_bid and not want_name_l:
        return None
    objc, cls, sel = rt
    try:
        msg_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_ulong = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_int = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_idx = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(("objc_msgSend", objc))
        msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_act = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(("objc_msgSend", objc))
        ws = msg_id(cls("NSWorkspace"), sel("sharedWorkspace"))
        apps = msg_id(ws, sel("runningApplications")) if ws else None
        if not apps:
            return None
        best: tuple[int, Any, str, int, str] | None = None
        for i in range(int(msg_ulong(apps, sel("count")))):
            app = msg_idx(apps, sel("objectAtIndex:"), i)
            if not app or int(msg_long(app, sel("activationPolicy"))) != 0:
                continue
            ns_bid, ns_name = msg_id(app, sel("bundleIdentifier")), msg_id(app, sel("localizedName"))
            bid = (msg_cstr(ns_bid, sel("UTF8String")) or b"").decode("utf-8", "ignore").strip() if ns_bid else ""
            name = (msg_cstr(ns_name, sel("UTF8String")) or b"").decode("utf-8", "ignore").strip() if ns_name else ""
            rank = (
                4 if (want_bid and bid.lower() == want_bid)
                else 3 if (want_name_l and name.lower() == want_name_l)
                else 2 if (want_name_l and _app_name_word_match(want_name_l, name.lower()))
                else 1 if (want_name_l and len(want_name_l) >= 4 and bid and want_name_l in bid.lower().split("."))
                else 0
            )
            if rank > 0 and (best is None or rank > best[0]):
                pid = int(msg_int(app, sel("processIdentifier")))
                ns_url = msg_id(app, sel("bundleURL"))
                ns_path = msg_id(ns_url, sel("path")) if ns_url else None
                bpath = (msg_cstr(ns_path, sel("UTF8String")) or b"").decode("utf-8", "ignore").strip() if ns_path else ""
                best = (rank, app, bid or name, pid, bpath)
        if best is None:
            return None
        _, target_app, resolved, pid, bpath = best
        if require_visible_window and "steamapps" not in bpath.lower():
            vis_pids = macos_visible_window_pids()
            if vis_pids and pid not in vis_pids:
                return None
        msg_bool(target_app, sel("unhide"))
        msg_act(target_app, sel("activateWithOptions:"), 3)
        return resolved
    except Exception:
        return None


def surface_macos_browser(bundle_id: str | None = None) -> None:
    """Bring the default macOS browser to the front in ~15 ms (spawns ``open -b`` only if hidden/closed)."""
    if sys.platform != "darwin":
        return
    bid = (bundle_id or resolve_default_browser_bundle_id()).strip()
    if not bid or any(ch in bid for ch in ('"', "\\", "\n", "\r", "\x00")):
        return
    with contextlib.suppress(TypeError):
        if activate_macos_running_app(bundle_id=bid, require_visible_window=True) is not None:
            return
    real_bid = activate_macos_running_app(bundle_id=bid) or bid
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(["open", "-b", real_bid], capture_output=True, text=True, check=False, timeout=1.5)
    activate_macos_running_app(bundle_id=real_bid)


def surface_macos_app(app_name: str) -> None:
    """Activate a macOS app in ~15 ms via AppKit, falling back to ``open -b/-a`` if no visible window exists."""
    if sys.platform != "darwin":
        return
    cleaned = app_name.strip()
    if not cleaned or any(ch in cleaned for ch in ('"', "\\", "\n", "\r", "\x00")):
        return
    stem = Path(cleaned).stem if cleaned.lower().endswith(".app") else cleaned
    with contextlib.suppress(TypeError):
        if activate_macos_running_app(app_name=stem, require_visible_window=True) is not None:
            return
    real_id = activate_macos_running_app(app_name=stem)
    if real_id and "." in real_id:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(["open", "-b", real_id], capture_output=True, text=True, check=False, timeout=1.5)
        activate_macos_running_app(bundle_id=real_id)
    elif not cleaned.startswith("~") and "/" not in cleaned:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(["open", "-a", cleaned], capture_output=True, text=True, check=False, timeout=1.5)
        activate_macos_running_app(app_name=stem)
