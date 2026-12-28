"""Cross-platform open browser-tab & window finder/switcher (Windows UIA, macOS AppleScript, Linux)."""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import os
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from xml.parsers.expat import ExpatError

from opendive_os.base import AdapterResult

_WINDOWS_UIA_TAB_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class WinFocus {
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr hWnd);
}
"@

$needle = ($env:OPENDIVE_TAB_QUERY).Trim().ToLowerInvariant()
if (-not $needle) { exit 2 }

$root = [System.Windows.Automation.AutomationElement]::RootElement
$winCond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::Window
)
$tabCond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::TabItem
)

$browserProcs = @('chrome','msedge','brave','firefox','opera','vivaldi','arc','thorium','chromium')
$windows = $root.FindAll([System.Windows.Automation.TreeScope]::Children, $winCond)

# Pass 1: Search TabItem controls inside all open browser windows.
foreach ($w in $windows) {
    $pidVal = $w.Current.ProcessId
    $procName = ''
    try { $procName = (Get-Process -Id $pidVal).ProcessName.ToLowerInvariant() } catch {}
    if ($browserProcs -notcontains $procName) { continue }

    $tabs = $w.FindAll([System.Windows.Automation.TreeScope]::Descendants, $tabCond)
    foreach ($t in $tabs) {
        $name = [string]$t.Current.Name
        if ($name -and $name.ToLowerInvariant().Contains($needle)) {
            $hwnd = [IntPtr]$w.Current.NativeWindowHandle
            if ($hwnd -ne [IntPtr]::Zero) {
                if ([WinFocus]::IsIconic($hwnd)) { [void][WinFocus]::ShowWindow($hwnd, 9) }
                [void][WinFocus]::SetForegroundWindow($hwnd)
            }
            $selPat = $null
            if ($t.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$selPat)) {
                $selPat.Select()
            } else {
                $invPat = $null
                if ($t.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$invPat)) {
                    $invPat.Invoke()
                }
            }
            Write-Output "TAB:$name"
            exit 0
        }
    }
}

# Pass 2: Match any visible top-level window title containing the query.
foreach ($w in $windows) {
    $wName = [string]$w.Current.Name
    if ($wName -and $wName.ToLowerInvariant().Contains($needle)) {
        $hwnd = [IntPtr]$w.Current.NativeWindowHandle
        if ($hwnd -ne [IntPtr]::Zero) {
            if ([WinFocus]::IsIconic($hwnd)) { [void][WinFocus]::ShowWindow($hwnd, 9) }
            [void][WinFocus]::SetForegroundWindow($hwnd)
            Write-Output "WIN:$wName"
            exit 0
        }
    }
}
exit 1
"""

_MACOS_TAB_APPLESCRIPT = r"""
on run argv
  set needle to item 1 of argv
  set preferOther to "0"
  if (count of argv) >= 2 then set preferOther to item 2 of argv
  set chromiumApps to {"Brave Browser", "Google Chrome", "Microsoft Edge", "Arc"}
  repeat with appName in chromiumApps
    if application appName is running then
      tell application appName
        set fallbackW to missing value
        set fallbackIdx to 0
        set fallbackTitle to ""
        repeat with w in windows
          set curIdx to active tab index of w
          set idx to 1
          repeat with t in tabs of w
            set ttl to (title of t as text) & " " & (URL of t as text)
            if ttl contains needle then
              if idx is not curIdx then
                set active tab index of w to idx
                set index of w to 1
                activate
                return "TAB:" & (title of t as text)
              else if fallbackIdx is 0 then
                set fallbackW to w
                set fallbackIdx to idx
                set fallbackTitle to (title of t as text)
              end if
            end if
            set idx to idx + 1
          end repeat
        end repeat
        if fallbackIdx > 0 and preferOther is not "1" then
          set active tab index of fallbackW to fallbackIdx
          set index of fallbackW to 1
          activate
          return "TAB:" & fallbackTitle
        end if
      end tell
    end if
  end repeat
  if application "Safari" is running then
    tell application "Safari"
      repeat with w in windows
        set curTab to current tab of w
        repeat with t in tabs of w
          set ttl to (name of t as text) & " " & (URL of t as text)
          if ttl contains needle then
            if (preferOther is not "1") or (t is not curTab) then
              set current tab of w to t
              set index of w to 1
              activate
              return "TAB:" & (name of t as text)
            end if
          end if
        end repeat
      end repeat
    end tell
  end if
  return ""
end run
"""

_MACOS_STEP_TAB_APPLESCRIPT = r"""
on run argv
  set dir to item 1 of argv
  set chromiumApps to {"Brave Browser", "Google Chrome", "Microsoft Edge", "Arc"}
  repeat with appName in chromiumApps
    if application appName is running then
      tell application appName
        if (count of windows) > 0 then
          set w to front window
          set n to count of tabs of w
          if n > 1 then
            set cur to active tab index of w
            if dir is "prev" then
              set nxt to ((cur - 2 + n) mod n) + 1
            else
              set nxt to (cur mod n) + 1
            end if
            set active tab index of w to nxt
            set index of w to 1
            activate
            return "TAB:" & (title of (tab nxt of w) as text)
          end if
        end if
      end tell
    end if
  end repeat
  if application "Safari" is running then
    tell application "Safari"
      if (count of windows) > 0 then
        set w to front window
        set n to count of tabs of w
        if n > 1 then
          set cur to index of current tab of w
          if dir is "prev" then
            set nxt to ((cur - 2 + n) mod n) + 1
          else
            set nxt to (cur mod n) + 1
          end if
          set current tab of w to tab nxt of w
          set index of w to 1
          activate
          return "TAB:" & (name of (tab nxt of w) as text)
        end if
      end if
    end tell
  end if
  return ""
end run
"""


def step_browser_tab(direction: str = "next", *, timeout_s: float = 3.0) -> AdapterResult:
    """Switch to the next or previous tab in the active browser window (native macOS AppleScript / Windows hotkey)."""
    step_dir = "prev" if direction.strip().lower().startswith("prev") else "next"
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["osascript", "-e", _MACOS_STEP_TAB_APPLESCRIPT, step_dir],
                capture_output=True, text=True, timeout=timeout_s, check=False,
            )
            out = proc.stdout.strip()
            if proc.returncode == 0 and out.startswith("TAB:"):
                return AdapterResult(ok=True, code="ok", message=f"Switched to {out[4:].strip()}")
        except (OSError, subprocess.SubprocessError) as exc:
            return AdapterResult(ok=False, code="tab_step_error", message=f"Tab step failed: {exc}")
        return AdapterResult(ok=False, code="tab_step_unavailable", message="No multi-tab browser window found")
    return send_viewport_shortcut("prev_tab" if step_dir == "prev" else "next_tab")


def focus_browser_tab(query: str, *, prefer_other: bool = False, timeout_s: float = 5.0) -> AdapterResult:
    """Find and focus an already-open browser tab (or window) matching ``query`` across the screen."""
    cleaned = query.strip()
    if not cleaned:
        return AdapterResult(ok=False, code="invalid_query", message="Empty tab query")

    if sys.platform == "win32":
        env = dict(os.environ)
        env["OPENDIVE_TAB_QUERY"] = cleaned
        kwargs: dict[str, object] = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "env": env,
            "timeout": timeout_s,
            "check": False,
        }
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", _WINDOWS_UIA_TAB_SCRIPT],
                **kwargs,  # type: ignore[call-overload]
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return AdapterResult(ok=False, code="tab_focus_error", message=f"Tab lookup failed: {exc}")
        out = proc.stdout.strip()
        if proc.returncode == 0 and out:
            label = out.split(":", 1)[1].strip() if ":" in out else out
            return AdapterResult(ok=True, code="ok", message=f"Switched to {label}")
        return AdapterResult(ok=False, code="tab_not_found", message=f"No open tab or window matching '{cleaned}'")

    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["osascript", "-e", _MACOS_TAB_APPLESCRIPT, cleaned, "1" if prefer_other else "0"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            out = proc.stdout.strip()
            if proc.returncode == 0 and out.startswith("TAB:"):
                return AdapterResult(ok=True, code="ok", message=f"Switched to {out[4:].strip()}")
        except (OSError, subprocess.SubprocessError) as exc:
            return AdapterResult(ok=False, code="tab_focus_error", message=f"Tab lookup failed: {exc}")
        return AdapterResult(ok=False, code="tab_not_found", message=f"No open tab matching '{cleaned}'")

    if shutil.which("wmctrl"):
        proc = subprocess.run(["wmctrl", "-a", cleaned], capture_output=True, text=True, timeout=timeout_s, check=False)
        if proc.returncode == 0:
            return AdapterResult(ok=True, code="ok", message=f"Switched to window matching '{cleaned}'")
    return AdapterResult(ok=False, code="tab_not_found", message=f"No open tab or window matching '{cleaned}'")


def scroll_viewport(direction: str = "down", amount: int = 960) -> AdapterResult:
    """Instant native OS mouse-wheel scroll (multi-tick so Chromium/Electron never clamps to 5 mm)."""
    down = direction.strip().lower() != "up"
    abs_amt = max(120, abs(int(amount)))
    # Send discrete WHEEL_DELTA (120) ticks spaced ~12 ms apart because Chromium/Edge/Electron
    # clamp single huge mouse_event deltas down to ~1 notch (~5 mm).
    ticks = max(1, min(30, round(abs_amt / 120)))
    tick_delta = -120 if down else 120

    if sys.platform == "win32":
        try:
            user32, tag = ctypes.windll.user32, ctypes.c_size_t(0x4F444956)  # type: ignore[attr-defined]
            mouseeventf_wheel = 0x0800
            for idx in range(ticks):
                user32.mouse_event(mouseeventf_wheel, 0, 0, tick_delta, tag)
                if idx + 1 < ticks:
                    time.sleep(0.012)
            return AdapterResult(ok=True, code="ok", message=f"Scrolled {'down' if down else 'up'} ({ticks} ticks)")
        except Exception as exc:
            return AdapterResult(ok=False, code="scroll_error", message=f"Scroll failed: {exc}")

    if sys.platform == "darwin":
        try:
            from opendive_os.macos_input import make_macos_event_source, stamp_macos_event

            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            create = cg.CGEventCreateScrollWheelEvent
            create.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32]
            create.restype = ctypes.c_void_p
            post = cg.CGEventPost
            post.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            release = cf.CFRelease
            release.argtypes = [ctypes.c_void_p]
            src = make_macos_event_source()
            lines = -max(3, ticks * 2) if down else max(3, ticks * 2)
            try:
                ev = create(src, 1, 1, lines)
                if ev:
                    stamp_macos_event(ev)
                    post(0, ev)
                    release(ev)
                    return AdapterResult(ok=True, code="ok", message=f"Scrolled {'down' if down else 'up'}")
            finally:
                if src:
                    release(src)
        except Exception as exc:
            return AdapterResult(ok=False, code="scroll_error", message=f"Scroll failed: {exc}")

    if shutil.which("xdotool"):
        btn = "5" if down else "4"
        try:
            res = subprocess.run(["xdotool", "click", "--repeat", str(ticks), "--", btn], check=False, timeout=2.0)
            if res.returncode == 0:
                return AdapterResult(ok=True, code="ok", message=f"Scrolled {'down' if down else 'up'}")
            return AdapterResult(ok=False, code="scroll_error", message=f"xdotool exited with {res.returncode}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            return AdapterResult(ok=False, code="scroll_error", message=f"Scroll failed: {exc}")
    return AdapterResult(ok=False, code="scroll_unavailable", message="No scroll backend available")


def send_viewport_shortcut(command: str) -> AdapterResult:
    """Instant native OS keyboard shortcut for next_tab / prev_tab / zoom_in / zoom_out."""
    key_map_win = {
        "next_tab": (0x11, None, 0x09),        # Ctrl+Tab
        "prev_tab": (0x11, 0x10, 0x09),        # Ctrl+Shift+Tab
        "zoom_in": (0x11, None, 0xBB),         # Ctrl+=
        "zoom_out": (0x11, None, 0xBD),        # Ctrl+-
    }
    if sys.platform == "win32" and command in key_map_win:
        try:
            user32, tag = ctypes.windll.user32, ctypes.c_size_t(0x4F444956)  # type: ignore[attr-defined]
            keyup = 0x0002
            mod1, mod2, vk = key_map_win[command]
            pressed: list[int] = []
            try:
                for code in (mod1, mod2, vk):
                    if code is not None:
                        user32.keybd_event(code, 0, 0, tag)
                        pressed.append(code)
            finally:
                for code in reversed(pressed):
                    user32.keybd_event(code, 0, keyup, tag)
            return AdapterResult(ok=True, code="ok", message=f"Ran {command.replace('_', ' ')}")
        except Exception as exc:
            return AdapterResult(ok=False, code="shortcut_error", message=f"Shortcut failed: {exc}")
    return AdapterResult(ok=False, code="shortcut_unavailable", message=f"Unsupported shortcut: {command}")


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
    """Return regular GUI macOS app names via zero-TCC ``NSWorkspace.runningApplications``."""
    if sys.platform != "darwin":
        return []
    rt = _load_objc_runtime()
    if rt is None:
        return []
    objc, cls, sel = rt
    try:
        msg_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_ulong = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_idx = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(("objc_msgSend", objc))
        msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        ws = msg_id(cls("NSWorkspace"), sel("sharedWorkspace"))
        apps = msg_id(ws, sel("runningApplications")) if ws else None
        if not apps:
            return []
        names: list[str] = []
        seen: set[str] = set()
        for i in range(int(msg_ulong(apps, sel("count")))):
            app = msg_idx(apps, sel("objectAtIndex:"), i)
            if not app or int(msg_long(app, sel("activationPolicy"))) != 0:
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
        arr = cg.CGWindowListCopyWindowInfo(17, 0)  # OnScreenOnly | ExcludeDesktopElements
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
            rank = 0
            if want_bid and bid.lower() == want_bid:
                rank = 4
            elif want_name_l and name.lower() == want_name_l:
                rank = 3
            elif want_name_l and (want_name_l in name.lower() or name.lower() in want_name_l):
                rank = 2
            elif want_name_l and bid and want_name_l in bid.lower():
                rank = 1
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
        # NSApplicationActivateAllWindows (1) | NSApplicationActivateIgnoringOtherApps (2) = 3
        msg_act(target_app, sel("activateWithOptions:"), 3)
        return resolved
    except Exception:
        return None


def surface_macos_browser(bundle_id: str | None = None) -> None:
    """Bring the default macOS browser to the front in ~15 ms (only spawns ``open -b`` if window is hidden/closed)."""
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
    """Activate a macOS app in ~15 ms via AppKit, falling back to ``open -b/-a`` only if no visible window exists."""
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


__all__ = [
    "activate_macos_running_app",
    "focus_browser_tab",
    "frontmost_macos_app_name",
    "list_running_macos_apps",
    "macos_visible_window_pids",
    "resolve_default_browser_bundle_id",
    "scroll_viewport",
    "send_viewport_shortcut",
    "step_browser_tab",
    "surface_macos_app",
    "surface_macos_browser",
]
