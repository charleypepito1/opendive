"""Cross-platform open browser-tab & window finder/switcher (Windows UIA, macOS AppleScript, Linux)."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import time

from opendive_os.base import AdapterResult
from opendive_os.macos_apps import (
    _load_objc_runtime,
    activate_macos_running_app,
    frontmost_macos_app_name,
    list_running_macos_apps,
    macos_visible_window_pids,
    resolve_default_browser_bundle_id,
    surface_macos_app,
    surface_macos_browser,
)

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


__all__ = [
    "_load_objc_runtime",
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
