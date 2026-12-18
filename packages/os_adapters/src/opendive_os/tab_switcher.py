"""Cross-platform open browser-tab & window finder/switcher (Windows UIA, macOS AppleScript, Linux)."""

from __future__ import annotations

import contextlib
import ctypes
import os
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path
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
  set lowerNeedle to do shell script "printf %s " & quoted form of needle & " | tr '[:upper:]' '[:lower:]'"
  set chromiumApps to {"Google Chrome", "Brave Browser", "Microsoft Edge", "Arc"}
  repeat with appName in chromiumApps
    if application appName is running then
      tell application appName
        repeat with w in windows
          set idx to 1
          repeat with t in tabs of w
            set ttl to (title of t as text) & " " & (URL of t as text)
            set low to do shell script "printf %s " & quoted form of ttl & " | tr '[:upper:]' '[:lower:]'"
            if low contains lowerNeedle then
              set active tab index of w to idx
              set index of w to 1
              activate
              return "TAB:" & (title of t as text)
            end if
            set idx to idx + 1
          end repeat
        end repeat
      end tell
    end if
  end repeat
  if application "Safari" is running then
    tell application "Safari"
      repeat with w in windows
        repeat with t in tabs of w
          set ttl to (name of t as text) & " " & (URL of t as text)
          set low to do shell script "printf %s " & quoted form of ttl & " | tr '[:upper:]' '[:lower:]'"
          if low contains lowerNeedle then
            set current tab of w to t
            set index of w to 1
            activate
            return "TAB:" & (name of t as text)
          end if
        end repeat
      end repeat
    end tell
  end if
  return ""
end run
"""


def focus_browser_tab(query: str, *, timeout_s: float = 5.0) -> AdapterResult:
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
                ["osascript", "-e", _MACOS_TAB_APPLESCRIPT, cleaned],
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
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            create = cg.CGEventCreateScrollWheelEvent
            create.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32]
            create.restype = ctypes.c_void_p
            post = cg.CGEventPost
            post.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            release = cf.CFRelease
            release.argtypes = [ctypes.c_void_p]
            lines = -max(3, ticks * 2) if down else max(3, ticks * 2)
            ev = create(None, 1, 1, lines)
            if ev:
                post(0, ev)
                release(ev)
                return AdapterResult(ok=True, code="ok", message=f"Scrolled {'down' if down else 'up'}")
        except Exception as exc:
            return AdapterResult(ok=False, code="scroll_error", message=f"Scroll failed: {exc}")

    if shutil.which("xdotool"):
        btn = "5" if down else "4"
        subprocess.run(["xdotool", "click", "--repeat", str(ticks), btn], check=False, timeout=2.0)
        return AdapterResult(ok=True, code="ok", message=f"Scrolled {'down' if down else 'up'}")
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
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            keyup = 0x0002
            mod1, mod2, vk = key_map_win[command]
            user32.keybd_event(mod1, 0, 0, 0)
            if mod2:
                user32.keybd_event(mod2, 0, 0, 0)
            user32.keybd_event(vk, 0, 0, 0)
            user32.keybd_event(vk, 0, keyup, 0)
            if mod2:
                user32.keybd_event(mod2, 0, keyup, 0)
            user32.keybd_event(mod1, 0, keyup, 0)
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


def surface_macos_browser(bundle_id: str | None = None) -> None:
    """Bring the default macOS browser to the front and unminimize any minimized window."""
    if sys.platform != "darwin":
        return
    bid = (bundle_id or resolve_default_browser_bundle_id()).strip()
    if not bid or any(ch in bid for ch in ('"', "\\", "\n", "\r", "\x00")):
        return
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(["open", "-b", bid], capture_output=True, text=True, check=False, timeout=3.0)
    script = (
        f'tell application id "{bid}"\n'
        "  activate\n"
        "  try\n"
        "    repeat with w in windows\n"
        "      if minimized of w is true then set minimized of w to false\n"
        "    end repeat\n"
        "  end try\n"
        "end tell"
    )
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False, timeout=2.0)


def surface_macos_app(app_name: str) -> None:
    """Activate and unminimize a macOS app by name after ``open -a``."""
    if sys.platform != "darwin":
        return
    cleaned = app_name.strip()
    if not cleaned or "/" in cleaned or cleaned.startswith("~") or any(ch in cleaned for ch in ('"', "\\", "\n", "\r", "\x00")):
        return
    script = (
        f'tell application "{cleaned}"\n'
        "  activate\n"
        "  try\n"
        "    repeat with w in windows\n"
        "      if minimized of w is true then set minimized of w to false\n"
        "    end repeat\n"
        "  end try\n"
        "end tell"
    )
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False, timeout=2.0)


__all__ = [
    "focus_browser_tab",
    "resolve_default_browser_bundle_id",
    "scroll_viewport",
    "send_viewport_shortcut",
    "surface_macos_app",
    "surface_macos_browser",
]
