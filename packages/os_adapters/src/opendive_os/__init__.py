"""Cross-platform OS adapter package and platform factory."""

from __future__ import annotations

import sys

from opendive_os.base import (
    ActiveWindowInfo,
    AdapterResult,
    AppEntry,
    MediaCommand,
    OSAdapter,
    VolumeCommand,
    WindowCommand,
)
from opendive_os.tab_switcher import focus_browser_tab


def get_os_adapter(platform_override: str | None = None) -> OSAdapter:
    """Return the native OSAdapter for the current (or overridden) platform."""
    plat = (platform_override or sys.platform).lower()
    if plat.startswith("darwin"):
        from opendive_os.macos import MacOSAdapter

        return MacOSAdapter()
    if plat.startswith(("win32", "cygwin", "windows")):
        from opendive_os.windows import WindowsAdapter

        return WindowsAdapter()
    from opendive_os.linux import LinuxAdapter

    return LinuxAdapter()


__all__ = [
    "ActiveWindowInfo",
    "AdapterResult",
    "AppEntry",
    "MediaCommand",
    "OSAdapter",
    "VolumeCommand",
    "WindowCommand",
    "focus_browser_tab",
    "get_os_adapter",
]
