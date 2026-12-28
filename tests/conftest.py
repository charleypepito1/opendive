"""Global pytest isolation guard: unit tests must NEVER switch tabs, focus apps, or click the host desktop."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from typing import Any

import pytest

_BLOCKED_DESKTOP_BINS = frozenset({
    "osascript",
    "open",
    "xdotool",
    "wmctrl",
    "screencapture",
    "pbcopy",
    "pbpaste",
})


def _extract_bin(cmd: Any) -> str:
    if isinstance(cmd, str):
        parts = cmd.strip().split()
        raw = parts[0] if parts else ""
    elif isinstance(cmd, Sequence) and cmd:
        raw = str(cmd[0])
    else:
        return ""
    return os.path.basename(raw).lower()


@pytest.fixture(autouse=True)
def _block_host_desktop_mutations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard-block any unmocked OS desktop mutation (tab switch, app focus, AppleScript, open)."""
    real_run = subprocess.run

    def _guarded_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        bin_name = _extract_bin(cmd)
        if bin_name in _BLOCKED_DESKTOP_BINS:
            raise AssertionError(
                f"Unit test attempted real host desktop command {cmd!r}. "
                "Mock the OS adapter / tab_switcher / subprocess.run instead."
            )
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _guarded_run)

    real_popen = subprocess.Popen

    def _guarded_popen(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        bin_name = _extract_bin(cmd)
        if bin_name in _BLOCKED_DESKTOP_BINS:
            raise AssertionError(
                f"Unit test attempted real host desktop Popen {cmd!r}. "
                "Mock the OS adapter / subprocess.Popen instead."
            )
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _guarded_popen)

    # Also block zero-TCC AppKit activation (unhide + activateWithOptions:) which bypasses subprocess.
    from opendive_os import macos as _mac
    from opendive_os import macos_apps as _ma
    from opendive_os import tab_switcher as _ts

    def _forbid_activate(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            f"Unit test attempted real macOS app activation (args={args!r}, kwargs={kwargs!r}). "
            "Mock activate_macos_running_app / surface_macos_browser / surface_macos_app instead."
        )

    monkeypatch.setattr(_ma, "activate_macos_running_app", _forbid_activate)
    monkeypatch.setattr(_ts, "activate_macos_running_app", _forbid_activate)
    monkeypatch.setattr(_mac, "activate_macos_running_app", _forbid_activate)
