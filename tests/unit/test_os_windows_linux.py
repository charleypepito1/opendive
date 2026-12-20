"""Mocked cross-platform unit tests for WindowsAdapter and LinuxAdapter (zero host side effects)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import pytest

from opendive_os import (
    MediaCommand,
    OSAdapter,
    VolumeCommand,
    WindowCommand,
    get_os_adapter,
)
from opendive_os.linux import CommandResult as LinuxCmdResult
from opendive_os.linux import LinuxAdapter
from opendive_os.windows import (
    ERROR_ACCESS_DENIED,
    ERROR_ELEVATION_REQUIRED,
    SW_MAXIMIZE,
    SW_MINIMIZE,
    VK_MEDIA_NEXT_TRACK,
    VK_MEDIA_PLAY_PAUSE,
    VK_MEDIA_PREV_TRACK,
    VK_MEDIA_STOP,
    WindowsAdapter,
)
from opendive_os.windows import CommandResult as WinCmdResult


class _WinElevationError(OSError):
    """Cross-platform OSError carrying a Windows winerror attribute (e.g. 740 / 5)."""

    def __init__(self, winerror: int, message: str = "Operation requires elevation") -> None:
        super().__init__(message)
        self.winerror = winerror


class _FakeWin32:
    def __init__(self) -> None:
        self.fg_hwnd = 101
        self.windows: dict[int, tuple[str, str]] = {101: ("Code.exe", "main.py - VS Code"), 202: ("firefox.exe", "Docs - Firefox")}
        self.calls: list[tuple[object, ...]] = []
        self.clipboard: str | None = None
        self.raise_on: dict[str, Exception] = {}

    def _maybe_raise(self, op: str) -> None:
        if op in self.raise_on:
            raise self.raise_on[op]

    def get_foreground_window(self) -> int:
        self._maybe_raise("get_foreground_window")
        return self.fg_hwnd

    def get_window_text(self, hwnd: int) -> str:
        self._maybe_raise("get_window_text")
        return self.windows.get(hwnd, ("", ""))[1]

    def get_window_process_name(self, hwnd: int) -> str:
        self._maybe_raise("get_window_process_name")
        return self.windows.get(hwnd, ("", ""))[0]

    def find_window(self, query: str, *, min_rank: int = 1) -> int | None:
        _ = min_rank
        self._maybe_raise("find_window")
        needle = query.lower()
        return next((h for h, (p, t) in self.windows.items() if needle in p.lower() or needle in t.lower()), None)

    def _record(self, op: str, tag: str, *args: object) -> bool:
        self._maybe_raise(op)
        self.calls.append((tag, *args))
        return True

    def set_foreground_window(self, hwnd: int) -> bool:
        return self._record("set_foreground_window", "focus", hwnd)

    def show_window(self, hwnd: int, cmd_show: int) -> bool:
        return self._record("show_window", "show", hwnd, cmd_show)

    def close_window(self, hwnd: int) -> bool:
        return self._record("close_window", "close", hwnd)

    def move_window_tile(self, hwnd: int, side: Literal["left", "right"]) -> bool:
        return self._record("move_window_tile", "tile", hwnd, side)

    def send_virtual_key(self, vk_code: int) -> bool:
        return self._record("send_virtual_key", "vk", vk_code)

    def send_unicode_text(self, text: str) -> bool:
        return self._record("send_unicode_text", "text", text)

    def clipboard_get_text(self) -> str | None:
        self._maybe_raise("clipboard_get_text")
        return self.clipboard

    def clipboard_set_text(self, text: str) -> bool:
        self._maybe_raise("clipboard_set_text")
        if self.clipboard is None:
            return False
        self.clipboard = text
        return True


class _FakePycaw:
    def __init__(self, scalar: float = 0.5, muted: bool = False, exc: Exception | None = None) -> None:
        self.scalar, self.muted, self.exc = scalar, muted, exc

    def _check(self) -> None:
        if self.exc is not None:
            raise self.exc

    def get_volume_scalar(self) -> float:
        self._check()
        return self.scalar

    def set_volume_scalar(self, level: float) -> None:
        self._check()
        self.scalar = level

    def get_mute(self) -> bool:
        self._check()
        return self.muted

    def set_mute(self, muted: bool) -> None:
        self._check()
        self.muted = muted


def _which_from(tools: set[str]):
    return lambda name: f"/usr/bin/{name}" if name in tools else None


# ── Protocol & Factory ───────────────────────────────────────────────────────


def test_adapters_satisfy_protocol_and_factory() -> None:
    win = get_os_adapter("win32")
    lin = get_os_adapter("linux")
    assert isinstance(win, WindowsAdapter) and isinstance(win, OSAdapter) and win.os_name == "windows"
    assert isinstance(lin, LinuxAdapter) and isinstance(lin, OSAdapter) and lin.os_name == "linux"


# ── WindowsAdapter Tests ─────────────────────────────────────────────────────


def test_windows_session_and_start_menu_scan(tmp_path: Path) -> None:
    p_all = tmp_path / "all"
    p_usr = tmp_path / "usr" / "Tools"
    p_all.mkdir(parents=True)
    p_usr.mkdir(parents=True)
    (p_all / "Firefox.lnk").write_bytes(b"lnk")
    (p_all / "readme.txt").write_text("ignore", encoding="utf-8")
    (p_usr / "Notepad.exe").write_bytes(b"exe")
    (p_usr / "firefox.lnk").write_bytes(b"dup")

    adapter = WindowsAdapter(app_dirs=[p_all, p_usr], env={"SESSIONNAME": "RDP-Tcp#2"})
    assert adapter.detect_session_type() == "rdp"
    assert WindowsAdapter(env={"SESSIONNAME": "Console"}).detect_session_type() == "desktop"
    assert WindowsAdapter(env={"SESSIONNAME": "Services"}).detect_session_type() == "service"

    apps = adapter.list_installed_apps()
    assert [a.name for a in apps] == ["Firefox", "Notepad"]
    assert all(a.path.endswith((".lnk", ".exe")) for a in apps)


@pytest.mark.parametrize(
    "bad_url",
    ["javascript:alert(1)", "file:///C:/Windows/win.ini", "ftp://example.com/a", "https://bad\nline.com", "http://", ""],
)
def test_windows_open_url_rejects_disallowed_schemes(bad_url: str) -> None:
    launched: list[str] = []
    adapter = WindowsAdapter(startfile_fn=launched.append)
    res = adapter.open_url(bad_url)
    assert not res.ok and res.code == "invalid_url" and launched == []


def test_windows_open_url_and_open_app_resolve_and_launch(tmp_path: Path) -> None:
    lnk = tmp_path / "Slack.lnk"
    lnk.write_bytes(b"lnk")
    launched: list[str] = []
    adapter = WindowsAdapter(startfile_fn=launched.append, app_dirs=[tmp_path])

    assert adapter.open_url("https://example.com/docs").ok
    assert adapter.open_app("slack").ok
    assert launched == ["https://example.com/docs", str(lnk)]

    def _missing(_target: str) -> None:
        raise FileNotFoundError("not found")

    res_missing = WindowsAdapter(startfile_fn=_missing, app_dirs=[]).open_app("ghost")
    assert not res_missing.ok and res_missing.code == "app_not_found"


def test_windows_uipi_elevation_guard_across_operations() -> None:
    err740 = _WinElevationError(ERROR_ELEVATION_REQUIRED, "The requested operation requires elevation")
    err5 = _WinElevationError(ERROR_ACCESS_DENIED, "Access is denied")

    def _raise_740(_target: str) -> None:
        raise err740

    win32 = _FakeWin32()
    win32.raise_on = {
        "get_foreground_window": err5,
        "set_foreground_window": err740,
        "show_window": PermissionError("UIPI blocked elevated window"),
        "send_virtual_key": err740,
        "send_unicode_text": err5,
        "clipboard_get_text": err740,
        "clipboard_set_text": PermissionError("Access denied"),
    }
    pycaw = _FakePycaw(exc=err740)
    adapter = WindowsAdapter(startfile_fn=_raise_740, win32_backend=win32, pycaw_backend=pycaw, app_dirs=[])

    assert adapter.get_active_window().app_name == ""
    for res in (
        adapter.open_url("https://example.com"),
        adapter.open_app("cmd.exe"),
        adapter.focus_app("firefox"),
        adapter.window_manage(WindowCommand.MINIMIZE, "firefox"),
        adapter.media_control(MediaCommand.TOGGLE),
        adapter.volume_control(VolumeCommand.SET, 50),
        adapter.clipboard_read(),
        adapter.clipboard_write("secret"),
        adapter.inject_text("hello"),
    ):
        assert not res.ok
        assert res.code == "elevation_required", f"Expected elevation_required, got {res}"


def test_windows_window_media_text_and_clipboard_ops() -> None:
    win32 = _FakeWin32()
    win32.clipboard = "initial"
    adapter = WindowsAdapter(win32_backend=win32, env={"SESSIONNAME": "Console"})

    active = adapter.get_active_window()
    assert active.os_name == "windows" and active.app_name == "Code.exe" and active.window_title == "main.py - VS Code"

    assert adapter.focus_app("firefox").ok
    assert adapter.window_manage(WindowCommand.MINIMIZE, "firefox").ok
    assert adapter.window_manage(WindowCommand.MAXIMIZE, "firefox").ok
    assert adapter.window_manage(WindowCommand.TILE_LEFT, "firefox").ok
    assert adapter.window_manage(WindowCommand.TILE_RIGHT, "firefox").ok
    assert adapter.window_manage(WindowCommand.CLOSE, "firefox").ok
    assert not adapter.focus_app("nonexistent").ok

    expected_vks = [
        (MediaCommand.PLAY, VK_MEDIA_PLAY_PAUSE),
        (MediaCommand.PAUSE, VK_MEDIA_PLAY_PAUSE),
        (MediaCommand.TOGGLE, VK_MEDIA_PLAY_PAUSE),
        (MediaCommand.NEXT, VK_MEDIA_NEXT_TRACK),
        (MediaCommand.PREVIOUS, VK_MEDIA_PREV_TRACK),
        (MediaCommand.STOP, VK_MEDIA_STOP),
    ]
    for cmd, vk in expected_vks:
        res = adapter.media_control(cmd)
        assert res.ok and res.data["vk_code"] == vk

    assert adapter.clipboard_read().data == {"text": "initial", "backend": "win32"}
    assert adapter.clipboard_write("updated").ok
    assert adapter.clipboard_read().data["text"] == "updated"
    assert adapter.inject_text("hi").ok and adapter.inject_text("").ok
    assert ("show", 202, SW_MINIMIZE) in win32.calls and ("show", 202, SW_MAXIMIZE) in win32.calls
    assert ("tile", 202, "left") in win32.calls and ("text", "hi") in win32.calls


def test_windows_volume_pycaw_clamp_and_fallbacks_and_ps_clipboard() -> None:
    pycaw = _FakePycaw(scalar=0.98, muted=False)
    adapter = WindowsAdapter(pycaw_backend=pycaw)
    assert adapter.volume_control(VolumeCommand.UP).data["level"] == 100
    assert adapter.volume_control(VolumeCommand.SET, -25).data["level"] == 0 and pycaw.scalar == 0.0
    assert adapter.volume_control(VolumeCommand.SET, 250).data["level"] == 100 and pycaw.scalar == 1.0
    assert adapter.volume_control(VolumeCommand.TOGGLE_MUTE).data["muted"] is True
    assert not adapter.volume_control(VolumeCommand.SET, None).ok

    recorded: list[tuple[list[str], str | None]] = []

    def _runner(argv: Sequence[str], *, input_text: str | None = None, timeout: float = 5.0) -> WinCmdResult:
        recorded.append((list(argv), input_text))
        return WinCmdResult(0, stdout="clip-utf8-✓")

    # pycaw ImportError -> nircmd fallback
    nircmd_adapter = WindowsAdapter(pycaw_backend=_FakePycaw(exc=ImportError("no pycaw")), runner=_runner, which_fn=_which_from({"nircmd", "powershell"}))
    r_nir = nircmd_adapter.volume_control(VolumeCommand.SET, 50)
    assert r_nir.ok and r_nir.data["backend"] == "nircmd" and recorded[-1][0][1:] == ["setsysvolume", "32768"]

    # pycaw ImportError + no nircmd -> PowerShell fallback + PowerShell UTF-8 clipboard fallback
    win32 = _FakeWin32()
    win32.clipboard = None
    ps_adapter = WindowsAdapter(win32_backend=win32, pycaw_backend=_FakePycaw(exc=ImportError("no pycaw")), runner=_runner, which_fn=_which_from({"powershell"}))
    assert ps_adapter.volume_control(VolumeCommand.DOWN).data["backend"] == "powershell"
    assert ps_adapter.clipboard_read().data == {"text": "clip-utf8-✓", "backend": "powershell"}
    assert ps_adapter.clipboard_write("hello $env:USER").ok
    assert recorded[-1][1] == "hello $env:USER" and "-NoProfile" in recorded[-1][0]


# ── LinuxAdapter Tests ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"XDG_SESSION_TYPE": "wayland"}, "wayland"),
        ({"XDG_SESSION_TYPE": "X11"}, "x11"),
        ({"XDG_SESSION_TYPE": "tty"}, "tty"),
        ({"WAYLAND_DISPLAY": "wayland-0"}, "wayland"),
        ({"DISPLAY": ":0"}, "x11"),
        ({}, "tty"),
    ],
)
def test_linux_detect_session_type(env: dict[str, str], expected: str) -> None:
    assert LinuxAdapter(env=env).detect_session_type() == expected


def test_linux_desktop_parsing_and_open_app_and_url(tmp_path: Path) -> None:
    (tmp_path / "firefox.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=Firefox\nExec=firefox --new-window %U\n\n[Desktop Action Private]\nName=Private\nExec=firefox --private\n",
        encoding="utf-8",
    )
    (tmp_path / "hidden.desktop").write_text("[Desktop Entry]\nType=Application\nName=HiddenApp\nExec=hidden\nNoDisplay=true\n", encoding="utf-8")
    (tmp_path / "dir.desktop").write_text("[Desktop Entry]\nType=Directory\nName=Folder\nExec=foo\n", encoding="utf-8")

    calls: list[list[str]] = []

    def _runner(argv: Sequence[str], *, input_text: str | None = None, timeout: float = 5.0) -> LinuxCmdResult:
        calls.append(list(argv))
        return LinuxCmdResult(0)

    adapter = LinuxAdapter(app_dirs=[tmp_path], runner=_runner, which_fn=_which_from({"gtk-launch", "xdg-open"}))
    apps = adapter.list_installed_apps()
    assert len(apps) == 1 and apps[0].name == "Firefox" and apps[0].bundle_id == "firefox"

    assert adapter.open_app("Firefox").data["backend"] == "gtk-launch"
    assert calls[-1] == ["/usr/bin/gtk-launch", "firefox"]

    # Without gtk-launch -> falls back to Exec= with %U stripped (no shell=True)
    adapter_no_gtk = LinuxAdapter(app_dirs=[tmp_path], runner=_runner, which_fn=_which_from({"alacritty"}))
    r_exec = adapter_no_gtk.open_app("firefox")
    assert r_exec.ok and r_exec.data["backend"] == "desktop-exec" and calls[-1] == ["firefox", "--new-window"]
    assert adapter_no_gtk.open_app("alacritty").data["backend"] == "binary"
    assert adapter_no_gtk.open_app("nonexistent").code == "app_not_found"

    assert adapter.open_url("https://opendive.dev").ok and calls[-1] == ["/usr/bin/xdg-open", "https://opendive.dev"]
    assert adapter.open_url("file:///etc/passwd").code == "invalid_url"
    assert LinuxAdapter(which_fn=_which_from(set())).open_url("https://opendive.dev").code == "missing_tool"


def test_linux_clipboard_and_text_injection_cascades() -> None:
    calls: list[tuple[list[str], str | None]] = []

    def _runner(argv: Sequence[str], *, input_text: str | None = None, timeout: float = 5.0) -> LinuxCmdResult:
        calls.append((list(argv), input_text))
        return LinuxCmdResult(0, stdout="copied-text")

    # Wayland -> wl-paste / wl-copy + ydotool -> wtype -> wayland_portal_required
    wl = LinuxAdapter(env={"XDG_SESSION_TYPE": "wayland"}, runner=_runner, which_fn=_which_from({"wl-paste", "wl-copy", "ydotool"}))
    assert wl.clipboard_read().data == {"text": "copied-text", "backend": "wl-paste"}
    assert wl.clipboard_write("abc").data["backend"] == "wl-copy" and calls[-1][1] == "abc"
    assert wl.inject_text("hello").data["backend"] == "ydotool" and calls[-1][0] == ["/usr/bin/ydotool", "type", "--", "hello"]

    wl_wtype = LinuxAdapter(env={"XDG_SESSION_TYPE": "wayland"}, runner=_runner, which_fn=_which_from({"wtype"}))
    assert wl_wtype.inject_text("hi").data["backend"] == "wtype"

    wl_none = LinuxAdapter(env={"XDG_SESSION_TYPE": "wayland"}, runner=_runner, which_fn=_which_from(set()))
    assert wl_none.inject_text("hi").code == "wayland_portal_required"
    assert wl_none.clipboard_read().code == "missing_tool"

    # X11 -> xclip -> xsel + xdotool -> missing_tool
    x11_xclip = LinuxAdapter(env={"XDG_SESSION_TYPE": "x11"}, runner=_runner, which_fn=_which_from({"xclip", "xdotool"}))
    assert x11_xclip.clipboard_read().data["backend"] == "xclip"
    assert x11_xclip.clipboard_write("xyz").data["backend"] == "xclip"
    assert x11_xclip.inject_text("xyz").data["backend"] == "xdotool"

    x11_xsel = LinuxAdapter(env={"XDG_SESSION_TYPE": "x11"}, runner=_runner, which_fn=_which_from({"xsel"}))
    assert x11_xsel.clipboard_read().data["backend"] == "xsel"
    assert x11_xsel.clipboard_write("xyz").data["backend"] == "xsel"
    assert x11_xsel.inject_text("xyz").code == "missing_tool"

    # Headless tty -> clean missing_tool
    tty = LinuxAdapter(env={"XDG_SESSION_TYPE": "tty"}, runner=_runner, which_fn=_which_from({"wl-paste", "xclip", "xdotool"}))
    assert tty.clipboard_read().code == "missing_tool" and tty.inject_text("hi").code == "missing_tool"


def test_linux_media_and_volume_cascade() -> None:
    calls: list[list[str]] = []

    def _runner(argv: Sequence[str], *, input_text: str | None = None, timeout: float = 5.0) -> LinuxCmdResult:
        calls.append(list(argv))
        return LinuxCmdResult(0)

    m_adapter = LinuxAdapter(runner=_runner, which_fn=_which_from({"playerctl"}))
    for cmd in MediaCommand:
        assert m_adapter.media_control(cmd).ok
    assert LinuxAdapter(which_fn=_which_from(set())).media_control(MediaCommand.PLAY).code == "missing_tool"

    for tool, expected_sub in (("wpctl", "set-volume"), ("pactl", "set-sink-volume"), ("amixer", "sset")):
        vol_adapter = LinuxAdapter(runner=_runner, which_fn=_which_from({tool}))
        res = vol_adapter.volume_control(VolumeCommand.SET, 140)
        assert res.ok and res.data == {"backend": tool, "level": 100} and expected_sub in calls[-1] and "100%" in calls[-1]
        assert vol_adapter.volume_control(VolumeCommand.MUTE).ok
    assert LinuxAdapter(which_fn=_which_from(set())).volume_control(VolumeCommand.UP).code == "missing_tool"
    assert LinuxAdapter(which_fn=_which_from({"wpctl"})).volume_control(VolumeCommand.SET, None).code == "invalid_argument"


def test_linux_active_window_and_window_manage_compositor_cascade() -> None:
    calls: list[list[str]] = []

    def _runner(argv: Sequence[str], *, input_text: str | None = None, timeout: float = 5.0) -> LinuxCmdResult:
        calls.append(list(argv))
        exe = Path(argv[0]).name
        if exe == "hyprctl" and "activewindow" in argv:
            return LinuxCmdResult(0, stdout=json.dumps({"class": "kitty", "title": "zsh"}))
        if exe == "swaymsg" and "-t" in argv:
            tree = {"nodes": [{"focused": False, "nodes": [{"focused": True, "app_id": "foot", "name": "vim"}]}]}
            return LinuxCmdResult(0, stdout=json.dumps(tree))
        if exe == "gdbus":
            return LinuxCmdResult(0, stdout="""(true, '{"app": "org.gnome.Nautilus", "title": "Home"}')""")
        if exe == "xdotool" and "getwindowname" in argv:
            return LinuxCmdResult(0, stdout="Terminal\n")
        if exe == "xdotool" and "getwindowclassname" in argv:
            return LinuxCmdResult(0, stdout="Alacritty\n")
        return LinuxCmdResult(0)

    hypr = LinuxAdapter(env={"XDG_SESSION_TYPE": "wayland"}, runner=_runner, which_fn=_which_from({"hyprctl"}))
    assert hypr.get_active_window().app_name == "kitty"
    assert hypr.focus_app("kitty").data["backend"] == "hyprctl"
    assert hypr.window_manage(WindowCommand.TILE_LEFT).data["backend"] == "hyprctl"

    sway = LinuxAdapter(env={"XDG_SESSION_TYPE": "wayland"}, runner=_runner, which_fn=_which_from({"swaymsg"}))
    assert sway.get_active_window().app_name == "foot" and sway.get_active_window().window_title == "vim"
    assert sway.focus_app('foot"]; exec bad').ok and "exec" in calls[-1][1] and '"' in calls[-1][1] and '"]' not in calls[-1][1].split("[app_id=")[1].split("]")[0]
    assert sway.window_manage(WindowCommand.CLOSE).data["backend"] == "swaymsg"

    gnome = LinuxAdapter(env={"XDG_SESSION_TYPE": "wayland"}, runner=_runner, which_fn=_which_from({"gdbus"}))
    g_win = gnome.get_active_window()
    assert g_win.app_name == "org.gnome.Nautilus" and g_win.window_title == "Home"

    x11 = LinuxAdapter(env={"XDG_SESSION_TYPE": "x11"}, runner=_runner, which_fn=_which_from({"xdotool", "wmctrl"}))
    x_win = x11.get_active_window()
    assert x_win.app_name == "Alacritty" and x_win.window_title == "Terminal"
    assert x11.focus_app("Alacritty").data["backend"] == "wmctrl"
    assert x11.window_manage(WindowCommand.MAXIMIZE).data["backend"] == "wmctrl"
    assert x11.window_manage(WindowCommand.MINIMIZE).data["backend"] == "xdotool"

    headless = LinuxAdapter(env={"XDG_SESSION_TYPE": "tty"}, runner=_runner, which_fn=_which_from(set()))
    assert headless.get_active_window().app_name == "" and headless.window_manage(WindowCommand.CLOSE).code == "missing_tool"
