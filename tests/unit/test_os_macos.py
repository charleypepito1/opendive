"""Isolated unit tests and one read-only live macOS scan test for MacOSAdapter."""

from __future__ import annotations

import plistlib
import subprocess
import sys
import time
from pathlib import Path

import pytest

from opendive_os import get_os_adapter
from opendive_os.app_index import AppIndex
from opendive_os.base import (
    AdapterResult,
    MediaCommand,
    OSAdapter,
    VolumeCommand,
    WindowCommand,
)
from opendive_os.macos import MacOSAdapter


def _ok(argv: list[str], stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")


def _fail(argv: list[str], stderr: str = "boom", returncode: int = 1) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(argv, returncode, stdout="", stderr=stderr)


def _create_fake_bundle(
    root: Path,
    bundle_name: str,
    plist_data: dict[str, object] | None = None,
    *,
    binary_plist: bool = False,
    corrupt_plist: bool = False,
) -> Path:
    bundle = root / f"{bundle_name}.app"
    contents = bundle / "Contents"
    contents.mkdir(parents=True, exist_ok=True)
    plist_path = contents / "Info.plist"
    if corrupt_plist:
        plist_path.write_bytes(b"<?xml version='1.0'?><plist><broken\x00/></plist>")
    elif plist_data is not None:
        fmt = plistlib.FMT_BINARY if binary_plist else plistlib.FMT_XML
        plist_path.write_bytes(plistlib.dumps(plist_data, fmt=fmt))
    return bundle


def test_protocol_conformance_and_factory() -> None:
    adapter = MacOSAdapter(runner=_ok)
    assert adapter.os_name == "darwin"
    assert isinstance(adapter, OSAdapter)

    from_factory = get_os_adapter("darwin")
    assert isinstance(from_factory, MacOSAdapter)
    assert isinstance(from_factory, OSAdapter)


def test_detect_session_type_aqua_and_ssh() -> None:
    assert MacOSAdapter(env={}).detect_session_type() == "aqua"
    assert MacOSAdapter(env={"SSH_CONNECTION": "10.0.0.1 1234 10.0.0.2 22"}).detect_session_type() == "ssh"
    assert (
        MacOSAdapter(
            env={
                "SSH_CONNECTION": "10.0.0.1 1234 10.0.0.2 22",
                "TERM_PROGRAM": "Apple_Terminal",
            }
        ).detect_session_type()
        == "aqua"
    )


def test_list_installed_apps_scans_fake_bundles_and_generates_aliases(tmp_path: Path) -> None:
    apps_dir = tmp_path / "Applications"
    apps_dir.mkdir()
    (apps_dir / "README.txt").write_text("ignore", encoding="utf-8")

    _create_fake_bundle(
        apps_dir,
        "Brave Browser",
        {"CFBundleIdentifier": "com.brave.Browser", "CFBundleDisplayName": "Brave Browser"},
    )
    _create_fake_bundle(
        apps_dir,
        "Visual Studio Code",
        {"CFBundleIdentifier": "com.microsoft.VSCode", "CFBundleName": "Code"},
        binary_plist=True,
    )
    _create_fake_bundle(
        apps_dir,
        "Google Chrome",
        {"CFBundleIdentifier": "com.google.Chrome"},
    )
    _create_fake_bundle(apps_dir, "NoPlistApp", plist_data=None)
    _create_fake_bundle(apps_dir, "CorruptPlistApp", corrupt_plist=True)

    missing_dir = tmp_path / "DoesNotExist"
    adapter = MacOSAdapter(runner=_ok, app_dirs=[apps_dir, missing_dir, apps_dir])
    apps = adapter.list_installed_apps()

    by_name = {app.name: app for app in apps}
    assert set(by_name) == {
        "Brave Browser",
        "Visual Studio Code",
        "Google Chrome",
        "NoPlistApp",
        "CorruptPlistApp",
    }
    assert by_name["Brave Browser"].bundle_id == "com.brave.Browser"
    assert "brave" in by_name["Brave Browser"].aliases
    assert by_name["Visual Studio Code"].bundle_id == "com.microsoft.VSCode"
    assert {"vscode", "code"}.issubset(set(by_name["Visual Studio Code"].aliases))
    assert "chrome" in by_name["Google Chrome"].aliases
    assert by_name["NoPlistApp"].bundle_id is None
    assert by_name["CorruptPlistApp"].bundle_id is None

    index = AppIndex(apps)
    matched = index.match("brave")
    assert matched is not None
    assert matched.entry.name == "Brave Browser"
    assert matched.score == 100.0


def test_open_app_and_focus_app_reject_flag_injection() -> None:
    calls: list[list[str]] = []

    def fake_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return _ok(argv)

    adapter = MacOSAdapter(runner=fake_runner)

    res_name = adapter.open_app("Safari")
    assert res_name.ok is True
    assert calls[-1] == ["open", "-a", "Safari"]

    res_path = adapter.open_app("/Applications/Safari.app")
    assert res_path.ok is True
    assert calls[-1] == ["open", "/Applications/Safari.app"]

    res_focus = adapter.focus_app("Brave Browser")
    assert res_focus.ok is True
    assert calls[-1] == ["open", "-a", "Brave Browser"]

    count_before = len(calls)
    for bad in ("", "   ", "-a", "--args", "-g", "Safari\nrm -rf /", "Bad\x00App"):
        assert adapter.open_app(bad).ok is False
        assert adapter.open_app(bad).code == "invalid_argument"
        assert adapter.focus_app(bad).ok is False
        assert adapter.focus_app(bad).code == "invalid_argument"
    assert len(calls) == count_before


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ssh://user@host",
        "ftp://example.com/file",
        "mailto:test@example.com",
        "data:text/html,<h1>x</h1>",
        "https://",
        "example.com",
        "-a",
        "",
        "https://example.com\nfoo",
    ],
)
def test_open_url_blocks_disallowed_schemes_and_invalid_urls(bad_url: str) -> None:
    calls: list[list[str]] = []

    def fake_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return _ok(argv)

    adapter = MacOSAdapter(runner=fake_runner)
    res = adapter.open_url(bad_url)
    assert res.ok is False
    assert calls == []


def test_open_url_allows_http_and_https() -> None:
    calls: list[list[str]] = []

    def fake_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return _ok(argv)

    adapter = MacOSAdapter(runner=fake_runner)
    for valid_url in ("https://example.com/docs?q=1", "http://localhost:8080/status"):
        res = adapter.open_url(valid_url)
        assert res.ok is True
        assert calls[-1] == ["open", valid_url]


def test_media_control_all_commands_and_no_player() -> None:
    calls: list[list[str]] = []

    def fake_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return _ok(argv, stdout="Spotify\n")

    adapter = MacOSAdapter(runner=fake_runner)
    for cmd in MediaCommand:
        res = adapter.media_control(cmd)
        assert res.ok is True
        assert res.data["command"] == cmd.value
        assert res.data["player"] == "Spotify"
        assert calls[-1][:2] == ["osascript", "-e"]

    none_adapter = MacOSAdapter(runner=lambda argv: _ok(argv, stdout="none\n"))
    res_none = none_adapter.media_control(MediaCommand.PLAY)
    assert res_none.ok is False
    assert res_none.code == "no_media_player"


def test_volume_control_commands_and_clamping() -> None:
    calls: list[list[str]] = []

    def fake_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return _ok(argv)

    adapter = MacOSAdapter(runner=fake_runner)

    assert adapter.volume_control(VolumeCommand.MUTE).ok is True
    assert calls[-1] == ["osascript", "-e", "set volume output muted true"]

    assert adapter.volume_control(VolumeCommand.UNMUTE).ok is True
    assert calls[-1] == ["osascript", "-e", "set volume output muted false"]

    assert adapter.volume_control(VolumeCommand.TOGGLE_MUTE).ok is True
    assert "not (output muted" in calls[-1][2]

    assert adapter.volume_control(VolumeCommand.UP).ok is True
    assert "+ 10" in calls[-1][2]

    assert adapter.volume_control(VolumeCommand.DOWN).ok is True
    assert "- 10" in calls[-1][2]

    missing = adapter.volume_control(VolumeCommand.SET)
    assert missing.ok is False
    assert missing.code == "invalid_argument"

    low = adapter.volume_control(VolumeCommand.SET, level=-25)
    assert low.ok is True and low.data["level"] == 0
    assert calls[-1] == ["osascript", "-e", "set volume output volume 0"]

    mid = adapter.volume_control(VolumeCommand.SET, level=42)
    assert mid.ok is True and mid.data["level"] == 42
    assert calls[-1] == ["osascript", "-e", "set volume output volume 42"]

    high = adapter.volume_control(VolumeCommand.SET, level=175)
    assert high.ok is True and high.data["level"] == 100
    assert calls[-1] == ["osascript", "-e", "set volume output volume 100"]


def test_window_manage_commands_escaping_and_permission_denied() -> None:
    calls: list[list[str]] = []

    def fake_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return _ok(argv)

    adapter = MacOSAdapter(runner=fake_runner)

    assert adapter.window_manage(WindowCommand.FOCUS).ok is False
    assert adapter.window_manage(WindowCommand.FOCUS, target="Safari").ok is True
    assert calls[-1] == ["open", "-a", "Safari"]

    for cmd in (WindowCommand.MINIMIZE, WindowCommand.MAXIMIZE, WindowCommand.TILE_LEFT, WindowCommand.TILE_RIGHT, WindowCommand.CLOSE):
        res = adapter.window_manage(cmd)
        assert res.ok is True
        assert calls[-1][:2] == ["osascript", "-e"]

    escaped_res = adapter.window_manage(WindowCommand.MINIMIZE, target='App "Quoted" \\1')
    assert escaped_res.ok is True
    assert r'App \"Quoted\" \\1' in calls[-1][2]

    tile_mail = adapter.window_manage(WindowCommand.TILE_RIGHT, target="Mail")
    assert tile_mail.ok is True
    assert 'attribute "AXFullScreen"' in calls[-1][2] and "set frontmost to true" in calls[-1][2]

    assert adapter.window_manage(WindowCommand.CLOSE, target="-flag").ok is False

    denied = MacOSAdapter(runner=lambda argv: _fail(argv, "osascript is not allowed assistive access. (-25211)"))
    res_denied = denied.window_manage(WindowCommand.MINIMIZE)
    assert res_denied.ok is False
    assert res_denied.code == "permission_denied"


def test_clipboard_and_inject_text_never_clobber_clipboard() -> None:
    clipboard_state = {"text": "original clipboard"}
    events: list[tuple[str, object]] = []
    injected: list[str] = []

    def fake_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
        events.append(("run", argv[0]))
        if argv == ["pbpaste"]:
            return _ok(argv, stdout=clipboard_state["text"])
        return _ok(argv)

    def fake_stdin_runner(argv: list[str], data: str) -> subprocess.CompletedProcess[str]:
        events.append(("stdin", data))
        clipboard_state["text"] = data
        return _ok(argv)

    def fake_injector(text: str) -> AdapterResult:
        injected.append(text)
        return AdapterResult(ok=True, message="Text injected", data={"length": len(text), "tier": "3a_ax"})

    adapter = MacOSAdapter(runner=fake_runner, stdin_runner=fake_stdin_runner, text_injector=fake_injector)

    assert adapter.clipboard_read().data["text"] == "original clipboard"
    assert adapter.clipboard_write("hello 🌍").ok is True
    assert clipboard_state["text"] == "hello 🌍"

    events.clear()
    assert adapter.inject_text("").ok is True
    assert events == []
    assert injected == []

    res = adapter.inject_text("typed text")
    assert res.ok is True
    assert injected == ["typed text"]
    # Clipboard MUST remain completely untouched (zero pbpaste/pbcopy/osascript calls).
    assert clipboard_state["text"] == "hello 🌍"
    assert events == []

    failing_adapter = MacOSAdapter(
        runner=fake_runner,
        stdin_runner=fake_stdin_runner,
        text_injector=lambda _text: AdapterResult(ok=False, code="permission_denied", message="Accessibility required"),
    )
    fail_res = failing_adapter.inject_text("will fail")
    assert fail_res.ok is False
    assert fail_res.code == "permission_denied"
    assert clipboard_state["text"] == "hello 🌍"
    assert events == []


def test_get_active_window_parses_fields_and_never_raises_on_errors() -> None:
    ok_adapter = MacOSAdapter(
        runner=lambda argv: _ok(argv, stdout="Brave Browser\x1fOpenDive Docs\x1fhttps://example.com\n"),
        env={},
    )
    info = ok_adapter.get_active_window()
    assert info.os_name == "darwin"
    assert info.session_type == "aqua"
    assert info.app_name == "Brave Browser"
    assert info.window_title == "OpenDive Docs"
    assert info.url == "https://example.com"

    def timeout_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=argv, timeout=1.0)

    timed_out = MacOSAdapter(runner=timeout_runner, env={}).get_active_window()
    assert timed_out.os_name == "darwin"
    assert timed_out.app_name == ""
    assert timed_out.url is None

    def oserror_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
        raise OSError("osascript missing")

    os_err_adapter = MacOSAdapter(runner=oserror_runner, env={})
    assert os_err_adapter.get_active_window().app_name == ""
    assert os_err_adapter.open_app("Safari").code == "os_error"
    assert MacOSAdapter(runner=timeout_runner).open_app("Safari").code == "timeout"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS-only read-only live app scan")
def test_live_readonly_list_installed_apps_is_fast_and_non_empty() -> None:
    adapter = MacOSAdapter()
    start = time.perf_counter()
    apps = adapter.list_installed_apps()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert len(apps) >= 1
    assert elapsed_ms < 100.0, f"list_installed_apps() took {elapsed_ms:.2f}ms (budget < 100ms)"
    assert all(app.name and app.path.endswith(".app") for app in apps)
