"""Contract & live sidecar teardown tests for the Phase 5 Tauri v2 shell."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import subprocess
import threading
import time
import tomllib
from pathlib import Path
from typing import Any

import psutil
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_TAURI = REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri"
TAURI_CONF = SRC_TAURI / "tauri.conf.json"
CAPABILITIES_DEFAULT = SRC_TAURI / "capabilities" / "default.json"
CARGO_TOML = SRC_TAURI / "Cargo.toml"
BUILD_RS = SRC_TAURI / "build.rs"
MAIN_RS = SRC_TAURI / "src" / "main.rs"
LIB_RS = SRC_TAURI / "src" / "lib.rs"
PANEL_MACOS_RS = SRC_TAURI / "src" / "panel_macos.rs"
SIDECAR_RS = SRC_TAURI / "src" / "sidecar.rs"
TRAY_RS = SRC_TAURI / "src" / "tray.rs"
SELF_SIGN_SH = REPO_ROOT / "scripts" / "macos_self_sign.sh"

OWNED_FILES: tuple[Path, ...] = (
    CARGO_TOML,
    BUILD_RS,
    TAURI_CONF,
    CAPABILITIES_DEFAULT,
    MAIN_RS,
    LIB_RS,
    PANEL_MACOS_RS,
    SIDECAR_RS,
    TRAY_RS,
    SELF_SIGN_SH,
    Path(__file__).resolve(),
)

FORBIDDEN_CRATES = {"webkit2gtk-sys-gpl", "gpl", "agpl", "espeak-rs"}


def _read_line_with_timeout(proc: subprocess.Popen[str], timeout_s: float) -> str:
    assert proc.stdout is not None
    out_q: queue.Queue[str] = queue.Queue(maxsize=1)

    def _reader() -> None:
        assert proc.stdout is not None
        with contextlib.suppress(OSError, ValueError):
            out_q.put(proc.stdout.readline())

    threading.Thread(target=_reader, daemon=True).start()
    try:
        line = out_q.get(timeout=timeout_s).strip()
    except queue.Empty:
        line = ""
    if line:
        return line
    stderr_out = proc.stderr.read() if proc.stderr is not None and proc.poll() is not None else ""
    raise TimeoutError(f"Timed out waiting for WsHandshake line; stderr={stderr_out!r}")


def test_all_shell_files_exist_and_within_line_budget() -> None:
    for path in OWNED_FILES:
        assert path.is_file(), f"Missing expected shell artifact: {path}"
        line_count = sum(1 for _ in path.open("r", encoding="utf-8"))
        assert line_count <= 450, f"{path.relative_to(REPO_ROOT)} has {line_count} lines (> 450)"


def test_tauri_conf_two_window_contract() -> None:
    conf: dict[str, Any] = json.loads(TAURI_CONF.read_text(encoding="utf-8"))

    assert conf["identifier"] == "ai.opendive.overlay"
    assert conf["build"]["frontendDist"] == "../ui"

    app = conf["app"]
    assert app["macOSPrivateApi"] is True
    assert "ws://127.0.0.1:*" in app["security"]["csp"]

    windows = {win["label"]: win for win in app["windows"]}
    assert set(windows) == {"overlay-canvas", "hud-pill"}

    canvas = windows["overlay-canvas"]
    assert canvas["url"] == "overlay.html"
    assert canvas["transparent"] is True
    assert canvas["decorations"] is False
    assert canvas["shadow"] is False
    assert canvas["alwaysOnTop"] is True
    assert canvas["skipTaskbar"] is True
    assert canvas["resizable"] is False
    assert canvas["focus"] is False

    hud = windows["hud-pill"]
    assert hud["url"] == "index.html"
    assert hud["transparent"] is True
    assert hud["decorations"] is False
    assert hud["shadow"] is False
    assert hud["alwaysOnTop"] is True
    assert hud["skipTaskbar"] is True
    assert hud["width"] == 160
    assert hud["height"] == 28

    bundle_icons: list[str] = conf["bundle"]["icon"]
    for required_icon in (
        "icons/32x32.png",
        "icons/128x128.png",
        "icons/128x128@2x.png",
        "icons/icon.icns",
        "icons/icon.ico",
    ):
        assert required_icon in bundle_icons
        icon_path = SRC_TAURI / required_icon
        assert icon_path.is_file() and icon_path.stat().st_size > 0, (
            f"Missing or empty Tauri bundle icon: {icon_path}"
        )


def test_capabilities_cover_both_windows() -> None:
    caps: dict[str, Any] = json.loads(CAPABILITIES_DEFAULT.read_text(encoding="utf-8"))
    assert set(caps["windows"]) == {"overlay-canvas", "hud-pill"}
    perms = set(caps["permissions"])
    assert "core:default" in perms
    assert "core:window:allow-set-ignore-cursor-events" in perms
    assert "global-shortcut:default" in perms
    assert "autostart:default" in perms


def test_cargo_toml_license_and_dependencies() -> None:
    manifest = tomllib.loads(CARGO_TOML.read_text(encoding="utf-8"))
    assert manifest["package"]["license"] == "Apache-2.0"

    deps: dict[str, Any] = manifest["dependencies"]
    for required in (
        "tauri",
        "tauri-plugin-global-shortcut",
        "tauri-plugin-autostart",
        "serde",
        "serde_json",
    ):
        assert required in deps, f"Missing dependency '{required}' in Cargo.toml"

    macos_target = manifest["target"]['cfg(target_os = "macos")']["dependencies"]
    assert macos_target["tauri-nspanel"] == "2.1"

    all_dep_names = {name.lower() for name in (*deps.keys(), *macos_target.keys())}
    assert not (all_dep_names & FORBIDDEN_CRATES)


def test_panel_macos_nspanel_invariants() -> None:
    src = PANEL_MACOS_RS.read_text(encoding="utf-8")

    # NonactivatingPanel & NSWindowStyleMaskNonactivatingPanel
    assert "NSWindowStyleMaskNonactivatingPanel" in src
    assert "nonactivating_panel()" in src
    assert "OverlayCanvasPanel" in src
    assert "HudPillPanel" in src

    # CollectionBehavior: CanJoinAllSpaces | FullScreenAuxiliary | Stationary ONLY
    assert ".can_join_all_spaces()" in src
    assert ".full_screen_auxiliary()" in src
    assert ".stationary()" in src
    assert "MoveToActiveSpace" not in src
    assert "move_to_active_space" not in src

    # Status window level (NSStatusWindowLevel = 25)
    assert "PanelLevel::Status" in src

    # Native resign-key delegate bridging macOS windowResignKeyNotification -> hud-resign-key
    assert "windowResignKeyNotification" in src
    assert "window_did_resign_key" in src
    assert '"hud-resign-key"' in src

    # Cross-platform compile gates
    assert '#[cfg(target_os = "macos")]' in src
    assert '#[cfg(not(target_os = "macos"))]' in src


def test_lib_rs_hotkeys_clickthrough_and_commands() -> None:
    src = LIB_RS.read_text(encoding="utf-8")

    # Always click-through on overlay-canvas
    assert "set_ignore_cursor_events(true)" in src

    # OS-global hotkey defaults to Option+Space (macOS) / Win+Alt+Space (Win) / Ctrl+Space (Linux)
    # and reads [overlay].global_hotkey (never hardcoded Cmd+D / Ctrl+D)
    assert "Modifiers::CONTROL" in src
    assert "Modifiers::ALT" in src
    assert "Modifiers::SUPER | Modifiers::ALT" in src
    assert "Code::Space" in src
    assert "extract_overlay_global_hotkey" in src
    assert not re.search(r"Shortcut::new\([^)]*KeyD", src)
    assert not re.search(r"Shortcut::new\([^)]*SUPER[^)]*KeyD", src)

    # Required Tauri IPC commands registered
    for cmd in ("get_ws_handshake", "show_hud_pill", "hide_hud_pill", "set_hud_focus"):
        assert f"pub fn {cmd}" in src
        assert cmd in src.split("generate_handler![", 1)[1]

    # Clean shutdown hook on exit
    assert "RunEvent::ExitRequested" in src
    assert "sidecar.shutdown()" in src


def test_sidecar_rs_zero_orphan_contract() -> None:
    src = SIDECAR_RS.read_text(encoding="utf-8")

    assert '["run", "--ws", "--port", "0"]' in src
    assert "OPENDIVE_DAEMON_BIN" in src
    assert ".stdin(Stdio::piped())" in src
    assert ".stdout(Stdio::piped())" in src
    assert "ChildStdin" in src
    assert "impl Drop for DaemonSidecar" in src
    assert "SHUTDOWN_GRACE_MS: u64 = 500" in src
    assert "child.kill()" in src

    for field in ("ws_url", "host", "port", "token", "protocol_version"):
        assert f"pub {field}:" in src
    assert '"127.0.0.1"' in src


def test_tray_rs_contract() -> None:
    src = TRAY_RS.read_text(encoding="utf-8")
    assert "TrayIconBuilder" in src
    assert "sidecar.shutdown()" in src
    assert "app.exit(0)" in src


def test_macos_self_sign_script_contract() -> None:
    assert SELF_SIGN_SH.is_file()
    if os.name == "posix":
        assert os.access(SELF_SIGN_SH, os.X_OK), "scripts/macos_self_sign.sh must be executable"
        syntax = subprocess.run(
            ["bash", "-n", str(SELF_SIGN_SH)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"

    src = SELF_SIGN_SH.read_text(encoding="utf-8")
    assert "set -euo pipefail" in src
    assert "OpenDive Dev" in src
    assert "OPENDIVE_SIGN_IDENTITY" in src
    assert "ai.opendive.overlay" in src
    assert "codesign --force --deep --options runtime --sign" in src
    assert "codesign --verify --deep --strict" in src
    assert "--create-cert" in src
    assert "tauri-apps/tauri#5566" in src


def test_live_sidecar_handshake_and_stdin_eof_teardown(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["OPENDIVE_CACHE_DIR"] = str(tmp_path / "cache")
    env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    # Preserve uv cache dir on POSIX when HOME is isolated so uv never touches network.
    if os.name == "posix":
        env.setdefault("UV_CACHE_DIR", str(Path.home() / ".cache" / "uv"))
    env["HOME"] = str(tmp_path / "home")
    Path(env["HOME"]).mkdir(parents=True, exist_ok=True)

    cmd = [
        "uv",
        "run",
        "--no-sync",
        "opendive",
        "run",
        "--ws",
        "--port",
        "0",
        "--no-audio",
        "--dry-run",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    descendant_pids: list[int] = []
    try:
        raw_line = _read_line_with_timeout(proc, timeout_s=10.0)
        handshake: dict[str, Any] = json.loads(raw_line)

        assert set(handshake.keys()) == {"ws_url", "host", "port", "token", "protocol_version"}
        assert handshake["host"] == "127.0.0.1"
        assert isinstance(handshake["port"], int) and handshake["port"] > 0
        assert handshake["ws_url"] == f"ws://127.0.0.1:{handshake['port']}/events"
        assert isinstance(handshake["token"], str) and len(handshake["token"]) >= 32
        assert handshake["protocol_version"] == "1.0"

        parent_ps = psutil.Process(proc.pid)
        descendant_pids = [child.pid for child in parent_ps.children(recursive=True)]

        assert proc.stdin is not None
        t0 = time.monotonic()
        proc.stdin.close()
        exit_code = proc.wait(timeout=1.0)
        elapsed_s = time.monotonic() - t0

        assert exit_code == 0, f"Expected clean exit 0 on stdin EOF, got {exit_code}"
        assert elapsed_s < 1.0, f"Daemon took {elapsed_s:.3f}s to exit after stdin EOF (>= 1.0s)"

        # Verify zero lingering child / orphan processes.
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            alive = [pid for pid in descendant_pids if psutil.pid_exists(pid)]
            if not alive:
                break
            time.sleep(0.02)
        still_alive = [pid for pid in descendant_pids if psutil.pid_exists(pid)]
        assert not still_alive, f"Orphaned daemon child PIDs remained: {still_alive}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        for pid in descendant_pids:
            if psutil.pid_exists(pid):
                with contextlib.suppress(psutil.Error):
                    psutil.Process(pid).kill()


@pytest.mark.parametrize("filename", ["main.rs", "build.rs"])
def test_minimal_rust_entrypoints_present(filename: str) -> None:
    target = BUILD_RS if filename == "build.rs" else MAIN_RS
    content = target.read_text(encoding="utf-8")
    assert "fn main()" in content
