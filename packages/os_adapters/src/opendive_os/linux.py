"""Linux OSAdapter implementation with $XDG_SESSION_TYPE detection and Wayland-first/X11 cascade."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

from opendive_os.base import (
    ActiveWindowInfo,
    AdapterResult,
    AppEntry,
    MediaCommand,
    VolumeCommand,
    WindowCommand,
)

_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_DESKTOP_FIELD_CODE_RE = re.compile(r"%[fFuUdDnNickvm]")
_MEDIA_PLAYERCTL_MAP: dict[MediaCommand, str] = {
    MediaCommand.PLAY: "play",
    MediaCommand.PAUSE: "pause",
    MediaCommand.TOGGLE: "play-pause",
    MediaCommand.NEXT: "next",
    MediaCommand.PREVIOUS: "previous",
    MediaCommand.STOP: "stop",
}
_WPCTL_MAP: dict[VolumeCommand, tuple[str, ...]] = {
    VolumeCommand.MUTE: ("set-mute", "@DEFAULT_AUDIO_SINK@", "1"),
    VolumeCommand.UNMUTE: ("set-mute", "@DEFAULT_AUDIO_SINK@", "0"),
    VolumeCommand.TOGGLE_MUTE: ("set-mute", "@DEFAULT_AUDIO_SINK@", "toggle"),
    VolumeCommand.UP: ("set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", "5%+"),
    VolumeCommand.DOWN: ("set-volume", "@DEFAULT_AUDIO_SINK@", "5%-"),
}
_PACTL_MAP: dict[VolumeCommand, tuple[str, ...]] = {
    VolumeCommand.MUTE: ("set-sink-mute", "@DEFAULT_SINK@", "1"),
    VolumeCommand.UNMUTE: ("set-sink-mute", "@DEFAULT_SINK@", "0"),
    VolumeCommand.TOGGLE_MUTE: ("set-sink-mute", "@DEFAULT_SINK@", "toggle"),
    VolumeCommand.UP: ("set-sink-volume", "@DEFAULT_SINK@", "+5%"),
    VolumeCommand.DOWN: ("set-sink-volume", "@DEFAULT_SINK@", "-5%"),
}
_AMIXER_MAP: dict[VolumeCommand, tuple[str, ...]] = {
    VolumeCommand.MUTE: ("sset", "Master", "mute"),
    VolumeCommand.UNMUTE: ("sset", "Master", "unmute"),
    VolumeCommand.TOGGLE_MUTE: ("sset", "Master", "toggle"),
    VolumeCommand.UP: ("sset", "Master", "5%+"),
    VolumeCommand.DOWN: ("sset", "Master", "5%-"),
}
_HYPR_WIN_MAP: dict[WindowCommand, tuple[str, ...]] = {
    WindowCommand.CLOSE: ("dispatch", "killactive"),
    WindowCommand.MAXIMIZE: ("dispatch", "fullscreen", "1"),
    WindowCommand.MINIMIZE: ("dispatch", "movetoworkspacesilent", "special:minimized"),
    WindowCommand.TILE_LEFT: ("dispatch", "movewindow", "l"),
    WindowCommand.TILE_RIGHT: ("dispatch", "movewindow", "r"),
    WindowCommand.FOCUS: ("dispatch", "cyclenext"),
}
_SWAY_WIN_MAP: dict[WindowCommand, str] = {
    WindowCommand.CLOSE: "kill",
    WindowCommand.MAXIMIZE: "fullscreen toggle",
    WindowCommand.MINIMIZE: "move scratchpad",
    WindowCommand.TILE_LEFT: "move left",
    WindowCommand.TILE_RIGHT: "move right",
    WindowCommand.FOCUS: "focus parent",
}


@dataclass(frozen=True, slots=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


class CommandRunner(Protocol):
    def __call__(self, argv: Sequence[str], *, input_text: str | None = None, timeout: float = 5.0) -> CommandResult: ...


def _default_runner(argv: Sequence[str], *, input_text: str | None = None, timeout: float = 5.0) -> CommandResult:
    proc = subprocess.run(list(argv), input=input_text, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)
    return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


def _validate_http_url(url: str) -> tuple[str | None, str | None]:
    cleaned = url.strip()
    if not cleaned or any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        return None, "URL must be a non-empty single-line http/https URL"
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES or not parsed.netloc:
        return None, f"Disallowed URL scheme or missing host: {parsed.scheme or '<none>'}"
    return cleaned, None


def _sanitize_ipc_token(value: str) -> str:
    return re.sub(r'[\r\n\x00";,\]]+', "", value).strip()


def _parse_desktop_file(path: Path) -> tuple[str, str] | None:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    in_entry = False
    fields: dict[str, str] = {}
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            if line == "[Desktop Entry]":
                in_entry = True
                continue
            if in_entry:
                break
            continue
        if in_entry and "=" in line:
            key, val = line.split("=", 1)
            fields.setdefault(key.strip(), val.strip())
    if fields.get("NoDisplay", "").lower() == "true" or fields.get("Hidden", "").lower() == "true":
        return None
    if fields.get("Type", "Application").lower() != "application":
        return None
    name, exec_cmd = fields.get("Name", "").strip(), fields.get("Exec", "").strip()
    return (name, exec_cmd) if name and exec_cmd else None


def _exec_line_to_argv(exec_cmd: str) -> list[str]:
    cleaned = _DESKTOP_FIELD_CODE_RE.sub("", exec_cmd).strip()
    try:
        return [tok for tok in shlex.split(cleaned) if tok]
    except ValueError:
        return []


def _find_sway_focused(node: Any) -> tuple[str, str] | None:
    if not isinstance(node, dict):
        return None
    if node.get("focused") is True:
        app_id = str(node.get("app_id") or "")
        if not app_id and isinstance(node.get("window_properties"), dict):
            app_id = str(node["window_properties"].get("class") or "")
        return app_id, str(node.get("name") or "")
    for key in ("nodes", "floating_nodes"):
        if isinstance(children := node.get(key), list):
            for child in children:
                if (found := _find_sway_focused(child)) is not None:
                    return found
    return None


class LinuxAdapter:
    """Cross-platform testable Linux OSAdapter with Wayland-first + X11 cascade."""

    os_name: Literal["linux"] = "linux"

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        which_fn: Callable[[str], str | None] | None = None,
        runner: CommandRunner | None = None,
        app_dirs: Sequence[Path | str] | None = None,
    ) -> None:
        self._env: Mapping[str, str] = env if env is not None else os.environ
        self._which: Callable[[str], str | None] = which_fn or shutil.which
        self._runner: CommandRunner = runner or _default_runner
        self._app_dirs: tuple[Path, ...] = (
            tuple(Path(p) for p in app_dirs)
            if app_dirs is not None
            else (Path("/usr/share/applications"), Path.home() / ".local" / "share" / "applications")
        )

    def _run_safe(self, argv: Sequence[str], *, input_text: str | None = None, timeout: float = 5.0) -> CommandResult | None:
        try:
            return self._runner(argv, input_text=input_text, timeout=timeout)
        except Exception:
            return None

    def detect_session_type(self) -> str:
        if xdg := self._env.get("XDG_SESSION_TYPE", "").strip().lower():
            return xdg
        if self._env.get("WAYLAND_DISPLAY", "").strip():
            return "wayland"
        return "x11" if self._env.get("DISPLAY", "").strip() else "tty"

    def list_installed_apps(self) -> list[AppEntry]:
        seen: dict[str, AppEntry] = {}
        for directory in self._app_dirs:
            if not directory.is_dir():
                continue
            try:
                candidates = sorted(directory.glob("*.desktop"))
            except OSError:
                continue
            for desktop_file in candidates:
                parsed = _parse_desktop_file(desktop_file)
                if parsed is None:
                    continue
                name, key = parsed[0], parsed[0].lower()
                if key not in seen:
                    desktop_id = desktop_file.stem
                    seen[key] = AppEntry(
                        name=name,
                        path=str(desktop_file),
                        bundle_id=desktop_id,
                        aliases=tuple(dict.fromkeys((key, desktop_id.lower()))),
                    )
        return sorted(seen.values(), key=lambda entry: entry.name.lower())

    def open_url(self, url: str) -> AdapterResult:
        cleaned, error = _validate_http_url(url)
        if error or cleaned is None:
            return AdapterResult(ok=False, code="invalid_url", message=error or "Invalid URL")
        xdg_open = self._which("xdg-open")
        if not xdg_open:
            return AdapterResult(ok=False, code="missing_tool", message="xdg-open is not installed")
        res = self._run_safe([xdg_open, cleaned])
        if res is None or res.returncode != 0:
            return AdapterResult(ok=False, code="launch_failed", message=(res.stderr.strip() if res else "") or "xdg-open failed")
        return AdapterResult(ok=True, message=f"Opened URL: {cleaned}", data={"url": cleaned})

    def open_app(self, app_name_or_path: str) -> AdapterResult:
        query = app_name_or_path.strip()
        if not query or query.startswith("-"):
            return AdapterResult(ok=False, code="invalid_target", message="Invalid application name")
        needle = query.lower()
        matched = next(
            (e for e in self.list_installed_apps() if e.name.lower() == needle or (e.bundle_id and e.bundle_id.lower() == needle) or e.path == query or needle in e.aliases),
            None,
        )
        if matched is not None or query.endswith(".desktop"):
            desktop_id = matched.bundle_id if matched and matched.bundle_id else Path(query).stem
            if (gtk_launch := self._which("gtk-launch")) and not desktop_id.startswith("-"):
                res = self._run_safe([gtk_launch, desktop_id])
                if res is not None and res.returncode == 0:
                    return AdapterResult(ok=True, message=f"Launched {desktop_id}", data={"backend": "gtk-launch", "target": desktop_id})
            desktop_path = Path(matched.path if matched else query)
            if desktop_path.is_file() and (parsed := _parse_desktop_file(desktop_path)) is not None and (argv := _exec_line_to_argv(parsed[1])):
                if self._runner is _default_runner:
                    try:
                        subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                        return AdapterResult(ok=True, message=f"Launched {parsed[0]}", data={"backend": "desktop-exec", "argv": argv})
                    except OSError:
                        return AdapterResult(ok=False, code="launch_failed", message=f"Failed to execute desktop entry: {parsed[0]}")
                res = self._run_safe(argv)
                if res is not None and res.returncode == 0:
                    return AdapterResult(ok=True, message=f"Launched {parsed[0]}", data={"backend": "desktop-exec", "argv": argv})
                return AdapterResult(ok=False, code="launch_failed", message=f"Failed to execute desktop entry: {parsed[0]}")
        binary = query if Path(query).is_file() else self._which(query)
        if binary:
            if self._runner is _default_runner:
                try:
                    subprocess.Popen([binary], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                    return AdapterResult(ok=True, message=f"Launched {query}", data={"backend": "binary", "target": binary})
                except OSError:
                    return AdapterResult(ok=False, code="launch_failed", message=f"Failed to launch binary: {query}")
            res = self._run_safe([binary])
            if res is not None and res.returncode == 0:
                return AdapterResult(ok=True, message=f"Launched {query}", data={"backend": "binary", "target": binary})
            return AdapterResult(ok=False, code="launch_failed", message=f"Failed to launch binary: {query}")
        return AdapterResult(ok=False, code="app_not_found", message=f"Application not found: {query}")

    def get_active_window(self) -> ActiveWindowInfo:
        session = self.detect_session_type()
        if session == "wayland":
            if (info := self._probe_wayland_active_window(session)) is not None:
                return info
            if self._env.get("DISPLAY") and (x11 := self._probe_x11_active_window(session)) is not None:
                return x11
        elif session == "x11" and (x11 := self._probe_x11_active_window(session)) is not None:
            return x11
        return ActiveWindowInfo(os_name=self.os_name, session_type=session)

    def _probe_wayland_active_window(self, session: str) -> ActiveWindowInfo | None:
        if hyprctl := self._which("hyprctl"):
            res = self._run_safe([hyprctl, "activewindow", "-j"], timeout=2.0)
            if res and res.returncode == 0 and res.stdout.strip():
                try:
                    data = json.loads(res.stdout)
                    if isinstance(data, dict) and (data.get("class") or data.get("title")):
                        return ActiveWindowInfo(os_name=self.os_name, session_type=session, app_name=str(data.get("class") or ""), window_title=str(data.get("title") or ""))
                except json.JSONDecodeError:
                    pass
        if swaymsg := self._which("swaymsg"):
            res = self._run_safe([swaymsg, "-t", "get_tree"], timeout=2.0)
            if res and res.returncode == 0 and res.stdout.strip():
                try:
                    if (found := _find_sway_focused(json.loads(res.stdout))) is not None:
                        return ActiveWindowInfo(os_name=self.os_name, session_type=session, app_name=found[0], window_title=found[1])
                except json.JSONDecodeError:
                    pass
        if gdbus := self._which("gdbus"):
            js = "global.display.focus_window ? JSON.stringify({app: global.display.focus_window.get_wm_class(), title: global.display.focus_window.get_title()}) : ''"
            res = self._run_safe([gdbus, "call", "--session", "--dest", "org.gnome.Shell", "--object-path", "/org/gnome/Shell", "--method", "org.gnome.Shell.Eval", js], timeout=2.0)
            if res and res.returncode == 0 and (m := re.search(r"\(true,\s*'(\{.*\})'\)", res.stdout.strip())):
                try:
                    data = json.loads(m.group(1))
                    return ActiveWindowInfo(os_name=self.os_name, session_type=session, app_name=str(data.get("app") or ""), window_title=str(data.get("title") or ""))
                except json.JSONDecodeError:
                    pass
        return None

    def _probe_x11_active_window(self, session: str) -> ActiveWindowInfo | None:
        xdotool = self._which("xdotool")
        if not xdotool:
            return None
        title_res = self._run_safe([xdotool, "getactivewindow", "getwindowname"], timeout=2.0)
        class_res = self._run_safe([xdotool, "getactivewindow", "getwindowclassname"], timeout=2.0)
        title = title_res.stdout.strip() if title_res and title_res.returncode == 0 else ""
        app = class_res.stdout.strip() if class_res and class_res.returncode == 0 else ""
        return ActiveWindowInfo(os_name=self.os_name, session_type=session, app_name=app, window_title=title) if (title or app) else None

    def focus_app(self, app_name: str) -> AdapterResult:
        query = app_name.strip()
        if not query or query.startswith("-"):
            return AdapterResult(ok=False, code="invalid_target", message="App name is empty or invalid")
        session, safe = self.detect_session_type(), _sanitize_ipc_token(query)
        if session == "wayland":
            if hyprctl := self._which("hyprctl"):
                return self._run_action([hyprctl, "dispatch", "focuswindow", f"class:(?i){safe}"], "hyprctl", f"Focused {query}")
            if swaymsg := self._which("swaymsg"):
                return self._run_action([swaymsg, f'[app_id="{safe}"] focus'], "swaymsg", f"Focused {query}")
        if session in {"x11", "wayland"}:
            if wmctrl := self._which("wmctrl"):
                return self._run_action([wmctrl, "-a", query], "wmctrl", f"Focused {query}")
            if xdotool := self._which("xdotool"):
                return self._run_action([xdotool, "search", "--name", "--", query, "windowactivate"], "xdotool", f"Focused {query}")
        return AdapterResult(ok=False, code="missing_tool", message=f"No window focus tool available for session '{session}'")

    def window_manage(self, command: WindowCommand, target: str | None = None) -> AdapterResult:
        session, safe_target = self.detect_session_type(), _sanitize_ipc_token(target) if target else ""
        if session == "wayland":
            if hyprctl := self._which("hyprctl"):
                args = ("dispatch", "focuswindow", f"class:(?i){safe_target}") if command is WindowCommand.FOCUS and safe_target else _HYPR_WIN_MAP[command]
                return self._run_action([hyprctl, *args], "hyprctl", f"Window {command.value} via hyprctl")
            if swaymsg := self._which("swaymsg"):
                expr = f'[app_id="{safe_target}"] focus' if command is WindowCommand.FOCUS and safe_target else _SWAY_WIN_MAP[command]
                return self._run_action([swaymsg, expr], "swaymsg", f"Window {command.value} via swaymsg")
        if session in {"x11", "wayland"}:
            wmctrl, xdotool = self._which("wmctrl"), self._which("xdotool")
            if command is WindowCommand.MINIMIZE and xdotool:
                return self._run_action([xdotool, "getactivewindow", "windowminimize"], "xdotool", "Minimized window")
            if wmctrl:
                return self._run_action(_wmctrl_window_argv(wmctrl, command, target), "wmctrl", f"Window {command.value} via wmctrl")
            if xdotool:
                return self._run_action(_xdotool_window_argv(xdotool, command, target), "xdotool", f"Window {command.value} via xdotool")
        return AdapterResult(ok=False, code="missing_tool", message=f"No window manager tool available for session '{session}'")

    def media_control(self, command: MediaCommand) -> AdapterResult:
        playerctl = self._which("playerctl")
        if not playerctl:
            return AdapterResult(ok=False, code="missing_tool", message="playerctl is required for Linux media control")
        return self._run_action([playerctl, _MEDIA_PLAYERCTL_MAP[command]], "playerctl", f"Executed media {command.value}")

    def volume_control(self, command: VolumeCommand, level: int | None = None) -> AdapterResult:
        clamped: int | None = None
        if command is VolumeCommand.SET:
            if level is None:
                return AdapterResult(ok=False, code="invalid_argument", message="Volume level is required for SET")
            clamped = max(0, min(100, int(level)))
        for tool, table, set_args in (
            ("wpctl", _WPCTL_MAP, ("set-volume", "@DEFAULT_AUDIO_SINK@", f"{clamped or 0}%")),
            ("pactl", _PACTL_MAP, ("set-sink-volume", "@DEFAULT_SINK@", f"{clamped or 0}%")),
            ("amixer", _AMIXER_MAP, ("sset", "Master", f"{clamped or 0}%")),
        ):
            if exe := self._which(tool):
                args = table.get(command) or set_args
                return self._run_action([exe, *args], tool, f"Volume {command.value} via {tool}", extra={"level": clamped})
        return AdapterResult(ok=False, code="missing_tool", message="No volume tool found (install wpctl, pactl, or amixer)")

    def clipboard_read(self) -> AdapterResult:
        session = self.detect_session_type()
        candidates: list[tuple[str, list[str]]] = []
        if session == "wayland" and (wl_paste := self._which("wl-paste")):
            candidates.append(("wl-paste", [wl_paste, "--no-newline"]))
        if session in {"wayland", "x11"}:
            if xclip := self._which("xclip"):
                candidates.append(("xclip", [xclip, "-selection", "clipboard", "-o"]))
            if xsel := self._which("xsel"):
                candidates.append(("xsel", [xsel, "--clipboard", "--output"]))
        if not candidates:
            return AdapterResult(ok=False, code="missing_tool", message="No clipboard tool found (install wl-clipboard, xclip, or xsel)")
        backend, argv = candidates[0]
        res = self._run_safe(argv)
        if res is None or res.returncode != 0:
            return AdapterResult(ok=False, code="clipboard_failed", message=(res.stderr.strip() if res else "") or f"{backend} failed", data={"backend": backend})
        return AdapterResult(ok=True, message="Read clipboard", data={"text": res.stdout, "backend": backend})

    def clipboard_write(self, text: str) -> AdapterResult:
        session = self.detect_session_type()
        if session == "wayland" and (wl_copy := self._which("wl-copy")):
            return self._run_action([wl_copy], "wl-copy", "Wrote clipboard", input_text=text, extra={"length": len(text)})
        if session in {"wayland", "x11"}:
            if xclip := self._which("xclip"):
                return self._run_action([xclip, "-selection", "clipboard", "-i"], "xclip", "Wrote clipboard", input_text=text, extra={"length": len(text)})
            if xsel := self._which("xsel"):
                return self._run_action([xsel, "--clipboard", "--input"], "xsel", "Wrote clipboard", input_text=text, extra={"length": len(text)})
        return AdapterResult(ok=False, code="missing_tool", message="No clipboard tool found (install wl-clipboard, xclip, or xsel)")

    def inject_text(self, text: str) -> AdapterResult:
        if not text:
            return AdapterResult(ok=True, message="No text to inject", data={"length": 0})
        session = self.detect_session_type()
        if session == "wayland":
            if ydotool := self._which("ydotool"):
                return self._run_action([ydotool, "type", "--", text], "ydotool", f"Injected {len(text)} character(s)", extra={"length": len(text)})
            if wtype := self._which("wtype"):
                return self._run_action([wtype, "--", text], "wtype", f"Injected {len(text)} character(s)", extra={"length": len(text)})
            return AdapterResult(
                ok=False,
                code="wayland_portal_required",
                message="Wayland text injection requires ydotool, wtype, or xdg-desktop-portal/libei permission",
                data={"session_type": session},
            )
        if session == "x11":
            if xdotool := self._which("xdotool"):
                return self._run_action([xdotool, "type", "--clearmodifiers", "--", text], "xdotool", f"Injected {len(text)} character(s)", extra={"length": len(text)})
            return AdapterResult(ok=False, code="missing_tool", message="xdotool is required for X11 text injection")
        return AdapterResult(ok=False, code="missing_tool", message=f"No text injection backend available for session '{session}'")

    def _run_action(
        self, argv: Sequence[str], backend: str, ok_message: str, *, input_text: str | None = None, extra: dict[str, object] | None = None
    ) -> AdapterResult:
        res = self._run_safe(argv, input_text=input_text)
        data: dict[str, object] = {"backend": backend, **(extra or {})}
        if res is None or res.returncode != 0:
            return AdapterResult(ok=False, code="command_failed", message=(res.stderr.strip() if res else "") or f"{backend} command failed", data=data)
        return AdapterResult(ok=True, message=ok_message, data=data)


def _wmctrl_window_argv(wmctrl: str, command: WindowCommand, target: str | None) -> list[str]:
    win = target or ":ACTIVE:"
    if command is WindowCommand.FOCUS and target:
        return [wmctrl, "-a", target]
    if command is WindowCommand.CLOSE:
        return [wmctrl, "-c", win]
    if command is WindowCommand.MAXIMIZE:
        return [wmctrl, "-r", win, "-b", "add,maximized_vert,maximized_horz"]
    if command is WindowCommand.MINIMIZE:
        return [wmctrl, "-r", win, "-b", "add,hidden"]
    return [wmctrl, "-r", win, "-e", "0,0,0,960,1080" if command is WindowCommand.TILE_LEFT else "0,960,0,960,1080"]


def _xdotool_window_argv(xdotool: str, command: WindowCommand, target: str | None) -> list[str]:
    if command is WindowCommand.FOCUS and target:
        return [xdotool, "search", "--name", target, "windowactivate"]
    if command is WindowCommand.CLOSE:
        return [xdotool, "getactivewindow", "windowclose"]
    if command is WindowCommand.MINIMIZE:
        return [xdotool, "getactivewindow", "windowminimize"]
    return [xdotool, "getactivewindow", "windowactivate"]
