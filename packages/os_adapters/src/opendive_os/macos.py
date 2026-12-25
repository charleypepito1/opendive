"""Native macOS (darwin) OSAdapter implementation for OpenDive."""

from __future__ import annotations

import os
import plistlib
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from xml.parsers.expat import ExpatError

from opendive_os.base import (
    ActiveWindowInfo,
    AdapterResult,
    AppEntry,
    MediaCommand,
    VolumeCommand,
    WindowCommand,
)
from opendive_os.macos_input import inject_text_macos
from opendive_os.tab_switcher import (
    activate_macos_running_app,
    frontmost_macos_app_name,
    list_running_macos_apps,
    surface_macos_app,
    surface_macos_browser,
)

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]
StdinCommandRunner = Callable[[list[str], str], subprocess.CompletedProcess[str]]

_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_AQUA_ENV_KEYS = ("__CFBundleIdentifier", "LaunchInstanceID", "Apple_PubSub_Socket_Render", "TERM_PROGRAM")
_FIELD_SEP = "\x1f"
_VOLUME_STEP = 10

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

_MEDIA_COMMANDS: dict[MediaCommand, tuple[str, str]] = {
    MediaCommand.PLAY: ("play", "play"),
    MediaCommand.PAUSE: ("pause", "pause"),
    MediaCommand.TOGGLE: ("playpause", "playpause"),
    MediaCommand.NEXT: ("next track", "next track"),
    MediaCommand.PREVIOUS: ("previous track", "previous track"),
    MediaCommand.STOP: ("pause", "stop"),
}

_VOLUME_SCRIPTS: dict[VolumeCommand, str] = {
    VolumeCommand.MUTE: "set volume output muted true",
    VolumeCommand.UNMUTE: "set volume output muted false",
    VolumeCommand.TOGGLE_MUTE: "set volume output muted (not (output muted of (get volume settings)))",
    VolumeCommand.UP: (
        f"set nxt to (output volume of (get volume settings)) + {_VOLUME_STEP}\n"
        "if nxt > 100 then set nxt to 100\nset volume output volume nxt"
    ),
    VolumeCommand.DOWN: (
        f"set nxt to (output volume of (get volume settings)) - {_VOLUME_STEP}\n"
        "if nxt < 0 then set nxt to 0\nset volume output volume nxt"
    ),
}

_WINDOW_BOUNDS: dict[WindowCommand, tuple[str, str]] = {
    WindowCommand.MAXIMIZE: ("{0, 25}", "{screenW, screenH - 25}"),
    WindowCommand.TILE_LEFT: ("{0, 25}", "{round (screenW / 2), screenH - 25}"),
    WindowCommand.TILE_RIGHT: ("{round (screenW / 2), 25}", "{round (screenW / 2), screenH - 25}"),
}

_ACTIVE_WINDOW_SCRIPT = (
    'set appName to ""\nset winTitle to ""\nset tabUrl to ""\n'
    'try\n  tell application "System Events"\n'
    "    set frontProc to first application process whose frontmost is true\n"
    "    set appName to name of frontProc\n"
    "    try\n      set winTitle to name of front window of frontProc\n    end try\n"
    "  end tell\nend try\n"
    "try\n"
    '  if appName is "Safari" then\n'
    '    tell application "Safari" to set tabUrl to URL of current tab of front window\n'
    '  else if appName is in {"Google Chrome", "Brave Browser", "Microsoft Edge", "Arc"} then\n'
    "    tell application appName to set tabUrl to URL of active tab of front window\n"
    "  end if\nend try\n"
    f'return appName & "{_FIELD_SEP}" & winTitle & "{_FIELD_SEP}" & tabUrl'
)


def _err(code: str, message: str, data: dict[str, object] | None = None) -> AdapterResult:
    return AdapterResult(ok=False, code=code, message=message, data=data or {})


def _escape_applescript(value: str) -> str:
    """Escape backslashes and double quotes for safe AppleScript string literals."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _validate_target(value: str, *, label: str) -> tuple[str | None, AdapterResult | None]:
    cleaned = value.strip()
    if not cleaned:
        return None, _err("invalid_argument", f"{label} must not be empty")
    if any(ch in cleaned for ch in ("\x00", "\n", "\r")):
        return None, _err("invalid_argument", f"{label} contains forbidden control characters")
    if cleaned.startswith("-"):
        return None, _err("invalid_argument", f"{label} must not start with '-'")
    return cleaned, None


def _is_permission_error(stderr: str) -> bool:
    lower = stderr.lower()
    return any(
        token in lower
        for token in ("not allowed assistive access", "not authorized to send apple events", "-25211", "(-1743)")
    )


def _derive_aliases(display_name: str, bundle_stem: str, bundle_name: str | None) -> tuple[str, ...]:
    """Build deduplicated lowercase aliases for a macOS application bundle."""
    canonical = display_name.strip().lower()
    candidates: list[str] = list(_KNOWN_APP_ALIASES.get(canonical, ()))

    for suffix in (" browser", " desktop"):
        if canonical.endswith(suffix):
            trimmed = canonical[: -len(suffix)].strip()
            if trimmed:
                candidates.append(trimmed)

    if canonical.startswith("google "):
        trimmed = canonical[len("google ") :].strip()
        if trimmed:
            candidates.append(trimmed)

    for extra in (bundle_stem, bundle_name):
        if extra:
            norm_extra = extra.strip().lower()
            if norm_extra and norm_extra != canonical:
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


class MacOSAdapter:
    """Deterministic macOS implementation of the OpenDive OSAdapter protocol."""

    os_name: Literal["darwin"] = "darwin"

    def __init__(
        self,
        runner: CommandRunner | None = None,
        app_dirs: Sequence[Path] | None = None,
        *,
        stdin_runner: StdinCommandRunner | None = None,
        env: Mapping[str, str] | None = None,
        text_injector: Callable[[str], AdapterResult] | None = None,
    ) -> None:
        self._runner = runner
        self._stdin_runner = stdin_runner
        self._app_dirs = tuple(app_dirs) if app_dirs is not None else None
        self._env = dict(env) if env is not None else None
        self._text_injector = text_injector
        self._win_cache: tuple[float, ActiveWindowInfo] | None = None
        self._osascript_backoff_until: float = 0.0

    def _run(
        self,
        argv: list[str],
        *,
        input_text: str | None = None,
        timeout: float = 5.0,
    ) -> tuple[subprocess.CompletedProcess[str] | None, AdapterResult | None]:
        try:
            if input_text is not None and self._stdin_runner is not None:
                return self._stdin_runner(argv, input_text), None
            if self._runner is not None:
                return self._runner(argv), None
            proc = subprocess.run(
                argv,
                input=input_text,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
                shell=False,
            )
            return proc, None
        except subprocess.TimeoutExpired:
            return None, _err("timeout", f"Command timed out after {timeout:.1f}s: {argv[0]}")
        except OSError as exc:
            return None, _err("os_error", f"Failed to execute {argv[0]}: {exc}")

    def _result_from_proc(
        self,
        proc: subprocess.CompletedProcess[str],
        *,
        ok_message: str,
        data: dict[str, object] | None = None,
    ) -> AdapterResult:
        if proc.returncode == 0:
            return AdapterResult(ok=True, message=ok_message, code="ok", data=data or {})
        err_text = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        code = "permission_denied" if _is_permission_error(err_text) else "command_failed"
        return _err(code, err_text, data)

    def _exec(
        self,
        argv: list[str],
        *,
        ok_message: str,
        data: dict[str, object] | None = None,
        input_text: str | None = None,
        timeout: float = 5.0,
    ) -> AdapterResult:
        proc, err = self._run(argv, input_text=input_text, timeout=timeout)
        if err is not None or proc is None:
            return err or _err("os_error", f"Failed to execute {argv[0]}", data)
        return self._result_from_proc(proc, ok_message=ok_message, data=data)

    def detect_session_type(self) -> str:
        """Return ``'aqua'`` for local GUI sessions or ``'ssh'`` when SSH lacks Aqua context."""
        env = self._env if self._env is not None else os.environ
        if env.get("SSH_CONNECTION") and not any(env.get(key) for key in _AQUA_ENV_KEYS):
            return "ssh"
        return "aqua"

    def get_active_window(self) -> ActiveWindowInfo:
        """Query frontmost app, window title, and optional browser URL with 0.1 ms AppKit fast-path."""
        session = self.detect_session_type()
        if self._runner is None:
            now = time.monotonic()
            fast_app = frontmost_macos_app_name()
            if self._win_cache is not None and (now - self._win_cache[0]) <= 0.4 and self._win_cache[1].app_name == fast_app:
                return self._win_cache[1]
            if fast_app and now < self._osascript_backoff_until:
                info = ActiveWindowInfo(os_name=self.os_name, session_type=session, app_name=fast_app)
                self._win_cache = (now, info)
                return info
        proc, err = self._run(["osascript", "-e", _ACTIVE_WINDOW_SCRIPT], timeout=1.0 if self._runner is not None else 0.35)
        if err is not None or proc is None or proc.returncode != 0:
            if self._runner is None:
                self._osascript_backoff_until = time.monotonic() + 60.0
            info = ActiveWindowInfo(os_name=self.os_name, session_type=session, app_name=frontmost_macos_app_name() if self._runner is None else "")
            if self._runner is None:
                self._win_cache = (time.monotonic(), info)
            return info
        parts = proc.stdout.rstrip("\r\n").split(_FIELD_SEP)
        app_name = (parts[0].strip() if len(parts) >= 1 else "") or (frontmost_macos_app_name() if self._runner is None else "")
        title = parts[1].strip() if len(parts) >= 2 else ""
        url = (parts[2].strip() or None) if len(parts) >= 3 else None
        if self._runner is None and not title and url is None:
            # Automation TCC returned no title/URL; back off 230ms osascript calls and serve 0.1ms AppKit.
            self._osascript_backoff_until = time.monotonic() + 60.0
        info = ActiveWindowInfo(os_name=self.os_name, session_type=session, app_name=app_name, window_title=title, url=url)
        if self._runner is None:
            self._win_cache = (time.monotonic(), info)
        return info

    def list_installed_apps(self) -> list[AppEntry]:
        """Scan macOS application directories and parse optional ``Info.plist`` metadata."""
        scan_dirs = self._app_dirs if self._app_dirs is not None else _default_app_dirs()
        seen_paths: set[str] = set()
        entries: list[AppEntry] = []

        for directory in scan_dirs:
            try:
                iterator = os.scandir(directory)
            except OSError:
                continue
            with iterator:
                for dir_entry in iterator:
                    if not dir_entry.name.endswith(".app") or dir_entry.path in seen_paths:
                        continue
                    seen_paths.add(dir_entry.path)
                    stem = dir_entry.name[:-4]
                    bundle_id, display_name, bundle_name = _read_bundle_plist(dir_entry.path)
                    name = display_name or stem
                    entries.append(AppEntry(name=name, path=dir_entry.path, bundle_id=bundle_id, aliases=_derive_aliases(name, stem, bundle_name)))

        entries.sort(key=lambda item: (item.name.lower(), item.path))
        return entries

    def list_open_windows(self) -> list[str]:
        """Return currently running GUI macOS apps via zero-TCC AppKit so the planner sees running apps."""
        return list_running_macos_apps() if self._runner is None else []

    def _discover_app_bundle(self, query: str) -> str | None:
        """Resolve any installed macOS app via AppIndex + Spotlight ``mdfind`` fallback."""
        from opendive_os.app_index import AppIndex

        if (match := AppIndex(self.list_installed_apps()).match(query, min_score=76.0)) is not None and match.entry.path:
            return match.entry.path
        safe = re.sub(r"[^A-Za-z0-9 ._+-]", "", query).strip()
        if not safe:
            return None
        proc, err = self._run(
            ["mdfind", f"kMDItemContentType == 'com.apple.application-bundle' && kMDItemFSName == '*{safe}*'c"],
            timeout=1.5,
        )
        if err is not None or proc is None or proc.returncode != 0:
            return None
        cands = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().endswith(".app") and "/Trash/" not in ln]
        if not cands:
            return None
        cands.sort(key=lambda p: (0 if p.startswith(("/Applications/", "/System/Applications/")) else 1, len(Path(p).stem)))
        return cands[0]

    def _wait_app_visible(self, target_name: str, *, timeout_s: float = 1.5) -> None:
        """Wait briefly for a cold-launched macOS app (e.g. Electron/Discord) to surface."""
        needle = Path(target_name).stem.lower() if target_name.lower().endswith(".app") else target_name.strip().lower()
        if not needle:
            return
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            cur = frontmost_macos_app_name().lower()
            if cur and (needle in cur or cur in needle):
                return
            time.sleep(0.15)

    def _open_or_focus_live(self, resolved: str, *, is_focus: bool) -> AdapterResult:
        is_path = "/" in resolved or resolved.startswith("~")
        if not is_path and self._runner is None:
            # 1. Already running WITH a visible window (or Steam game): instant zero-relaunch AppKit focus.
            if activate_macos_running_app(app_name=resolved, require_visible_window=True) is not None:
                msg = f"Focused {resolved}" if is_focus else f"Focused already-running {resolved}"
                return AdapterResult(ok=True, message=msg, code="ok", data={"app_name": resolved, "target": resolved, "already_running": True})
            # 2. Running in menu bar / Dock with NO visible window (e.g. Discord closed-to-tray): reopen via bundle ID!
            if (running_id := activate_macos_running_app(app_name=resolved, require_visible_window=False)) is not None and "." in running_id:
                reopen_res = self._exec(["open", "-b", running_id], ok_message=f"Reopened {resolved}", data={"app_name": resolved, "target": resolved, "bundle_id": running_id})
                if reopen_res.ok:
                    activate_macos_running_app(bundle_id=running_id)
                    self._wait_app_visible(resolved, timeout_s=1.2)
                    return reopen_res
        argv = ["open", resolved] if is_path else ["open", "-a", resolved]
        res = self._exec(argv, ok_message=f"{'Focused' if is_focus else 'Opened'} {resolved}", data={"app_name": resolved, "target": resolved})
        if not res.ok and not is_path and self._runner is None and (found_path := self._discover_app_bundle(resolved)) is not None:
            res = self._exec(["open", found_path], ok_message=f"{'Focused' if is_focus else 'Opened'} {Path(found_path).stem}", data={"app_name": Path(found_path).stem, "target": found_path})
        if res.ok and self._runner is None:
            surface_macos_app(resolved)
            self._wait_app_visible(resolved, timeout_s=1.5)
        return res

    def open_app(self, app_name_or_path: str) -> AdapterResult:
        """Open any macOS app by name, alias, bundle path, AppIndex, or Spotlight ``mdfind``."""
        cleaned, err = _validate_target(app_name_or_path, label="Application target")
        if err is not None or cleaned is None:
            return err or _err("invalid_argument", "Invalid target")
        resolved = _resolve_macos_app_name(cleaned) if self._runner is None else cleaned
        return self._open_or_focus_live(resolved, is_focus=False)

    def focus_app(self, app_name: str) -> AdapterResult:
        """Bring any macOS app to the foreground, reopening closed-to-tray windows when needed."""
        cleaned, err = _validate_target(app_name, label="Application name")
        if err is not None or cleaned is None:
            return err or _err("invalid_argument", "Invalid app name")
        resolved = _resolve_macos_app_name(cleaned) if self._runner is None else cleaned
        return self._open_or_focus_live(resolved, is_focus=True)

    def open_url(self, url: str) -> AdapterResult:
        """Validate ``http``/``https`` URL scheme strictly and open via macOS ``open``."""
        cleaned, err = _validate_target(url, label="URL")
        if err is not None or cleaned is None:
            return err or _err("invalid_argument", "Invalid URL")

        parsed = urlsplit(cleaned)
        scheme = parsed.scheme.lower()
        if scheme not in _ALLOWED_URL_SCHEMES:
            return _err(
                "invalid_url_scheme",
                f"Unsupported URL scheme {scheme or '<missing>'!r}; only http and https are allowed",
            )
        if not parsed.netloc:
            return _err("invalid_url", "URL must include a non-empty host")
        from opendive_os.browser_prefs import resolve_effective_browser

        pref = resolve_effective_browser() if self._runner is None else None
        argv = (
            ["open", "-b", pref.bundle_id, cleaned]
            if (pref is not None and pref.source == "user_override" and pref.bundle_id)
            else ["open", cleaned]
        )
        res = self._exec(argv, ok_message=f"Opened URL {cleaned}", data={"url": cleaned})
        if res.ok and self._runner is None:
            surface_macos_browser(pref.bundle_id if pref is not None else None)
        return res

    def media_control(self, command: MediaCommand) -> AdapterResult:
        """Control playback in Spotify or Apple Music deterministically via AppleScript."""
        spotify_cmd, music_cmd = _MEDIA_COMMANDS[command]
        script = (
            'if application "Spotify" is running then\n'
            f'    tell application "Spotify" to {spotify_cmd}\n'
            '    return "Spotify"\n'
            'else if application "Music" is running then\n'
            f'    tell application "Music" to {music_cmd}\n'
            '    return "Music"\n'
            'else\n    return "none"\nend if'
        )
        proc, run_err = self._run(["osascript", "-e", script])
        if run_err is not None or proc is None:
            return run_err or _err("os_error", "Media control failed")
        if proc.returncode == 0 and proc.stdout.strip().lower() == "none":
            return _err("no_media_player", "No supported media player (Spotify or Music) is currently running", {"command": command.value})
        player = proc.stdout.strip() or "system"
        return self._result_from_proc(proc, ok_message=f"Media command '{command.value}' sent to {player}", data={"command": command.value, "player": player})

    def volume_control(self, command: VolumeCommand, level: int | None = None) -> AdapterResult:
        """Control macOS output mute and volume level via ``osascript``."""
        data: dict[str, object] = {"command": command.value}
        if command is VolumeCommand.SET:
            if level is None:
                return _err("invalid_argument", "Volume level (0..100) is required for SET")
            clamped = max(0, min(100, int(level)))
            data["level"] = clamped
            script = f"set volume output volume {clamped}"
        elif command in _VOLUME_SCRIPTS:
            script = _VOLUME_SCRIPTS[command]
        else:
            return _err("unsupported_command", f"Unsupported volume command: {command}")

        return self._exec(["osascript", "-e", script], ok_message=f"Volume command '{command.value}' executed", data=data)

    def window_manage(self, command: WindowCommand, target: str | None = None) -> AdapterResult:
        """Manage the frontmost or targeted application window via System Events."""
        cleaned_target: str | None = None
        if target is not None and target.strip():
            cleaned_target, err = _validate_target(target, label="Window target")
            if err is not None:
                return err

        if command is WindowCommand.FOCUS:
            if cleaned_target is None:
                return _err("invalid_argument", "Target application is required for FOCUS")
            return self.focus_app(cleaned_target)

        proc_expr = (
            f'application process "{_escape_applescript(cleaned_target)}"'
            if cleaned_target is not None
            else "first application process whose frontmost is true"
        )

        if command is WindowCommand.MINIMIZE:
            script = (
                f'tell application "System Events" to tell ({proc_expr}) '
                'to set value of attribute "AXMinimized" of window 1 to true'
            )
        elif command is WindowCommand.CLOSE:
            script = (
                f'tell application "System Events" to tell ({proc_expr}) '
                'to click (first button of window 1 whose subrole is "AXCloseButton")'
            )
        elif command in _WINDOW_BOUNDS:
            pos_expr, size_expr = _WINDOW_BOUNDS[command]
            script = (
                'tell application "Finder" to set desktopBounds to bounds of window of desktop\n'
                "set screenW to item 3 of desktopBounds\nset screenH to item 4 of desktopBounds\n"
                f'tell application "System Events"\n  tell ({proc_expr})\n'
                f"    set position of window 1 to {pos_expr}\n"
                f"    set size of window 1 to {size_expr}\n"
                "  end tell\nend tell"
            )
        else:
            return _err("unsupported_command", f"Unsupported window command: {command}")

        return self._exec(
            ["osascript", "-e", script],
            ok_message=f"Window command '{command.value}' executed",
            data={"command": command.value, "target": cleaned_target},
        )

    def clipboard_read(self) -> AdapterResult:
        """Read UTF-8 text from the macOS pasteboard via ``pbpaste``."""
        proc, run_err = self._run(["pbpaste"])
        if run_err is not None or proc is None:
            return run_err or _err("os_error", "pbpaste failed")
        return self._result_from_proc(proc, ok_message="Clipboard read", data={"text": proc.stdout})

    def clipboard_write(self, text: str) -> AdapterResult:
        """Write UTF-8 text to the macOS pasteboard via ``pbcopy`` stdin."""
        return self._exec(["pbcopy"], ok_message="Clipboard updated", data={"length": len(text)}, input_text=text)

    def inject_text(self, text: str) -> AdapterResult:
        """Inject text via Tier 3A (AX direct) -> Tier 3B (CGEvent Unicode) without touching clipboard."""
        if not text:
            return AdapterResult(ok=True, message="No text to inject", data={"length": 0})
        if self._text_injector is not None:
            return self._text_injector(text)
        return inject_text_macos(text)
