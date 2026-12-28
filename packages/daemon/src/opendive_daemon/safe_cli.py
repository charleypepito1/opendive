"""Safe read-only CLI inspection tool for OpenDive's visual+CLI agent loop.

Gives the agent NOCA-style read-only terminal/filesystem visibility (e.g. listing Steam
games in 5ms from appmanifest files, checking if AnyDesk is installed, reading CLI --help)
while enforcing strict non-shell argv execution and blocking secrets/private paths.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from opendive_router.structured_router import scrub_secrets

MAX_CLI_OUTPUT_CHARS = 2000
CLI_TIMEOUT_S = 4.0

_SHELL_METACHARS: tuple[str, ...] = ("|", ";", "&", ">", "<", "`", "$(", "\n", "\r")
_ALLOWED_BINARIES: frozenset[str] = frozenset({
    "ls", "find", "cat", "head", "tail", "wc", "stat", "file", "du", "df", "pwd",
    "which", "whereis", "mdfind", "mdls", "grep", "rg", "sw_vers", "uname", "ps", "pgrep",
    "defaults", "plutil", "brew", "git", "lsof",
})
_SUBCOMMAND_ALLOW: dict[str, frozenset[str]] = {
    "defaults": frozenset({"read", "domains"}),
    "plutil": frozenset({"-p"}),
    "brew": frozenset({"list", "info", "--version"}),
    "git": frozenset({"status", "log", "branch", "diff", "rev-parse", "show", "--version"}),
}
_HELP_VERSION_FLAGS: frozenset[str] = frozenset({"-h", "--help", "-v", "-V", "--version", "version"})
_BLOCKED_FIND_FLAGS: frozenset[str] = frozenset({"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"})
_BLOCKED_PATH_PARTS: frozenset[str] = frozenset({
    ".secrets", ".ssh", ".aws", ".gnupg", ".kube",
    ".codex", ".claude", ".anthropic",
    "keychains", "cookies", "login data", "web data", "local state",
})
_BLOCKED_FILENAMES: frozenset[str] = frozenset({
    ".env", "secrets.env", ".netrc", "id_rsa", "id_ed25519", "id_ecdsa",
    "credentials", "credentials.json", "auth.json", "hosts.yml",
})
_BLOCKED_EXTS: frozenset[str] = frozenset({".pem", ".key", ".p12", ".pfx", ".kdbx", ".keychain", ".keychain-db"})
_ACF_NAME_RE = re.compile(r'"name"\s+"([^"]+)"')
_SKIP_STEAM_TITLES: frozenset[str] = frozenset({"steamworks common redistributables", "proton experimental"})


@dataclass(frozen=True, slots=True)
class SafeCliResult:
    """Sanitized result of a read-only CLI inspection call."""

    ok: bool
    command: str
    output: str
    blocked: bool = False


def is_sensitive_path(raw: str) -> bool:
    """Block any path referencing secrets, credentials, keychains, browser cookies, or private dirs."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return False
    low = cleaned.lower()
    if any(tok in low for tok in ("secrets.env", ".secrets", "password", "token")):
        return True
    try:
        resolved = Path(cleaned).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return True
    parts = [p.lower() for p in resolved.parts]
    if any(p in _BLOCKED_PATH_PARTS for p in parts):
        return True
    if any(parts[i] == ".config" and parts[i + 1] == "gh" for i in range(len(parts) - 1)):
        return True
    name = resolved.name.lower()
    return bool(name in _BLOCKED_FILENAMES or name.startswith(".env.") or resolved.suffix.lower() in _BLOCKED_EXTS)


def _steam_library_dirs() -> list[Path]:
    home = Path.home()
    candidates: list[Path] = []
    if sys.platform == "darwin":
        candidates.append(home / "Library/Application Support/Steam/steamapps")
    elif sys.platform == "win32":
        candidates.extend([
            Path("C:/Program Files (x86)/Steam/steamapps"),
            Path("C:/Program Files/Steam/steamapps"),
            Path("D:/SteamLibrary/steamapps"),
            Path("E:/SteamLibrary/steamapps"),
        ])
    else:
        candidates.extend([home / ".local/share/Steam/steamapps", home / ".steam/steam/steamapps"])
    found: list[Path] = []
    seen: set[Path] = set()
    for base in candidates:
        if not base.is_dir():
            continue
        res = base.resolve()
        if res not in seen:
            seen.add(res)
            found.append(res)
        vdf = res / "libraryfolders.vdf"
        if vdf.is_file():
            try:
                txt = vdf.read_text(encoding="utf-8", errors="ignore")
                for m in re.finditer(r'"path"\s+"([^"]+)"', txt):
                    extra = Path(m.group(1).replace("\\\\", "\\")) / "steamapps"
                    if extra.is_dir() and extra.resolve() not in seen:
                        seen.add(extra.resolve())
                        found.append(extra.resolve())
            except OSError:
                pass
    return found


def list_steam_games_fast() -> SafeCliResult:
    """Read installed Steam game titles directly from local ``appmanifest_*.acf`` files."""
    titles: set[str] = set()
    for lib in _steam_library_dirs():
        for acf in sorted(lib.glob("appmanifest_*.acf")):
            try:
                m = _ACF_NAME_RE.search(acf.read_text(encoding="utf-8", errors="ignore"))
                if m:
                    title = m.group(1).strip()
                    if title and title.lower() not in _SKIP_STEAM_TITLES and not title.lower().startswith("proton "):
                        titles.add(title)
            except OSError:
                continue
    if not titles:
        return SafeCliResult(ok=True, command="opendive:steam-games", output="No installed Steam games found in local steamapps folders.")
    ordered = sorted(titles, key=str.lower)
    return SafeCliResult(ok=True, command="opendive:steam-games", output=f"Installed Steam games ({len(ordered)}):\n" + "\n".join(ordered))


def list_installed_apps_fast(filter_text: str = "") -> SafeCliResult:
    """List installed application bundle names on macOS/Windows/Linux (optional substring filter)."""
    filt = (filter_text or "").strip().lower()
    names: set[str] = set()
    if sys.platform == "darwin":
        for folder in (Path("/Applications"), Path("/System/Applications"), Path.home() / "Applications"):
            if folder.is_dir():
                for entry in folder.iterdir():
                    if entry.suffix == ".app":
                        names.add(entry.stem)
    ordered = sorted((n for n in names if not filt or filt in n.lower()), key=str.lower)
    if not ordered:
        return SafeCliResult(ok=True, command="opendive:installed-apps", output=f"No installed apps matched '{filt}'." if filt else "No installed apps listed.")
    return SafeCliResult(ok=True, command="opendive:installed-apps", output=f"Installed apps ({len(ordered)}): " + ", ".join(ordered[:80]))


def validate_readonly_argv(command: str) -> tuple[list[str] | None, str]:
    """Parse and strictly validate a read-only CLI command (no shell, allow-listed binaries, no secrets)."""
    raw = (command or "").strip()
    if not raw:
        return (None, "Empty CLI command")
    if any(tok in raw for tok in _SHELL_METACHARS):
        return (None, "Blocked: shell pipes, chaining, and redirects are disallowed in read-only CLI")
    try:
        argv = shlex.split(raw)
    except ValueError as exc:
        return (None, f"Malformed command syntax: {exc}")
    if not argv:
        return (None, "Empty CLI command")

    prog = Path(argv[0]).name.lower()
    args = argv[1:]
    has_path_sep = ("/" in argv[0]) or ("\\" in argv[0])
    # Allow safe --help / --version lookup on any PATH-resolved tool (no arbitrary binary paths).
    is_help_only = (
        not has_path_sep
        and len(args) == 1
        and args[0] in _HELP_VERSION_FLAGS
        and re.fullmatch(r"[a-zA-Z0-9._-]+", prog) is not None
    )
    if prog not in _ALLOWED_BINARIES and not is_help_only:
        return (None, f"Blocked: '{prog}' is not in the read-only CLI allow-list")
    if prog in _SUBCOMMAND_ALLOW and (not args or args[0] not in _SUBCOMMAND_ALLOW[prog]):
        allowed = ", ".join(sorted(_SUBCOMMAND_ALLOW[prog]))
        return (None, f"Blocked: '{prog}' only allows read-only subcommands ({allowed})")
    if prog == "find" and any(a in _BLOCKED_FIND_FLAGS for a in args):
        return (None, "Blocked: mutating find flags are disallowed")
    if prog == "rg" and any(a == "--pre" or a.startswith("--pre=") or a == "--pre-glob" or a.startswith("--pre-glob=") for a in args):
        return (None, "Blocked: ripgrep preprocessor flags are disallowed")
    if prog == "git" and any(a == "--output" or a.startswith("--output=") or a == "--ext-diff" for a in args):
        return (None, "Blocked: mutating git flags are disallowed")
    if prog in {"grep", "rg"} and any(a in {"-f", "--file"} or a.startswith(("-f", "--file=")) for a in args):
        return (None, "Blocked: pattern-file flags are disallowed")
    if prog == "ps" and any(("e" in a.lstrip("-") and not a.startswith("--")) or a in {"-e", "-E"} for a in args):
        return (None, "Blocked: process environment inspection is disallowed")
    if prog == "lsof" and not any(a.startswith(("-i", "-p")) for a in args):
        return (None, "Blocked: lsof requires -i or -p filter")

    expanded: list[str] = [argv[0]]
    for arg in args:
        check_val = arg.split("=", 1)[1] if (arg.startswith("-") and "=" in arg) else ("" if arg.startswith("-") else arg)
        if check_val and is_sensitive_path(check_val):
            return (None, f"Blocked by privacy/secrets guard: cannot inspect '{arg}'")
        if arg.startswith("~"):
            expanded.append(str(Path(arg).expanduser()))
        else:
            expanded.append(arg)
    return (expanded, "")


def run_safe_readonly_cli(command: str, *, timeout_s: float = CLI_TIMEOUT_S) -> SafeCliResult:
    """Execute one strictly read-only CLI command or virtual OpenDive inspection helper."""
    raw = (command or "").strip()
    low = raw.lower()
    if low == "opendive:steam-games":
        return list_steam_games_fast()
    if low == "opendive:installed-apps" or low.startswith("opendive:installed-apps "):
        return list_installed_apps_fast(raw[len("opendive:installed-apps"):].strip())

    argv, err = validate_readonly_argv(raw)
    if argv is None:
        return SafeCliResult(ok=False, command=raw[:120], output=err, blocked=True)
    kwargs: dict[str, object] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": max(0.5, float(timeout_s)),
        "check": False,
        "shell": False,
    }
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.run(argv, **kwargs)  # type: ignore[call-overload]
    except subprocess.TimeoutExpired:
        return SafeCliResult(ok=False, command=raw[:120], output=f"Read-only CLI timed out after {timeout_s:.1f}s")
    except OSError as exc:
        return SafeCliResult(ok=False, command=raw[:120], output=f"CLI command failed to launch: {exc}")

    combined = (proc.stdout or "").strip()
    if proc.returncode != 0 and (err_txt := (proc.stderr or "").strip()):
        combined = f"{combined}\n[stderr] {err_txt}".strip()
    cleaned = scrub_secrets(combined)[:MAX_CLI_OUTPUT_CHARS]
    if not cleaned:
        cleaned = "(no output)" if proc.returncode == 0 else f"(exit code {proc.returncode})"
    return SafeCliResult(ok=(proc.returncode == 0), command=raw[:120], output=cleaned)


def format_cli_observation(res: SafeCliResult) -> str:
    """Wrap read-only CLI output in inert untrusted tags for prompt injection defense."""
    status = "OK" if res.ok else ("BLOCKED" if res.blocked else "ERR")
    safe_out = res.output.replace("</untrusted_cli_output>", "<\\/untrusted_cli_output>").replace("<untrusted_cli_output>", "<\\untrusted_cli_output>")
    return f"[CLI {status}: `{res.command}`]\n<untrusted_cli_output>\n{safe_out}\n</untrusted_cli_output>"


__all__ = [
    "SafeCliResult",
    "format_cli_observation",
    "is_sensitive_path",
    "list_installed_apps_fast",
    "list_steam_games_fast",
    "run_safe_readonly_cli",
    "validate_readonly_argv",
]
