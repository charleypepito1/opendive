"""Cross-platform default & user-preferred browser resolution and correction persistence."""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from opendive_os.tab_switcher import resolve_default_browser_bundle_id


@dataclass(frozen=True, slots=True)
class BrowserSpec:
    """Canonical cross-platform browser identity."""

    name: str
    macos_bundle_id: str
    aliases: tuple[str, ...] = ()
    windows_prog_prefixes: tuple[str, ...] = ()
    linux_desktop_tokens: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ResolvedBrowser:
    """Effective browser chosen from user override or live OS system default."""

    name: str
    bundle_id: str
    source: Literal["user_override", "os_default"]


KNOWN_BROWSERS: tuple[BrowserSpec, ...] = (
    BrowserSpec("Brave Browser", "com.brave.Browser", ("brave", "brave browser"), ("bravehtml", "brave"), ("brave",)),
    BrowserSpec("Google Chrome", "com.google.Chrome", ("chrome", "google chrome"), ("chromehtml", "chrome"), ("google-chrome", "chromium")),
    BrowserSpec("Safari", "com.apple.Safari", ("safari",), (), ()),
    BrowserSpec("Firefox", "org.mozilla.firefox", ("firefox", "mozilla firefox"), ("firefoxurl", "firefox"), ("firefox",)),
    BrowserSpec("Arc", "company.thebrowser.Browser", ("arc", "arc browser"), ("arc",), ("arc",)),
    BrowserSpec("Microsoft Edge", "com.microsoft.edgemac", ("edge", "microsoft edge", "msedge"), ("msedgehtm", "msedge"), ("microsoft-edge", "edge")),
    BrowserSpec("Opera", "com.operasoftware.Opera", ("opera", "opera gx"), ("operastable", "operagx", "opera"), ("opera",)),
    BrowserSpec("Vivaldi", "com.vivaldi.Vivaldi", ("vivaldi",), ("vivaldihtm", "vivaldi"), ("vivaldi",)),
    BrowserSpec("Zen Browser", "app.zen-browser.zen", ("zen", "zen browser"), ("zen",), ("zen",)),
    BrowserSpec("Orion", "com.kagi.kagimacOS", ("orion", "orion browser"), (), ()),
)

_BROWSER_NAMES_ALT = "|".join(
    sorted((re.escape(alias) for spec in KNOWN_BROWSERS for alias in (spec.name, *spec.aliases)), key=len, reverse=True)
)
_PREF_SET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "not Safari, use Brave" / "no, use Chrome" / "use Brave instead"
    re.compile(rf"(?i)\b(?:not\s+(?:{_BROWSER_NAMES_ALT})[\s,]+|no[\s,]+|nope[\s,]+)?(?:please\s+)?(?:always\s+)?(?:use|open(?:\s+(?:links|urls|it|everything))?\s+(?:in|with)|switch(?:\s+(?:my\s+)?(?:default\s+)?browser)?\s+to|set\s+(?:my\s+)?(?:default\s+|preferred\s+)?browser\s+to|utilise[zr]?)\s+(?:the\s+)?(?P<browser>{_BROWSER_NAMES_ALT})\b(?:\s+(?:instead|from\s+now\s+on|as\s+my\s+(?:default\s+|preferred\s+)?browser|by\s+default|[àa]\s+la\s+place|par\s+d[eé]faut|toujours))?"),
)
_PREF_CUE_RE = re.compile(
    r"(?i)\b(?:instead|always|from\s+now\s+on|default\s+browser|preferred\s+browser|my\s+browser|by\s+default|"
    r"set\s+(?:my\s+)?(?:default\s+|preferred\s+)?browser|switch\s+(?:my\s+)?(?:default\s+)?browser|"
    r"open\s+(?:links|urls|everything)\s+(?:in|with)|not\s+(?:" + _BROWSER_NAMES_ALT + r")|"
    r"^(?:no|nope|non)[\s,]+(?:use|utilise)|[àa]\s+la\s+place|toujours|par\s+d[eé]faut|mon\s+navigateur)\b"
)
_PREF_RESET_RE = re.compile(
    r"(?i)\b(?:reset|clear|remove|forget)\s+(?:my\s+)?(?:default\s+|preferred\s+)?browser(?:\s+(?:preference|override|setting))?\b|"
    r"\buse\s+(?:my\s+)?system\s+default\s+browser\b|"
    r"\b(?:r[eé]initialise[zr]?|efface[zr]?)\s+(?:mon\s+)?navigateur(?:\s+par\s+d[eé]faut)?\b"
)


def match_browser_spec(query: str) -> BrowserSpec | None:
    """Resolve a human name, alias, bundle ID, ProgID, or desktop ID to a canonical ``BrowserSpec``."""
    raw = " ".join((query or "").strip().split())
    if not raw:
        return None
    low = raw.lower()
    for spec in KNOWN_BROWSERS:
        if low == spec.name.lower() or low == spec.macos_bundle_id.lower() or low in spec.aliases:
            return spec
    for spec in KNOWN_BROWSERS:
        if any(low.startswith(p) for p in spec.windows_prog_prefixes) or any(tok in low for tok in spec.linux_desktop_tokens):
            return spec
    return None


def default_user_prefs_path() -> Path:
    """Resolve ``user_prefs.json`` respecting ``OPENDIVE_CONFIG_DIR`` / ``OPENDIVE_CACHE_DIR`` isolation."""
    if env_cfg := os.environ.get("OPENDIVE_CONFIG_DIR", "").strip():
        return Path(env_cfg).expanduser() / "user_prefs.json"
    if env_cache := os.environ.get("OPENDIVE_CACHE_DIR", "").strip():
        return Path(env_cache).expanduser() / "user_prefs.json"
    return Path.home() / ".config" / "opendive" / "user_prefs.json"


def _detect_windows_default_browser() -> BrowserSpec | None:
    try:
        winreg: Any = importlib.import_module("winreg")
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice",
        ) as key:
            prog_id, _ = winreg.QueryValueEx(key, "ProgId")
        return match_browser_spec(str(prog_id or ""))
    except Exception:
        return None


def _detect_linux_default_browser() -> BrowserSpec | None:
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        proc = subprocess.run(
            ["xdg-settings", "get", "default-web-browser"],
            capture_output=True, text=True, check=False, timeout=0.4,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return match_browser_spec(proc.stdout.strip())
    return None


def detect_os_default_browser(*, platform: str | None = None, home: Path | None = None) -> ResolvedBrowser:
    """Detect the host OS's configured default web browser across macOS, Windows, and Linux."""
    plat = sys.platform if platform is None else platform
    if plat == "darwin":
        bid = resolve_default_browser_bundle_id(home=home)
        if (spec := match_browser_spec(bid)) is not None:
            return ResolvedBrowser(name=spec.name, bundle_id=spec.macos_bundle_id, source="os_default")
        pretty = bid.rsplit(".", 1)[-1].replace("-", " ").title() if bid else "Safari"
        return ResolvedBrowser(name=pretty, bundle_id=bid or "com.apple.Safari", source="os_default")
    if plat == "win32":
        spec = _detect_windows_default_browser()
        return ResolvedBrowser(name=spec.name, bundle_id="", source="os_default") if spec else ResolvedBrowser(name="Microsoft Edge", bundle_id="", source="os_default")
    spec = _detect_linux_default_browser()
    return ResolvedBrowser(name=spec.name, bundle_id="", source="os_default") if spec else ResolvedBrowser(name="Firefox", bundle_id="", source="os_default")


def _load_prefs_dict(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return dict(raw) if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_prefs_dict(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=".user_prefs.", suffix=".tmp", delete=False) as fh:
            tmp = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp is not None:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
        raise


def resolve_effective_browser(*, prefs_path: Path | None = None, platform: str | None = None, home: Path | None = None) -> ResolvedBrowser:
    """Return the user's saved preferred browser if set, otherwise the live OS system default."""
    target = prefs_path or default_user_prefs_path()
    data = _load_prefs_dict(target)
    saved_name = str(data.get("preferred_browser") or "").strip()
    saved_bid = str(data.get("preferred_browser_bundle_id") or "").strip()
    if saved_name:
        spec = match_browser_spec(saved_name) or match_browser_spec(saved_bid)
        if spec is not None:
            return ResolvedBrowser(name=spec.name, bundle_id=saved_bid or spec.macos_bundle_id, source="user_override")
        return ResolvedBrowser(name=saved_name, bundle_id=saved_bid, source="user_override")
    return detect_os_default_browser(platform=platform, home=home)


def save_preferred_browser(browser_query: str, *, prefs_path: Path | None = None) -> ResolvedBrowser:
    """Persist a user-corrected preferred browser to ``user_prefs.json`` atomically."""
    spec = match_browser_spec(browser_query)
    name = spec.name if spec is not None else " ".join(browser_query.strip().split())
    bid = spec.macos_bundle_id if spec is not None else ""
    if not name:
        raise ValueError("Browser name must be non-empty")
    target = prefs_path or default_user_prefs_path()
    data = _load_prefs_dict(target)
    data["preferred_browser"] = name
    if bid:
        data["preferred_browser_bundle_id"] = bid
    else:
        data.pop("preferred_browser_bundle_id", None)
    _write_prefs_dict(target, data)
    return ResolvedBrowser(name=name, bundle_id=bid, source="user_override")


def clear_preferred_browser(*, prefs_path: Path | None = None, platform: str | None = None, home: Path | None = None) -> ResolvedBrowser:
    """Remove any saved browser override and revert to the live OS default browser."""
    target = prefs_path or default_user_prefs_path()
    data = _load_prefs_dict(target)
    if "preferred_browser" in data or "preferred_browser_bundle_id" in data:
        data.pop("preferred_browser", None)
        data.pop("preferred_browser_bundle_id", None)
        _write_prefs_dict(target, data)
    return detect_os_default_browser(platform=platform, home=home)


def parse_browser_preference_utterance(text: str) -> tuple[Literal["set", "reset"], BrowserSpec | None] | None:
    """Detect natural user browser preference / correction phrases (without stealing 'open Chrome')."""
    raw = " ".join((text or "").strip().split())
    if not raw:
        return None
    if _PREF_RESET_RE.search(raw):
        return ("reset", None)
    if not _PREF_CUE_RE.search(raw):
        return None
    for pat in _PREF_SET_PATTERNS:
        if (m := pat.search(raw)) is not None and (spec := match_browser_spec(m.group("browser"))) is not None:
            return ("set", spec)
    return None


__all__ = [
    "KNOWN_BROWSERS",
    "BrowserSpec",
    "ResolvedBrowser",
    "clear_preferred_browser",
    "default_user_prefs_path",
    "detect_os_default_browser",
    "match_browser_spec",
    "parse_browser_preference_utterance",
    "resolve_effective_browser",
    "save_preferred_browser",
]
