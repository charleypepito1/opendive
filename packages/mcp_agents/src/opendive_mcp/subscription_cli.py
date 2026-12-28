"""Subscription CLI discovery & runner (Claude Code CLI + ChatGPT Desktop Codex helper).

Enables users to run OpenDive on existing Claude Pro/Max (``claude`` CLI) and
ChatGPT Plus/Pro (``codex`` CLI or helper bundled in ``ChatGPT.app``) plans without
paying separate per-token API bills. Zero vendor SDKs, zero persistent screenshots on disk.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_CLAUDE_FAST_MODEL = "claude-sonnet-4-6"
DEFAULT_CLAUDE_THINKER_MODEL = "claude-opus-4-6"

CLAUDE_MODEL_ALIASES: dict[str, str] = {
    "sonnet": DEFAULT_CLAUDE_FAST_MODEL,
    "claude-sonnet": DEFAULT_CLAUDE_FAST_MODEL,
    "opus": DEFAULT_CLAUDE_THINKER_MODEL,
    "claude-opus": DEFAULT_CLAUDE_THINKER_MODEL,
    "haiku": "claude-haiku-4-5",
}


def normalize_claude_cli_model(model: str | None, *, default: str = DEFAULT_CLAUDE_FAST_MODEL) -> str:
    raw = (model or "").strip()
    if not raw:
        return default
    return CLAUDE_MODEL_ALIASES.get(raw.lower(), raw)


def find_chatgpt_desktop_codex() -> Path | None:
    """Discover a ``codex`` helper bundled inside ChatGPT Desktop on macOS/Windows."""
    candidates: list[Path] = []
    if sys.platform == "darwin":
        for app_root in (Path("/Applications/ChatGPT.app"), Path.home() / "Applications" / "ChatGPT.app"):
            candidates.extend(
                [
                    app_root / "Contents" / "Resources" / "codex",
                    app_root / "Contents" / "MacOS" / "codex",
                    app_root / "Contents" / "Helpers" / "codex",
                ]
            )
    elif sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            candidates.append(Path(local_app) / "Programs" / "ChatGPT" / "resources" / "codex.exe")
    return next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)


def find_claude_binary() -> Path | None:
    """Locate the official Anthropic ``claude`` (Claude Code) CLI binary on PATH or standard paths."""
    for name in ("claude", "claude.cmd", "claude.exe") if sys.platform == "win32" else ("claude",):
        if found := shutil.which(name):
            return Path(found)
    home = Path.home()
    candidates: list[Path] = [
        home / ".local" / "bin" / ("claude.exe" if sys.platform == "win32" else "claude"),
        home / ".claude" / "local" / ("claude.exe" if sys.platform == "win32" else "claude"),
    ]
    if sys.platform == "darwin":
        candidates.extend([Path("/opt/homebrew/bin/claude"), Path("/usr/local/bin/claude")])
    elif sys.platform == "win32":
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            candidates.extend([Path(appdata) / "npm" / n for n in ("claude.cmd", "claude.exe")])
    return next((c for c in candidates if c.is_file()), None)


def detect_desktop_apps() -> dict[str, bool]:
    """Check whether ChatGPT.app / Claude.app desktop apps exist locally (zero subprocess)."""
    if sys.platform == "darwin":
        chatgpt = any((r / "ChatGPT.app").is_dir() for r in (Path("/Applications"), Path.home() / "Applications"))
        claude_app = any((r / "Claude.app").is_dir() for r in (Path("/Applications"), Path.home() / "Applications"))
        return {"chatgpt_desktop_found": chatgpt, "claude_desktop_found": claude_app}
    return {"chatgpt_desktop_found": find_chatgpt_desktop_codex() is not None, "claude_desktop_found": False}


def detect_claude_auth(overrides: Mapping[str, Any] | None = None) -> tuple[bool, bool]:
    """Return ``(claude_installed, claude_logged_in)`` using fast local credential checks."""
    ov = overrides or {}
    if "claude_logged_in" in ov:
        logged = bool(ov["claude_logged_in"])
        return bool(ov.get("claude_installed", logged)), logged
    installed = bool(ov["claude_installed"]) if "claude_installed" in ov else (find_claude_binary() is not None)
    if not installed:
        return False, False
    home = Path.home()
    for cred in (home / ".claude" / ".credentials.json", home / ".claude" / "credentials.json"):
        with contextlib.suppress(OSError):
            if cred.is_file() and cred.stat().st_size > 10:
                return True, True
    cfg_json = home / ".claude.json"
    with contextlib.suppress(OSError, ValueError):
        if cfg_json.is_file():
            data = json.loads(cfg_json.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(data, dict) and (data.get("oauthAccount") or data.get("primaryApiKey")):
                return True, True
    if sys.platform == "darwin" and shutil.which("security"):
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            res = subprocess.run(
                ["security", "find-generic-password", "-s", "Claude Code-credentials"],
                capture_output=True, text=True, timeout=0.6, check=False,
            )
            if res.returncode == 0:
                return True, True
    return True, False


async def run_claude_cli_prompt(
    claude_bin: str,
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    image_bytes: bytes | None = None,
    image_mime: str = "image/jpeg",
    timeout_s: float = 45.0,
) -> str:
    """Run one non-interactive Claude Code subscription turn (ephemeral 0600 image if provided)."""
    tmp_path: str | None = None
    try:
        effective_prompt = user_prompt
        cmd = [
            claude_bin,
            "-p",
            "--model",
            normalize_claude_cli_model(model),
            "--output-format",
            "text",
            "--no-session-persistence",
        ]
        if system_prompt.strip():
            cmd.extend(["--system-prompt", system_prompt])
        if image_bytes:
            suffix = ".png" if "png" in image_mime.lower() else ".jpg"
            fd, tmp_path = tempfile.mkstemp(prefix="od_claude_", suffix=suffix)
            os.close(fd)
            os.chmod(tmp_path, 0o600)
            Path(tmp_path).write_bytes(image_bytes)
            cmd.extend(["--allowedTools", "Read"])
            effective_prompt = f"Read the screenshot image at {tmp_path} first, then respond.\n\n{user_prompt}"
        else:
            cmd.extend(["--tools", ""])

        spawn_kw: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if sys.platform == "win32":
            spawn_kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        else:
            spawn_kw["start_new_session"] = True
        proc = await asyncio.create_subprocess_exec(*cmd, **spawn_kw)

        async def _kill_reap() -> None:
            if proc.returncode is not None:
                return
            with contextlib.suppress(ProcessLookupError, OSError):
                if sys.platform == "win32":
                    proc.kill()
                else:
                    import signal

                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=2.0)

        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(effective_prompt.encode("utf-8")),
                timeout=timeout_s,
            )
        except TimeoutError as exc:
            await _kill_reap()
            raise RuntimeError(f"Claude Code CLI timed out after {timeout_s:.0f}s") from exc
        except asyncio.CancelledError:
            await _kill_reap()
            raise

        out_text = stdout_b.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0 or not out_text:
            err_text = stderr_b.decode("utf-8", errors="replace").strip() or out_text or f"exit {proc.returncode}"
            raise RuntimeError(f"Claude Code CLI failed: {err_text[:240]}")
        return out_text
    finally:
        if tmp_path and os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


__all__ = [
    "CLAUDE_MODEL_ALIASES",
    "DEFAULT_CLAUDE_FAST_MODEL",
    "DEFAULT_CLAUDE_THINKER_MODEL",
    "detect_claude_auth",
    "detect_desktop_apps",
    "find_chatgpt_desktop_codex",
    "find_claude_binary",
    "normalize_claude_cli_model",
    "run_claude_cli_prompt",
]
