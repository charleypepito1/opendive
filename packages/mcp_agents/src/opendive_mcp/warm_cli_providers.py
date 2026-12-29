"""Persistent warm CLI subscription providers + multi-account switcher (zero cold-start tax).

Keeps ONE warm persistent subprocess session across turns for existing user subscriptions:
- Antigravity (`agy acp` JSON-RPC over stdio)
- Claude Code (`claude -p --input-format stream-json --output-format stream-json`)
- OpenCode (`opencode acp` JSON-RPC over stdio)

Security & lifecycle invariants:
- Isolated `start_new_session=True` + `os.killpg` teardown (`0` orphans on shutdown/timeout).
- Trimmed environment (never leaks unrelated API keys; supports per-account `cli_home` dirs).
- Atomic `0600` persistence for named provider accounts (`provider_accounts.json`, zero raw secrets).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ProviderKind = Literal["antigravity", "claude_code", "opencode", "codex"]

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
_ENV_SAFE_KEYS: frozenset[str] = frozenset({
    "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "TEMP", "TMP", "PATH", "LANG", "TERM",
    "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "SYSTEMROOT", "WINDIR",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY",
})

_PROVIDER_SPECS: dict[ProviderKind, tuple[str, tuple[str, ...], str]] = {
    "antigravity": ("agy", ("acp",), "GEMINI_CLI_HOME"),
    "claude_code": ("claude", ("-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"), "CLAUDE_CONFIG_DIR"),
    "opencode": ("opencode", ("acp",), "OPENCODE_HOME"),
    "codex": ("codex", ("app-server", "--listen", "stdio://"), "CODEX_HOME"),
}


@dataclass(frozen=True, slots=True)
class ProviderAccountProfile:
    """Named multi-account subscription profile pointing to an isolated CLI auth directory."""

    account_id: str
    provider: ProviderKind
    label: str
    cli_home: str = ""
    model: str = ""
    reasoning_effort: str = "low"
    fast_mode: bool = False
    is_default: bool = False


class ProviderAccountStore:
    """Atomic 0600 JSON store for multi-account CLI subscription profiles (zero secrets stored)."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is not None:
            self.path: Path | None = Path(path)
        elif os.environ.get("OPENDIVE_TEST_MODE") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
            self.path = None
        else:
            cfg = os.environ.get("OPENDIVE_CONFIG_DIR", "").strip()
            root = Path(cfg).expanduser() if cfg else (Path.home() / ".config" / "opendive")
            self.path = root / "provider_accounts.json"
        self._accounts: dict[str, ProviderAccountProfile] = {}
        self._active_id: str = ""
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        with contextlib.suppress(Exception):
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                self._active_id = str(raw.get("active_id") or "")
                for item in raw.get("accounts") or ():
                    if isinstance(item, Mapping) and item.get("account_id") and item.get("provider") in _PROVIDER_SPECS:
                        prof = ProviderAccountProfile(
                            account_id=str(item["account_id"]),
                            provider=item["provider"],
                            label=str(item.get("label") or item["account_id"]),
                            cli_home=str(item.get("cli_home") or ""),
                            model=str(item.get("model") or ""),
                            reasoning_effort=str(item.get("reasoning_effort") or "low"),
                            fast_mode=bool(item.get("fast_mode", False)),
                            is_default=bool(item.get("is_default", False)),
                        )
                        self._accounts[prof.account_id] = prof

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_id": self._active_id,
            "accounts": [
                {
                    "account_id": a.account_id, "provider": a.provider, "label": a.label,
                    "cli_home": a.cli_home, "model": a.model, "reasoning_effort": a.reasoning_effort,
                    "fast_mode": a.fast_mode, "is_default": a.is_default,
                }
                for a in self._accounts.values()
            ],
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o600)
        tmp.replace(self.path)

    def upsert(self, profile: ProviderAccountProfile, *, activate: bool = False) -> ProviderAccountProfile:
        self._accounts[profile.account_id] = profile
        if activate or not self._active_id:
            self._active_id = profile.account_id
        self._save()
        return profile

    def switch_active(self, account_id: str) -> ProviderAccountProfile:
        if account_id not in self._accounts:
            raise KeyError(f"Unknown provider account: {account_id}")
        self._active_id = account_id
        self._save()
        return self._accounts[account_id]

    def remove(self, account_id: str) -> bool:
        removed = self._accounts.pop(account_id, None) is not None
        if self._active_id == account_id:
            self._active_id = next(iter(self._accounts), "")
        if removed:
            self._save()
        return removed

    def active(self) -> ProviderAccountProfile | None:
        return self._accounts.get(self._active_id)

    def list_accounts(self) -> list[ProviderAccountProfile]:
        return list(self._accounts.values())


def build_trimmed_cli_env(provider: ProviderKind, *, cli_home: str = "") -> dict[str, str]:
    """Return a minimal subprocess env with optional isolated per-account CLI home directory."""
    env = {k: v for k, v in os.environ.items() if k in _ENV_SAFE_KEYS}
    _, _, home_var = _PROVIDER_SPECS[provider]
    if cli_home.strip():
        env[home_var] = str(Path(cli_home).expanduser())
    elif home_var in os.environ:
        env[home_var] = os.environ[home_var]
    return env


def discover_available_cli_providers() -> dict[ProviderKind, str]:
    """Discover installed local subscription CLIs on PATH without executing them."""
    found: dict[ProviderKind, str] = {}
    for kind, (binary, _, _) in _PROVIDER_SPECS.items():
        if (resolved := shutil.which(binary)) is not None:
            found[kind] = resolved
    return found


class WarmCliProviderSession:
    """Persistent warm JSON-lines / ACP stdio session with zero-orphan process-group cleanup."""

    def __init__(
        self,
        provider: ProviderKind,
        *,
        command: Sequence[str] | None = None,
        cli_home: str = "",
        model: str = "",
    ) -> None:
        self.provider: ProviderKind = provider
        self.cli_home = cli_home
        self.model = model
        binary, default_args, _ = _PROVIDER_SPECS[provider]
        self._command: tuple[str, ...] = tuple(command) if command is not None else (binary, *default_args)
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._req_id = 0
        self.warm_started_at: float = 0.0

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def warm_start(self) -> bool:
        """Spawn the persistent provider CLI once ahead of Turn 1 (idempotent)."""
        async with self._lock:
            if self.is_alive:
                return True
            exe = self._command[0]
            if not Path(exe).is_file() and shutil.which(exe) is None:
                return False
            env = build_trimmed_cli_env(self.provider, cli_home=self.cli_home)
            kwargs: dict[str, Any] = {
                "stdin": asyncio.subprocess.PIPE,
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.DEVNULL,
                "env": env,
            }
            if sys.platform == "win32":
                kwargs["creationflags"] = _CREATE_NO_WINDOW
            else:
                kwargs["start_new_session"] = True
            self._proc = await asyncio.create_subprocess_exec(*self._command, **kwargs)
            self.warm_started_at = time.monotonic()
            return True

    async def send_turn(self, prompt: str, *, timeout_s: float = 18.0) -> tuple[str, float]:
        """Send one warm JSON-line request and return ``(response_text, latency_ms)``."""
        t0 = time.perf_counter()
        if not self.is_alive and not await self.warm_start():
            raise RuntimeError(f"CLI provider {self.provider!r} unavailable")
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        async with self._lock:
            self._req_id += 1
            if self.provider == "claude_code":
                wire = {"type": "user", "message": {"role": "user", "content": prompt}}
            else:
                wire = {"jsonrpc": "2.0", "id": self._req_id, "method": "session/prompt", "params": {"prompt": prompt, "model": self.model}}
            self._proc.stdin.write((json.dumps(wire, ensure_ascii=False) + "\n").encode("utf-8"))
            await self._proc.stdin.drain()
            raw_line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=timeout_s)
            if not raw_line:
                await self._terminate_locked()
                raise RuntimeError(f"CLI provider {self.provider!r} closed stream")
            text = _extract_provider_reply_text(raw_line.decode("utf-8", "replace"))
            return (text, (time.perf_counter() - t0) * 1000.0)

    async def _terminate_locked(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.returncode is not None:
            return
        with contextlib.suppress(Exception):
            if sys.platform != "win32" and proc.pid:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            else:
                proc.terminate()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), timeout=0.5)
        if proc.returncode is None:
            with contextlib.suppress(Exception):
                if sys.platform != "win32" and proc.pid:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=0.5)

    async def close(self) -> None:
        async with self._lock:
            await self._terminate_locked()


def _extract_provider_reply_text(raw_line: str) -> str:
    stripped = raw_line.strip()
    if not stripped:
        return ""
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return stripped
    if not isinstance(obj, Mapping):
        return stripped
    if isinstance(obj.get("result"), Mapping):
        res = obj["result"]
        for key in ("text", "content", "output", "message"):
            if isinstance(res.get(key), str):
                return res[key].strip()
    if isinstance(obj.get("result"), str):
        return obj["result"].strip()
    if isinstance(obj.get("message"), Mapping):
        content = obj["message"].get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [str(c.get("text") or "") for c in content if isinstance(c, Mapping)]
            joined = "".join(parts).strip()
            if joined:
                return joined
    for key in ("text", "content", "output"):
        if isinstance(obj.get(key), str):
            return obj[key].strip()
    return stripped


__all__ = [
    "ProviderAccountProfile",
    "ProviderAccountStore",
    "ProviderKind",
    "WarmCliProviderSession",
    "build_trimmed_cli_env",
    "discover_available_cli_providers",
]
