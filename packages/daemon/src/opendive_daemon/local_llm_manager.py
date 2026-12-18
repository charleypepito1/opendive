"""Auto-discovery, auto-launch, and plain-English readiness diagnostics for local LLM servers."""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from opendive_daemon.gpu_runtime import GpuRuntimePlan, build_llama_gpu_args, probe_gpu_runtime
from opendive_daemon.model_catalog import resolve_cache_dir
from opendive_daemon.user_config import is_tcp_open, load_user_env_file
from opendive_mcp.byom import probe_local_runtimes
from opendive_protocol.config import OpenDiveConfig

KEV_GGUF_RELPATH = Path("systemone") / "Kev-4B-Q4_K_M.gguf"


@dataclass(frozen=True, slots=True)
class RouterReadiness:
    """Plain-English readiness status surfaced in the HUD pill, Setup UI, and Doctor."""

    ready: bool
    code: str
    title: str
    detail: str
    action_hint: str = ""
    auto_started: bool = False
    gguf_path: str | None = None
    llama_server_bin: str | None = None


def find_cached_kev_gguf(models_dir: Path | None = None) -> Path | None:
    """Locate ``Kev-4B-Q4_K_M.gguf`` inside the resolved OpenDive models cache."""
    load_user_env_file()
    root = models_dir if models_dir is not None else resolve_cache_dir(None)
    candidate = root / KEV_GGUF_RELPATH
    return candidate if candidate.is_file() else None


def find_llama_server_binary() -> Path | None:
    """Find ``llama-server`` on PATH or common Windows WinGet / Scoop / macOS Homebrew folders."""
    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path)

    candidates: list[Path] = []
    if sys.platform == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        user_prof = Path(os.environ.get("USERPROFILE", ""))
        if str(local_app):
            candidates.append(local_app / "Microsoft" / "WinGet" / "Links" / "llama-server.exe")
            pkg_root = local_app / "Microsoft" / "WinGet" / "Packages"
            if pkg_root.is_dir():
                with contextlib.suppress(OSError):
                    for match in pkg_root.glob("ggml.llamacpp*"):
                        candidates.extend(match.rglob("llama-server.exe"))
        if str(user_prof):
            candidates.append(user_prof / "scoop" / "shims" / "llama-server.exe")
    elif sys.platform == "darwin":
        candidates.extend(
            (Path("/opt/homebrew/bin/llama-server"), Path("/usr/local/bin/llama-server"))
        )
    else:
        candidates.extend((Path("/usr/local/bin/llama-server"), Path("/usr/bin/llama-server")))

    for path in candidates:
        if path.is_file():
            return path
    return None


def build_llama_server_cmd(
    binary: Path | str,
    gguf: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    base_args: Sequence[str] = (),
    gpu_plan: GpuRuntimePlan | None = None,
) -> list[str]:
    """Build ``llama-server`` CLI args with GPU cascade flags and Turing sm_75 FP16/q8_0 enforcement."""
    plan = gpu_plan if gpu_plan is not None else probe_gpu_runtime()
    tuned_args = build_llama_gpu_args(base_args, plan)
    return [str(binary), "-m", str(gguf), "--host", host, "--port", str(port), *tuned_args]


class LocalLlamaManager:
    """Manages an auto-spawned local ``llama-server`` subprocess with zero-orphan teardown."""

    def __init__(self, config: OpenDiveConfig) -> None:
        self.config = config
        self._proc: subprocess.Popen[Any] | None = None
        self.auto_started = False

    def ensure_running(self, *, wait_s: float = 8.0) -> bool:
        """Auto-start ``llama-server`` if ``Kev-4B`` is cached, binary exists, and port is free."""
        url = self.config.router.local_llama_url
        if is_tcp_open(url):
            return True
        gguf = find_cached_kev_gguf()
        binary = find_llama_server_binary()
        if gguf is None or binary is None:
            return False

        parsed = urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8080
        cmd = build_llama_server_cmd(
            binary,
            gguf,
            host=host,
            port=port,
            base_args=self.config.router.local_llama_args,
        )
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            if hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True

        try:
            proc: subprocess.Popen[Any] = subprocess.Popen(cmd, **kwargs)
        except OSError:
            self._proc = None
            return False
        self._proc = proc

        deadline = time.monotonic() + max(0.5, wait_s)
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                self._proc = None
                return False
            if is_tcp_open(url, timeout_s=0.15):
                self.auto_started = True
                return True
            time.sleep(0.15)
        self.auto_started = proc.poll() is None
        return self.auto_started

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            if os.name == "nt":
                with contextlib.suppress(Exception):
                    proc.terminate()
                    proc.wait(timeout=1.5)
                if proc.poll() is None:
                    with contextlib.suppress(Exception):
                        proc.kill()
            else:
                with contextlib.suppress(Exception):
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=1.5)
                if proc.poll() is None:
                    with contextlib.suppress(Exception):
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)


def diagnose_router_readiness(
    config: OpenDiveConfig,
    *,
    auto_started: bool = False,
    models_dir: Path | None = None,
) -> RouterReadiness:
    """Produce a clear, human-friendly explanation of AI router/planner readiness."""
    load_user_env_file()
    gguf = find_cached_kev_gguf(models_dir=models_dir)
    llama_bin = find_llama_server_binary()

    # Check configured cloud keys first.
    cloud_names = [
        label
        for label, ok in (
            ("OpenAI", bool(os.environ.get("OPENAI_API_KEY", "").strip())),
            ("Anthropic Claude", bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())),
            ("Google Gemini", bool(os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GEMINI_PAID_API_KEY", "").strip())),
            ("OpenRouter", bool(os.environ.get("OPENROUTER_API_KEY", "").strip())),
            ("Cloudflare Workers AI", bool(os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip() and os.environ.get("CLOUDFLARE_API_TOKEN", "").strip())),
            ("TypeSafe", bool(os.environ.get("TYPESAFE_API_KEY", "").strip())),
            ("Groq", bool(os.environ.get("GROQ_API_KEY", "").strip())),
        )
        if ok
    ]

    # Check if Codex CLI (ChatGPT subscription) is installed even without a separate API key.
    from opendive_mcp.visual_planner import find_codex_binary

    if find_codex_binary() is not None and not cloud_names:
        cloud_names.append("ChatGPT / Codex CLI (gpt-6.1-terra)")

    if is_tcp_open(config.router.local_llama_url):
        note = "auto-started by OpenDive" if auto_started else "running on :8080"
        return RouterReadiness(
            ready=True,
            code="local_llama_running",
            title="Local AI Brain Ready (llama-server)",
            detail=f"Kev-4B local router & planner is {note}.",
            auto_started=auto_started,
            gguf_path=str(gguf) if gguf else None,
            llama_server_bin=str(llama_bin) if llama_bin else None,
        )

    runtimes = probe_local_runtimes(timeout_s=0.35)
    for rt in runtimes:
        if rt.reachable:
            model_preview = ", ".join(rt.models[:2]) or "default model"
            return RouterReadiness(
                ready=True,
                code=f"{rt.runtime}_running",
                title=f"Local AI Brain Ready ({rt.runtime})",
                detail=f"Connected to {rt.base_url} ({model_preview}).",
                gguf_path=str(gguf) if gguf else None,
                llama_server_bin=str(llama_bin) if llama_bin else None,
            )

    if cloud_names:
        return RouterReadiness(
            ready=True,
            code="cloud_byom_ready",
            title=f"Cloud AI Brain Ready ({cloud_names[0]})",
            detail=f"Configured provider(s): {', '.join(cloud_names)}. Audio stays 100% local.",
            gguf_path=str(gguf) if gguf else None,
            llama_server_bin=str(llama_bin) if llama_bin else None,
        )

    if gguf is not None and llama_bin is None:
        install_cmd = "winget install ggml.llamacpp" if sys.platform == "win32" else "brew install llama.cpp"
        return RouterReadiness(
            ready=False,
            code="gguf_ready_need_llama_server",
            title="Local model downloaded — install llama-server to run it",
            detail=f"Found {gguf.name} on disk, but llama-server isn't installed yet.",
            action_hint=f"Run `{install_cmd}` (then restart OpenDive — it will auto-start automatically), or add an API key in Setup.",
            gguf_path=str(gguf),
            llama_server_bin=None,
        )

    if gguf is not None and llama_bin is not None:
        return RouterReadiness(
            ready=False,
            code="local_llama_stopped",
            title="Local AI model ready but server is not running",
            detail=f"Found {gguf.name} and {llama_bin.name}; OpenDive will auto-start it on launch.",
            action_hint="Restart OpenDive, or start Ollama / LM Studio.",
            gguf_path=str(gguf),
            llama_server_bin=str(llama_bin),
        )

    return RouterReadiness(
        ready=False,
        code="no_router_configured",
        title="No AI brain running yet (Offline Tier-0 only)",
        detail="Basic commands ('open Chrome', 'volume up') work now. Add a brain for natural-language control.",
        action_hint="Open Tray -> Setup & Models to start Ollama/LM Studio, download Kev-4B, or paste an OpenAI/Claude/Gemini key.",
        gguf_path=None,
        llama_server_bin=str(llama_bin) if llama_bin else None,
    )


__all__ = [
    "KEV_GGUF_RELPATH",
    "LocalLlamaManager",
    "RouterReadiness",
    "build_llama_server_cmd",
    "diagnose_router_readiness",
    "find_cached_kev_gguf",
    "find_llama_server_binary",
]
