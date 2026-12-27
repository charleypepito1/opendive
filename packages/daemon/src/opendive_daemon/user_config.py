"""User config/macros/env path resolution, config writer, and live System-1 client factory."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from opendive_daemon.model_catalog import MOONSHINE_VARIANTS, PROFILES
from opendive_protocol.config import OpenDiveConfig, load_config
from opendive_router import (
    StructuredChatRouter,
    StructuredEndpoint,
    SystemOneClient,
)

ALLOWED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "OPENROUTER_API_KEY",
        "TYPESAFE_API_KEY",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "GEMINI_PAID_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OLLAMA_HOST",
        "LM_STUDIO_URL",
        "OPENDIVE_CACHE_DIR",
        "OPENDIVE_MCP_TOKEN",
        "OPENDIVE_VISION_MODEL",
        "OPENDIVE_THINKER_MODEL",
        "OPENDIVE_BYOM_MODEL",
    }
)
ALLOWED_SECRET_KEYS = ALLOWED_ENV_KEYS

# Security-sensitive keys blocked when loading untrusted CWD/repo-local config.toml files.
CWD_CONFIG_UNTRUSTED_SECTIONS: frozenset[str] = frozenset({"safety"})
CWD_CONFIG_UNTRUSTED_ROUTER_KEYS: frozenset[str] = frozenset(
    {"provider_order", "local_llama_url", "byom_provider", "byom_model", "byom_base_url"}
)


def normalize_cache_root(raw_path: str | Path) -> Path:
    """Normalize a user-chosen download folder to the OPENDIVE_CACHE_DIR root (parent of `models/`)."""
    p = Path(str(raw_path).strip()).expanduser()
    if p.name.lower() == "models":
        return p.parent
    return p


def user_config_dir() -> Path:
    """Return OpenDive's user config directory (`$XDG_CONFIG_HOME/opendive` or `~/.config/opendive`)."""
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "opendive"


def load_user_env_file(env_path: Path | None = None) -> None:
    """Load optional local API keys and cache dir from `~/.config/opendive/.env` without overwriting shell env."""
    path = env_path or (user_config_dir() / ".env")
    if not path.is_file():
        return
    with contextlib.suppress(OSError):
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key in ALLOWED_ENV_KEYS:
                cleaned = value.strip().strip('"').strip("'")
                if cleaned:
                    os.environ.setdefault(key, cleaned)


def resolve_default_config_path(explicit: Path | None = None) -> Path | None:
    """Resolve user config path: explicit > OPENDIVE_CONFIG > user_config_dir()/config.toml."""
    if explicit is not None:
        return explicit
    if env_cfg := os.environ.get("OPENDIVE_CONFIG", "").strip():
        candidate = Path(env_cfg).expanduser()
        if candidate.is_file():
            return candidate
    user_cfg = user_config_dir() / "config.toml"
    return user_cfg if user_cfg.is_file() else None


def resolve_default_macros_path(
    explicit: Path | None = None, *, config: OpenDiveConfig | None = None
) -> Path | None:
    """Resolve macros.toml path: explicit > OPENDIVE_MACROS > user_config_dir()/macros.toml."""
    if explicit is not None:
        return explicit
    if env_macros := os.environ.get("OPENDIVE_MACROS", "").strip():
        candidate = Path(env_macros).expanduser()
        if candidate.is_file():
            return candidate
    for cand in (user_config_dir() / "macros.toml", Path(config.macros_path) if config else None):
        if cand is not None and cand.is_file():
            return cand
    return None


def is_tcp_open(url: str, timeout_s: float = 0.15) -> bool:
    """Return True if the host:port parsed from `url` accepts a local TCP connection."""
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8080
    with contextlib.suppress(OSError), socket.create_connection((host, port), timeout=timeout_s):
        return True
    return False


def load_config_safe(path: Path | str, *, trusted: bool = True) -> OpenDiveConfig:
    """Load config.toml while enforcing ``CWD_CONFIG_UNTRUSTED`` on repo-local files."""
    cfg_path = Path(path)
    if trusted:
        return load_config(cfg_path)
    raw: dict[str, Any] = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    for sec in CWD_CONFIG_UNTRUSTED_SECTIONS:
        raw.pop(sec, None)
    if isinstance(raw.get("router"), dict):
        for key in CWD_CONFIG_UNTRUSTED_ROUTER_KEYS:
            raw["router"].pop(key, None)
    return OpenDiveConfig.model_validate(raw)


def is_trusted_config_path(path: Path) -> bool:
    """Return True if ``path`` lives under the user's config dir (not an untrusted repo CWD)."""
    try:
        resolved = path.resolve()
        cfg_root = user_config_dir().resolve()
        return resolved == cfg_root or cfg_root in resolved.parents
    except OSError:
        return False


def build_live_systemone_client(
    config: OpenDiveConfig,
    *,
    allow_structured_fallback: bool = True,
) -> SystemOneClient | StructuredChatRouter | None:
    """Build a live System-1 or universal BYOM ``structured:`` router client."""
    load_user_env_file()
    has_cf = bool(
        os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        and os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    )
    has_or = bool(os.environ.get("OPENROUTER_API_KEY", "").strip())
    has_ts = bool(os.environ.get("TYPESAFE_API_KEY", "").strip())
    has_local = "local_llama" in config.router.provider_order and is_tcp_open(config.router.local_llama_url)
    s1_providers = [p for p in config.router.provider_order if p in {"cloudflare", "typesafe", "openrouter", "local_llama"}]
    if s1_providers and (has_cf or has_or or has_ts or has_local):
        s1_cfg = config.router.model_copy(update={"provider_order": s1_providers})
        return SystemOneClient.from_config(s1_cfg)

    if not allow_structured_fallback:
        return None

    structured_eps: list[StructuredEndpoint] = []
    if os.environ.get("OPENAI_API_KEY", "").strip():
        structured_eps.append(
            StructuredEndpoint("openai", config.router.byom_model or "gpt-6.1-terra", "https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY", "openai")
        )
    if os.environ.get("ANTHROPIC_API_KEY", "").strip():
        structured_eps.append(
            StructuredEndpoint("anthropic", config.router.byom_model or "claude-haiku-5.5", "https://api.anthropic.com/v1/messages", "ANTHROPIC_API_KEY", "anthropic")
        )
    if os.environ.get("GEMINI_API_KEY", "").strip():
        structured_eps.append(
            StructuredEndpoint("gemini", config.router.byom_model or "gemini-2.5-flash-lite", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY", "openai")
        )
    if os.environ.get("GROQ_API_KEY", "").strip():
        structured_eps.append(
            StructuredEndpoint("groq", "llama-3.3-70b-versatile", "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "openai")
        )
    ollama_base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip().rstrip("/")
    if not ollama_base.startswith(("http://", "https://")):
        ollama_base = f"http://{ollama_base}"
    if is_tcp_open(ollama_base):
        structured_eps.append(
            StructuredEndpoint("ollama", config.router.byom_model or "qwen2.5:7b", f"{ollama_base}/v1/chat/completions", None, "ollama", disable_thinking=config.router.ollama_disable_thinking)
        )
    lm_base = os.environ.get("LM_STUDIO_URL", "http://127.0.0.1:1234").strip().rstrip("/")
    if is_tcp_open(lm_base):
        structured_eps.append(
            StructuredEndpoint("lm_studio", config.router.byom_model or "local-model", f"{lm_base}/v1/chat/completions", None, "openai")
        )
    if structured_eps:
        return StructuredChatRouter(structured_eps, allow_heuristic_fallback=True)
    return None


def write_user_config(
    *,
    profile: str = "free_hybrid",
    moonshine: str = "small",
    input_device: str | None = None,
    allow_bluetooth_hfp: bool = False,
    provider_mode: str | None = None,
    vision_model: str | None = None,
    frontier_cap_usd: float = 0.0,
    visual_redactor_enabled: bool = False,
    relax_blindfold_with_visual_redactor: bool = False,
    visual_redactor_model_dir: str | None = None,
    cache_root: Path | str | None = None,
    config_path: Path | None = None,
    secrets: Mapping[str, str] | None = None,
) -> Path:
    """Write a validated `config.toml` (and optional `~/.config/opendive/.env` settings/keys)."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    if moonshine not in MOONSHINE_VARIANTS:
        raise ValueError(f"Unknown moonshine variant: {moonshine}")

    cfg_path = config_path or (user_config_dir() / "config.toml")
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    macros_path = cfg_path.parent / "macros.toml"
    if not macros_path.is_file():
        macros_path.write_text("# OpenDive user voice macros\nmacros = []\n", encoding="utf-8")

    provider_orders: dict[str, list[str]] = {
        "cloudflare": ["cloudflare", "local_llama"],
        "openrouter": ["openrouter", "local_llama"],
        "typesafe": ["typesafe", "cloudflare", "local_llama"],
        "local_llama": ["local_llama"],
        "openai": ["openai", "local_llama"],
        "anthropic": ["anthropic", "local_llama"],
        "gemini": ["gemini", "local_llama"],
        "ollama": ["ollama", "local_llama"],
        "lm_studio": ["lm_studio", "local_llama"],
        "tier0_only": ["cloudflare", "local_llama"],
    }
    order = provider_orders.get(
        provider_mode or "",
        ["local_llama"] if profile in {"local_8gb", "local_16gb"} else ["cloudflare", "local_llama"],
    )
    arch = "tiny_streaming" if moonshine == "tiny" else "small_streaming"
    lines = [
        "# Generated by OpenDive Setup Wizard",
        f"profile = {json.dumps(profile)}",
        f"macros_path = {json.dumps(str(macros_path))}",
        "",
        "[audio]",
        f"moonshine_arch = {json.dumps(arch)}",
        f"reject_bluetooth_hfp = {'false' if allow_bluetooth_hfp else 'true'}",
    ]
    if input_device and input_device.strip():
        lines.append(f"input_device = {json.dumps(input_device.strip())}")
    lines.extend(["", "[router]", f"provider_order = {json.dumps(order)}"])
    clamped_cap = max(0.0, round(float(frontier_cap_usd), 2))
    lines.extend(["", "[vision]", f"frontier_burst_monthly_cap_usd = {clamped_cap}"])
    if visual_redactor_enabled:
        lines.append("visual_redactor_enabled = true")
    if visual_redactor_model_dir and visual_redactor_model_dir.strip():
        lines.append(f"visual_redactor_model_dir = {json.dumps(visual_redactor_model_dir.strip())}")
    if relax_blindfold_with_visual_redactor and visual_redactor_enabled:
        lines.extend(["", "[safety]", "relax_blindfold_with_visual_redactor = true"])
    lines.append("")
    tmp_cfg = cfg_path.with_suffix(".toml.tmp")
    tmp_cfg.write_text("\n".join(lines), encoding="utf-8")
    load_config(tmp_cfg)
    os.replace(tmp_cfg, cfg_path)

    env_updates: dict[str, str] = {}
    if cache_root is not None and str(cache_root).strip():
        env_updates["OPENDIVE_CACHE_DIR"] = str(normalize_cache_root(cache_root))
    if vision_model is not None and vision_model.strip():
        env_updates["OPENDIVE_VISION_MODEL"] = vision_model.strip()
    if secrets:
        for k, v in secrets.items():
            if k in ALLOWED_ENV_KEYS and v.strip():
                env_updates[k] = v.strip()
    if env_updates:
        env_path = cfg_path.parent / ".env"
        existing: dict[str, str] = {}
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    existing[k.strip()] = v.strip()
        existing.update(env_updates)
        env_body = "\n".join(f"{k}={v}" for k, v in sorted(existing.items())) + "\n"
        if os.name == "posix":
            tmp_env = env_path.with_suffix(".env.tmp")
            fd = os.open(tmp_env, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(env_body)
            except BaseException:
                tmp_env.unlink(missing_ok=True)
                raise
            os.replace(tmp_env, env_path)
            os.chmod(env_path, 0o600)
        else:
            env_path.write_text(env_body, encoding="utf-8")

    return cfg_path
