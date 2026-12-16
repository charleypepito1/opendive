"""User config/macros/env path resolution, config writer, and live System-1 client factory."""

from __future__ import annotations

import contextlib
import json
import os
import socket
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlparse

from opendive_daemon.model_catalog import MOONSHINE_VARIANTS, PROFILES
from opendive_protocol.config import OpenDiveConfig, load_config
from opendive_router import SystemOneClient

ALLOWED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "OPENROUTER_API_KEY",
        "TYPESAFE_API_KEY",
        "GROQ_API_KEY",
        "GEMINI_PAID_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENDIVE_CACHE_DIR",
    }
)
ALLOWED_SECRET_KEYS = ALLOWED_ENV_KEYS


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


def build_live_systemone_client(config: OpenDiveConfig) -> SystemOneClient | None:
    """Build a live SystemOneClient when cloud credentials or a local llama-server are available."""
    load_user_env_file()
    has_cf = bool(
        os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        and os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    )
    has_or = bool(os.environ.get("OPENROUTER_API_KEY", "").strip())
    has_ts = bool(os.environ.get("TYPESAFE_API_KEY", "").strip())
    has_local = "local_llama" in config.router.provider_order and is_tcp_open(config.router.local_llama_url)
    if has_cf or has_or or has_ts or has_local:
        return SystemOneClient.from_config(config.router)
    return None


def write_user_config(
    *,
    profile: str = "free_hybrid",
    moonshine: str = "small",
    input_device: str | None = None,
    allow_bluetooth_hfp: bool = False,
    provider_mode: str | None = None,
    frontier_cap_usd: float = 0.0,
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
    lines.extend(["", "[vision]", f"frontier_burst_monthly_cap_usd = {clamped_cap}", ""])
    tmp_cfg = cfg_path.with_suffix(".toml.tmp")
    tmp_cfg.write_text("\n".join(lines), encoding="utf-8")
    load_config(tmp_cfg)
    os.replace(tmp_cfg, cfg_path)

    env_updates: dict[str, str] = {}
    if cache_root is not None and str(cache_root).strip():
        env_updates["OPENDIVE_CACHE_DIR"] = str(normalize_cache_root(cache_root))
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
        env_path.write_text(
            "\n".join(f"{k}={v}" for k, v in sorted(existing.items())) + "\n",
            encoding="utf-8",
        )
        if os.name == "posix":
            os.chmod(env_path, 0o600)

    return cfg_path
