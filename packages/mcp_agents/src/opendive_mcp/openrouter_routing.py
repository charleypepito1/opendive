"""OpenRouter zero-retention provider routing and fast-lane defaults (Fireworks / US ZDR)."""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from typing import Any

OPENROUTER_REFERER = "https://github.com/charleypepito1/opendive"
OPENROUTER_TITLE = "OpenDive Desktop Agent"

# Fast-lane model prefixes that default to Fireworks zero-retention ordering on OpenRouter.
_FIREWORKS_FAST_PREFIXES: tuple[str, ...] = (
    "deepseek/",
    "meta-llama/",
    "qwen/",
)


def parse_provider_order(raw: str | None) -> list[str]:
    """Parse comma-separated OpenRouter provider names (e.g. ``Fireworks,Together``)."""
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def build_openrouter_provider_prefs(
    model: str,
    *,
    env: Mapping[str, str] | None = None,
    zero_retention: bool = True,
) -> dict[str, Any]:
    """Construct OpenRouter ``provider`` routing object enforcing zero data retention."""
    source = os.environ if env is None else env
    prefs: dict[str, Any] = {
        "data_collection": "deny" if zero_retention else "allow",
        "allow_fallbacks": True,
    }
    if zero_retention and (source.get("OPENDIVE_OPENROUTER_ZDR", "1").strip().lower() not in {"0", "false", "no"}):
        prefs["zdr"] = True

    explicit = parse_provider_order(source.get("OPENDIVE_OPENROUTER_PROVIDERS"))
    if explicit:
        prefs["order"] = explicit
    elif any(model.strip().lower().startswith(prefix) for prefix in _FIREWORKS_FAST_PREFIXES):
        prefs["order"] = ["Fireworks"]
    return prefs


def apply_openrouter_routing(
    payload: MutableMapping[str, Any],
    headers: MutableMapping[str, str],
    *,
    provider: str,
    model: str,
    env: Mapping[str, str] | None = None,
    zero_retention: bool = True,
) -> None:
    """Attach zero-retention provider preferences and OpenRouter headers when targeting OpenRouter."""
    if provider.strip().lower() != "openrouter":
        return
    headers.setdefault("HTTP-Referer", OPENROUTER_REFERER)
    headers.setdefault("X-Title", OPENROUTER_TITLE)
    if "provider" not in payload:
        payload["provider"] = build_openrouter_provider_prefs(
            model, env=env, zero_retention=zero_retention
        )


__all__ = [
    "OPENROUTER_REFERER",
    "OPENROUTER_TITLE",
    "apply_openrouter_routing",
    "build_openrouter_provider_prefs",
    "parse_provider_order",
]
