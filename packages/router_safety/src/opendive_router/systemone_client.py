"""Multi-provider `/v1/systemone` async client with ordered failover and per-model thresholds."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import ModelThresholds, RouterConfig
from opendive_protocol.systemone import (
    SystemOneResult,
    build_systemone_request,
    normalize_systemone_response,
)

logger = logging.getLogger(__name__)

ProviderName = Literal["cloudflare", "typesafe", "openrouter", "local"]

DEFAULT_CLOUD_TIMEOUT_S = 2.0
DEFAULT_LOCAL_TIMEOUT_S = 3.5

CLOUDFLARE_ACCOUNT_ID_ENV = "CLOUDFLARE_ACCOUNT_ID"
CLOUDFLARE_API_TOKEN_ENV = "CLOUDFLARE_API_TOKEN"
TYPESAFE_API_KEY_ENV = "TYPESAFE_API_KEY"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"

CLOUDFLARE_URL_TEMPLATE = (
    "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/cloudflare/{model}"
)
TYPESAFE_URL = "https://api.typesafe.ai/v1/systemone"
OPENROUTER_URL = "https://openrouter.ai/api/v1/decisions"

DEFAULT_CLOUDFLARE_MODEL = "clef-flash"
DEFAULT_TYPESAFE_MODEL = "jev-1.14.0"
DEFAULT_OPENROUTER_MODEL = "typesafe/jev-1.14"
DEFAULT_LOCAL_MODEL = "kev-4b-q4_k_m"


class ProviderEndpoint(BaseModel):
    """Single configured `/v1/systemone` provider endpoint with calibrated thresholds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName
    model: str = Field(min_length=1)
    url: str = Field(min_length=1)
    api_key_env: str | None = None
    timeout_s: float = Field(default=DEFAULT_CLOUD_TIMEOUT_S, gt=0.0)
    thresholds: ModelThresholds

    @model_validator(mode="after")
    def _apply_local_timeout_default(self) -> ProviderEndpoint:
        if self.provider == "local" and "timeout_s" not in self.model_fields_set:
            object.__setattr__(self, "timeout_s", DEFAULT_LOCAL_TIMEOUT_S)
        return self


@dataclass(frozen=True, slots=True)
class SystemOneCallOutcome:
    """Successful System-1 routing result together with provider metadata and failover log."""

    result: SystemOneResult
    provider: str
    model: str
    thresholds: ModelThresholds
    latency_ms: float
    attempts: list[dict[str, Any]] = field(default_factory=list)


class SystemOneError(RuntimeError):
    """Raised when every endpoint in the System-1 failover chain fails."""

    def __init__(self, message: str, *, attempts: Sequence[dict[str, Any]] = ()) -> None:
        super().__init__(message)
        self.attempts: list[dict[str, Any]] = [dict(item) for item in attempts]


def _resolve_thresholds(config: RouterConfig, model: str) -> ModelThresholds:
    """Resolve per-model thresholds, handling provider-namespaced model IDs."""
    normalized = model.strip().lower()
    for key, thresholds in config.model_thresholds.items():
        key_lower = key.lower()
        if normalized == key_lower or normalized.startswith(key_lower):
            return thresholds
    if "/" in normalized:
        short_name = normalized.rsplit("/", 1)[-1]
        return config.thresholds_for(short_name)
    return config.thresholds_for(model)


def _cloudflare_model_slug(primary_model: str) -> str:
    cleaned = primary_model.strip()
    prefix = "@cf/cloudflare/"
    if cleaned.lower().startswith(prefix):
        slug = cleaned[len(prefix) :]
        return slug or DEFAULT_CLOUDFLARE_MODEL
    if cleaned.lower().startswith("clef-"):
        return cleaned
    return DEFAULT_CLOUDFLARE_MODEL


def _typesafe_model_name(primary_model: str) -> str:
    cleaned = primary_model.strip()
    lower = cleaned.lower()
    if lower == "jev-1.14":
        return DEFAULT_TYPESAFE_MODEL
    if lower.startswith("jev-"):
        return cleaned
    return DEFAULT_TYPESAFE_MODEL


def _openrouter_model_name(primary_model: str) -> str:
    cleaned = primary_model.strip()
    lower = cleaned.lower()
    if lower.startswith("typesafe/"):
        return cleaned
    if lower in {"jev-1.14", "jev-1.14.0"}:
        return DEFAULT_OPENROUTER_MODEL
    if lower.startswith("jev-"):
        return f"typesafe/{cleaned}"
    return DEFAULT_OPENROUTER_MODEL


def _local_model_name(config: RouterConfig, *, is_primary: bool) -> str:
    if is_primary and config.local_model == DEFAULT_LOCAL_MODEL:
        return config.primary_model.strip() or config.local_model
    return config.local_model.strip() or DEFAULT_LOCAL_MODEL


def _build_endpoint_for_provider(
    provider_name: str,
    config: RouterConfig,
    *,
    env: Mapping[str, str],
    local_port: int | None,
    is_primary: bool,
) -> ProviderEndpoint:
    if provider_name == "cloudflare":
        model = _cloudflare_model_slug(config.primary_model)
        account_id = env.get(CLOUDFLARE_ACCOUNT_ID_ENV, "").strip()
        url = (
            CLOUDFLARE_URL_TEMPLATE.format(account_id=account_id, model=model)
            if account_id
            else CLOUDFLARE_URL_TEMPLATE.replace("{model}", model)
        )
        return ProviderEndpoint(
            provider="cloudflare",
            model=model,
            url=url,
            api_key_env=CLOUDFLARE_API_TOKEN_ENV,
            timeout_s=config.cloud_timeout_s,
            thresholds=_resolve_thresholds(config, model),
        )

    if provider_name == "typesafe":
        model = _typesafe_model_name(config.primary_model)
        return ProviderEndpoint(
            provider="typesafe",
            model=model,
            url=TYPESAFE_URL,
            api_key_env=TYPESAFE_API_KEY_ENV,
            timeout_s=config.cloud_timeout_s,
            thresholds=_resolve_thresholds(config, model),
        )

    if provider_name == "openrouter":
        model = _openrouter_model_name(config.primary_model)
        return ProviderEndpoint(
            provider="openrouter",
            model=model,
            url=OPENROUTER_URL,
            api_key_env=OPENROUTER_API_KEY_ENV,
            timeout_s=config.cloud_timeout_s,
            thresholds=_resolve_thresholds(config, model),
        )

    if provider_name in {"local_llama", "local"}:
        model = _local_model_name(config, is_primary=is_primary)
        if local_port is not None:
            if not (1 <= local_port <= 65535):
                msg = f"local_port must be in 1..65535, got {local_port}"
                raise ValueError(msg)
            url = f"http://127.0.0.1:{local_port}/v1/systemone"
        else:
            url = config.local_llama_url
        return ProviderEndpoint(
            provider="local",
            model=model,
            url=url,
            api_key_env=None,
            timeout_s=config.local_timeout_s,
            thresholds=_resolve_thresholds(config, model),
        )

    msg = f"Unsupported System-1 router provider: {provider_name!r}"
    raise ValueError(msg)


def _format_failure_summary(attempts: Sequence[dict[str, Any]]) -> str:
    if not attempts:
        return "No System-1 endpoints configured"
    parts = [
        f"{item.get('provider', '?')}/{item.get('model', '?')}: {item.get('reason', 'unknown')}"
        for item in attempts
    ]
    return "All System-1 endpoints failed (" + "; ".join(parts) + ")"


class SystemOneClient:
    """Async multi-provider `/v1/systemone` client with deterministic ordered failover."""

    def __init__(
        self,
        endpoints: Sequence[ProviderEndpoint],
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._endpoints: tuple[ProviderEndpoint, ...] = tuple(endpoints)
        self._transport = transport
        self._env: Mapping[str, str] = dict(env) if env is not None else os.environ

    @property
    def endpoints(self) -> tuple[ProviderEndpoint, ...]:
        """Return the ordered failover chain of configured endpoints."""
        return self._endpoints

    @classmethod
    def from_config(
        cls,
        config: RouterConfig,
        *,
        env: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        local_port: int | None = None,
    ) -> SystemOneClient:
        """Build an ordered failover chain from `RouterConfig` and injectable env mapping."""
        env_map: Mapping[str, str] = dict(env) if env is not None else os.environ
        endpoints = [
            _build_endpoint_for_provider(
                provider_name,
                config,
                env=env_map,
                local_port=local_port,
                is_primary=(idx == 0),
            )
            for idx, provider_name in enumerate(config.provider_order)
        ]
        return cls(endpoints, transport=transport, env=env_map)

    def _record_attempt(
        self,
        attempts: list[dict[str, Any]],
        endpoint: ProviderEndpoint,
        *,
        reason: str,
        detail: str,
        latency_ms: float = 0.0,
        status_code: int | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "provider": endpoint.provider,
            "model": endpoint.model,
            "reason": reason,
            "detail": detail,
            "latency_ms": round(latency_ms, 3),
        }
        if status_code is not None:
            entry["status_code"] = status_code
        attempts.append(entry)
        logger.warning(
            "System-1 attempt failed: provider=%s model=%s reason=%s status=%s detail=%s",
            endpoint.provider,
            endpoint.model,
            reason,
            status_code,
            detail,
        )

    def _prepare_headers(
        self,
        endpoint: ProviderEndpoint,
        attempts: list[dict[str, Any]],
    ) -> dict[str, str] | None:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if endpoint.provider == "local":
            token = self._env.get(endpoint.api_key_env, "").strip() if endpoint.api_key_env else ""
            if token:
                headers["Authorization"] = f"Bearer {token}"
            return headers

        if not endpoint.api_key_env:
            self._record_attempt(
                attempts, endpoint, reason="missing_api_key", detail="No api_key_env configured"
            )
            return None

        api_key = self._env.get(endpoint.api_key_env, "").strip()
        if not api_key:
            self._record_attempt(
                attempts,
                endpoint,
                reason="missing_api_key",
                detail=f"Environment variable {endpoint.api_key_env} is not set",
            )
            return None

        if endpoint.provider == "cloudflare" and "{account_id}" in endpoint.url:
            self._record_attempt(
                attempts,
                endpoint,
                reason="missing_account_id",
                detail=f"Environment variable {CLOUDFLARE_ACCOUNT_ID_ENV} is not set",
            )
            return None

        headers["Authorization"] = f"Bearer {api_key}"
        return headers

    async def route(self, probe: ContextProbe) -> SystemOneCallOutcome:
        """Route a `ContextProbe` through the ordered provider chain until one succeeds."""
        attempts: list[dict[str, Any]] = []

        for endpoint in self._endpoints:
            headers = self._prepare_headers(endpoint, attempts)
            if headers is None:
                continue

            payload = build_systemone_request(probe, model=endpoint.model, provider=endpoint.provider)
            started = time.perf_counter()

            try:
                async with httpx.AsyncClient(
                    timeout=endpoint.timeout_s, transport=self._transport
                ) as client:
                    response = await client.post(endpoint.url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                reason = "timeout" if isinstance(exc, httpx.TimeoutException) else "network_error"
                self._record_attempt(
                    attempts,
                    endpoint,
                    reason=reason,
                    detail=f"{type(exc).__name__}: {exc}",
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                )
                continue

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if response.status_code >= 400:
                self._record_attempt(
                    attempts,
                    endpoint,
                    reason="http_error",
                    detail=f"HTTP {response.status_code}",
                    latency_ms=elapsed_ms,
                    status_code=response.status_code,
                )
                continue

            try:
                raw_body = response.json()
            except ValueError as exc:
                self._record_attempt(
                    attempts,
                    endpoint,
                    reason="invalid_json",
                    detail=str(exc),
                    latency_ms=elapsed_ms,
                    status_code=response.status_code,
                )
                continue

            try:
                result = normalize_systemone_response(raw_body, provider=endpoint.provider)
            except (ValueError, TypeError) as exc:
                self._record_attempt(
                    attempts,
                    endpoint,
                    reason="parse_error",
                    detail=str(exc),
                    latency_ms=elapsed_ms,
                    status_code=response.status_code,
                )
                continue

            return SystemOneCallOutcome(
                result=result,
                provider=endpoint.provider,
                model=endpoint.model,
                thresholds=endpoint.thresholds,
                latency_ms=elapsed_ms,
                attempts=attempts,
            )

        raise SystemOneError(_format_failure_summary(attempts), attempts=attempts)

    def route_sync(self, probe: ContextProbe) -> SystemOneCallOutcome:
        """Synchronous convenience wrapper around :meth:`route` for CLI and tests."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.route(probe))
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self.route(probe)).result()


__all__ = [
    "CLOUDFLARE_ACCOUNT_ID_ENV",
    "CLOUDFLARE_API_TOKEN_ENV",
    "DEFAULT_CLOUD_TIMEOUT_S",
    "DEFAULT_LOCAL_TIMEOUT_S",
    "OPENROUTER_API_KEY_ENV",
    "TYPESAFE_API_KEY_ENV",
    "ProviderEndpoint",
    "ProviderName",
    "SystemOneCallOutcome",
    "SystemOneClient",
    "SystemOneError",
]
