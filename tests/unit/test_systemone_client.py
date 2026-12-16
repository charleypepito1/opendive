"""Offline unit tests for the multi-provider `/v1/systemone` client."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import ModelThresholds, RouterConfig, profile_defaults
from opendive_protocol.events import TriggerSource
from opendive_router.systemone_client import (
    CLOUDFLARE_ACCOUNT_ID_ENV,
    CLOUDFLARE_API_TOKEN_ENV,
    DEFAULT_CLOUD_TIMEOUT_S,
    DEFAULT_LOCAL_TIMEOUT_S,
    OPENROUTER_API_KEY_ENV,
    TYPESAFE_API_KEY_ENV,
    ProviderEndpoint,
    SystemOneCallOutcome,
    SystemOneClient,
    SystemOneError,
)


def _sample_probe(utterance: str = "search github for opendive") -> ContextProbe:
    return ContextProbe(
        utterance=utterance,
        trigger_source=TriggerSource.VOICE,
        os="darwin",
        session_type="aqua",
        active_app="Brave Browser",
        active_window_title="GitHub",
        active_url="https://github.com",
    )


def _cloudflare_response() -> dict[str, Any]:
    return {
        "success": True,
        "result": {
            "model": "@cf/cloudflare/clef-flash",
            "answers": {
                "is_directed_command": {"type": "noul", "noul": 0.96},
                "intent": {
                    "type": "choice",
                    "choice": "web_search",
                    "probabilities": {"web_search": 0.91, "open_app_or_url": 0.06, "other_or_unclear": 0.03},
                },
                "has_arguments": {"type": "noul", "noul": 0.94},
                "needs_tier2_agent": {"type": "noul", "noul": 0.05},
                "risk_level": {"type": "score", "score": 0.04, "probabilities": [0.96, 0.04, 0.0]},
            },
            "usage": {"prompt_tokens": 280, "completion_tokens": 5, "total_tokens": 285},
        },
        "errors": [],
    }


def _typesafe_response() -> dict[str, Any]:
    return {
        "model": "jev-1.14.0",
        "answers": {
            "is_directed_command": 0.93,
            "intent": {
                "type": "choice",
                "choice": "multi_step_task",
                "probabilities": {"multi_step_task": 0.88, "other_or_unclear": 0.12},
            },
            "has_arguments": 0.40,
            "needs_tier2_agent": 0.89,
            "risk_level": {"type": "score", "probabilities": {"2": 0.81, "0": 0.04, "1": 0.15}},
        },
    }


def _openrouter_response(*, list_probs: bool = True) -> dict[str, Any]:
    probs: list[float] | dict[str, float] = (
        [0.08, 0.82, 0.10] if list_probs else {"0": 0.08, "1": 0.82, "2": 0.10}
    )
    return {
        "model": "typesafe/jev-1.14",
        "answers": {
            "is_directed_command": {"type": "noul", "noul": 0.91},
            "intent": {
                "type": "choice",
                "choice": "dictate_text",
                "probabilities": {"dictate_text": 0.85, "other_or_unclear": 0.15},
            },
            "risk_level": {"type": "score", "score": 1.02, "probabilities": probs},
        },
    }


def _local_response() -> dict[str, Any]:
    return {
        "model": "Kev-4B-Q4_K_M",
        "answers": {
            "is_directed_command": {"type": "noul", "noul": 0.84},
            "intent": {
                "type": "choice",
                "choice": "open_app_or_url",
                "confidence": 0.68,
                "probabilities": {"open_app_or_url": 0.72, "web_search": 0.17, "other_or_unclear": 0.11},
            },
            "has_arguments": {"type": "noul", "noul": 0.12},
            "needs_tier2_agent": {"type": "noul", "noul": 0.08},
            "risk_level": {"type": "score", "score": 0.14, "probabilities": {"0": 0.88, "1": 0.10, "2": 0.02}},
        },
        "usage": {"prompt_tokens": 310, "completion_tokens": 5, "total_tokens": 315},
    }


def test_provider_endpoint_timeout_defaults_and_override() -> None:
    th = ModelThresholds(directed_min=0.75, choice_min=0.80, margin_min=0.25)
    cloud_ep = ProviderEndpoint(
        provider="cloudflare",
        model="clef-flash",
        url="https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef-flash",
        api_key_env=CLOUDFLARE_API_TOKEN_ENV,
        thresholds=th,
    )
    local_default = ProviderEndpoint(
        provider="local",
        model="kev-4b-q4_k_m",
        url="http://127.0.0.1:8080/v1/systemone",
        thresholds=ModelThresholds(directed_min=0.50, choice_min=0.45, margin_min=0.15),
    )
    local_custom = ProviderEndpoint(
        provider="local",
        model="kev-4b-q4_k_m",
        url="http://127.0.0.1:8080/v1/systemone",
        timeout_s=2.0,
        thresholds=ModelThresholds(directed_min=0.50, choice_min=0.45, margin_min=0.15),
    )

    assert cloud_ep.timeout_s == pytest.approx(DEFAULT_CLOUD_TIMEOUT_S)
    assert local_default.timeout_s == pytest.approx(DEFAULT_LOCAL_TIMEOUT_S)
    assert local_custom.timeout_s == pytest.approx(2.0)


async def test_cloudflare_payload_headers_envelope_and_timeout() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "clef-flash"
        for q_body in body["questions"].values():
            assert "options" not in q_body
            assert "levels" not in q_body
            if q_body["type"] == "noul":
                assert "criteria" not in q_body
            elif q_body["type"] == "choice":
                assert "other_or_unclear" in q_body["criteria"]
            elif q_body["type"] == "score":
                assert isinstance(q_body["criteria"], list)
        return httpx.Response(200, json=_cloudflare_response())

    cfg = profile_defaults("free_hybrid").router
    client = SystemOneClient.from_config(
        cfg,
        env={
            CLOUDFLARE_ACCOUNT_ID_ENV: "acct-999",
            CLOUDFLARE_API_TOKEN_ENV: "cf-test-token",
        },
        transport=httpx.MockTransport(handler),
    )

    outcome = await client.route(_sample_probe())
    assert isinstance(outcome, SystemOneCallOutcome)
    assert len(seen) == 1
    assert str(seen[0].url) == (
        "https://api.cloudflare.com/client/v4/accounts/acct-999/ai/run/@cf/cloudflare/clef-flash"
    )
    assert seen[0].headers["authorization"] == "Bearer cf-test-token"
    assert seen[0].extensions["timeout"]["read"] == pytest.approx(2.0)
    assert outcome.provider == "cloudflare"
    assert outcome.model == "clef-flash"
    assert outcome.thresholds == ModelThresholds(directed_min=0.75, choice_min=0.80, margin_min=0.25)
    assert outcome.attempts == []
    assert outcome.latency_ms >= 0.0
    assert outcome.result.is_directed_command == pytest.approx(0.96)
    assert outcome.result.intent is not None
    assert outcome.result.intent.top1_prob == pytest.approx(0.91)
    assert outcome.result.intent.margin == pytest.approx(0.85)


async def test_typesafe_and_openrouter_providers_and_custom_thresholds() -> None:
    requests_seen: list[tuple[str, str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append((str(request.url), request.headers.get("authorization", ""), body))
        if "typesafe.ai" in str(request.url):
            return httpx.Response(200, json=_typesafe_response())
        return httpx.Response(200, json=_openrouter_response(list_probs=False))

    custom_jev = ModelThresholds(directed_min=0.71, choice_min=0.79, margin_min=0.22)
    cfg = RouterConfig(
        provider_order=["typesafe", "openrouter"],
        primary_model="jev-1.14",
        model_thresholds={
            "clef-flash": ModelThresholds(directed_min=0.75, choice_min=0.80, margin_min=0.25),
            "jev-1.14": custom_jev,
            "kev-4b-q4_k_m": ModelThresholds(directed_min=0.50, choice_min=0.45, margin_min=0.15),
        },
    )

    ts_client = SystemOneClient.from_config(
        cfg,
        env={TYPESAFE_API_KEY_ENV: "ts-secret", OPENROUTER_API_KEY_ENV: "or-secret"},
        transport=httpx.MockTransport(handler),
    )
    ts_outcome = await ts_client.route(_sample_probe("delete draft email"))
    assert ts_outcome.provider == "typesafe"
    assert ts_outcome.model == "jev-1.14.0"
    assert ts_outcome.thresholds == custom_jev
    assert ts_outcome.result.risk_level is not None
    assert ts_outcome.result.risk_level.level_index == 2
    assert requests_seen[0][0] == "https://api.typesafe.ai/v1/systemone"
    assert requests_seen[0][1] == "Bearer ts-secret"
    assert requests_seen[0][2]["model"] == "jev-1.14.0"

    # Skip TypeSafe via missing key -> verify OpenRouter gets exact custom jev-1.14 thresholds
    or_client = SystemOneClient.from_config(
        cfg,
        env={OPENROUTER_API_KEY_ENV: "or-secret"},
        transport=httpx.MockTransport(handler),
    )
    or_outcome = await or_client.route(_sample_probe("dictate hello world"))
    assert or_outcome.provider == "openrouter"
    assert or_outcome.model == "typesafe/jev-1.14"
    assert or_outcome.thresholds == custom_jev
    assert len(or_outcome.attempts) == 1
    assert or_outcome.attempts[0]["provider"] == "typesafe"
    assert or_outcome.attempts[0]["reason"] == "missing_api_key"
    assert or_outcome.result.risk_level is not None
    assert or_outcome.result.risk_level.probabilities == [0.08, 0.82, 0.10]
    assert requests_seen[1][0] == "https://openrouter.ai/api/v1/decisions"
    assert requests_seen[1][1] == "Bearer or-secret"


async def test_local_provider_port_timeout_and_per_model_thresholds() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=_local_response())

    cfg = profile_defaults("local_8gb").router
    client = SystemOneClient.from_config(
        cfg,
        env={},
        local_port=18080,
        transport=httpx.MockTransport(handler),
    )

    outcome = await client.route(_sample_probe("open notes"))
    assert len(captured) == 1
    assert str(captured[0].url) == "http://127.0.0.1:18080/v1/systemone"
    assert "authorization" not in captured[0].headers
    assert captured[0].extensions["timeout"]["read"] == pytest.approx(3.5)
    assert outcome.provider == "local"
    assert outcome.model == "kev-4b-q4_k_m"
    assert outcome.thresholds == ModelThresholds(directed_min=0.56, choice_min=0.45, margin_min=0.15)
    assert outcome.result.intent is not None
    # Parser-derived top1_prob/margin (0.72, 0.55) instead of raw chance-adjusted confidence (0.68)
    assert outcome.result.intent.confidence == pytest.approx(0.68)
    assert outcome.result.intent.top1_prob == pytest.approx(0.72)
    assert outcome.result.intent.margin == pytest.approx(0.55)


@pytest.mark.parametrize(
    ("failure_mode", "expected_reason"),
    [
        ("timeout", "timeout"),
        ("connect_error", "network_error"),
        ("http_500", "http_error"),
        ("http_429", "http_error"),
        ("bad_json", "invalid_json"),
        ("cf_error_envelope", "parse_error"),
    ],
)
async def test_failover_from_cloud_to_local_switches_thresholds(
    failure_mode: str,
    expected_reason: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "cloudflare.com" in str(request.url):
            if failure_mode == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            if failure_mode == "connect_error":
                raise httpx.ConnectError("connection refused", request=request)
            if failure_mode == "http_500":
                return httpx.Response(500, text="internal error")
            if failure_mode == "http_429":
                return httpx.Response(429, text="rate limited")
            if failure_mode == "bad_json":
                return httpx.Response(200, content=b"{not-valid-json")
            return httpx.Response(200, json={"success": False, "errors": [{"message": "boom"}]})
        return httpx.Response(200, json=_local_response())

    cfg = profile_defaults("free_hybrid").router
    client = SystemOneClient.from_config(
        cfg,
        env={
            CLOUDFLARE_ACCOUNT_ID_ENV: "acct-1",
            CLOUDFLARE_API_TOKEN_ENV: "cf-tok",
        },
        transport=httpx.MockTransport(handler),
    )

    outcome = await client.route(_sample_probe())
    assert outcome.provider == "local"
    assert outcome.model == "kev-4b-q4_k_m"
    # Critical invariant: local fallback uses Kev-4B thresholds, NEVER Cloudflare's thresholds!
    assert outcome.thresholds == ModelThresholds(directed_min=0.56, choice_min=0.45, margin_min=0.15)
    assert len(outcome.attempts) == 1
    assert outcome.attempts[0]["provider"] == "cloudflare"
    assert outcome.attempts[0]["reason"] == expected_reason


async def test_missing_cloudflare_account_id_and_api_key_skip_without_network() -> None:
    called_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        return httpx.Response(200, json=_local_response())

    cfg = profile_defaults("free_hybrid").router
    # Token set, account_id missing -> must NOT send HTTP request to literal {account_id}
    client_no_acct = SystemOneClient.from_config(
        cfg,
        env={CLOUDFLARE_API_TOKEN_ENV: "cf-tok-only"},
        transport=httpx.MockTransport(handler),
    )
    outcome = await client_no_acct.route(_sample_probe())
    assert outcome.provider == "local"
    assert outcome.attempts[0]["reason"] == "missing_account_id"
    assert called_urls == ["http://127.0.0.1:8080/v1/systemone"]

    # Both missing -> skips with missing_api_key
    called_urls.clear()
    client_empty_env = SystemOneClient.from_config(
        cfg,
        env={},
        transport=httpx.MockTransport(handler),
    )
    outcome2 = await client_empty_env.route(_sample_probe())
    assert outcome2.provider == "local"
    assert outcome2.attempts[0]["reason"] == "missing_api_key"
    assert called_urls == ["http://127.0.0.1:8080/v1/systemone"]


async def test_all_endpoints_fail_raises_systemone_error_without_leaking_secrets() -> None:
    secret_ts = "super-secret-typesafe-key-98765"

    def handler(request: httpx.Request) -> httpx.Response:
        if "typesafe.ai" in str(request.url):
            return httpx.Response(503, text="service unavailable")
        raise httpx.ReadTimeout("openrouter timed out", request=request)

    cfg = profile_defaults("paid_hybrid").router
    client = SystemOneClient.from_config(
        cfg,
        env={
            TYPESAFE_API_KEY_ENV: secret_ts,
            OPENROUTER_API_KEY_ENV: "super-secret-openrouter-key-12345",
        },
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(SystemOneError) as exc_info:
        await client.route(_sample_probe())

    err = exc_info.value
    assert isinstance(err, RuntimeError)
    assert len(err.attempts) == 3
    assert [a["provider"] for a in err.attempts] == ["cloudflare", "typesafe", "openrouter"]
    assert [a["reason"] for a in err.attempts] == ["missing_api_key", "http_error", "timeout"]
    assert secret_ts not in str(err)
    assert "super-secret-openrouter-key-12345" not in str(err)

    empty_client = SystemOneClient([], env={})
    with pytest.raises(SystemOneError) as empty_exc:
        await empty_client.route(_sample_probe())
    assert empty_exc.value.attempts == []


def test_from_config_all_profiles_and_route_sync() -> None:
    free_client = SystemOneClient.from_config(
        profile_defaults("free_hybrid").router,
        env={CLOUDFLARE_ACCOUNT_ID_ENV: "acct-free"},
    )
    assert [(e.provider, e.model, e.timeout_s) for e in free_client.endpoints] == [
        ("cloudflare", "clef-flash", 2.0),
        ("local", "kev-4b-q4_k_m", 3.5),
    ]
    assert free_client.endpoints[0].thresholds.directed_min == pytest.approx(0.75)
    assert free_client.endpoints[1].thresholds.directed_min == pytest.approx(0.56)

    paid_client = SystemOneClient.from_config(
        profile_defaults("paid_hybrid").router,
        env={CLOUDFLARE_ACCOUNT_ID_ENV: "acct-paid"},
    )
    assert [(e.provider, e.model) for e in paid_client.endpoints] == [
        ("cloudflare", "clef-flash"),
        ("typesafe", "jev-1.14.0"),
        ("openrouter", "typesafe/jev-1.14"),
    ]

    local16_client = SystemOneClient.from_config(profile_defaults("local_16gb").router, env={})
    assert [(e.provider, e.model) for e in local16_client.endpoints] == [("local", "clef-flash")]
    assert local16_client.endpoints[0].thresholds.directed_min == pytest.approx(0.75)

    # route_sync works cleanly outside an active event loop
    sync_client = SystemOneClient.from_config(
        profile_defaults("local_8gb").router,
        env={},
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=_local_response())),
    )
    outcome = sync_client.route_sync(_sample_probe("open calendar"))
    assert outcome.provider == "local"
    assert outcome.result.intent is not None
    assert outcome.result.intent.choice == "open_app_or_url"


async def test_route_sync_inside_running_event_loop() -> None:
    client = SystemOneClient.from_config(
        profile_defaults("local_8gb").router,
        env={},
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=_local_response())),
    )
    outcome = client.route_sync(_sample_probe("open notes"))
    assert outcome.provider == "local"
    assert outcome.model == "kev-4b-q4_k_m"
