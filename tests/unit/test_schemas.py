"""Unit tests for frozen OpenDive protocol schemas, System-1 normalization, and configs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from pydantic import ValidationError

from opendive_protocol import (
    AbortRequestEvent,
    ActionResultEvent,
    AudioLevelEvent,
    BlindfoldStatusEvent,
    ConfirmDecisionEvent,
    ConfirmRequestEvent,
    ContextProbe,
    DaemonState,
    ExecutionTier,
    HudFocusChangedEvent,
    OverlayClearEvent,
    OverlayHighlightEvent,
    QaAnswerEvent,
    RiskTier,
    ScreenPoint,
    ScreenRect,
    StateChangedEvent,
    Tier0FlashEvent,
    TranscriptUpdateEvent,
    TriggerSource,
    TypedCommandEvent,
    WsEnvelope,
    WsEvent,
    build_systemone_request,
    load_config,
    load_macros,
    normalize_systemone_response,
    profile_defaults,
)
from opendive_protocol.export_schema import main as export_schema_main

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "ws_events.schema.json"
MOCK_PLAYER_PATH = REPO_ROOT / "apps" / "overlay-tauri" / "ui" / "mock_player.html"
CONFIG_EXAMPLE_PATH = REPO_ROOT / "config.example.toml"
MACROS_EXAMPLE_PATH = REPO_ROOT / "macros.example.toml"

EXPECTED_SCENARIOS = [
    "1_idle",
    "2_armed_waveform",
    "3_tier0_flash",
    "4_overlay_highlight",
    "5_yellow_veto",
    "6_red_modal",
    "7_qa_card",
    "8_blindfold",
]


def _load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _extract_mock_scenarios() -> dict[str, list[dict[str, Any]]]:
    html = MOCK_PLAYER_PATH.read_text(encoding="utf-8")
    match = re.search(
        r'<script\s+id="mock-scenarios"\s+type="application/json">\s*(.*?)\s*</script>',
        html,
        flags=re.DOTALL,
    )
    assert match is not None, "Could not find <script id='mock-scenarios' type='application/json'>"
    data = json.loads(match.group(1))
    assert isinstance(data, dict)
    return data


def _all_sample_events() -> list[WsEvent]:
    rect = ScreenRect(x=100.0, y=200.0, width=120.0, height=36.0, display_scale=2.0)
    return [
        StateChangedEvent(state=DaemonState.ARMED, previous_state=DaemonState.IDLE, reason="hotkey_pressed", trigger_source=TriggerSource.HOTKEY),
        AudioLevelEvent(rms_db=-20.5, peak=0.52, bands=[0.1, 0.3, 0.7, 0.5], vad_prob=0.91, is_speech=True),
        TranscriptUpdateEvent(text="open terminal", is_final=True, source=TriggerSource.VOICE, latency_ms=48.5),
        Tier0FlashEvent(command="mute", action_summary="Toggle mute", latency_ms=2.1, risk=RiskTier.GREEN),
        OverlayHighlightEvent(target_id="btn-1", bounds=rect, label="Click Save", arrow_from=ScreenPoint(x=40.0, y=50.0), step_index=1, total_steps=2, style="ring", ttl_ms=3000),
        OverlayClearEvent(target_id="btn-1"),
        ConfirmRequestEvent(action_id="act-1", risk="yellow", title="Type comment", summary="Insert 20 chars", details="Press Esc to veto", countdown_ms=2000, target_bounds=rect),
        QaAnswerEvent(query="What window is focused?", answer="Brave Browser", source="ax", speaking_tts=False, citations=["AXWindow: Brave Browser"]),
        BlindfoldStatusEvent(active=True, app_name="1Password", window_title="Vault", matched_rule="1Password", message="Blindfold enabled"),
        ActionResultEvent(action_id="act-1", status="ok", message="Done", tier=ExecutionTier.TIER1, latency_ms=85.0),
        TypedCommandEvent(text="open github", source="hud_pill"),
        ConfirmDecisionEvent(action_id="act-1", decision="approve"),
        AbortRequestEvent(reason="double_esc"),
        HudFocusChangedEvent(focused=True),
    ]


def test_all_ws_events_roundtrip_and_schema_validate() -> None:
    schema = _load_schema()
    validator = jsonschema.Draft202012Validator(schema)
    events = _all_sample_events()
    assert len(events) == 14

    seen_types: set[str] = set()
    for idx, event in enumerate(events, start=1):
        envelope = WsEnvelope(seq=idx, timestamp_ms=1734310000000 + idx, event=event)
        dumped = envelope.model_dump(mode="json")
        validator.validate(dumped)
        reloaded = WsEnvelope.model_validate_json(envelope.model_dump_json())
        assert reloaded == envelope
        seen_types.add(dumped["event"]["type"])

    assert len(seen_types) == 14


def test_ws_envelope_forbids_extra_fields_and_missing_type() -> None:
    schema = _load_schema()
    validator = jsonschema.Draft202012Validator(schema)

    with pytest.raises(ValidationError):
        WsEnvelope.model_validate(
            {
                "protocol_version": "1.0",
                "seq": 1,
                "timestamp_ms": 100,
                "unexpected": True,
                "event": {"type": "overlay_clear", "target_id": None},
            }
        )

    missing_type = {
        "protocol_version": "1.0",
        "seq": 1,
        "timestamp_ms": 100,
        "event": {"target_id": None},
    }
    with pytest.raises(ValidationError):
        WsEnvelope.model_validate(missing_type)
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(missing_type)


def test_mock_player_8_scenarios_validate_against_schema_and_pydantic() -> None:
    schema = _load_schema()
    validator = jsonschema.Draft202012Validator(schema)
    scenarios = _extract_mock_scenarios()

    assert list(scenarios.keys()) == EXPECTED_SCENARIOS

    total_events = 0
    covered_types: set[str] = set()
    for name, frames in scenarios.items():
        assert isinstance(frames, list) and len(frames) >= 2, f"Scenario {name} needs >= 2 frames"
        for frame in frames:
            validator.validate(frame)
            parsed = WsEnvelope.model_validate(frame)
            covered_types.add(parsed.event.type)
            total_events += 1

    assert total_events >= 30
    assert len(covered_types) == 14


def test_export_schema_cli_check_passes_and_detects_drift(tmp_path: Path) -> None:
    assert export_schema_main(["--check", str(SCHEMA_PATH)]) == 0

    drifted = tmp_path / "drifted.schema.json"
    drifted.write_text('{"drifted": true}\n', encoding="utf-8")
    assert export_schema_main(["--check", str(drifted)]) == 1

    missing = tmp_path / "missing.schema.json"
    assert export_schema_main(["--check", str(missing)]) == 1


def test_build_systemone_request_invariants() -> None:
    probe = ContextProbe(
        utterance="search github for opendive",
        trigger_source=TriggerSource.VOICE,
        os="darwin",
        session_type="aqua",
        active_app="Brave Browser",
        active_window_title="GitHub",
    )

    cf_req = build_systemone_request(probe, model="clef-flash", provider="cloudflare")
    assert cf_req["model"] == "clef-flash"
    questions = cf_req["questions"]
    assert set(questions.keys()) == {
        "is_directed_command",
        "intent",
        "has_arguments",
        "needs_tier2_agent",
        "risk_level",
    }

    for q_name, q_body in questions.items():
        assert "options" not in q_body
        assert "levels" not in q_body
        if q_body["type"] == "noul":
            assert "criteria" not in q_body, f"Cloudflare noul '{q_name}' must omit criteria"
        elif q_body["type"] == "choice":
            criteria = q_body["criteria"]
            assert isinstance(criteria, dict)
            assert len(criteria) <= 20
            assert "other_or_unclear" in criteria
        elif q_body["type"] == "score":
            assert isinstance(q_body["criteria"], list)
            assert len(q_body["criteria"]) == 3


def test_normalize_systemone_llama_server_chance_adjusted_confidence() -> None:
    raw = {
        "model": "Kev-4B-Q4_K_M",
        "answers": {
            "is_directed_command": {"type": "noul", "noul": 0.84},
            "intent": {
                "type": "choice",
                "choice": "open_app_or_url",
                # llama-server chance-adjusted (0.72 - 0.125)/(1 - 0.125) ~= 0.68
                "confidence": 0.68,
                "probabilities": {
                    "open_app_or_url": 0.72,
                    "web_search": 0.17,
                    "other_or_unclear": 0.11,
                },
            },
            "has_arguments": {"type": "noul", "noul": 0.12},
            "needs_tier2_agent": {"type": "noul", "noul": 0.08},
            "risk_level": {
                "type": "score",
                "score": 0.14,
                "probabilities": {"0": 0.88, "1": 0.10, "2": 0.02},
            },
        },
        "usage": {"prompt_tokens": 310, "completion_tokens": 5, "total_tokens": 315},
    }

    result = normalize_systemone_response(raw, provider="local_llama")
    assert result.is_directed_command == pytest.approx(0.84)
    assert result.intent is not None
    assert result.intent.choice == "open_app_or_url"
    assert result.intent.confidence == pytest.approx(0.68)
    assert result.intent.top1_prob == pytest.approx(0.72)
    assert result.intent.top2_prob == pytest.approx(0.17)
    assert result.intent.margin == pytest.approx(0.55)
    assert result.risk_level is not None
    assert result.risk_level.probabilities == [0.88, 0.10, 0.02]
    assert result.risk_level.level_index == 0
    assert result.usage.total_tokens == 315


def test_normalize_systemone_cloudflare_typesafe_openrouter_envelopes() -> None:
    cloudflare_raw = {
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
                "risk_level": {
                    "type": "score",
                    "score": 0.05,
                    "probabilities": [0.95, 0.05, 0.0],
                },
            },
            "usage": {"prompt_tokens": 280, "completion_tokens": 5, "total_tokens": 285},
        },
        "errors": [],
    }
    cf_res = normalize_systemone_response(cloudflare_raw)
    assert cf_res.provider == "cloudflare"
    assert cf_res.is_directed_command == pytest.approx(0.96)
    assert cf_res.intent is not None
    assert cf_res.intent.top1_prob == pytest.approx(0.91)
    assert cf_res.intent.margin == pytest.approx(0.85)
    assert cf_res.risk_level is not None
    assert cf_res.risk_level.level_index == 0

    typesafe_raw = {
        "model": "jev-1.14.0",
        "answers": {
            "is_directed_command": 0.93,
            "intent": {
                "type": "choice",
                "choice": "multi_step_task",
                "probabilities": {"multi_step_task": 0.88, "other_or_unclear": 0.12},
            },
            "risk_level": {
                "type": "score",
                "probabilities": {"2": 0.81, "0": 0.04, "1": 0.15},
            },
        },
    }
    ts_res = normalize_systemone_response(typesafe_raw, provider="typesafe")
    assert ts_res.is_directed_command == pytest.approx(0.93)
    assert ts_res.risk_level is not None
    assert ts_res.risk_level.probabilities == [0.04, 0.15, 0.81]
    assert ts_res.risk_level.level_index == 2
    assert ts_res.risk_level.score == pytest.approx(1.77)

    openrouter_list_raw = {
        "model": "typesafe/jev-1.14",
        "answers": {
            "is_directed_command": {"type": "noul", "noul": 0.91},
            "intent": {
                "type": "choice",
                "choice": "dictate_text",
                "probabilities": {"dictate_text": 0.85, "other_or_unclear": 0.15},
            },
            "risk_level": {
                "type": "score",
                "score": 1.02,
                "probabilities": [0.08, 0.82, 0.10],
            },
        },
    }
    or_res = normalize_systemone_response(openrouter_list_raw, provider="openrouter")
    assert or_res.intent is not None and or_res.intent.margin == pytest.approx(0.70)
    assert or_res.risk_level is not None and or_res.risk_level.level_index == 1

    openrouter_dict_raw = {
        "model": "typesafe/jev-1.14",
        "answers": {
            "is_directed_command": {"type": "noul", "noul": 0.92},
            "intent": {
                "type": "choice",
                "choice": "multi_step_task",
                "probabilities": {"multi_step_task": 0.89, "other_or_unclear": 0.11},
            },
            "risk_level": {
                "type": "score",
                "score": 1.84,
                "probabilities": {"0": 0.03, "1": 0.10, "2": 0.87},
            },
        },
    }
    or_dict_res = normalize_systemone_response(openrouter_dict_raw, provider="openrouter")
    assert or_dict_res.risk_level is not None
    assert or_dict_res.risk_level.probabilities == [0.03, 0.10, 0.87]
    assert or_dict_res.risk_level.level_index == 2


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"success": False, "errors": [{"message": "rate limit"}]},
        {"success": True, "result": "not-a-dict"},
        {"answers": {}},
        {"answers": {"is_directed_command": True}},
        {"answers": {"is_directed_command": 1.5}},
        {"answers": {"intent": {"type": "choice", "choice": "missing", "probabilities": {"a": 1.0}}}},
        {"answers": {"risk_level": {"type": "score", "probabilities": {"bad": 0.5}}}},
        {"answers": {"risk_level": {"type": "score", "probabilities": []}}},
        {"answers": {"unknown": {"type": "mystery", "val": 1}}},
    ],
)
def test_normalize_systemone_rejects_invalid_payloads(bad_payload: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        normalize_systemone_response(bad_payload)


def test_load_example_config_and_macros_and_safety_invariants(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_EXAMPLE_PATH)
    assert cfg.profile == "free_hybrid"
    assert cfg.audio.stream_delay_ms == 75
    assert cfg.audio.aec_mode == "webrtc"
    assert cfg.audio.enable_cpu_mem_arena is False
    assert cfg.audio.moonshine_arch == "small_streaming"
    assert cfg.audio.keyterm_boost == pytest.approx(2.0)
    assert cfg.audio.kokoro_quant == "int8"
    assert cfg.audio.kokoro_unload_idle_s == 60
    assert cfg.clap.dsp_db_threshold == pytest.approx(12.0)
    assert cfg.clap.rising_edge_db == pytest.approx(5.0)
    assert cfg.clap.quiet_window_ms == 220
    assert cfg.clap.cooldown_ms == 600
    assert cfg.clap.min_clap_prob == pytest.approx(0.35)
    assert cfg.clap.contrastive_margin == pytest.approx(0.15)
    assert cfg.safety.allow_unpaid_training_providers is False
    assert cfg.vision.letterbox_size == 1024
    assert cfg.vision.frontier_burst_monthly_cap_usd == 0.0
    assert cfg.mcp.browser_mode == "managed"
    assert cfg.mcp.ocu_disable_app_agent_proxy is True
    assert cfg.mcp.ocu_visual_cursor is False
    assert cfg.mcp.ocu_allow_global_pointer_fallbacks is False
    assert cfg.mcp.playwright_no_webmcp is True
    assert "browser_run_code_unsafe" in cfg.mcp.denied_tools

    kev_th = cfg.router.thresholds_for("Kev-4B-Q4_K_M")
    assert (kev_th.directed_min, kev_th.choice_min, kev_th.margin_min) == (0.56, 0.45, 0.15)
    assert cfg.router.thresholds_for("ggml-org/Kev-4B-GGUF:Q4_K_M") == kev_th
    clef_th = cfg.router.thresholds_for("clef-flash")
    assert (clef_th.directed_min, clef_th.choice_min, clef_th.margin_min) == (0.75, 0.80, 0.25)

    for prof in ("free_hybrid", "paid_hybrid", "local_8gb", "local_16gb"):
        p_cfg = profile_defaults(prof)
        assert p_cfg.profile == prof
        assert p_cfg.safety.allow_unpaid_training_providers is False
        assert p_cfg.vision.frontier_burst_monthly_cap_usd == 0.0

    local_toml = tmp_path / "local.toml"
    local_toml.write_text('profile = "local_8gb"\n', encoding="utf-8")
    local_cfg = load_config(local_toml)
    assert local_cfg.router.provider_order == ["local_llama"]
    assert local_cfg.router.primary_model == "kev-4b-q4_k_m"
    assert local_cfg.vision.local_vlm_model == "qwen3-vl-2b"

    macros = load_macros(MACROS_EXAMPLE_PATH)
    assert macros.version == 1
    assert len(macros.macros) >= 5
    assert any(m.kind == "open_url_template" and "{query}" in m.target for m in macros.macros)
