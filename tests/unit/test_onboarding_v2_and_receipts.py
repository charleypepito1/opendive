"""Unit tests for Onboarding v2 (1-click 3-role presets, Claude/OpenRouter/Groq/DeepSeek, receipts, Doctor auth)."""

from __future__ import annotations

from pathlib import Path

import pytest

from opendive_daemon.doctor import run_doctor
from opendive_mcp.brain_planner import resolve_brain_endpoint
from opendive_mcp.subscription_cli import (
    DEFAULT_CLAUDE_FAST_MODEL,
    DEFAULT_CLAUDE_THINKER_MODEL,
    detect_claude_auth,
    normalize_claude_cli_model,
)
from opendive_mcp.visual_planner import resolve_vision_planner_endpoint
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ActionResultEvent, ExecutionTier, WsEnvelope

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_claude_cli_and_multi_provider_vision_and_thinker_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_claude = tmp_path / "claude"
    fake_claude.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr("opendive_mcp.subscription_cli.find_claude_binary", lambda: fake_claude)

    assert normalize_claude_cli_model("sonnet") == DEFAULT_CLAUDE_FAST_MODEL
    assert normalize_claude_cli_model("opus") == DEFAULT_CLAUDE_THINKER_MODEL
    assert detect_claude_auth({"claude_installed": True, "claude_logged_in": True}) == (True, True)

    # Everyday Brain: Claude Plan (Sonnet), OpenRouter, Groq, DeepSeek
    ep_claude = resolve_vision_planner_endpoint(env={"OPENDIVE_VISION_MODEL": "claude:sonnet"}, probe_local=False)
    assert ep_claude is not None and ep_claude.wire_format == "claude_cli" and ep_claude.model == DEFAULT_CLAUDE_FAST_MODEL

    ep_or = resolve_vision_planner_endpoint(
        env={"OPENDIVE_VISION_MODEL": "openrouter:anthropic/claude-sonnet-4.6", "OPENROUTER_API_KEY": "sk-or-test-key-123456"},
        probe_local=False,
    )
    assert ep_or is not None and ep_or.provider == "openrouter" and ep_or.model == "anthropic/claude-sonnet-4.6"

    ep_groq = resolve_vision_planner_endpoint(
        env={"OPENDIVE_VISION_MODEL": "groq:meta-llama/llama-4-scout-17b-16e-instruct", "GROQ_API_KEY": "gsk_test_key_123456"},
        probe_local=False,
    )
    assert ep_groq is not None and ep_groq.provider == "groq"

    ep_ds = resolve_vision_planner_endpoint(
        env={"OPENDIVE_VISION_MODEL": "deepseek:deepseek-chat", "DEEPSEEK_API_KEY": "sk-ds-test-key-123456"},
        probe_local=False,
    )
    assert ep_ds is not None and ep_ds.provider == "deepseek"

    # Deep Thinker: OPENDIVE_THINKER_MODEL overrides Brain independently of Everyday Vision
    br_opus = resolve_brain_endpoint(env={"OPENDIVE_THINKER_MODEL": "claude:opus"})
    assert br_opus is not None and br_opus.wire_format == "claude_cli" and br_opus.model == DEFAULT_CLAUDE_THINKER_MODEL

    br_or = resolve_brain_endpoint(env={"OPENDIVE_THINKER_MODEL": "openrouter:anthropic/claude-opus-4-6", "OPENROUTER_API_KEY": "sk-or-test-key-123456"})
    assert br_or is not None and br_or.provider == "openrouter" and br_or.model == "anthropic/claude-opus-4-6"


def test_doctor_reports_ai_account_auth_and_remediation(tmp_path: Path) -> None:
    rep_ok = run_doctor(
        OpenDiveConfig(),
        probe_overrides={
            "models_dir": tmp_path,
            "platform": "darwin",
            "env": {"OPENROUTER_API_KEY": "sk-or-1234567890"},
            "claude_installed": True,
            "claude_logged_in": True,
            "codex_logged_in": False,
        },
    )
    chk_ok = rep_ok.get_check("ai_accounts")
    assert chk_ok is not None and chk_ok.status == "ok"
    assert "OpenRouter" in chk_ok.summary and "Claude Plan" in chk_ok.summary

    rep_warn = run_doctor(
        OpenDiveConfig(),
        probe_overrides={
            "models_dir": tmp_path,
            "platform": "darwin",
            "env": {},
            "claude_installed": False,
            "claude_logged_in": False,
            "codex_logged_in": False,
        },
    )
    chk_warn = rep_warn.get_check("ai_accounts")
    assert chk_warn is not None and chk_warn.status == "warn" and chk_warn.remediation


def test_action_result_receipt_model_calls_and_onboarding_ui_invariants() -> None:
    ev_local = ActionResultEvent(action_id="a1", status="ok", message="Switched tab", tier=ExecutionTier.TIER0, latency_ms=14.2, model_calls=0)
    ev_cloud = ActionResultEvent(action_id="a2", status="ok", message="Played move", tier=ExecutionTier.TIER3A, latency_ms=2340.0, model_calls=2)
    env1 = WsEnvelope(seq=1, timestamp_ms=100, event=ev_local)
    env2 = WsEnvelope(seq=2, timestamp_ms=200, event=ev_cloud)
    assert env1.event.model_calls == 0  # type: ignore[union-attr]
    assert env2.event.model_calls == 2  # type: ignore[union-attr]

    ui = REPO_ROOT / "apps" / "overlay-tauri" / "ui"
    html = (ui / "setup.html").read_text(encoding="utf-8")
    presets_js = (ui / "js" / "setup_presets.js").read_text(encoding="utf-8")
    hud_js = (ui / "js" / "hud_pill.js").read_text(encoding="utf-8")
    first_md = (REPO_ROOT / "docs" / "FIRST.md").read_text(encoding="utf-8")

    assert 'id="stack-preset-grid"' in html and 'id="preflight-strip"' in html
    assert 'id="thinker-model-select"' in html and 'id="byom-model-select"' in html
    assert 'id="btn-reopen-guided"' in html and "./js/setup_presets.js" in html
    assert 'value="openrouter"' in html and 'value="groq"' in html and 'value="deepseek"' in html
    assert ".innerHTML" not in presets_js and "eval(" not in presets_js
    assert "\u2014" not in presets_js and "\u2014" not in html and "\u2014" not in first_md
    assert "model_calls" in hud_js
    assert "Ten Things to Say First" in first_md and "Ctrl+Shift+D" in first_md
