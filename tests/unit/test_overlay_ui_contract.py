"""Contract and structural tests for OpenDive's two-window Tauri v2 overlay UI."""

from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from opendive_protocol.events import DaemonState, WsEnvelope

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "ws_events.schema.json"
UI_ROOT = REPO_ROOT / "apps" / "overlay-tauri" / "ui"
JS_DIR = UI_ROOT / "js"
STYLES_DIR = UI_ROOT / "styles"
ICONS_DIR = UI_ROOT / "icons"
MOCK_PLAYER_PATH = UI_ROOT / "mock_player.html"
THIS_TEST_PATH = Path(__file__).resolve()

CREATED_FILES: tuple[Path, ...] = (
    UI_ROOT / "index.html",
    UI_ROOT / "overlay.html",
    STYLES_DIR / "theme.css",
    STYLES_DIR / "hud-pill.css",
    STYLES_DIR / "overlay-canvas.css",
    STYLES_DIR / "v34-surfaces.css",
    JS_DIR / "ws_client.js",
    JS_DIR / "plan_card.js",
    JS_DIR / "a2ui_cards.js",
    JS_DIR / "v34_surfaces.js",
    JS_DIR / "hud_pill.js",
    JS_DIR / "overlay_canvas.js",
    ICONS_DIR / "opendive-icon.svg",
    ICONS_DIR / "tray-icon.svg",
    THIS_TEST_PATH,
)

EXPECTED_SERVER_EVENTS: frozenset[str] = frozenset(
    {
        "state_changed",
        "audio_level",
        "transcript_update",
        "tier0_flash",
        "overlay_highlight",
        "overlay_clear",
        "confirm_request",
        "qa_answer",
        "blindfold_status",
        "action_result",
        "mode_changed",
        "status_update",
        "hold_state",
        "plan_card",
        "surface_card",
        "runtime_settings",
        "macro_suggestion",
        "undo_result",
        "skill_proposal",
        "visual_memory_status",
        "mini_app",
    }
)

EXPECTED_CLIENT_EVENTS: frozenset[str] = frozenset(
    {
        "typed_command",
        "confirm_decision",
        "abort_request",
        "hud_focus_changed",
        "set_mode",
        "voice_trigger",
        "resume_hold",
        "revise_plan",
        "update_runtime_settings",
        "macro_decision",
        "skill_decision",
        "browser_state_trigger",
        "circle_ask",
    }
)

EXPECTED_MOCK_SCENARIOS: tuple[str, ...] = (
    "1_idle",
    "2_armed_waveform",
    "3_tier0_flash",
    "4_overlay_highlight",
    "5_yellow_veto",
    "6_red_modal",
    "7_qa_card",
    "8_blindfold",
)


def _load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _read_all_js_source() -> str:
    js_files = sorted(JS_DIR.glob("*.js"))
    assert len(js_files) >= 3
    return "\n".join(p.read_text(encoding="utf-8") for p in js_files)


def test_all_ui_files_exist_and_stay_within_450_lines() -> None:
    for path in CREATED_FILES:
        assert path.is_file(), f"Missing expected UI deliverable: {path}"
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= 450, f"{path.name} has {line_count} lines (limit <= 450)"


def test_all_schema_server_and_client_events_are_handled_in_ui_js() -> None:
    schema = _load_schema()
    mapping: dict[str, str] = schema["properties"]["event"]["discriminator"]["mapping"]
    schema_event_types = set(mapping.keys())
    assert schema_event_types == EXPECTED_SERVER_EVENTS | EXPECTED_CLIENT_EVENTS

    combined_js = _read_all_js_source()
    for event_type in sorted(EXPECTED_SERVER_EVENTS):
        assert f'"{event_type}"' in combined_js, f"Missing ServerEvent handler for {event_type!r}"
    for event_type in sorted(EXPECTED_CLIENT_EVENTS):
        assert f'"{event_type}"' in combined_js, f"Missing ClientEvent emitter for {event_type!r}"

    # Verify overlay-canvas explicitly renders overlay_highlight & overlay_clear and all 3 styles.
    overlay_js = (JS_DIR / "overlay_canvas.js").read_text(encoding="utf-8")
    for token in ('"overlay_highlight"', '"overlay_clear"', '"ring"', '"box"', '"pulse"', '"preview"'):
        assert token in overlay_js, f"overlay_canvas.js missing {token}"

    # Verify hud-pill handles all 6 DaemonState values and Tauri bridge contracts.
    hud_js = (JS_DIR / "hud_pill.js").read_text(encoding="utf-8")
    for state in DaemonState:
        assert state.value in hud_js, f"hud_pill.js missing DaemonState {state.value}"

    ws_js = (JS_DIR / "ws_client.js").read_text(encoding="utf-8")
    assert "get_ws_handshake" in ws_js
    assert "hud-resign-key" in ws_js


@pytest.mark.parametrize(
    "js_name", ["ws_client.js", "plan_card.js", "a2ui_cards.js", "v34_surfaces.js", "hud_pill.js", "overlay_canvas.js", "overlay_circle_ask.js", "setup.js"]
)
def test_js_files_pass_node_syntax_check(js_name: str) -> None:
    js_path = JS_DIR / js_name
    result = subprocess.run(
        ["node", "--check", str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"node --check failed for {js_name}: {result.stderr}"


def test_js_client_envelopes_validate_against_frozen_schema() -> None:
    schema = _load_schema()
    validator = jsonschema.Draft202012Validator(schema)
    ws_client_uri = (JS_DIR / "ws_client.js").as_uri()
    script = (
        f"import * as ws from {json.dumps(ws_client_uri)};"
        "const frames = ["
        "  ws.buildWsEnvelope(1, ws.createTypedCommandEvent('open terminal', 'hud_pill'), 1734000000001),"
        "  ws.buildWsEnvelope(2, ws.createConfirmDecisionEvent('act-1', 'approve'), 1734000000002),"
        "  ws.buildWsEnvelope(3, ws.createConfirmDecisionEvent('act-2', 'veto'), 1734000000003),"
        "  ws.buildWsEnvelope(4, ws.createConfirmDecisionEvent('act-3', 'cancel'), 1734000000004),"
        "  ws.buildWsEnvelope(5, ws.createAbortRequestEvent('user_click'), 1734000000005),"
        "  ws.buildWsEnvelope(6, ws.createAbortRequestEvent('double_esc'), 1734000000006),"
        "  ws.buildWsEnvelope(7, ws.createHudFocusChangedEvent(true), 1734000000007),"
        "  ws.buildWsEnvelope(8, ws.createHudFocusChangedEvent(false), 1734000000008),"
        "  ws.buildWsEnvelope(9, ws.createSetModeEvent('dry_run', 'Safari'), 1734000000009),"
        "  ws.buildWsEnvelope(10, ws.createVoiceTriggerEvent('ptt_release'), 1734000000010),"
        "  ws.buildWsEnvelope(11, ws.createResumeHoldEvent('task-1', 2, 'resume'), 1734000000011),"
        "  ws.buildWsEnvelope(12, ws.createResumeHoldEvent('task-1', 2, 'cancel'), 1734000000012),"
        "  ws.buildWsEnvelope(13, ws.createRevisePlanEvent('task-1', 2, 'target', 'Button B'), 1734000000013),"
        "  ws.buildWsEnvelope(14, ws.createUpdateRuntimeSettingsEvent({ mic_privacy_mode: 'standby_gated', live_mode_enabled: true }), 1734000000014),"
        "  ws.buildWsEnvelope(15, ws.createMacroDecisionEvent('mac-1', 'save'), 1734000000015),"
        "  ws.buildWsEnvelope(16, ws.createSkillDecisionEvent('sk_discord_01', 'save'), 1734000000016),"
        "  ws.buildWsEnvelope(17, ws.createBrowserStateTriggerEvent({ reason: 'nav_completed', tab_id: 7, etld_plus_1: 'youtube.com' }), 1734000000017),"
        "  ws.buildWsEnvelope(18, ws.createCircleAskEvent({ x: 100, y: 60, width: 48, height: 32 }, 'What does this button do?'), 1734000000018),"
        "];"
        "console.log(JSON.stringify(frames));"
    )
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Node envelope emission failed: {result.stderr}"
    frames = json.loads(result.stdout)
    assert isinstance(frames, list) and len(frames) == 18

    emitted_types: set[str] = set()
    for frame in frames:
        validator.validate(frame)
        envelope = WsEnvelope.model_validate(frame)
        emitted_types.add(envelope.event.type)

    assert emitted_types == EXPECTED_CLIENT_EVENTS


def test_zero_external_cdn_links_in_html_and_css() -> None:
    external_tag_re = re.compile(
        r"<(?:script|link)\b[^>]*(?:src|href)\s*=\s*['\"]https?://",
        flags=re.IGNORECASE,
    )
    external_css_re = re.compile(r"(?:@import|url\()\s*['\"]?https?://", flags=re.IGNORECASE)

    for html_name in ("index.html", "overlay.html"):
        content = (UI_ROOT / html_name).read_text(encoding="utf-8")
        assert external_tag_re.search(content) is None, f"External CDN tag found in {html_name}"
        sanitized = content.replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in sanitized and "https://" not in sanitized

    for css_path in sorted(STYLES_DIR.glob("*.css")):
        css_text = css_path.read_text(encoding="utf-8")
        assert external_css_re.search(css_text) is None, f"External URL found in {css_path.name}"


def test_overlay_canvas_is_strictly_click_through() -> None:
    overlay_css = (STYLES_DIR / "overlay-canvas.css").read_text(encoding="utf-8")
    assert "pointer-events: none" in overlay_css
    assert "pointer-events: auto" not in overlay_css


def test_svg_icons_are_valid_xml_with_viewbox() -> None:
    for svg_name in ("opendive-icon.svg", "tray-icon.svg"):
        svg_path = ICONS_DIR / svg_name
        tree = ET.parse(svg_path)
        root = tree.getroot()
        assert root.tag.endswith("svg"), f"{svg_name} root element must be <svg>"
        assert root.attrib.get("viewBox"), f"{svg_name} missing viewBox attribute"


def test_mock_player_phase0_harness_remains_intact() -> None:
    assert MOCK_PLAYER_PATH.is_file()
    html = MOCK_PLAYER_PATH.read_text(encoding="utf-8")
    match = re.search(
        r'<script\s+id="mock-scenarios"\s+type="application/json">\s*(.*?)\s*</script>',
        html,
        flags=re.DOTALL,
    )
    assert match is not None
    scenarios = json.loads(match.group(1))
    assert tuple(scenarios.keys()) == EXPECTED_MOCK_SCENARIOS
