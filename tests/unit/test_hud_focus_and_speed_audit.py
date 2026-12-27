"""Regression tests for Gemini Helium speed (no 3x SSE/1024 retry cascade) and OpenDive HUD self-focus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from opendive_daemon.human_tone import format_seeing_status, friendly_app_name
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_daemon.visual_stream_turn import _should_use_sse_stream
from opendive_mcp.streaming_actions import _extract_gemini_sse_text
from opendive_mcp.visual_planner import VisionEndpoint, VisualPlannerClient
from opendive_os.native_actions import _is_hud_process_or_title
from opendive_protocol.config import OpenDiveConfig


def test_opendive_overlay_never_treated_as_user_app_or_hud_target() -> None:
    for name in ("opendive-overlay", "OpenDive", "OpenDive HUD", "OpenDive Overlay"):
        assert _is_hud_process_or_title(name) is True
        assert friendly_app_name(name) == "screen"
        assert format_seeing_status(name) == "Looking at screen"
    assert _is_hud_process_or_title("Brave Browser") is False
    assert friendly_app_name("Brave Browser") == "Brave Browser"

    plist = (Path(__file__).resolve().parents[2] / "apps" / "overlay-tauri" / "src-tauri" / "Info.plist").read_text(encoding="utf-8")
    assert "<key>LSUIElement</key>" in plist and "<true/>" in plist


def test_gemini_sse_delta_preserves_chunk_boundary_whitespace() -> None:
    chunk = json.dumps({"candidates": [{"content": {"parts": [{"text": " the play button"}]}}]})
    assert _extract_gemini_sse_text(chunk) == " the play button"


@pytest.mark.asyncio
async def test_gemini_helium_skips_sse_and_starts_at_2048_output_tokens() -> None:
    ep = VisionEndpoint(
        provider="gemini",
        model="gemini-helium",
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-helium:generateContent",
        api_key="test-key",
        wire_format="gemini_native",
    )
    seen_max_tokens: list[int] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        assert ":generateContent" in str(req.url) and ":streamGenerateContent" not in str(req.url)
        body = json.loads(req.content.decode("utf-8"))
        seen_max_tokens.append(int(body["generationConfig"]["maxOutputTokens"]))
        payload: dict[str, Any] = {
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"action":"wait"}'}]}}]
        }
        return httpx.Response(200, json=payload)

    client = VisualPlannerClient(ep, transport=httpx.MockTransport(_handler))
    ex = VisualActionExecutor(visual_planner=client, config=OpenDiveConfig())
    assert _should_use_sse_stream(ex) is False

    out = await client.plan_visual_step("play chess", screenshot_png=b"\xff\xd8\xff", image_mime="image/jpeg")
    assert out.step.action == "wait"
    assert seen_max_tokens == [2048]
    await client.close()


@pytest.mark.asyncio
async def test_interactive_game_goals_skip_turbo_browser_click_hijack() -> None:
    from opendive_daemon.browser_bridge import BrowserBridgeServer
    from opendive_daemon.fastpath_guards import is_interactive_game_goal, is_multi_step_goal
    from opendive_protocol.actions import ContextProbe
    from opendive_protocol.config import SafetyConfig

    for phrase in (
        "play this game of chess",
        "play chess",
        "can you play this game of chess",
        "solve this sudoku",
        "play wordle",
        "make the next move",
    ):
        assert is_interactive_game_goal(phrase) is True
        assert is_multi_step_goal(phrase) is True

    assert is_interactive_game_goal("play the latest video") is False

    bridge = BrowserBridgeServer()
    bridge._client_ws = object()  # type: ignore[assignment]
    res = await bridge.try_fast_browser_goal(
        "play this game of chess",
        ContextProbe(utterance="play this game of chess", active_app="Brave Browser", active_url="https://www.chess.com/play/computer"),
        safety=SafetyConfig(),
    )
    assert res is None

