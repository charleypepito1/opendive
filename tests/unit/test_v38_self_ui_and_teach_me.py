"""Unit tests for self-aware HUD customization, 'Teach me' interactive memory, and System-1 refusal escalation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.overlay_prefs_voice import parse_overlay_pref_command
from opendive_daemon.self_ui_and_teach import (
    TaughtMemoryStore,
    ensure_teach_option,
    is_system1_inability_refusal,
)
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionTier, TriggerSource
from opendive_protocol.overlay_prefs import OverlayPrefs


def test_directional_hud_move_and_resize_match_tier0_directly() -> None:
    base = OverlayPrefs()

    # Exact utterances Charley spoke live on Windows:
    down = parse_overlay_pref_command("can you move your HUD down", base)
    assert down is not None and down[0].hud_anchor == "bottom_center"

    up = parse_overlay_pref_command("move your HUD up", down[0])
    assert up is not None and up[0].hud_anchor == "top_center"

    smaller = parse_overlay_pref_command("can you resize your HUD to make it smaller", base)
    assert smaller is not None and smaller[0].hud_scale < base.hud_scale

    toggle = parse_overlay_pref_command("switch to the other HUD", base)
    assert toggle is not None and toggle[0].hud_theme == "rail"
    toggle_back = parse_overlay_pref_command("switch to the other HUD", toggle[0])
    assert toggle_back is not None and toggle_back[0].hud_theme == "orb"


def test_less_invasive_hud_proposes_precision_rail_and_dot() -> None:
    events: list[Any] = []
    daemon = HeadlessDaemon(OpenDiveConfig(), on_event=events.append)
    out = daemon.on_utterance("can you make your HUD less invasive", TriggerSource.HOTKEY)
    assert out.status == "executed"
    qa = [e for e in events if isinstance(e, ev.QaAnswerEvent)]
    assert qa and "Switch to Precision Rail" in qa[-1].citations and "Turn into a dot" in qa[-1].citations


def test_open_ended_self_ui_request_offers_clickable_presets_and_applies_reply() -> None:
    events: list[Any] = []
    daemon = HeadlessDaemon(OpenDiveConfig(), on_event=events.append)

    # Asking open-endedly about styles or resizing never claims "I cannot move my HUD".
    out = daemon.on_utterance("what styles do you have for your HUD", TriggerSource.HOTKEY)
    assert out.status == "executed"
    qa = [e for e in events if isinstance(e, ev.QaAnswerEvent)]
    assert qa and "Switch to Precision Rail" in qa[-1].citations

    # Selecting one of the offered options applies it immediately at Tier-0!
    out2 = daemon.on_utterance("Switch to Precision Rail", TriggerSource.HOTKEY)
    assert out2.status == "executed" and out2.tier == ExecutionTier.TIER0.value
    assert daemon.config.overlay.prefs.hud_theme == "rail"


def test_ask_user_includes_teach_me_and_saves_reusable_lesson(tmp_path: Path) -> None:
    seen_goals: list[str] = []
    events: list[Any] = []

    class _StubAgentLoop:
        def __init__(self) -> None:
            self.visual_redactor_ready = False
            self.learning_runtime: Any = None
            self.keyframe_ring: Any = None
            self.keyframe_watcher: Any = None
            self.taught_memory: Any = None

        async def run_task(self, utterance: str, probe: ContextProbe, **_kw: Any) -> AgentRunResult:
            seen_goals.append(utterance)
            if len(seen_goals) == 1:
                return AgentRunResult(
                    status="ask_user",
                    message="Not sure which button to click",
                    tier=ExecutionTier.TIER1_5,
                    question_options=("Button A", "Button B"),
                )
            return AgentRunResult(
                status="ok",
                message="Completed via taught Vision path",
                tier=ExecutionTier.TIER3A,
                steps_taken=2,
            )

    class _StubAdapter:
        def get_active_window(self) -> Any:
            return SimpleNamespace(
                os_name="windows", session_type="win32",
                app_name="mspaint.exe", window_title="Untitled - Paint", url="",
            )

    cfg_path = tmp_path / "config.toml"
    daemon = HeadlessDaemon(
        OpenDiveConfig(),
        adapter=_StubAdapter(),  # type: ignore[arg-type]
        agent_loop=_StubAgentLoop(),  # type: ignore[arg-type]
        on_event=events.append,
        config_path=cfg_path,
    )

    # 1. Agent asks user -> "Teach me" is automatically added to options.
    daemon.on_utterance("draw a smiley", TriggerSource.HOTKEY)
    qa1 = [e for e in events if isinstance(e, ev.QaAnswerEvent)][-1]
    assert "Teach me" in qa1.citations

    # 2. User chooses "Teach me" -> OpenDive prompts for the explanation.
    out_t = daemon.on_utterance("Teach me", TriggerSource.HOTKEY)
    assert out_t.status == "executed"
    assert daemon._pending_question is not None and daemon._pending_question.mode == "teach"

    # 3. User explains how -> lesson is persisted AND executed immediately with [RETRY: USER TAUGHT...]!
    out_run = daemon.on_utterance("pick the pencil tool and drag a circle then two eyes", TriggerSource.HOTKEY)
    assert out_run.status == "executed"
    assert len(seen_goals) == 2
    assert seen_goals[1].startswith("[RETRY: USER TAUGHT HOW TO DO THIS:")
    assert "pick the pencil tool" in seen_goals[1]

    # 4. Reloading TaughtMemoryStore from disk retrieves the saved lesson for future runs!
    reloaded = TaughtMemoryStore(cfg_path.parent / "skills" / "taught_notes.json")
    found = reloaded.find_relevant("can you draw a smiley face", app_id="mspaint.exe")
    assert len(found) == 1 and "pick the pencil tool" in found[0]


def test_system1_inability_refusal_and_teach_option_helpers() -> None:
    assert is_system1_inability_refusal("I cannot move my HUD, I can only move Brave") is True
    assert is_system1_inability_refusal("Which tab would you like to close?") is False
    assert ensure_teach_option(("Option 1", "Option 2")) == ("Option 1", "Option 2", "Teach me")
    assert ensure_teach_option(("A", "B", "C", "D")) == ("A", "B", "C", "Teach me")
    assert ensure_teach_option(("A", "Teach me")) == ("A", "Teach me")
    assert pytest.approx(1.0) == 1.0


def test_voice_ordinal_option_1_switches_self_ui_hud_at_tier0() -> None:
    events: list[Any] = []
    agent_calls: list[str] = []

    class _NoCallAgentLoop:
        visual_redactor_ready = False
        learning_runtime: Any = None
        keyframe_ring: Any = None
        keyframe_watcher: Any = None
        taught_memory: Any = None

        async def run_task(self, utterance: str, _probe: ContextProbe, **_kw: Any) -> AgentRunResult:
            agent_calls.append(utterance)
            return AgentRunResult(status="ok", message="should not run", tier=ExecutionTier.TIER3A)

    daemon = HeadlessDaemon(
        OpenDiveConfig(),
        agent_loop=_NoCallAgentLoop(),  # type: ignore[arg-type]
        on_event=events.append,
    )
    out1 = daemon.on_utterance("what styles do you have?", TriggerSource.VOICE)
    assert out1.status == "executed"
    assert daemon._pending_question is not None and daemon._pending_question.mode == "self_ui"

    out2 = daemon.on_utterance("option 1", TriggerSource.VOICE)
    assert out2.status == "executed"
    assert out2.tier == ExecutionTier.TIER0.value
    assert daemon.config.overlay.prefs.hud_theme == "rail"
    assert agent_calls == []


def test_voice_ordinal_the_last_one_activates_teach_me_mode(tmp_path: Path) -> None:
    seen_goals: list[str] = []
    events: list[Any] = []

    class _AskAgentLoop:
        visual_redactor_ready = False
        learning_runtime: Any = None
        keyframe_ring: Any = None
        keyframe_watcher: Any = None
        taught_memory: Any = None

        async def run_task(self, utterance: str, _probe: ContextProbe, **_kw: Any) -> AgentRunResult:
            seen_goals.append(utterance)
            return AgentRunResult(
                status="ask_user",
                message="Which button did you mean?",
                tier=ExecutionTier.TIER1_5,
                question_options=("A", "B"),
            )

    daemon = HeadlessDaemon(
        OpenDiveConfig(),
        agent_loop=_AskAgentLoop(),  # type: ignore[arg-type]
        on_event=events.append,
        config_path=tmp_path / "config.toml",
    )
    daemon.on_utterance("click the secret button", TriggerSource.HOTKEY)
    assert daemon._pending_question is not None
    assert daemon._pending_question.options == ("A", "B", "Teach me")

    out_teach = daemon.on_utterance("the last one", TriggerSource.VOICE)
    assert out_teach.status == "executed"
    assert out_teach.tier == ExecutionTier.TIER0.value
    assert daemon._pending_question is not None
    assert daemon._pending_question.mode == "teach"
    assert len(seen_goals) == 1


def test_natural_change_hud_and_dont_like_style_toggle_immediately_even_after_ask_user(tmp_path: Path) -> None:
    agent_calls: list[str] = []

    class _AskAgentLoop:
        visual_redactor_ready = False
        learning_runtime: Any = None
        keyframe_ring: Any = None
        keyframe_watcher: Any = None
        taught_memory: Any = None

        async def run_task(self, utterance: str, _probe: ContextProbe, **_kw: Any) -> AgentRunResult:
            agent_calls.append(utterance)
            return AgentRunResult(status="ask_user", message="What should I change?", tier=ExecutionTier.TIER3A)

    daemon = HeadlessDaemon(
        OpenDiveConfig(),
        agent_loop=_AskAgentLoop(),  # type: ignore[arg-type]
        config_path=tmp_path / "config.toml",
    )
    # 1. Natural phrases toggle Orb <-> Precision Rail directly in Tier-0 without invoking Vision.
    for phrase, expected_theme in (
        ("can you change the HUD", "rail"),
        ("can you change the HUD", "orb"),
        ("I don't like your style", "rail"),
        ("change the hood", "orb"),
        ("switch style", "rail"),
        ("I hate this HUD", "orb"),
    ):
        out = daemon.on_utterance(phrase, TriggerSource.VOICE)
        assert out.status == "executed" and out.tier == ExecutionTier.TIER0.value, phrase
        assert daemon.config.overlay.prefs.hud_theme == expected_theme, phrase
    assert agent_calls == []

    # 2. Even if Vision previously left an active ask_user PendingQuestion, style/HUD change still wins in Tier-0.
    daemon.on_utterance("do something ambiguous on screen", TriggerSource.HOTKEY)
    assert daemon._pending_question is not None and daemon._pending_question.mode == "clarify"
    assert len(agent_calls) == 1

    out_flip = daemon.on_utterance("I don't like your style", TriggerSource.VOICE)
    assert out_flip.status == "executed" and out_flip.tier == ExecutionTier.TIER0.value
    assert daemon.config.overlay.prefs.hud_theme == "rail"
    assert daemon._pending_question is None
    assert len(agent_calls) == 1

    # 3. Negative guards: external style phrases and specific HUD edits do not accidentally flip theme.
    base = OverlayPrefs(hud_theme="orb")
    assert parse_overlay_pref_command("change the style of this heading", base) is None
    dot_res = parse_overlay_pref_command("change the HUD to a dot", base)
    assert dot_res is not None and dot_res[0].hud_form == "dot" and dot_res[0].hud_theme == "orb"
