"""Tests for cross-app multi-step gating, AgentWorkingMemory, dynamic VLM plans, and multi-line typing."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image

from opendive_daemon import noca_controls as _nc
from opendive_daemon import visual_actions as _va
from opendive_daemon import visual_executor as _ve
from opendive_daemon.fastpath_guards import decompose_multi_step_plan, is_multi_step_goal
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.visual_parse import parse_visual_steps_json
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os.base import ActiveWindowInfo, AdapterResult
from opendive_os.macos import _resolve_macos_app_name
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


@pytest.mark.parametrize(
    "utterance",
    [
        "can you open steam and check my games and give me a list of all of them in my notepad",
        "can you open steam and list all my games in notepad",
        "can you open steam to check my games",
        "copy all my games from steam into my notepad",
        "i want you to open chrome and export my bookmarks",
        "check my steam games and put them in notes",
    ],
)
def test_cross_app_multi_step_goals_bypass_single_step_shortcuts(utterance: str) -> None:
    clauses = decompose_multi_step_plan(utterance)
    assert len(clauses) >= 2
    assert is_multi_step_goal(utterance) is True


@pytest.mark.parametrize(
    "utterance",
    [
        "open steam",
        "click Play",
        "type hello world into the search box",
        "scroll down",
        "what is on my screen",
    ],
)
def test_atomic_single_step_goals_stay_single_step(utterance: str) -> None:
    assert is_multi_step_goal(utterance) is False


def test_working_memory_persists_across_ledger_truncation_and_deduplicates() -> None:
    mem = _nc.AgentWorkingMemory()
    assert mem.add("Hades\nCeleste", source_app="Steam") is True
    assert mem.add("Hades\nCeleste", source_app="Steam") is False
    assert mem.add("Hollow Knight", source_app="Steam") is True

    ledger = _nc.CompactStepLedger()
    for idx in range(1, 7):
        ledger.record(
            step_index=idx,
            obs_id=f"obs-{idx}-g0",
            action="scroll",
            label="down",
            outcome=f"Scrolled page {idx}",
            changed=True,
        )

    tracker = _nc.MultiStepPlanTracker(("Open Steam", "Collect games", "Open Notes", "Write list"))
    rendered = tracker.inject_into_history(ledger.render_history([]), working_memory=mem)
    assert rendered[0].startswith("[MULTI-STEP PLAN")
    assert rendered[1].startswith("[WORKING MEMORY")
    assert "Hades; Celeste" in rendered[1]
    assert "Hollow Knight" in rendered[1]
    assert "[Ledger steps 1..3]" in rendered[2]


def test_dynamic_llm_plan_adoption_and_premature_done_gate() -> None:
    tracker = _nc.MultiStepPlanTracker.from_goal("open steam and list games in notepad")
    tracker.adopt_llm_plan(
        ["Open Steam Library", "Collect game titles", "Open Notes", "Type all titles"],
        active_step=2,
    )
    assert tracker.llm_owned is True
    assert tracker.format_hud_detail(1) == "Plan 2/4 · Collect game titles"
    banner = tracker.render_plan_banner()
    assert banner is not None
    assert "1. [x] Open Steam Library" in banner
    assert "2. [>] Collect game titles" in banner
    assert "3. [ ] Open Notes" in banner

    veto = tracker.check_premature_batch_done(
        step_index=2, max_steps=18, prior_batch_actions=[], reported_plan_step=2
    )
    assert veto is not None
    assert "plan step 2/4" in veto

    assert (
        tracker.check_premature_batch_done(
            step_index=4, max_steps=18, prior_batch_actions=[], reported_plan_step=4
        )
        is None
    )


def test_visual_parse_supports_memo_plan_plan_step_and_remember() -> None:
    raw = (
        '{"action": "remember", "text": "Hades, Celeste", "memo": null, '
        '"plan": ["Open Steam", "Read games", "Write in Notes"], "plan_step": 2.0, '
        '"label": "Save games", "reasoning": "Recording visible games"}'
    )
    steps = parse_visual_steps_json(raw, step_model=VisualPlanStep)
    assert len(steps) == 1
    s = steps[0]
    assert s.action == "remember"
    assert s.text == "Hades, Celeste"
    assert s.memo == ""
    assert s.plan == ["Open Steam", "Read games", "Write in Notes"]
    assert s.plan_step == 2


def test_multiline_type_splits_lines_and_presses_enter_between_them(monkeypatch: pytest.MonkeyPatch) -> None:
    typed: list[str] = []
    pressed: list[str] = []

    adapter = MagicMock()
    adapter.inject_text.side_effect = lambda txt: (typed.append(txt), AdapterResult(ok=True, message=txt))[1]
    monkeypatch.setattr(
        _ve,
        "press_hotkey",
        lambda key: (pressed.append(key), AdapterResult(ok=True, message=key))[1],
    )

    step = VisualPlanStep(action="type", text="Hades\nCeleste\nHollow Knight", submit=False)
    ok, msg = _va.execute_visual_action(step, logical_xy=None, adapter=adapter, abort_check=None)
    assert ok is True
    assert "3 lines" in msg
    assert typed == ["Hades", "Celeste", "Hollow Knight"]
    assert pressed == ["enter", "enter"]


def test_macos_app_alias_resolution() -> None:
    assert _resolve_macos_app_name("notepad") == "Notes"
    assert _resolve_macos_app_name("Note Pad") == "Notes"
    assert _resolve_macos_app_name("apple notes") == "Notes"
    assert _resolve_macos_app_name("vscode") == "Visual Studio Code"
    assert _resolve_macos_app_name("Steam") == "Steam"
    assert _resolve_macos_app_name("/Applications/Steam.app") == "/Applications/Steam.app"


def test_visual_executor_end_to_end_cross_app_gather_and_write(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = [Image.new("RGB", (640, 360), color=(c, c, c)) for c in (20, 60, 100, 140, 180, 220, 240)]
    frame_idx = {"i": 0}
    active_app = {"name": "Brave Browser"}
    typed_lines: list[str] = []
    pressed_keys: list[str] = []
    seen_histories: list[list[str]] = []

    def fake_capture(_rect: ScreenRect | None) -> _vt.CapturedWindow:
        img = frames[min(frame_idx["i"], len(frames) - 1)]
        frame_idx["i"] += 1
        return _vt.CapturedWindow(
            image=img,
            window_bounds=ScreenRect(x=0, y=0, width=640, height=360),
            backend="stub",
        )

    adapter = MagicMock()
    adapter.get_active_window.side_effect = lambda: ActiveWindowInfo(
        os_name="darwin", session_type="aqua", app_name=active_app["name"], window_title=""
    )
    adapter.open_app.side_effect = lambda app: (
        active_app.__setitem__("name", app),
        AdapterResult(ok=True, message=f"Opened {app}"),
    )[1]
    adapter.inject_text.side_effect = lambda txt: (typed_lines.append(txt), AdapterResult(ok=True, message=txt))[1]

    monkeypatch.setattr(
        _ve,
        "press_hotkey",
        lambda key: (pressed_keys.append(key), AdapterResult(ok=True, message=key))[1],
    )
    monkeypatch.setattr(
        _ve,
        "scroll_with_focus_restore",
        lambda *_a, **_kw: AdapterResult(ok=True, message="Scrolled down"),
    )

    scripted_batches: list[tuple[VisualPlanStep, ...]] = [
        (
            VisualPlanStep(
                action="open_app",
                text="Steam",
                plan=["Open Steam", "Gather games", "Open Notes", "Type list"],
                plan_step=1,
            ),
        ),
        (
            VisualPlanStep(
                action="scroll",
                direction="down",
                amount=360,
                memo="Hades\nCeleste",
                plan_step=2,
            ),
        ),
        (
            VisualPlanStep(
                action="remember",
                text="Hollow Knight",
                plan_step=2,
            ),
        ),
        (
            VisualPlanStep(
                action="open_app",
                text="Notes",
                plan_step=3,
            ),
        ),
        (
            VisualPlanStep(
                action="type",
                text="Hades\nCeleste\nHollow Knight",
                plan_step=4,
            ),
            VisualPlanStep(
                action="done",
                text="Listed all 3 Steam games in Notes",
                plan_step=4,
            ),
        ),
    ]

    class _FakePlanner:
        def __init__(self) -> None:
            self.call_idx = 0

        async def plan_visual_step(self, goal: str, **kwargs: Any) -> VisualPlanOutcome:
            _ = goal
            seen_histories.append(list(kwargs.get("history") or []))
            batch = scripted_batches[min(self.call_idx, len(scripted_batches) - 1)]
            self.call_idx += 1
            return VisualPlanOutcome(step=batch[0], steps=batch, provider="gemini", model="gemini-3-flash-preview", latency_ms=10.0)

    executor = VisualActionExecutor(
        visual_planner=_FakePlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        adapter=adapter,
        capture_fn=fake_capture,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    probe = ContextProbe(utterance="open steam and check my games and list them in my notepad", active_app="Brave Browser")
    res = asyncio.run(executor.run(probe.utterance, probe, max_steps=18))

    assert res.status == "ok"
    assert "3 Steam games" in res.message
    assert typed_lines == ["Hades", "Celeste", "Hollow Knight"]
    assert pressed_keys == ["enter", "enter"]
    # Step 5 (index 4, after switching to Notes) must still see all gathered games in WORKING MEMORY!
    final_hist = "\n".join(seen_histories[4])
    assert "[WORKING MEMORY" in final_hist
    assert "Hades; Celeste" in final_hist
    assert "Hollow Knight" in final_hist
