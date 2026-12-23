"""Regression tests for EXECUTING HUD click-through, stuck-type pivot, done evidence gate, and fast macOS typing."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image

from opendive_daemon import noca_controls as _nc
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os import macos as _macos_mod
from opendive_os.macos import MacOSAdapter
from opendive_os.macos_input import inject_text_macos
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


def test_stuck_type_pivots_on_third_attempt_even_when_text_varies() -> None:
    ledger = _nc.CompactStepLedger()
    s1 = VisualPlanStep(action="type", text="hello world", x=500.0, y=60.0)
    s2 = VisualPlanStep(action="type", text="hello world!", x=505.0, y=62.0)
    s3 = VisualPlanStep(action="type", text="hello again", x=498.0, y=58.0)

    sig1 = _nc.action_signature(s1, (500.0, 60.0))
    sig2 = _nc.action_signature(s2, (505.0, 62.0))
    assert sig1 == sig2

    ledger.record(step_index=1, obs_id="obs-1-g0", action="type", label="search", outcome="Typed", changed=False, sig=sig1)
    assert ledger.check_repeated_action_pivot(s2, (505.0, 62.0)) is None

    ledger.record(step_index=2, obs_id="obs-2-g0", action="type", label="search", outcome="Typed", changed=False, sig=sig2)
    pivot = ledger.check_repeated_action_pivot(s3, (498.0, 58.0))
    assert pivot is not None
    assert "STRATEGY PIVOT" in pivot
    assert "typing at this field" in pivot


def test_done_evidence_gate_vetoes_after_failed_later_mutating_step() -> None:
    ledger = _nc.CompactStepLedger()
    # Earlier steps succeeded (e.g. open_app + click).
    ledger.record(step_index=1, obs_id="obs-1-g0", action="open_app", label="Notes", outcome="Opened Notes", changed=True)
    ledger.record(step_index=2, obs_id="obs-2-g0", action="click", label="Editor", outcome="Clicked", changed=True)
    # Step 3 (type) produced NO visual change!
    ledger.record(step_index=3, obs_id="obs-3-g0", action="type", label="Games", outcome="Typed", changed=False)

    veto = ledger.check_done_evidence(step_index=3, max_steps=18)
    assert veto is not None
    assert "EVIDENCE GATE" in veto

    # Once a subsequent type DOES visibly change the screen, done is allowed.
    ledger.record(step_index=4, obs_id="obs-4-g0", action="type", label="Games", outcome="Typed", changed=True)
    assert ledger.check_done_evidence(step_index=4, max_steps=18) is None


def test_inject_text_macos_skip_ax_uses_cgevent_without_ax_ipc() -> None:
    ax = MagicMock()
    ax.is_trusted.return_value = True
    cg = MagicMock()
    cg.send_unicode_chunks.return_value = True

    res = inject_text_macos("Celeste", ax_backend=ax, cgevent_backend=cg, skip_ax=True)
    assert res.ok is True
    assert res.data.get("tier") == "3b_cgevent"
    ax.get_focused_context.assert_not_called()
    cg.send_unicode_chunks.assert_called_once()


def test_hud_pill_registers_escape_during_executing_and_pulses_clickthrough_only_on_top_clicks() -> None:
    js_path = Path(__file__).resolve().parents[2] / "apps" / "overlay-tauri" / "ui" / "js" / "hud_pill.js"
    src = js_path.read_text(encoding="utf-8")
    assert 'state === "EXECUTING" || state === "ROUTING"' in src
    assert 'pulseTopClickthrough(event)' in src
    assert 'set_hud_clickthrough", { enabled: true }' in src
    assert 'set_hud_clickthrough", { enabled: false }' in src
    rust_path = Path(__file__).resolve().parents[2] / "apps" / "overlay-tauri" / "src-tauri" / "src" / "panel_macos.rs"
    rust_src = rust_path.read_text(encoding="utf-8")
    assert "pub fn set_hud_panel_clickthrough" in rust_src
    assert "panel.set_ignores_mouse_events(enabled)" in rust_src


def test_macos_open_and_focus_app_activate_already_running_before_open_cmd(monkeypatch: pytest.MonkeyPatch) -> None:
    activated: list[tuple[str | None, bool]] = []
    monkeypatch.setattr(
        _macos_mod,
        "activate_macos_running_app",
        lambda *, bundle_id=None, app_name=None, require_visible_window=False: (
            activated.append((app_name, require_visible_window)),
            "com.example.balatro",
        )[1],
    )
    monkeypatch.setattr(_macos_mod, "list_running_macos_apps", lambda: ["Steam", "Balatro", "Notes"])
    adapter = MacOSAdapter()
    monkeypatch.setattr(adapter, "_exec", lambda *_a, **_kw: pytest.fail("Should not call open -a for visible running app"))

    assert adapter.list_open_windows() == ["Steam", "Balatro", "Notes"]
    res_open = adapter.open_app("Balatro")
    assert res_open.ok is True
    assert res_open.data.get("already_running") is True
    res_focus = adapter.focus_app("Balatro")
    assert res_focus.ok is True
    assert activated == [("Balatro", True), ("Balatro", True)]


def test_macos_open_app_reopens_closed_to_tray_discord_and_falls_back_to_discover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opendive_os.base import AdapterResult

    exec_calls: list[list[str]] = []

    def fake_activate(*, bundle_id=None, app_name=None, require_visible_window=False):
        if bundle_id == "com.hnc.Discord":
            return "com.hnc.Discord"
        # Visible window check returns None (closed to tray), non-visible check returns bundle ID!
        return None if require_visible_window else "com.hnc.Discord"

    monkeypatch.setattr(_macos_mod, "activate_macos_running_app", fake_activate)
    adapter = MacOSAdapter()
    monkeypatch.setattr(adapter, "_wait_app_visible", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        adapter,
        "_exec",
        lambda argv, **_kw: (exec_calls.append(list(argv)), AdapterResult(ok=True, message="ok"))[1],
    )

    res = adapter.open_app("Discord")
    assert res.ok is True
    assert exec_calls == [["open", "-b", "com.hnc.Discord"]]

    # Cold launch where `open -a` fails -> falls back to _discover_app_bundle() (AppIndex / mdfind).
    exec_calls.clear()
    monkeypatch.setattr(_macos_mod, "activate_macos_running_app", lambda **_kw: None)
    monkeypatch.setattr(_macos_mod, "surface_macos_app", lambda *_a: None)
    monkeypatch.setattr(adapter, "_discover_app_bundle", lambda _q: "/Applications/CustomApp.app")
    monkeypatch.setattr(
        adapter,
        "_exec",
        lambda argv, **_kw: (
            exec_calls.append(list(argv)),
            AdapterResult(ok=(argv == ["open", "/Applications/CustomApp.app"]), message="ok"),
        )[1],
    )
    res2 = adapter.open_app("CustomApp")
    assert res2.ok is True
    assert exec_calls == [["open", "-a", "CustomApp"], ["open", "/Applications/CustomApp.app"]]


def test_ledger_clears_stale_type_lockout_after_ui_transition() -> None:
    ledger = _nc.CompactStepLedger()
    t_step = VisualPlanStep(action="type", text="Balatro")
    sig = _nc.action_signature(t_step, None)
    ledger.record(step_index=1, obs_id="obs-1-g0", action="type", label="input", outcome="Typed", changed=False, sig=sig)
    ledger.record(step_index=2, obs_id="obs-2-g0", action="type", label="input", outcome="Typed", changed=False, sig=sig)
    assert ledger.check_repeated_action_pivot(t_step, None) is not None

    # Pressing a shortcut or clicking a new input with a visual change clears stale typing lockout.
    ledger.record(step_index=3, obs_id="obs-3-g0", action="press", label="cmd+l", outcome="Pressed cmd+l", changed=True, sig="press:cmd+l")
    assert ledger.check_repeated_action_pivot(t_step, None) is None


def test_consecutive_pivot_circuit_breaker_returns_ask_user_instead_of_spiraling() -> None:
    static_img = Image.new("RGB", (640, 360), color=(40, 40, 40))

    def fake_capture(_rect: ScreenRect | None) -> _vt.CapturedWindow:
        return _vt.CapturedWindow(image=static_img, window_bounds=ScreenRect(x=0, y=0, width=640, height=360), backend="stub")

    class _StubbornPlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan_visual_step(self, goal: str, **kwargs: Any) -> VisualPlanOutcome:
            _ = (goal, kwargs)
            self.calls += 1
            step = VisualPlanStep(action="type", text="Balatro")
            return VisualPlanOutcome(step=step, steps=(step,), provider="gemini", model="gemini-3-flash-preview", latency_ms=5.0)

    planner = _StubbornPlanner()
    executor = VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=fake_capture,
        action_runner=lambda *_a, **_kw: (True, "Typed"),
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    probe = ContextProbe(utterance="open balatro", active_app="Steam")
    res = asyncio.run(executor.run(probe.utterance, probe, max_steps=18))
    assert res.status == "ask_user"
    # 2 failed runs + 3 blocked pivots = 5 calls total, NOT 18+ turns!
    assert planner.calls == 5


def test_browser_ax_bypass_and_enter_refocuses_last_typed_input(monkeypatch: pytest.MonkeyPatch) -> None:
    from opendive_os.macos_input import FocusedAXContext, is_browser_process

    assert is_browser_process("Brave Browser") is True
    assert is_browser_process("Google Chrome") is True
    assert is_browser_process("Notes") is False

    # Browser search/URL inputs bypass Tier 3A AXSelectedText -> Tier 3B CGEvent so Enter works reliably.
    ax = MagicMock()
    ax.is_trusted.return_value = True
    ax.get_focused_context.return_value = FocusedAXContext(element=object(), pid=123, role="AXTextField", browser_input=True)
    cg = MagicMock()
    cg.send_unicode_chunks.return_value = True
    res = inject_text_macos("cyprien", ax_backend=ax, cgevent_backend=cg, chunk_delay_s=0.0)
    assert res.ok and res.data.get("tier") == "3b_cgevent"
    ax.set_string_attribute.assert_not_called()

    # Split Step 1 type(x, y) -> Step 2 press('enter') with no xy automatically re-clicks last_typed_xy
    # and emits an explicit search-button / re-focus hint if Enter causes no visual change.
    static_img = Image.new("RGB", (640, 360), color=(35, 35, 35))
    seen_histories: list[list[str]] = []
    seen_runs: list[tuple[str, tuple[float, float] | None]] = []

    class _SplitTypeThenEnterPlanner:
        def __init__(self) -> None:
            self.turn = 0

        async def plan_visual_step(self, _goal: str, *, history: list[str], **_kw: Any) -> VisualPlanOutcome:
            self.turn += 1
            seen_histories.append(list(history))
            if self.turn == 1:
                step = VisualPlanStep(action="type", x=500.0, y=220.0, text="cyprien", submit=False, label="YouTube Search")
            elif self.turn == 2:
                step = VisualPlanStep(action="press", text="enter", label="Submit search")
            else:
                step = VisualPlanStep(action="done", text="Clicked search button")
            return VisualPlanOutcome(step=step, steps=(step,), provider="gemini", model="gemini-helium", latency_ms=10.0)

    def _run_action(step: VisualPlanStep, *, logical_xy: tuple[float, float] | None = None, **_kw: Any) -> tuple[bool, str]:
        seen_runs.append((step.action, logical_xy))
        return (True, f"{step.action} ok")

    ex = VisualActionExecutor(
        visual_planner=_SplitTypeThenEnterPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _r: _vt.CapturedWindow(image=static_img, window_bounds=ScreenRect(x=0, y=0, width=640, height=360), backend="stub"),
        action_runner=_run_action,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    out = asyncio.run(ex.run("search cyprien on youtube", ContextProbe(utterance="search cyprien", active_app="Brave Browser"), max_steps=6))
    assert out.status == "ok"
    assert seen_runs[0][0] == "type" and seen_runs[0][1] is not None
    assert seen_runs[1] == ("press", seen_runs[0][1])
    assert any("ENTER DID NOT SUBMIT" in line for line in seen_histories[2])


