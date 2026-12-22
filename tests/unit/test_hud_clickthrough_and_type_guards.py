"""Regression tests for EXECUTING HUD click-through, stuck-type pivot, done evidence gate, and fast macOS typing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from opendive_daemon import noca_controls as _nc
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_os.macos_input import inject_text_macos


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


def test_hud_pill_toggles_clickthrough_during_executing() -> None:
    js_path = Path(__file__).resolve().parents[2] / "apps" / "overlay-tauri" / "ui" / "js" / "hud_pill.js"
    src = js_path.read_text(encoding="utf-8")
    assert 'set_hud_clickthrough' in src
    assert 'state === "EXECUTING"' in src
    assert 'set_hud_focus", { focused: false }' in src
    rust_path = Path(__file__).resolve().parents[2] / "apps" / "overlay-tauri" / "src-tauri" / "src" / "panel_macos.rs"
    rust_src = rust_path.read_text(encoding="utf-8")
    assert "pub fn set_hud_panel_clickthrough" in rust_src
    assert "panel.set_ignores_mouse_events(enabled)" in rust_src
