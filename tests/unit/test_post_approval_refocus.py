"""Unit tests for universal post-approval app refocus & input-box re-click across any app."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from opendive_daemon import red_binding as _rb
from opendive_daemon.visual_executor import (
    _record_enter_hint_and_typed_focus,
    _resolve_enter_focus_xy,
)
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_protocol.events import ScreenRect


def test_cross_step_click_preserves_input_coordinates_for_subsequent_type() -> None:
    typed_focus: list[tuple[float, float] | None] = [None]
    history: list[str] = []

    # Step 1 clicks any app's message/search box at (420, 880).
    click_step = VisualPlanStep(action="click", x=420.0, y=880.0, label="Message input")
    _record_enter_hint_and_typed_focus(click_step, (420.0, 880.0), None, typed_focus, True, history)
    assert typed_focus[0] == (420.0, 880.0)

    # Step 2 emits a RED-gated type without repeating (x, y); resolver recovers (420, 880)!
    type_step = VisualPlanStep(action="type", text="On my way!", submit=True, is_destructive_ui=True)
    assert _resolve_enter_focus_xy(type_step, None, typed_focus, 0) == (420.0, 880.0)

    # Navigating away clears stale typed_focus so we never click old coordinates on a new page.
    nav_step = VisualPlanStep(action="open_url", text="https://example.com")
    _record_enter_hint_and_typed_focus(nav_step, None, None, typed_focus, True, history)
    assert typed_focus[0] is None


def test_resolve_approved_xy_falls_back_to_target_bounds_center() -> None:
    step = VisualPlanStep(action="type", text="hello", submit=True, is_destructive_ui=True)
    act_with_xy = _rb.make_visual_pending_action(step, logical_xy=(310.0, 740.0))
    assert _rb._resolve_approved_xy(act_with_xy) == (310.0, 740.0)

    act_bounds_only = _rb.make_visual_pending_action(
        step,
        logical_xy=None,
        target_bounds=ScreenRect(x=300.0, y=720.0, width=40.0, height=20.0),
    )
    assert _rb._resolve_approved_xy(act_bounds_only) == (320.0, 730.0)


def test_restore_target_app_focus_reactivates_any_app_on_approval() -> None:
    calls: list[str] = []

    class _FakeAdapter:
        _runner = None

        def focus_app(self, app_name: str) -> Any:
            calls.append(f"focus:{app_name}")
            return type("R", (), {"ok": True})()

    with patch("opendive_daemon.red_executor.sys.platform", "darwin"), patch(
        "opendive_os.native_actions.restore_non_hud_focus",
        side_effect=lambda preferred_app=None: calls.append(f"mac_restore:{preferred_app}") or True,
    ), patch("opendive_daemon.red_executor.time.sleep"):
        _rb._restore_target_app_focus_for_red(_FakeAdapter(), "Slack")
    assert calls == ["mac_restore:Slack"]

    calls.clear()
    with patch("opendive_daemon.red_executor.sys.platform", "win32"), patch("opendive_daemon.red_executor.time.sleep"):
        _rb._restore_target_app_focus_for_red(_FakeAdapter(), "Notion")
    assert calls == ["focus:Notion"]
