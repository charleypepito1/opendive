"""Unit tests for F03: macOS platform-aware viewport & CommandForm shortcuts."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import Mock

import pytest

from opendive_daemon.executor import execute_plan, resolve_platform_shortcut
from opendive_daemon.form_executor import execute_command_form
from opendive_os import AdapterResult
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe, PlannedStep
from opendive_protocol.command_form import CommandAction, CommandForm, ExecutionMethod
from opendive_protocol.config import SafetyConfig
from opendive_protocol.events import ExecutionTier, RiskTier

_DARWIN_EXPECTED: list[tuple[str, str]] = [
    ("new_tab", "cmd+t"),
    ("close_tab", "cmd+w"),
    ("reopen_tab", "cmd+shift+t"),
    ("browser_back", "cmd+["),
    ("browser_forward", "cmd+]"),
    ("browser_reload", "cmd+r"),
    ("browser_find", "cmd+f"),
    ("undo", "cmd+z"),
    ("copy", "cmd+c"),
    ("zoom_in", "cmd++"),
    ("zoom_out", "cmd+-"),
    ("zoom_reset", "cmd+0"),
    ("next_tab", "ctrl+tab"),
    ("prev_tab", "ctrl+shift+tab"),
    ("scroll_top", "home"),
    ("scroll_bottom", "end"),
]

_WIN_LINUX_EXPECTED: list[tuple[str, str]] = [
    ("new_tab", "ctrl+t"),
    ("close_tab", "ctrl+w"),
    ("reopen_tab", "ctrl+shift+t"),
    ("browser_back", "alt+left"),
    ("browser_forward", "alt+right"),
    ("browser_reload", "ctrl+r"),
    ("browser_find", "ctrl+f"),
    ("undo", "ctrl+z"),
    ("copy", "ctrl+c"),
    ("zoom_in", "ctrl++"),
    ("zoom_out", "ctrl+-"),
    ("zoom_reset", "ctrl+0"),
    ("next_tab", "ctrl+tab"),
    ("prev_tab", "ctrl+shift+tab"),
]


@pytest.mark.parametrize(("command", "expected"), _DARWIN_EXPECTED)
def test_executor_viewport_hotkeys_use_cmd_on_macos(
    command: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    assert resolve_platform_shortcut(command) == expected

    sent: list[str] = []
    monkeypatch.setattr(
        "opendive_os.native_actions.press_hotkey",
        lambda chord: sent.append(chord) or AdapterResult(ok=True, code="ok", message=f"Pressed {chord}"),
    )
    plan = ActionPlan(
        action_id="p-mac",
        utterance=command,
        tier=ExecutionTier.TIER1_5,
        risk=RiskTier.GREEN,
        summary=command,
        steps=[
            PlannedStep(
                step_id="s1",
                kind=ActionKind.WINDOW_MANAGE,
                target=command,
                params={"command": command},
                summary=command,
            )
        ],
    )
    res = execute_plan(plan, Mock())
    assert res.ok is True
    assert sent == [expected]


@pytest.mark.parametrize("platform_name", ["win32", "linux"])
@pytest.mark.parametrize(("command", "expected"), _WIN_LINUX_EXPECTED)
def test_executor_viewport_hotkeys_preserve_ctrl_alt_on_win_linux(
    platform_name: str, command: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", platform_name)
    assert resolve_platform_shortcut(command) == expected


@pytest.mark.parametrize(
    ("platform_name", "action", "target", "expected"),
    [
        ("darwin", CommandAction.NEW_TAB, "", "cmd+t"),
        ("darwin", CommandAction.CLOSE_TAB, "", "cmd+w"),
        ("darwin", CommandAction.FOCUS_TAB, "reopen_tab", "cmd+shift+t"),
        ("darwin", CommandAction.FOCUS_TAB, "next_tab", "ctrl+tab"),
        ("darwin", CommandAction.FOCUS_TAB, "prev_tab", "ctrl+shift+tab"),
        ("win32", CommandAction.NEW_TAB, "", "ctrl+t"),
        ("win32", CommandAction.CLOSE_TAB, "", "ctrl+w"),
        ("win32", CommandAction.FOCUS_TAB, "reopen_tab", "ctrl+shift+t"),
    ],
)
def test_command_form_tab_hotkeys_are_platform_aware(
    platform_name: str,
    action: CommandAction,
    target: str,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", platform_name)
    monkeypatch.setattr(
        "opendive_os.tab_switcher.step_browser_tab",
        lambda *_a, **_kw: AdapterResult(ok=False, code="tab_step_unavailable", message="mock"),
    )
    sent: list[str] = []
    monkeypatch.setattr(
        "opendive_daemon.form_executor.press_hotkey",
        lambda chord: sent.append(chord) or AdapterResult(ok=True, code="ok", message=f"Pressed {chord}"),
    )
    form = CommandForm(
        utterance=f"{action.value} {target}".strip(),
        window="Safari",
        action=action,
        target=target,
        method=ExecutionMethod.OS_ADAPTER,
        summary="Tab action",
    )
    probe = ContextProbe(utterance=form.utterance, active_app="Safari")
    res = asyncio.run(
        execute_command_form(
            form, adapter=Mock(), browser_bridge=None, probe=probe, safety=SafetyConfig()
        )
    )
    assert res is not None and res[0] is True
    assert sent == [expected]
