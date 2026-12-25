"""Unit tests for F04: prevent Tier-1.5 and CommandForm browser hijacks when native apps are active."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.form_executor import try_resolve_command_form
from opendive_daemon.headless import HeadlessDaemon
from opendive_os import ActiveWindowInfo, AdapterResult
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig, SafetyConfig
from opendive_protocol.events import ExecutionTier, TriggerSource


def _make_adapter(app_name: str, title: str = "Main", url: str | None = None) -> Mock:
    adapter = Mock()
    adapter.get_active_window.return_value = ActiveWindowInfo("windows", "win32", app_name, title, url=url)
    return adapter


@pytest.mark.parametrize("native_app", ["obs64.exe", "Code", "PowerShell"])
@pytest.mark.parametrize("utterance", ["switch to the audio tab", "open the output tab", "click the settings tab"])
def test_native_app_tab_utterances_never_hijack_browser(
    native_app: str, utterance: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    focus_tab_spy = Mock(return_value=AdapterResult(ok=True, code="ok", message="focused"))
    monkeypatch.setattr("opendive_os.tab_switcher.focus_browser_tab", focus_tab_spy)
    monkeypatch.setattr("opendive_daemon.form_executor.focus_browser_tab", focus_tab_spy)

    bridge = Mock()
    bridge.is_connected = True
    bridge.call = AsyncMock(return_value={"tabs": [{"title": "Audio"}]})
    bridge.dom_snapshot = AsyncMock(return_value={"elements": []})

    seen_agent: list[str] = []

    class _FakeLoop:
        visual_redactor_ready = False
        browser_bridge = bridge

        async def run_task(self, utt: str, probe: ContextProbe, **_kw: Any) -> AgentRunResult:
            seen_agent.append(utt)
            # Also exercise try_resolve_command_form directly inside the same native context.
            form, res = await try_resolve_command_form(
                utt, probe=probe, browser_bridge=bridge, adapter=None, safety=SafetyConfig()
            )
            assert form is None and res is None
            return AgentRunResult(status="ok", message="handled on native app", tier=ExecutionTier.TIER3A)

    daemon = HeadlessDaemon(
        OpenDiveConfig(),
        adapter=_make_adapter(native_app),
        agent_loop=_FakeLoop(),  # type: ignore[arg-type]
    )
    out = daemon.on_utterance(utterance, TriggerSource.HOTKEY)
    assert out.status == "executed"
    assert seen_agent == [utterance]
    focus_tab_spy.assert_not_called()
    bridge.call.assert_not_awaited()


def test_non_browser_app_blocks_youtube_and_foreign_app_bridge_probes() -> None:
    bridge = Mock()
    bridge.is_connected = True
    bridge.call = AsyncMock(return_value={"tabs": [{"title": "YouTube"}]})
    bridge.dom_snapshot = AsyncMock(return_value={"elements": []})

    obs_probe = ContextProbe(utterance="click the YouTube stream key in OBS", active_app="obs64.exe", active_window_title="OBS Studio")
    form, res = asyncio.run(
        try_resolve_command_form(
            "click the YouTube stream key in OBS",
            probe=obs_probe,
            browser_bridge=bridge,
            adapter=None,
            safety=SafetyConfig(),
        )
    )
    assert form is None and res is None
    bridge.call.assert_not_awaited()

    # Foreign native app targeted while another native app is active -> skip immediately.
    code_probe = ContextProbe(utterance="switch to the audio tab in OBS", active_app="Code", active_window_title="main.py")
    form2, res2 = asyncio.run(
        try_resolve_command_form(
            "switch to the audio tab in OBS",
            probe=code_probe,
            browser_bridge=bridge,
            adapter=None,
            safety=SafetyConfig(),
        )
    )
    assert form2 is None and res2 is None
    bridge.call.assert_not_awaited()


def test_known_web_site_and_explicit_browser_still_focus_browser_tab(monkeypatch: pytest.MonkeyPatch) -> None:
    focused: list[str] = []
    monkeypatch.setattr(
        "opendive_os.tab_switcher.focus_browser_tab",
        lambda q: focused.append(q) or AdapterResult(ok=True, code="ok", message=f"Focused {q}"),
    )

    daemon = HeadlessDaemon(OpenDiveConfig(), adapter=_make_adapter("obs64.exe"))
    out_yt = daemon.on_utterance("switch to the youtube tab", TriggerSource.HOTKEY)
    assert out_yt.status == "executed"
    assert focused == ["youtube"]

    out_chrome = daemon.on_utterance("switch to the audio tab in chrome", TriggerSource.HOTKEY)
    assert out_chrome.status == "executed"
    assert focused == ["youtube", "audio"]

    # When a browser IS active, generic tab focus works as before.
    daemon_browser = HeadlessDaemon(OpenDiveConfig(), adapter=_make_adapter("Google Chrome", "Docs"))
    out_browser = daemon_browser.on_utterance("switch to the audio tab", TriggerSource.HOTKEY)
    assert out_browser.status == "executed"
    assert focused == ["youtube", "audio", "audio"]


def test_polite_spoken_app_launch_and_macos_cross_os_aliases_hit_tier0() -> None:
    from opendive_daemon.fastpath_guards import match_fastpath_for_probe, strip_polite_for_fastpath
    from opendive_os.base import AppEntry
    from opendive_os.macos import _derive_aliases

    assert strip_polite_for_fastpath("Can you open Notepad?") == "open Notepad"
    assert strip_polite_for_fastpath("Now please open Safari for me?") == "open Safari"
    assert strip_polite_for_fastpath("Can you explain what this error means?") == "Can you explain what this error means?"

    mac_apps = [
        AppEntry(name="TextEdit", path="/System/Applications/TextEdit.app", aliases=_derive_aliases("TextEdit", "TextEdit", None)),
        AppEntry(name="Terminal", path="/System/Applications/Utilities/Terminal.app", aliases=_derive_aliases("Terminal", "Terminal", None)),
        AppEntry(name="Screenshot", path="/System/Applications/Utilities/Screenshot.app", aliases=_derive_aliases("Screenshot", "Screenshot", None)),
        AppEntry(name="System Settings", path="/System/Applications/System Settings.app", aliases=_derive_aliases("System Settings", "System Settings", None)),
    ]
    daemon = HeadlessDaemon(OpenDiveConfig(), apps=mac_apps)
    probe = ContextProbe(utterance="", active_app="Brave Browser")
    for phrase, expected in (
        ("Can you open Notepad?", "TextEdit"),
        ("Could you open PowerShell?", "Terminal"),
        ("Can you open Snipping Tool?", "Screenshot"),
        ("Please open Control Panel?", "System Settings"),
    ):
        plan = match_fastpath_for_probe(
            daemon.action_memory, phrase, probe, macros=None, apps=mac_apps, trigger_source=TriggerSource.HOTKEY, min_score=88.0,
        )
        assert plan is not None and plan.steps and plan.steps[0].params.get("app_name") == expected, phrase
