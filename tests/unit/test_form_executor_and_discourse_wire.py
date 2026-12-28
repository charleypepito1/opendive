"""Integration tests for Phase B: CommandForm executor, Brave MV3 tabs RPC, and discourse wiring."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

from opendive_daemon import form_executor as fe
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.headless import HeadlessDaemon, PendingQuestion
from opendive_mcp.qa_steer import MidTaskSteerer
from opendive_os import (
    ActiveWindowInfo,
    AdapterResult,
    AppEntry,
    MediaCommand,
    OSAdapter,
    VolumeCommand,
    WindowCommand,
)
from opendive_os.browser_prefs import ResolvedBrowser
from opendive_protocol.actions import ContextProbe
from opendive_protocol.command_form import CommandAction, CommandForm, ExecutionMethod
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    ActionResultEvent,
    DaemonState,
    ExecutionTier,
    RiskTier,
    StatusUpdateEvent,
    TriggerSource,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_BG_JS = REPO_ROOT / "apps" / "browser-extension" / "background.js"


class _RecordingAdapter(OSAdapter):
    @property
    def os_name(self) -> Literal["darwin"]:
        return "darwin"

    def __init__(self, active_app: str = "Brave Browser") -> None:
        self.active_app = active_app
        self.calls: list[tuple[str, Any]] = []

    def _ok(self, name: str, arg: Any, msg: str | None = None) -> AdapterResult:
        self.calls.append((name, arg))
        return AdapterResult(ok=True, code="ok", message=msg or f"{name}:{arg}")

    def detect_session_type(self) -> str:
        return "quartz"

    def list_installed_apps(self) -> list[AppEntry]:
        return [AppEntry(name="Brave Browser", path="/Applications/Brave Browser.app", aliases=("brave",))]

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(os_name="darwin", session_type="quartz", app_name=self.active_app, window_title="Tab", url="https://www.youtube.com/watch?v=1")

    def open_app(self, app_name_or_path: str) -> AdapterResult: return self._ok("open_app", app_name_or_path, f"Opened {app_name_or_path}")
    def focus_app(self, app_name: str) -> AdapterResult: return self._ok("focus_app", app_name, f"Focused {app_name}")
    def open_url(self, url: str) -> AdapterResult: return self._ok("open_url", url, f"Opened {url}")
    def media_control(self, command: MediaCommand) -> AdapterResult: return self._ok("media_control", command)
    def volume_control(self, command: VolumeCommand, level: int | None = None) -> AdapterResult: return self._ok("volume_control", (command, level))
    def window_manage(self, command: WindowCommand, target: str | None = None) -> AdapterResult: return self._ok("window_manage", (command, target))
    def clipboard_read(self) -> AdapterResult: return AdapterResult(ok=True, code="ok", message="")
    def clipboard_write(self, text: str) -> AdapterResult: return self._ok("clipboard_write", text)
    def inject_text(self, text: str) -> AdapterResult: return self._ok("inject_text", text)


class _MockBrowserBridge:
    def __init__(
        self,
        *,
        tabs: list[dict[str, Any]] | None = None,
        dom_elements: list[dict[str, Any]] | None = None,
        close_result: dict[str, Any] | None = None,
        click_result: dict[str, Any] | None = None,
    ) -> None:
        self.is_connected = True
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._tabs = tabs or []
        self._dom_elements = dom_elements or []
        self._close_result = close_result or {"ok": True, "closed": 3, "kept": "YouTube"}
        self._click_result = click_result or {"clicked": True, "label": "Home"}

    async def call(self, method: str, params: dict[str, Any] | None = None, **_: Any) -> dict[str, Any]:
        payload = dict(params or {})
        self.calls.append((method, payload))
        if method == "list_tabs":
            return {"tabs": list(self._tabs)}
        if method == "close_other_tabs":
            return dict(self._close_result)
        if method == "click_text":
            return dict(self._click_result)
        if method == "open_url":
            return {"opened": True, "url": payload.get("url", "")}
        if method == "focus_tab":
            return {"focused": True, "title": payload.get("query", "")}
        return {"ok": True}

    async def dom_snapshot(self, **_: Any) -> dict[str, Any]:
        self.calls.append(("dom_snapshot", {}))
        return {"elements": list(self._dom_elements)}

    async def try_fast_browser_goal(self, *_: Any, **__: Any) -> tuple[bool, str] | None:
        return None


class _ForbidVisionPlanner:
    def __init__(self) -> None:
        self.calls = 0

    async def plan_step(self, *_: Any, **__: Any) -> Any:
        self.calls += 1
        raise AssertionError("Vision planner must NOT be called when CommandForm handles the task")

    async def close(self) -> None:
        pass


class _StubFormFiller:
    def __init__(self, result: CommandForm | None) -> None:
        self._result = result
        self.calls: list[str] = []

    async def fill(
        self,
        utterance: str,
        *,
        probe: ContextProbe,
        browser_bridge_connected: bool = False,
        default_browser: str = "Brave Browser",
        dom_elements: Sequence[Mapping[str, Any]] = (),
        open_tabs: Sequence[Mapping[str, Any]] = (),
        installed_apps: Sequence[str] = (),
    ) -> CommandForm | None:
        _ = (probe, browser_bridge_connected, default_browser, dom_elements, open_tabs, installed_apps)
        self.calls.append(utterance)
        return self._result


class _RecordingAgentLoop:
    def __init__(self) -> None:
        self.steerer = MidTaskSteerer()
        self.goals: list[str] = []

    async def run_task(self, utterance: str, probe: ContextProbe, **_: Any) -> AgentRunResult:
        self.goals.append(utterance)
        return AgentRunResult(status="ok", message=f"ran:{utterance}", tier=ExecutionTier.TIER2, steps_taken=1)

    async def run_qa(self, utterance: str, probe: ContextProbe, **_: Any) -> AgentRunResult:
        self.goals.append(utterance)
        return AgentRunResult(status="ok", message=f"qa:{utterance}", tier=ExecutionTier.QA, steps_taken=1)


@pytest.mark.asyncio
async def test_agent_loop_command_form_deterministic_skips_vision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fe, "surface_macos_browser", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        fe,
        "resolve_effective_browser",
        lambda *_a, **_kw: ResolvedBrowser(name="Brave Browser", bundle_id="com.brave.Browser", source="os_default"),
    )
    adapter = _RecordingAdapter()
    bridge = _MockBrowserBridge(
        tabs=[
            {"id": 1, "windowId": 1, "active": True, "title": "YouTube", "url": "https://www.youtube.com/watch?v=1"},
            {"id": 2, "windowId": 1, "active": False, "title": "News", "url": "https://news.example"},
        ],
        dom_elements=[{"ref": "#1", "text": "Home"}],
    )
    vision = _ForbidVisionPlanner()
    filler = _StubFormFiller(None)
    loop = LiveAgentLoop(
        OpenDiveConfig(),
        visual_planner=vision,  # type: ignore[arg-type]
        adapter=adapter,
        browser_bridge=bridge,  # type: ignore[arg-type]
        form_filler=filler,  # type: ignore[arg-type]
    )

    yt_probe = ContextProbe(utterance="", active_app="Brave Browser", active_url="https://www.youtube.com/watch?v=1")

    res_close = await loop.run_task("Can you close all the tabs but YouTube", yt_probe)
    assert res_close.status == "ok" and res_close.tier == ExecutionTier.TIER1_5 and res_close.steps_taken == 1
    assert "Closed 3 other tab(s), kept YouTube" in res_close.message
    assert ("close_other_tabs", {"keep_query": "YouTube"}) in bridge.calls

    res_home = await loop.run_task("Can you go back to YouTube home", yt_probe)
    assert res_home.status == "ok" and res_home.tier == ExecutionTier.TIER1_5 and res_home.steps_taken == 1
    assert "Clicked 'Home' via Turbo Browser DOM" in res_home.message
    assert ("click_text", {"query": "Home"}) in bridge.calls

    desktop_probe = ContextProbe(utterance="", active_app="Finder")
    res_brave = await loop.run_task("Can you open brave on my screen", desktop_probe)
    assert res_brave.status == "ok" and res_brave.tier == ExecutionTier.TIER1_5 and res_brave.steps_taken == 1
    assert ("open_app", "Brave Browser") in adapter.calls

    assert vision.calls == 0
    assert filler.calls == []


@pytest.mark.asyncio
async def test_agent_loop_command_form_tier1_llm_open_url_and_ask_user(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fe, "surface_macos_browser", lambda *_a, **_kw: None)
    monkeypatch.setattr("opendive_daemon.tab_actions.surface_macos_browser", lambda *_a, **_kw: None)
    adapter = _RecordingAdapter()
    bridge = _MockBrowserBridge()
    vision = _ForbidVisionPlanner()

    url_form = CommandForm(
        utterance="take me to my twitter feed",
        window="Brave Browser",
        action=CommandAction.OPEN_URL,
        target="https://x.com",
        method=ExecutionMethod.BROWSER_BRIDGE,
        filled_by="tier1_local_llm",
    )
    loop_url = LiveAgentLoop(
        OpenDiveConfig(),
        visual_planner=vision,  # type: ignore[arg-type]
        adapter=adapter,
        browser_bridge=bridge,  # type: ignore[arg-type]
        form_filler=_StubFormFiller(url_form),  # type: ignore[arg-type]
    )
    res_url = await loop_url.run_task("take me to my twitter feed", ContextProbe(utterance="", active_app="Finder"))
    assert res_url.status == "ok" and res_url.tier == ExecutionTier.TIER1_5 and res_url.steps_taken == 1
    assert ("open_url", {"url": "https://x.com"}) in bridge.calls

    ask_form = CommandForm(
        utterance="add this to my playlist",
        window="Brave Browser",
        action=CommandAction.ASK_USER,
        method=ExecutionMethod.CONTROL,
        filled_by="tier1_local_llm",
        missing_info="Which playlist?",
        question_options=["Watch Later", "Liked"],
    )
    loop_ask = LiveAgentLoop(
        OpenDiveConfig(),
        visual_planner=vision,  # type: ignore[arg-type]
        adapter=adapter,
        browser_bridge=bridge,  # type: ignore[arg-type]
        form_filler=_StubFormFiller(ask_form),  # type: ignore[arg-type]
    )
    res_ask = await loop_ask.run_task("add this to my playlist", ContextProbe(utterance="", active_app="Brave Browser"))
    assert res_ask.status == "ask_user"
    assert res_ask.message == "Which playlist?"
    assert res_ask.question_options == ("Watch Later", "Liked")
    assert vision.calls == 0


def test_headless_discourse_triggers_while_executing_and_pending_question() -> None:
    events: list[Any] = []
    adapter = _RecordingAdapter()
    agent = _RecordingAgentLoop()
    daemon = HeadlessDaemon(
        OpenDiveConfig(),
        adapter=adapter,
        agent_loop=agent,  # type: ignore[arg-type]
        on_event=events.append,
    )

    # 1. EXECUTING + "thank you" -> calm SOFT_STOP_DONE
    daemon.fsm.arm(TriggerSource.VOICE, reason="t1")
    daemon.fsm.begin_routing("t1")
    daemon.fsm.begin_executing("act-1")
    out_done = daemon.on_utterance("thank you", TriggerSource.VOICE, stt_ms=12.0)
    assert out_done.status == "executed"
    assert out_done.tier == "discourse"
    assert out_done.message == "All good - stopped"
    assert daemon.fsm.state == DaemonState.IDLE
    assert agent.steerer.cancelled_event.is_set()
    assert any(isinstance(e, ActionResultEvent) and e.status == "ok" and e.message == "All good - stopped" for e in events)

    # 2. EXECUTING + "wait" -> cancels & re-arms to ARMED
    events.clear()
    agent.steerer.cancelled_event.clear()
    daemon.fsm.arm(TriggerSource.VOICE, reason="t2")
    daemon.fsm.begin_routing("t2")
    daemon.fsm.begin_executing("act-2")
    out_wait = daemon.on_utterance("wait", TriggerSource.VOICE)
    assert out_wait.status == "aborted"
    assert out_wait.tier == "discourse"
    assert out_wait.message == "Paused - listening"
    assert daemon.fsm.state == DaemonState.ARMED
    assert any(isinstance(e, StatusUpdateEvent) and e.phase == "listening" for e in events)

    # 3. EXECUTING + "actually mute" -> cancels & immediately executes "mute"!
    daemon.on_abort("reset")
    agent.steerer.cancelled_event.clear()
    daemon.fsm.arm(TriggerSource.VOICE, reason="t3")
    daemon.fsm.begin_routing("t3")
    daemon.fsm.begin_executing("act-3")
    out_redir = daemon.on_utterance("actually mute", TriggerSource.VOICE)
    assert out_redir.status == "executed"
    assert daemon.fsm.state == DaemonState.IDLE
    assert adapter.calls[-1] == ("volume_control", (VolumeCommand.MUTE, None))

    # 4. PendingQuestion + "first one", "Yeah the first one", "Hey the first one", "le deuxième" -> resolves exact option
    for phrase, expected_option in (
        ("first one", "Pointer"),
        ("Yeah the first one", "Pointer"),
        ("Hey the first one", "Pointer"),
        ("yes the second one", "Window"),
        ("le deuxième", "Window"),
        ("oui le premier", "Pointer"),
    ):
        daemon.fsm.arm(TriggerSource.HOTKEY, reason="q_reply")
        daemon._armed_trigger = TriggerSource.HOTKEY
        daemon._pending_question = PendingQuestion(
            original_goal="move it right",
            question="Move the pointer or the window?",
            options=("Pointer", "Window"),
            asked_at=time.monotonic(),
        )
        out_pick = daemon.on_utterance(phrase, TriggerSource.VOICE)
        assert out_pick.status == "executed"
        assert daemon._pending_question is None
        assert f"User answered: {expected_option}" in agent.goals[-1]
        assert "move it right" in agent.goals[-1]

    # 5. PendingQuestion + "non" -> dismisses cleanly
    daemon._pending_question = PendingQuestion(
        original_goal="move it right",
        question="Move the pointer or the window?",
        options=("Pointer", "Window"),
        asked_at=time.monotonic(),
    )
    daemon.fsm.arm(TriggerSource.VOICE, reason="t5")
    out_no = daemon.on_utterance("non", TriggerSource.VOICE)
    assert out_no.status == "aborted" and out_no.message == "Dismissed"
    assert daemon._pending_question is None
    assert daemon.fsm.state == DaemonState.IDLE

    # 6. Spatial correction in ARMED enriches with recent_actions[-1]
    daemon.recent_actions.append("Clicked Subscribe")
    daemon.fsm.arm(TriggerSource.HOTKEY, reason="t6")
    out_sp = daemon.on_utterance("the one above", TriggerSource.HOTKEY)
    assert out_sp.status == "executed"
    assert "[Spatial correction: above; last action: Clicked Subscribe]" in agent.goals[-1]

    # 7. AWAITING_CONFIRM is never bypassed by discourse triggers
    daemon.fsm.arm(TriggerSource.VOICE, reason="t7")
    daemon.fsm.begin_routing("t7")
    daemon.fsm.request_confirmation("red-1", RiskTier.RED, reason="destructive")
    out_conf = daemon.on_utterance("wait", TriggerSource.VOICE)
    assert out_conf.status == "awaiting_confirm"
    assert daemon.fsm.state == DaemonState.AWAITING_CONFIRM


def test_extension_background_list_tabs_and_close_other_tabs_in_node() -> None:
    script = f"""
    const calls = {{ removed: [], updatedTabs: [], updatedWindows: [] }};
    let tabs = [
      {{ id: 10, windowId: 5, active: true, incognito: false, title: "Docs - OpenDive", url: "https://docs.example/guide" }},
      {{ id: 11, windowId: 5, active: false, incognito: false, title: "YouTube - Home", url: "https://www.youtube.com/" }},
      {{ id: 12, windowId: 5, active: false, incognito: false, title: "Chase Banking", url: "https://chase.com/checking" }},
      {{ id: 13, windowId: 6, active: false, incognito: true, title: "Private Page", url: "https://secret.example" }},
    ];
    globalThis.chrome = {{
      tabs: {{
        async query(filter) {{
          if (filter && filter.currentWindow) return tabs.filter((t) => t.windowId === 5);
          return [...tabs];
        }},
        async remove(ids) {{
          calls.removed.push(ids);
          const rm = new Set(ids);
          tabs = tabs.filter((t) => !rm.has(t.id));
        }},
        async update(id, props) {{ calls.updatedTabs.push([id, props]); }},
      }},
      windows: {{
        async get(id) {{ return {{ id, state: "minimized" }}; }},
        async update(id, props) {{ calls.updatedWindows.push([id, props]); }},
      }},
    }};
    const bg = require({json.dumps(str(EXT_BG_JS))});
    (async () => {{
      const listed = await bg.handleRpc("list_tabs", {{}});
      const noMatch = await bg.handleRpc("close_other_tabs", {{ keep_query: "nonexistent" }});
      const removedAfterNoMatch = calls.removed.length;
      const keepYt = await bg.handleRpc("close_other_tabs", {{ keep_query: "youtube" }});
      console.log(JSON.stringify({{ listed, noMatch, removedAfterNoMatch, keepYt, calls, remainingIds: tabs.map((t) => t.id) }}));
    }})();
    """
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    data = json.loads(res.stdout)

    listed_ids = [t["id"] for t in data["listed"]["tabs"]]
    assert listed_ids == [10, 11], f"Expected incognito + blindfolded tabs filtered out, got {data['listed']}"
    assert data["noMatch"] == {"ok": False, "closed": 0, "error": "no_matching_tab"}
    assert data["removedAfterNoMatch"] == 0
    assert data["keepYt"] == {"ok": True, "closed": 2, "kept": "YouTube - Home"}
    assert data["calls"]["removed"] == [[10, 12]]
    assert data["calls"]["updatedTabs"] == [[11, {"active": True}]]
    assert data["calls"]["updatedWindows"] == [[5, {"focused": True, "state": "normal"}]]
    assert data["remainingIds"] == [11, 13]
