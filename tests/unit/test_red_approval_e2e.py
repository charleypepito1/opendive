"""End-to-end unit tests for F01: RED confirmation approval binding, revision, hold-resume, and direct execution."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image

from opendive_daemon import visual_executor as ve
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.desktop_gbuffer import DesktopGBuffer
from opendive_daemon.direct_hit_resolver import DirectHitResolver
from opendive_daemon.form_executor import run_command_form_stage
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.v37_runtime_wiring import try_direct_hit_stage, try_system1_grounded_stage
from opendive_mcp.system1_grounded_planner import GroundedDecision, System1GroundedPlanner
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisionEndpoint, VisualPlannerClient
from opendive_os import ActiveWindowInfo, AdapterResult
from opendive_protocol.actions import ContextProbe
from opendive_protocol.command_form import CommandAction, CommandForm, ExecutionMethod
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    DaemonState,
    ExecutionTier,
    PlanCardEvent,
    RiskTier,
    ScreenRect,
    TriggerSource,
)


class _MutableAdapter:
    def __init__(self, app_name: str = "Mail", title: str = "Draft", url: str | None = None) -> None:
        self.app_name = app_name
        self.title = title
        self.url = url

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(
            os_name="darwin",
            session_type="aqua",
            app_name=self.app_name,
            window_title=self.title,
            url=self.url,
        )


def test_vision_red_step_approves_executes_once_and_rejects_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"vlm": 0}
    clicked: list[tuple[float, float]] = []

    def _handler(_req: httpx.Request) -> httpx.Response:
        calls["vlm"] += 1
        step = {
            "action": "click",
            "x": 500,
            "y": 500,
            "label": "Send",
            "reasoning": "Click Send button",
            "is_destructive_ui": True,
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(step)}}]})

    ep = VisionEndpoint("openai", "gpt-4o-mini", "https://api.openai.com/v1/chat/completions", "sk-test-12345678", "openai")
    vclient = VisualPlannerClient(ep, transport=httpx.MockTransport(_handler))
    fake_img = Image.new("RGB", (800, 600), (30, 30, 30))
    monkeypatch.setattr(
        ve,
        "capture_active_window_ram",
        lambda _b: CapturedWindow(image=fake_img, window_bounds=ScreenRect(x=0, y=0, width=800, height=600), backend="test"),
    )
    monkeypatch.setattr(
        ve,
        "click_point",
        lambda x, y, **_kw: clicked.append((x, y)) or AdapterResult(ok=True, code="ok", message="clicked Send"),
    )

    adapter = _MutableAdapter("Mail", "Draft")
    loop = LiveAgentLoop(OpenDiveConfig(), visual_planner=vclient, adapter=adapter)  # type: ignore[arg-type]
    orig_run_task = loop.run_task
    run_task_spy = AsyncMock(side_effect=orig_run_task)
    monkeypatch.setattr(loop, "run_task", run_task_spy)

    daemon = HeadlessDaemon(OpenDiveConfig(), adapter=adapter, agent_loop=loop)  # type: ignore[arg-type]
    paused = daemon.on_utterance("click the button now", TriggerSource.HOTKEY)
    assert paused.status == "awaiting_confirm"
    assert paused.action_id is not None
    assert daemon._pending_direct_action is not None
    assert daemon._pending_direct_action.kind == "visual_step"
    assert clicked == []
    assert run_task_spy.await_count == 1

    approved = daemon.confirm_red(paused.action_id, approved=True)
    assert approved.status == "executed"
    assert daemon.fsm.state == DaemonState.IDLE
    assert len(clicked) == 1
    assert run_task_spy.await_count == 1
    assert calls["vlm"] == 1

    replay = daemon.confirm_red(paused.action_id, approved=True)
    assert replay.status == "rejected"
    assert replay.message == "approval_already_redeemed"
    assert len(clicked) == 1


def test_direct_hit_and_system1_and_command_form_red_approvals_e2e(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OpenDiveConfig()
    adapter = _MutableAdapter("Mail", "Draft")
    probe = ContextProbe(utterance="click Delete", active_app="Mail", active_window_title="Draft")

    # 1. Direct-Hit RED step binds PendingDirectAction and executes directly on confirm_red.
    gbuffer = DesktopGBuffer()
    gbuffer.update_from_sources(
        app_id="Mail",
        window_title="Draft",
        uia_nodes=(
            type("_N", (), {
                "id": "n1", "name": "Delete", "automation_id": "btn-del",
                "control_type": 50000, "bounds": (100.0, 200.0, 80.0, 30.0),
                "is_enabled": True, "is_password": False, "supports_invoke": False,
            })(),
        ),
        now=time.monotonic(),
    )
    dh_res, _ = asyncio.run(
        try_direct_hit_stage(
            "click Delete", probe, gbuffer=gbuffer, resolver=DirectHitResolver(),
            config=cfg, adapter=adapter,  # type: ignore[arg-type]
        )
    )
    assert dh_res is not None and dh_res.status == "needs_confirmation"
    assert dh_res.pending_action is not None and dh_res.pending_action.kind == "direct_click"

    direct_clicks: list[tuple[float, float]] = []
    monkeypatch.setattr(
        "opendive_daemon.v37_runtime_wiring.click_point",
        lambda x, y, **_kw: direct_clicks.append((x, y)) or AdapterResult(ok=True, code="ok", message="clicked"),
    )
    loop_dh = Mock()
    loop_dh.desktop_gbuffer = gbuffer
    loop_dh.keyframe_ring = None
    loop_dh.visual_redactor = None
    loop_dh.win_native_rpc = None
    loop_dh.visual_redactor_ready = False
    loop_dh.run_task = AsyncMock(return_value=dh_res)
    daemon_dh = HeadlessDaemon(cfg, adapter=adapter, agent_loop=loop_dh)  # type: ignore[arg-type]
    p_dh = daemon_dh.on_utterance("press the item", TriggerSource.HOTKEY)
    assert p_dh.status == "awaiting_confirm" and p_dh.action_id is not None
    ok_dh = daemon_dh.confirm_red(p_dh.action_id, approved=True)
    assert ok_dh.status == "executed"
    assert len(direct_clicks) == 1
    assert loop_dh.run_task.await_count == 1

    # 2. System-1 RED step binds PendingDirectAction (press clipboard paste) and executes directly.
    pressed: list[str] = []
    monkeypatch.setattr(
        "opendive_daemon.red_executor.press_hotkey",
        lambda chord: pressed.append(chord) or AdapterResult(ok=True, code="ok", message=f"Pressed {chord}"),
    )

    class _FakeSys1(System1GroundedPlanner):
        def __init__(self) -> None:
            pass

        async def plan(self, *_a: Any, **_kw: Any) -> GroundedDecision:
            return GroundedDecision(decision="press", action_arg="ctrl+v", label="Paste", is_destructive_ui=False)

    gbuffer.update_from_sources(
        app_id="Mail",
        window_title="Draft",
        uia_nodes=(
            type("_N", (), {
                "id": "n2", "name": "Body", "automation_id": "txt-body",
                "control_type": 50004, "bounds": (10.0, 10.0, 400.0, 200.0),
                "is_enabled": True, "is_password": False, "supports_invoke": False,
            })(),
        ),
        now=time.monotonic(),
    )
    s1_res, _ = asyncio.run(
        try_system1_grounded_stage(
            "paste now", probe, gbuffer=gbuffer, snap=gbuffer.snapshot(),
            config=cfg, adapter=adapter, system1_planner=_FakeSys1(),  # type: ignore[arg-type]
        )
    )
    assert s1_res is not None and s1_res.status == "needs_confirmation"
    assert s1_res.pending_action is not None and s1_res.pending_action.kind == "system1_action"
    loop_s1 = Mock()
    loop_s1.desktop_gbuffer = gbuffer
    loop_s1.keyframe_ring = None
    loop_s1.visual_redactor = None
    loop_s1.win_native_rpc = None
    loop_s1.visual_redactor_ready = False
    loop_s1.run_task = AsyncMock(return_value=s1_res)
    daemon_s1 = HeadlessDaemon(cfg, adapter=adapter, agent_loop=loop_s1)  # type: ignore[arg-type]
    p_s1 = daemon_s1.on_utterance("paste it here", TriggerSource.HOTKEY)
    assert p_s1.status == "awaiting_confirm" and p_s1.action_id is not None
    assert daemon_s1.confirm_red(p_s1.action_id, approved=True).status == "executed"
    assert pressed == ["ctrl+v"]
    assert loop_s1.run_task.await_count == 1

    # 3. CommandForm RED step binds PendingDirectAction and executes via browser bridge on approval.
    bridge = Mock()
    bridge.is_connected = True
    bridge.call = AsyncMock(return_value={"clicked": True, "label": "Send"})
    bridge.dom_snapshot = AsyncMock(return_value={"elements": [{"ref": 1, "label": "Send"}]})
    red_form = CommandForm(
        utterance="click Send",
        window="Google Chrome",
        action=CommandAction.CLICK_DOM,
        target="Send",
        method=ExecutionMethod.BROWSER_BRIDGE,
        params={"query": "Send"},
        risk=RiskTier.RED,
        summary="Click Send",
    )
    filler = Mock()
    filler.fill = AsyncMock(return_value=red_form)
    chrome_adapter = _MutableAdapter("Google Chrome", "Gmail", "https://mail.google.com")
    chrome_probe = ContextProbe(utterance="click Send", active_app="Google Chrome", active_window_title="Gmail", active_url="https://mail.google.com")
    cf_res, _ = asyncio.run(
        run_command_form_stage(
            "click Send", "click Send", probe=chrome_probe, browser_bridge=bridge,
            adapter=chrome_adapter, form_filler=filler, safety=cfg.safety,  # type: ignore[arg-type]
        )
    )
    assert cf_res is not None and cf_res.status == "needs_confirmation"
    assert cf_res.pending_action is not None and cf_res.pending_action.kind == "command_form"

    loop_cf = Mock()
    loop_cf.browser_bridge = bridge
    loop_cf.desktop_gbuffer = None
    loop_cf.keyframe_ring = None
    loop_cf.visual_redactor = None
    loop_cf.visual_redactor_ready = False
    loop_cf.run_task = AsyncMock(return_value=cf_res)
    daemon_cf = HeadlessDaemon(cfg, adapter=chrome_adapter, agent_loop=loop_cf)  # type: ignore[arg-type]
    p_cf = daemon_cf.on_utterance("hit the blue button", TriggerSource.HOTKEY)
    assert p_cf.status == "awaiting_confirm" and p_cf.action_id is not None
    assert daemon_cf.confirm_red(p_cf.action_id, approved=True).status == "executed"
    assert any(c.args[0] == "click_text" for c in bridge.call.await_args_list)
    assert loop_cf.run_task.await_count == 1


def test_revise_pending_plan_and_resume_from_hold_approve_and_forward_human_approved() -> None:
    events: list[Any] = []
    seen_approved: list[bool] = []

    class _RecordingLoop:
        visual_redactor_ready = False
        steerer = Mock(cancelled_event=Mock(set=Mock()))

        async def run_task(self, utterance: str, probe: ContextProbe, **kwargs: Any) -> AgentRunResult:
            seen_approved.append(bool(kwargs.get("human_approved", False)))
            return AgentRunResult(status="ok", message=f"Ran {utterance}", tier=ExecutionTier.TIER2)

    # 1. Revise pending plan -> old id stale -> revised id approves & forwards human_approved=True!
    adapter = _MutableAdapter("Finder", "Downloads")
    daemon = HeadlessDaemon(OpenDiveConfig(), adapter=adapter, agent_loop=_RecordingLoop(), on_event=events.append)  # type: ignore[arg-type]
    paused = daemon.on_utterance("delete my files", TriggerSource.HOTKEY)
    assert paused.status == "awaiting_confirm" and paused.action_id is not None
    cards = [e for e in events if isinstance(e, PlanCardEvent)]
    assert cards

    rev = daemon.revise_pending_plan(cards[-1].task_id, cards[-1].epoch, "pending_change", "Delete temp.txt only")
    assert daemon.confirm_red(paused.action_id, approved=True).message == "epoch_stale"
    assert daemon.confirm_red(rev.approval.approval_id, approved=True, epoch=cards[-1].epoch).status == "rejected"

    # Fresh pause + revise + approve succeeds cleanly!
    paused2 = daemon.on_utterance("delete my files", TriggerSource.HOTKEY)
    assert paused2.status == "awaiting_confirm"
    cards2 = [e for e in events if isinstance(e, PlanCardEvent)]
    rev2 = daemon.revise_pending_plan(cards2[-1].task_id, cards2[-1].epoch, "pending_change", "Delete temp.txt only")
    res_rev = daemon.confirm_red(rev2.approval.approval_id, approved=True)
    assert res_rev.status == "executed"
    assert seen_approved[-1] is True

    # 2. Mouse takeover + resume_from_hold -> approve succeeds & forwards human_approved=True!
    paused3 = daemon.on_utterance("delete my files", TriggerSource.HOTKEY)
    assert paused3.status == "awaiting_confirm"
    hold_evt = daemon.handle_mouse_takeover("mouse_override")
    assert hold_evt is not None and daemon.fsm.state == DaemonState.HELD
    resumed = daemon.resume_from_hold(hold_evt.task_id, hold_evt.epoch, action="resume")
    assert resumed.status == "awaiting_confirm" and resumed.action_id is not None
    res_hold = daemon.confirm_red(resumed.action_id, approved=True)
    assert res_hold.status == "executed"
    assert seen_approved[-1] is True

    # 3. Tampered foreground window after resume_from_hold rejects with approval_target_changed!
    paused4 = daemon.on_utterance("delete my files", TriggerSource.HOTKEY)
    assert paused4.status == "awaiting_confirm"
    hold4 = daemon.handle_mouse_takeover("mouse_override")
    assert hold4 is not None
    resumed4 = daemon.resume_from_hold(hold4.task_id, hold4.epoch, action="resume")
    assert resumed4.action_id is not None
    adapter.app_name = "Terminal"
    tampered = daemon.confirm_red(resumed4.action_id, approved=True)
    assert tampered.status == "rejected"
    assert tampered.message == "approval_target_changed"


def test_approve_mouse_grace_prevents_self_cancel_and_keeps_double_esc() -> None:
    import time

    from opendive_mcp.mouse_guard import KeyEventSample, MouseEventSample, PhysicalOverrideGuard
    from opendive_router.safety_gate import is_destructive_utterance

    aborts: list[str] = []
    guard = PhysicalOverrideGuard(on_abort=aborts.append, mouse_override_px=40.0)
    guard.activate(grace_ms=250.0)

    # Moving the mouse right after clicking Approve must NOT trigger mouse_override during grace.
    assert guard.handle_mouse_event(MouseEventSample(x=100.0, y=100.0, timestamp_ms=10.0)) is False
    assert guard.handle_mouse_event(MouseEventSample(x=240.0, y=240.0, timestamp_ms=30.0)) is False
    assert aborts == []

    # Emergency 2xEsc STILL works immediately even during the mouse grace window.
    assert guard.handle_key_event(KeyEventSample(keycode=53, timestamp_ms=40.0)) is False
    assert guard.handle_key_event(KeyEventSample(keycode=53, timestamp_ms=90.0)) is True
    assert aborts == ["double_esc"]

    # After grace expires, physical mouse override resumes normally.
    guard.activate(grace_ms=20.0)
    time.sleep(0.03)
    assert guard.handle_mouse_event(MouseEventSample(x=100.0, y=100.0, timestamp_ms=200.0)) is False
    assert guard.handle_mouse_event(MouseEventSample(x=200.0, y=100.0, timestamp_ms=220.0)) is True
    assert aborts == ["double_esc", "mouse_override"]

    # Harmless navigation to a post must not trigger destructive RED; publishing still must.
    assert is_destructive_utterance("open the post on Reddit")[0] is False
    assert is_destructive_utterance("click that post about macOS")[0] is False
    assert is_destructive_utterance("post this update to Twitter")[0] is True
    assert is_destructive_utterance("can you post a comment")[0] is True
