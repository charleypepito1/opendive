"""Regression tests for v3.8 Astra audit P0-02, P0-05, P1-05, and kinetic overlay cues."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any, Literal

import pytest
import websockets.asyncio.client as ws_client
from PIL import Image
from websockets.typing import Origin

import opendive_daemon.form_executor as fe
import opendive_os as od_os
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.browser_bridge import BrowserBridgeServer
from opendive_daemon.executor import execute_plan
from opendive_daemon.keyframe_ring import KeyframeRingBuffer
from opendive_daemon.speculative_capture import SpeculativeCaptureBuffer
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe, PlannedStep
from opendive_protocol.command_form import CommandAction, CommandForm, ExecutionMethod
from opendive_protocol.config import OpenDiveConfig, SafetyConfig
from opendive_protocol.events import ExecutionTier, OverlayHighlightEvent, RiskTier, ScreenRect
from opendive_router.safety_gate import is_clipboard_paste_action, is_destructive_target


class _StubAdapter(od_os.OSAdapter):
    @property
    def os_name(self) -> Literal["darwin"]:
        return "darwin"

    def detect_session_type(self) -> str: return "aqua"
    def list_installed_apps(self) -> list[od_os.AppEntry]: return []
    def get_active_window(self) -> od_os.ActiveWindowInfo: return od_os.ActiveWindowInfo(os_name="darwin", session_type="aqua", app_name="Brave", window_title="Mail")
    def open_app(self, app_name_or_path: str) -> od_os.AdapterResult: return od_os.AdapterResult(ok=True, code="ok", message=app_name_or_path)
    def focus_app(self, app_name: str) -> od_os.AdapterResult: return od_os.AdapterResult(ok=True, code="ok", message=app_name)
    def open_url(self, url: str) -> od_os.AdapterResult: return od_os.AdapterResult(ok=True, code="ok", message=url)
    def media_control(self, command: od_os.MediaCommand) -> od_os.AdapterResult: return od_os.AdapterResult(ok=True, code="ok", message=command.value)
    def volume_control(self, command: od_os.VolumeCommand, level: int | None = None) -> od_os.AdapterResult: return od_os.AdapterResult(ok=True, code="ok", message=f"{command.value}:{level}")
    def window_manage(self, command: od_os.WindowCommand, target: str | None = None) -> od_os.AdapterResult: return od_os.AdapterResult(ok=True, code="ok", message=f"{command.value}:{target}")
    def clipboard_read(self) -> od_os.AdapterResult: return od_os.AdapterResult(ok=True, code="ok", message="")
    def clipboard_write(self, text: str) -> od_os.AdapterResult: return od_os.AdapterResult(ok=True, code="ok", message=text)
    def inject_text(self, text: str) -> od_os.AdapterResult: return od_os.AdapterResult(ok=True, code="ok", message=text)


class _RecordingBridge:
    def __init__(self, dom_elements: list[dict[str, Any]] | None = None) -> None:
        self.is_connected = True
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._dom_elements = dom_elements or []
        self.fast_goal_calls: list[str] = []

    async def call(self, method: str, params: dict[str, Any] | None = None, **_: Any) -> dict[str, Any]:
        payload = dict(params or {})
        self.calls.append((method, payload))
        if method == "list_tabs":
            return {"tabs": [{"id": 1, "active": True, "title": "Mail", "url": "https://mail.example.com"}]}
        if method == "scroll_page":
            return {"scrolled": True}
        if method == "focus_tab":
            return {"focused": True, "title": payload.get("query", "")}
        return {"ok": True, "clicked": True, "label": payload.get("query", "")}

    async def dom_snapshot(self, **_: Any) -> dict[str, Any]:
        return {"elements": list(self._dom_elements)}

    async def try_fast_browser_goal(self, goal: str, *_: Any, **__: Any) -> tuple[bool, str] | None:
        self.fast_goal_calls.append(goal)
        return (True, f"fast-clicked:{goal}")


def _captured(color: tuple[int, int, int] = (20, 40, 200)) -> CapturedWindow:
    return CapturedWindow(image=Image.new("RGB", (320, 200), color), window_bounds=ScreenRect(x=0.0, y=0.0, width=320.0, height=200.0, display_scale=1.0), backend="test")


# --- P0-02: Safety gate paste normalization, destructive target, and CommandForm RED ---


@pytest.mark.parametrize("combo", ["ctrl+v", "cmd+v", "ctrl-v", "cmd-v", "ctrl_v", "cmd_v", "ctrl v", "Control - V"])
def test_clipboard_paste_normalizes_separators(combo: str) -> None:
    assert is_clipboard_paste_action("press", combo) is True


@pytest.mark.parametrize("action,combo", [("press", "ctrl-c"), ("press", "cmd-z"), ("click", "ctrl-v"), ("press", None)])
def test_clipboard_paste_ignores_non_paste(action: str, combo: str | None) -> None:
    assert is_clipboard_paste_action(action, combo) is False


def test_is_destructive_target_checks_label_ref_and_submit() -> None:
    assert is_destructive_target("Button", "Send") is True
    assert is_destructive_target("OK", "btn-delete") is True
    assert is_destructive_target("Submit", "btn-1") is True
    assert is_destructive_target("Search", "input-search") is False
    assert is_destructive_target("Search", "input-search", action="type", submit=True) is False
    assert is_destructive_target("Reply box", "input-1", action="type", submit=False) is False
    assert is_destructive_target("Reply box", "input-1", action="type", submit=True) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance,btn_label", [("click Send", "Send"), ("click Submit", "Submit")])
async def test_command_form_blocks_red_dom_buttons_without_fallthrough(utterance: str, btn_label: str) -> None:
    probe = ContextProbe(utterance=utterance, active_app="Brave", active_url="https://mail.example.com")
    bridge = _RecordingBridge(dom_elements=[{"ref": "#1", "text": btn_label, "role": "button"}])

    form, exec_res = await fe.try_resolve_command_form(
        utterance, probe=probe, browser_bridge=bridge, adapter=_StubAdapter(), safety=SafetyConfig(),  # type: ignore[arg-type]
    )
    assert form is not None and form.risk == RiskTier.RED and exec_res is None
    assert not any(m == "click_text" for m, _ in bridge.calls)

    stage_res, _ = await fe.run_command_form_stage(
        utterance, utterance, probe=probe, browser_bridge=bridge, adapter=_StubAdapter(),  # type: ignore[arg-type]
        form_filler=None, safety=SafetyConfig(),
    )
    assert stage_res is not None and stage_res.status == "needs_confirmation"
    assert stage_res.tier == ExecutionTier.TIER1_5 and stage_res.steps_taken == 0
    assert btn_label in stage_res.message

    loop = LiveAgentLoop(OpenDiveConfig(), adapter=_StubAdapter(), browser_bridge=bridge)  # type: ignore[arg-type]
    loop_res = await loop.run_task(utterance, probe)
    assert loop_res.status == "needs_confirmation"
    assert bridge.fast_goal_calls == []
    assert not any(m == "click_text" for m, _ in bridge.calls)


# --- Kinetic Overlay Animations: CommandForm & Tier-0 executor ---


@pytest.mark.asyncio
async def test_command_form_emits_kinetic_scroll_and_focus_cues() -> None:
    events: list[Any] = []
    probe = ContextProbe(utterance="scroll down", active_app="Brave", active_url="https://example.com")
    bridge = _RecordingBridge()
    adapter = _StubAdapter()

    for direction, expected_style in (("down", "scroll_down"), ("up", "scroll_up")):
        events.clear()
        form = CommandForm(
            utterance=f"scroll {direction}", action=CommandAction.SCROLL, target=direction,
            method=ExecutionMethod.BROWSER_BRIDGE, params={"direction": direction, "amount": 400},
        )
        res = await fe.execute_command_form(
            form, adapter=adapter, browser_bridge=bridge, probe=probe, safety=SafetyConfig(), emit=events.append,  # type: ignore[arg-type]
        )
        assert res is not None and res[0] is True
        assert any(isinstance(e, OverlayHighlightEvent) and e.style == expected_style for e in events)

    events.clear()
    focus_form = CommandForm(utterance="open Notes", action=CommandAction.OPEN_APP, target="Notes", method=ExecutionMethod.OS_ADAPTER)
    res_focus = await fe.execute_command_form(focus_form, adapter=adapter, browser_bridge=None, probe=probe, safety=SafetyConfig(), emit=events.append)
    assert res_focus is not None and res_focus[0] is True
    assert any(isinstance(e, OverlayHighlightEvent) and e.style == "focus" for e in events)


def test_tier0_executor_emits_kinetic_animations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_os.native_actions.scroll_with_focus_restore", lambda d, a: od_os.AdapterResult(ok=True, code="ok", message=f"scroll:{d}:{a}"))
    monkeypatch.setattr("opendive_os.native_actions.slow_scroll", lambda d, steps=12: od_os.AdapterResult(ok=True, code="ok", message=f"slow:{d}:{steps}"))
    adapter = _StubAdapter()
    cases: list[tuple[PlannedStep, str]] = [
        (PlannedStep(step_id="s1", kind=ActionKind.WINDOW_MANAGE, target="down", params={"command": "scroll", "direction": "down"}, summary="Scroll down"), "scroll_down"),
        (PlannedStep(step_id="s2", kind=ActionKind.WINDOW_MANAGE, target="up", params={"command": "scroll", "direction": "up"}, summary="Scroll up"), "scroll_up"),
        (PlannedStep(step_id="s3", kind=ActionKind.WINDOW_MANAGE, target="down", params={"command": "slow_scroll", "direction": "down"}, summary="Slow scroll"), "slow_scroll"),
        (PlannedStep(step_id="s4", kind=ActionKind.WINDOW_MANAGE, target="tile_left", params={"command": "tile_left"}, summary="Tile left"), "window_manage"),
        (PlannedStep(step_id="s5", kind=ActionKind.OPEN_APP, target="Notes", params={"app_name": "Notes"}, summary="Open Notes"), "focus"),
        (PlannedStep(step_id="s6", kind=ActionKind.FOCUS_WINDOW, target="Mail", params={"app_name": "Mail"}, summary="Focus Mail"), "focus"),
        (PlannedStep(step_id="s7", kind=ActionKind.DICTATE_TEXT, target="hello", params={"text": "hello"}, summary="Type hello"), "type"),
    ]
    for step, expected_style in cases:
        seen: list[Any] = []
        plan = ActionPlan(action_id=f"a-{step.step_id}", utterance=step.summary, tier=ExecutionTier.TIER0, risk=RiskTier.GREEN, summary=step.summary, steps=[step])
        res = execute_plan(plan, adapter, on_event=seen.append)
        assert res.ok is True
        highlights = [e for e in seen if isinstance(e, OverlayHighlightEvent)]
        assert len(highlights) == 1 and highlights[0].style == expected_style


# --- P0-05: Speculative capture purge race, pre-push redaction, and async consume ---


def test_speculative_capture_clear_prevents_stale_worker_repopulating_ring() -> None:
    ring = KeyframeRingBuffer(capacity=4)
    buf = SpeculativeCaptureBuffer(keyframe_ring=ring)
    started, release = threading.Event(), threading.Event()

    def _paused_capture() -> CapturedWindow:
        started.set()
        release.wait(timeout=2.0)
        return _captured((250, 10, 10))

    buf.start_prefetch(_paused_capture, OpenDiveConfig(), app_name="1Password")
    assert started.wait(timeout=1.0)
    buf.clear()
    ring.purge_blindfold()
    release.set()
    time.sleep(0.15)
    assert ring.latest() is None
    assert buf.consume_fresh(wait_s=0.1) is None


def test_speculative_capture_redacts_before_pushing_to_keyframe_ring() -> None:
    class _Redactor:
        ready = True

        def redact_image(self, img: Image.Image) -> Any:
            return type("Red", (), {"applied": True, "image": Image.new("RGB", img.size, (0, 0, 0))})()

    ring = KeyframeRingBuffer(capacity=4)
    buf = SpeculativeCaptureBuffer(keyframe_ring=ring)
    buf.start_prefetch(lambda: _captured((240, 240, 240)), OpenDiveConfig(), app_name="Chrome", visual_redactor=_Redactor())
    frame = buf.consume_fresh(wait_s=2.0)
    assert frame is not None
    entry = ring.latest()
    assert entry is not None
    # Sanitized black frame pushed to ring must have near-zero grayscale mean (raw was 240).
    assert float(entry.sig_32.mean()) < 10.0


@pytest.mark.asyncio
async def test_speculative_consume_fresh_async_does_not_block_event_loop() -> None:
    buf = SpeculativeCaptureBuffer()
    release = threading.Event()

    def _slow_capture() -> CapturedWindow:
        release.wait(timeout=1.0)
        return _captured()

    buf.start_prefetch(_slow_capture, OpenDiveConfig(), app_name="Chrome")
    t0 = time.perf_counter()
    tick_ms: list[float] = []

    async def _timer() -> None:
        await asyncio.sleep(0.02)
        tick_ms.append((time.perf_counter() - t0) * 1000.0)

    timer_task = asyncio.create_task(_timer())
    res = await buf.consume_fresh_async(wait_s=0.25)
    await timer_task
    release.set()
    assert res is None
    assert tick_ms and tick_ms[0] < 120.0


# --- P1-05: BrowserBridge cross-loop marshalling, pending cleanup, and disconnect ---


@pytest.mark.asyncio
async def test_browser_bridge_cross_loop_rpc_and_disconnect(tmp_path: Path) -> None:
    server_loop = asyncio.new_event_loop()
    ready = threading.Event()
    stop_evt_holder: dict[str, asyncio.Event] = {}
    client_ws_holder: dict[str, Any] = {}
    bridge = BrowserBridgeServer(port=0, token_path=tmp_path / "tok", pairing_token="x" * 40)

    async def _run_server_and_client() -> None:
        stop_evt = asyncio.Event()
        stop_evt_holder["ev"] = stop_evt
        port = await bridge.start()
        origin = Origin(f"chrome-extension://{bridge.allowed_extension_ids[0]}")
        async with ws_client.connect(f"ws://127.0.0.1:{port}/browser", origin=origin) as ws:
            client_ws_holder["ws"] = ws
            await ws.send(json.dumps({"type": "auth_hello", "token": bridge.pairing_token}))
            _ = await ws.recv()
            ready.set()
            async for raw in ws:
                req = json.loads(raw)
                if req["method"] == "click_text":
                    await ws.send(json.dumps({"id": req["id"], "ok": True, "result": {"clicked": True, "label": "Home"}}))
                elif req["method"] == "drop_me":
                    await ws.close()
                    break
        await stop_evt.wait()
        await bridge.stop()

    thread = threading.Thread(target=lambda: server_loop.run_until_complete(_run_server_and_client()), daemon=True)
    thread.start()
    assert ready.wait(timeout=3.0)
    try:
        # Cross-loop RPC from pytest's loop -> server_loop succeeds with zero RuntimeError.
        res = await bridge.call("click_text", {"query": "Home"}, timeout_s=2.0)
        assert res["clicked"] is True and res["label"] == "Home"
        assert bridge._pending == {}

        # Disconnect mid-RPC fails pending future immediately and cleans _pending.
        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="disconnected"):
            await bridge.call("drop_me", {}, timeout_s=5.0)
        assert (time.perf_counter() - t0) < 2.0
        assert bridge._pending == {}
    finally:
        server_loop.call_soon_threadsafe(stop_evt_holder["ev"].set)
        thread.join(timeout=3.0)
        server_loop.close()


@pytest.mark.asyncio
async def test_browser_bridge_cleans_pending_on_send_error_and_timeout(tmp_path: Path) -> None:
    bridge = BrowserBridgeServer(port=0, token_path=tmp_path / "tok", pairing_token="y" * 40)

    class _BoomWs:
        async def send(self, _data: str) -> None: raise RuntimeError("send exploded")

    bridge._client = _BoomWs()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="send exploded"):
        await bridge.call("click_text", {"query": "Home"}, timeout_s=1.0)
    assert bridge._pending == {}

    class _SilentWs:
        async def send(self, _data: str) -> None: return None

    bridge._client = _SilentWs()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="timed out"):
        await bridge.call("click_text", {"query": "Home"}, timeout_s=0.05)
    assert bridge._pending == {}
