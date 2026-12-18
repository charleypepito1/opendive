"""Isolated unit tests for OpenDive v3.6.1 live-boot wiring, BrowserBridge triggers, and LiveFrameGate."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
import websockets.asyncio.client as ws_client_mod
from PIL import Image, ImageDraw

from opendive_daemon.browser_bridge import DEFAULT_EXTENSION_ID, BrowserBridgeServer
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.keyframe_ring import KeyframeRingBuffer
from opendive_daemon.keyframe_watcher import KeyframeWatcher
from opendive_daemon.learning_runtime import LearningRuntime
from opendive_daemon.runner import RuntimeSettingsController
from opendive_daemon.v36_runtime_wiring import (
    V36LiveBundle,
    attach_live_frame_gate_v36,
    bootstrap_v36_live,
    make_initial_memory_status_v36,
    make_live_capture_sample_fn,
    resolve_default_skills_dir,
)
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_os.game_battery_guard import GameAndBatteryGuard, PauseVerdict
from opendive_protocol import events as ev
from opendive_protocol.config import KeyframeMemoryConfig, OpenDiveConfig


def _img(color: tuple[int, int, int], *, stripe: tuple[int, int, int] | None = None) -> Image.Image:
    im = Image.new("RGB", (320, 180), color)
    if stripe is not None:
        ImageDraw.Draw(im).rectangle((20, 20, 160, 90), fill=stripe)
    return im


async def _auth_ext_connect(bridge: BrowserBridgeServer, port: int) -> Any:
    ws = await ws_client_mod.connect(f"ws://127.0.0.1:{port}/browser", origin=f"chrome-extension://{DEFAULT_EXTENSION_ID}")  # type: ignore[arg-type]
    await ws.send(json.dumps({"type": "auth_hello", "token": bridge.pairing_token}))
    ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
    assert ack["type"] == "auth_ack" and ack["ok"] is True
    return ws


def test_resolve_default_skills_dir_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    monkeypatch.delenv("OPENDIVE_CACHE_DIR", raising=False)
    assert resolve_default_skills_dir(tmp_path / "explicit") == tmp_path / "explicit"
    assert resolve_default_skills_dir() is None

    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "cache"))
    assert resolve_default_skills_dir() == tmp_path / "cache" / "skills"

    monkeypatch.delenv("OPENDIVE_CACHE_DIR", raising=False)
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path / "fakehome"))
    assert resolve_default_skills_dir() == tmp_path / "fakehome" / ".config" / "opendive" / "skills"


def test_bootstrap_v36_live_creates_components_and_emits_ready_on_push(tmp_path: Path) -> None:
    emitted: list[Any] = []
    bundle = bootstrap_v36_live(OpenDiveConfig(), emit=emitted.append, skills_dir=tmp_path / "skills")
    try:
        assert isinstance(bundle, V36LiveBundle)
        assert isinstance(bundle.ring, KeyframeRingBuffer)
        assert isinstance(bundle.watcher, KeyframeWatcher)
        assert isinstance(bundle.learning_runtime, LearningRuntime)
        assert isinstance(bundle.battery_guard, GameAndBatteryGuard)
        assert bundle.ring.push(_img((40, 80, 120)), trigger_event="mouse_up", force=True) is not None
        mem_events = [e for e in emitted if isinstance(e, ev.VisualMemoryStatusEvent)]
        assert len(mem_events) == 1
        assert mem_events[0].status == "ready" and mem_events[0].frame_count == 1 and mem_events[0].reason == "mouse_up"
    finally:
        bundle.stop()


def test_bootstrap_v36_live_test_mode_never_touches_real_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_home = tmp_path / "untouched_home"
    fake_home.mkdir()
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    monkeypatch.delenv("OPENDIVE_CACHE_DIR", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    bundle = bootstrap_v36_live(OpenDiveConfig())
    try:
        assert bundle.learning_runtime is None and bundle.mog_grounder is None
        assert bundle.ring is not None and bundle.watcher is not None
        assert list(fake_home.iterdir()) == []
    finally:
        bundle.stop()


def test_bootstrap_v36_live_honors_opendive_cache_dir_in_test_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_home, cache_dir = tmp_path / "home", tmp_path / "cache"
    fake_home.mkdir()
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    bundle = bootstrap_v36_live(OpenDiveConfig())
    try:
        assert bundle.learning_runtime is not None
        assert bundle.learning_runtime.skills_dir == cache_dir / "skills"
        assert list(fake_home.iterdir()) == []
    finally:
        bundle.stop()


def test_bootstrap_v36_live_dry_run_skips_watcher_lr_and_mog(tmp_path: Path) -> None:
    bundle = bootstrap_v36_live(OpenDiveConfig(), skills_dir=tmp_path / "skills", dry_run=True)
    try:
        assert bundle.ring is not None and bundle.battery_guard is not None
        assert bundle.watcher is None and bundle.learning_runtime is None and bundle.mog_grounder is None
    finally:
        bundle.stop()


def test_bootstrap_v36_live_disabled_keyframe_memory_skips_ring_and_watcher(tmp_path: Path) -> None:
    cfg = OpenDiveConfig(keyframe_memory=KeyframeMemoryConfig(enabled=False))
    bundle = bootstrap_v36_live(cfg, skills_dir=tmp_path / "skills")
    try:
        assert bundle.ring is None and bundle.watcher is None and bundle.learning_runtime is not None
    finally:
        bundle.stop()


def test_make_live_capture_sample_fn_test_mode_error_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OpenDiveConfig()
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    assert make_live_capture_sample_fn(cfg)() is None

    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    monkeypatch.setattr("opendive_daemon.v36_runtime_wiring.capture_via_win_rpc", lambda _r, _c: None)
    monkeypatch.setattr("opendive_daemon.v36_runtime_wiring.capture_active_window_ram", lambda _b: (_ for _ in ()).throw(RuntimeError("no screen")))
    assert make_live_capture_sample_fn(cfg)() is None

    win_cap = CapturedWindow(image=_img((15, 25, 35)), window_bounds=ev.ScreenRect(x=10.0, y=20.0, width=320.0, height=180.0, display_scale=2.0), backend="stub")
    class _StubAdapter:
        def get_active_window(self) -> Any:
            return type("W", (), {"app_name": "Chrome", "window_title": "Docs", "url": "https://docs.python.org/3/"})()

    monkeypatch.setattr("opendive_daemon.v36_runtime_wiring.capture_via_win_rpc", lambda _r, _c: win_cap)
    sample = make_live_capture_sample_fn(cfg, adapter=_StubAdapter())()
    assert sample is not None and sample.app_id == "Chrome" and sample.window_title == "Docs"
    assert sample.etld_plus_1 == "docs.python.org" and sample.logical_bounds == (10.0, 20.0, 320.0, 180.0)


def test_make_initial_memory_status_v36_ready_and_disabled() -> None:
    dis_none = make_initial_memory_status_v36(None, enabled=True)
    assert dis_none.status == "disabled" and dis_none.reason == "startup" and dis_none.frame_count == 0
    ring = KeyframeRingBuffer(capacity=4)
    ring.push(_img((20, 40, 60)), trigger_event="mouse_up", force=True)
    ready = make_initial_memory_status_v36(ring, enabled=True)
    assert ready.status == "ready" and ready.reason == "startup" and ready.frame_count == 1 and ready.ram_bytes > 0
    dis_off = make_initial_memory_status_v36(ring, enabled=False)
    assert dis_off.status == "disabled" and dis_off.reason == "startup"


def test_bundle_stop_cancels_watcher_timers_and_closes_experience_store(tmp_path: Path) -> None:
    bundle = bootstrap_v36_live(OpenDiveConfig(), skills_dir=tmp_path / "skills")
    assert bundle.watcher is not None and bundle.learning_runtime is not None
    bundle.watcher.settle_ms = 5000
    assert bundle.watcher.on_mouse_up() is True
    assert bundle.watcher.has_pending_debounce is True
    bundle.stop()
    assert bundle.watcher.has_pending_debounce is False
    with pytest.raises(sqlite3.ProgrammingError):
        bundle.learning_runtime.store._conn.execute("SELECT 1")
    bundle.stop()  # idempotent


@pytest.mark.asyncio
async def test_browser_bridge_forwards_normal_nav_trigger_to_watcher(tmp_path: Path) -> None:
    ring = KeyframeRingBuffer(capacity=4)
    watcher = KeyframeWatcher(ring, lambda: None, settle_ms=5000)
    bridge = BrowserBridgeServer(port=0, token_path=tmp_path / "tok")
    bridge.set_state_trigger_handler(watcher.on_browser_state_trigger)
    port = await bridge.start()
    try:
        ws = await _auth_ext_connect(bridge, port)
        try:
            await ws.send(json.dumps({"type": "browser_state_trigger", "reason": "nav_completed", "url": "https://github.com/opendive", "etld_plus_1": "github.com", "is_incognito": False}))
            await asyncio.sleep(0.05)
            assert watcher.has_pending_debounce is True and watcher.focus_tracker.active_etld == "github.com"
        finally:
            await ws.close()
    finally:
        watcher.stop()
        await bridge.stop()


@pytest.mark.asyncio
async def test_browser_bridge_incognito_trigger_purges_ring_and_emits_status(tmp_path: Path) -> None:
    emitted: list[Any] = []
    bundle = bootstrap_v36_live(OpenDiveConfig(), emit=emitted.append, skills_dir=tmp_path / "skills")
    assert bundle.ring is not None and bundle.watcher is not None
    entry = bundle.ring.push(_img((90, 45, 20), stripe=(240, 240, 240)), trigger_event="browser_nav", force=True)
    assert entry is not None and any(b != 0 for b in entry.jpeg_buf)
    emitted.clear()

    bridge = BrowserBridgeServer(port=0, token_path=tmp_path / "tok")
    bridge.set_state_trigger_handler(bundle.watcher.on_browser_state_trigger)
    port = await bridge.start()
    try:
        ws = await _auth_ext_connect(bridge, port)
        try:
            await ws.send(json.dumps({"type": "browser_state_trigger", "reason": "tab_activated", "url": "https://private.example", "is_incognito": True}))
            await asyncio.sleep(0.05)
            assert len(bundle.ring) == 0 and bundle.ring.ram_bytes() == 0 and all(b == 0 for b in entry.jpeg_buf)
            assert any(isinstance(e, ev.VisualMemoryStatusEvent) and e.status == "blindfold_purged" for e in emitted)
        finally:
            await ws.close()
    finally:
        bundle.stop()
        await bridge.stop()


@pytest.mark.asyncio
async def test_browser_bridge_init_state_trigger_suppresses_handler_errors(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    def _bad_handler(msg: dict[str, Any]) -> None:
        seen.append(msg)
        raise RuntimeError("boom")

    bridge = BrowserBridgeServer(port=0, token_path=tmp_path / "tok", on_state_trigger=_bad_handler)
    port = await bridge.start()
    try:
        ws = await _auth_ext_connect(bridge, port)
        try:
            await ws.send(json.dumps({"type": "browser_state_trigger", "reason": "focus_change"}))
            await ws.send(json.dumps({"type": "ping", "ts": 123}))
            pong = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
            assert pong == {"type": "pong", "ts": 123}
            assert len(seen) == 1 and seen[0]["reason"] == "focus_change"
        finally:
            await ws.close()
    finally:
        await bridge.stop()


@pytest.mark.asyncio
async def test_attach_live_frame_gate_v36_guards_and_detach() -> None:
    ring = KeyframeRingBuffer(capacity=4)
    assert attach_live_frame_gate_v36(None, object()) is None
    assert attach_live_frame_gate_v36(ring, None) is None

    sent: list[bytes] = []
    class _Client:
        async def send_video_jpeg(self, data: bytes) -> bool:
            sent.append(data)
            return True

    attached = attach_live_frame_gate_v36(ring, _Client(), loop=asyncio.get_running_loop())
    assert attached is not None
    gate, detach = attached
    ring.push(_img((10, 100, 200)), trigger_event="mouse_up", force=True)
    await asyncio.sleep(0.05)
    assert len(sent) == 1 and sent[0].startswith(b"\xff\xd8")
    detach()
    assert gate.enabled is False
    ring.push(_img((220, 40, 10)), trigger_event="mouse_up", force=True)
    await asyncio.sleep(0.05)
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_runtime_settings_controller_attaches_and_detaches_live_frame_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[bytes] = []
    async def _spy_send(_self: Any, jpeg_bytes: bytes, *, force: bool = False) -> bool:
        _ = force
        sent.append(jpeg_bytes)
        return True

    monkeypatch.setattr("opendive_daemon.runner.GeminiLiveClient.send_video_jpeg", _spy_send)
    ring = KeyframeRingBuffer(capacity=4)
    daemon = HeadlessDaemon(OpenDiveConfig(), dry_run=True, keyframe_ring=ring)
    ctrl = RuntimeSettingsController(daemon, keyframe_ring=ring, loop=asyncio.get_running_loop(), environ={"GEMINI_API_KEY": "test-paid-key"})

    snap_on = ctrl.apply_update(ev.UpdateRuntimeSettingsEvent(live_mode_enabled=True))
    assert snap_on.live_mode_enabled is True
    assert ctrl.live_client is not None and ctrl.live_frame_gate is not None

    ring.push(_img((30, 150, 90)), trigger_event="mouse_up", force=True)
    await asyncio.sleep(0.05)
    assert len(sent) == 1 and sent[0].startswith(b"\xff\xd8")

    snap_off = ctrl.apply_update(ev.UpdateRuntimeSettingsEvent(live_mode_enabled=False))
    assert snap_off.live_mode_enabled is False and ctrl.live_frame_gate is None
    ring.push(_img((240, 20, 20), stripe=(10, 10, 10)), trigger_event="mouse_up", force=True)
    await asyncio.sleep(0.05)
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_runtime_settings_controller_cancel_live_detaches_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[bytes] = []
    async def _spy(_self: Any, b: bytes, *, force: bool = False) -> bool:
        _ = force
        sent.append(b)
        return True

    monkeypatch.setattr("opendive_daemon.runner.GeminiLiveClient.send_video_jpeg", _spy)
    ring = KeyframeRingBuffer(capacity=4)
    daemon = HeadlessDaemon(OpenDiveConfig(), dry_run=True, keyframe_ring=ring)
    ctrl = RuntimeSettingsController(daemon, keyframe_ring=ring, loop=asyncio.get_running_loop(), environ={"GEMINI_API_KEY": "test-key"})
    ctrl.apply_update(ev.UpdateRuntimeSettingsEvent(live_mode_enabled=True))
    assert ctrl.live_frame_gate is not None
    ctrl.cancel_live("mouse_override")
    assert ctrl.live_frame_gate is None
    ring.push(_img((75, 75, 75)), trigger_event="mouse_up", force=True)
    await asyncio.sleep(0.05)
    assert sent == []


def test_watcher_status_cb_emits_paused_game_event(tmp_path: Path) -> None:
    class _GameGuard:
        def should_pause(self) -> PauseVerdict:
            return PauseVerdict(True, "paused_game", "cyberpunk.exe:d3d_fullscreen")

    emitted: list[Any] = []
    bundle = bootstrap_v36_live(OpenDiveConfig(), emit=emitted.append, battery_guard=_GameGuard(), skills_dir=tmp_path / "skills")
    try:
        assert bundle.watcher is not None and bundle.watcher._execute_capture("mouse_up") is False
        assert any(isinstance(e, ev.VisualMemoryStatusEvent) and e.status == "paused_game" and e.reason == "cyberpunk.exe:d3d_fullscreen" for e in emitted)
    finally:
        bundle.stop()
