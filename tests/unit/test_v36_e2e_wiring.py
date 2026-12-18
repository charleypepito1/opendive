"""End-to-end Sprint 3 integration tests for OpenDive v3.6 runtime wiring."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest
import websockets.asyncio.client as ws_client_mod
from PIL import Image, ImageDraw

from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.keyframe_ring import KeyframeRingBuffer
from opendive_daemon.keyframe_watcher import CaptureSample, KeyframeWatcher
from opendive_daemon.learning_runtime import LearningRuntime, TurnOutcome
from opendive_daemon.mog_grounder import MogBox
from opendive_daemon.runner import run_idle_housekeeping
from opendive_daemon.speculative_capture import SpeculativeCaptureBuffer
from opendive_daemon.v36_runtime_wiring import (
    handle_client_v36_event,
    handle_override_v36,
    make_memory_status_event,
    record_turn_outcome_v36,
    run_idle_housekeeping_v36,
    select_temporal_frames_v36,
)
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_daemon.ws_server import CLIENT_EVENT_TYPES, LoopbackWsServer
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os import game_battery_guard as _gbg
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_router.skill_schema import SkillTier


def _img(color: tuple[int, int, int], *, stripe: tuple[int, int, int] | None = None, size: tuple[int, int] = (640, 360)) -> Image.Image:
    im = Image.new("RGB", size, color)
    if stripe is not None:
        ImageDraw.Draw(im).rectangle((40, 40, 260, 140), fill=stripe)
    return im


def _cap(color: tuple[int, int, int] = (24, 48, 72), size: tuple[int, int] = (640, 360)) -> CapturedWindow:
    return CapturedWindow(image=_img(color, size=size), window_bounds=ev.ScreenRect(x=0.0, y=0.0, width=float(size[0]), height=float(size[1]), display_scale=1.0), backend="test")


class _ManualScheduler:
    def __init__(self) -> None:
        self.jobs: list[tuple[float, dict[str, Any]]] = []

    def schedule(self, delay_s: float, fn: Any) -> dict[str, Any]:
        job = {"delay_s": delay_s, "fn": fn, "cancelled": False}
        self.jobs.append((delay_s, job))
        return job

    def cancel(self, handle: Any) -> None:
        if isinstance(handle, dict):
            handle["cancelled"] = True

    def fire_all(self) -> int:
        fired = 0
        while self.jobs:
            _, job = self.jobs.pop(0)
            if not job["cancelled"]:
                job["fn"]()
                fired += 1
        return fired


class _StubMog:
    def __init__(self) -> None:
        self.ready, self.calls = True, 0
        self._marks = (MogBox(1, 100.0, 80.0, 180.0, 130.0, "icon_onnx", "fullscreen", 0.92),)

    def ground(self, _im: Image.Image) -> tuple[MogBox, ...]:
        self.calls += 1
        return self._marks


class _TemporalPlanner:
    def __init__(self, steps: list[VisualPlanStep]) -> None:
        self._steps, self.calls = list(steps), []

    async def plan_visual_step(self, goal: str, *, screenshot_png: bytes, ax_text: str = "", history: Any = (), active_app: str = "", image_mime: str = "image/jpeg", temporal_frames: Any = None) -> VisualPlanOutcome:
        self.calls.append({"goal": goal, "bytes": screenshot_png, "history": list(history), "temporal_frames": temporal_frames})
        step = self._steps.pop(0) if self._steps else VisualPlanStep(action="done", text="Done")
        return VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="stub-vlm", latency_ms=1.0)


class _LegacyPlanner:
    def __init__(self, steps: list[VisualPlanStep]) -> None:
        self._steps, self.histories = list(steps), []

    async def plan_visual_step(self, goal: str, *, screenshot_png: bytes, ax_text: str = "", history: Any = (), active_app: str = "", image_mime: str = "image/jpeg") -> VisualPlanOutcome:
        _ = (goal, screenshot_png, ax_text, active_app, image_mime)
        self.histories.append(list(history))
        step = self._steps.pop(0) if self._steps else VisualPlanStep(action="done", text="Done")
        return VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="stub-vlm", latency_ms=1.0)


def test_passive_youtube_watching_zero_captures_zero_ring_entries() -> None:
    ring, sched, caps = KeyframeRingBuffer(capacity=6), _ManualScheduler(), [0]
    def _cap_sample() -> CaptureSample:
        caps[0] += 1
        return CaptureSample(image=_img((10, 20, 30)), app_id="chrome.exe")
    watcher = KeyframeWatcher(ring, _cap_sample, schedule_fn=sched.schedule, cancel_fn=sched.cancel, clock_fn=lambda: 100.0)
    assert watcher.on_key_event("f", injected=True) is False
    assert watcher.on_mouse_up(injected=True) is False
    assert sched.fire_all() == 0 and caps[0] == 0 and len(ring) == 0 and ring.ram_bytes() == 0


@pytest.mark.asyncio
async def test_youtube_fullscreen_quns3_bare_f_warm_handoff_zero_os_capture_and_click(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    now, ring, sched, w_caps = [100.0], KeyframeRingBuffer(capacity=6), _ManualScheduler(), [0]
    guard = _gbg.GameAndBatteryGuard(win_quns_fn=lambda: _gbg.QUNS_RUNNING_D3D_FULL_SCREEN, win_fg_fn=lambda: _gbg.WinForegroundSnapshot(1, "chrome.exe", (0, 0, 1920, 1080), (0, 0, 1920, 1080)))
    assert guard.should_pause(platform_override="win32").paused is False

    def _watcher_cap() -> CaptureSample:
        w_caps[0] += 1
        return CaptureSample(image=_img((12, 24, 48), stripe=(220, 160, 40)), app_id="Google Chrome", window_title="YouTube", etld_plus_1="youtube.com", logical_bounds=(0.0, 0.0, 640.0, 360.0))

    watcher = KeyframeWatcher(ring, _watcher_cap, guard=guard, clock_fn=lambda: now[0], schedule_fn=sched.schedule, cancel_fn=sched.cancel)
    assert watcher.on_key_event("f") is True and sched.jobs[0][0] == pytest.approx(0.22)
    now[0] += 0.22
    assert sched.fire_all() >= 1 and w_caps[0] == 1 and len(ring) == 1 and not watcher.has_pending_debounce

    mog, os_calls = _StubMog(), [0]
    buf = SpeculativeCaptureBuffer(clock=lambda: now[0], keyframe_ring=ring, keyframe_watcher=watcher, mog_grounder=mog, dom_snapshot_fn=lambda: "button#fullscreen")
    def _forbid_os() -> CapturedWindow:
        os_calls[0] += 1
        return _cap((200, 10, 10))

    now[0] += 0.4
    buf.start_prefetch(_forbid_os, OpenDiveConfig(), app_name="Google Chrome")
    frame = buf.consume_fresh(max_age_s=8.0, wait_s=2.0)
    assert frame is not None and frame.from_ring is True and os_calls[0] == 0 and mog.calls == 1 and len(frame.mog_marks) == 1
    latest = ring.latest()
    assert latest is not None and len(latest.mog_marks or []) == 1 and latest.dom_summary == "button#fullscreen"

    buf.start_prefetch(_forbid_os, OpenDiveConfig(), app_name="Google Chrome")
    clicked: list[tuple[float, float] | None] = []
    planner = _TemporalPlanner([VisualPlanStep(action="click", x=500.0, y=500.0, label="Exit Fullscreen"), VisualPlanStep(action="done", text="Exited")])
    ex = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(), capture_fn=lambda _: _cap((220, 220, 220)),  # type: ignore[arg-type]
        speculative_capture=buf, keyframe_ring=ring, mog_grounder=mog,
        action_runner=lambda s, logical_xy=None, **__: (clicked.append(logical_xy) or True, f"click {s.label}"),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await ex.run("exit fullscreen", ContextProbe(utterance="exit fullscreen", active_app="Google Chrome"), max_steps=3)
    assert res.status == "ok" and os_calls[0] == 0 and len(clicked) == 1 and clicked[0] is not None and len(ex.last_mog_marks) == 1


def test_stale_ring_frame_falls_back_to_live_capture_and_pushes_to_ring() -> None:
    now, ring, calls = [100.0], KeyframeRingBuffer(capacity=6), [0]
    ring.push(_img((10, 10, 10)), trigger_event="mouse_up", app_id="Chrome", timestamp=100.0, force=True)
    now[0] = 125.0
    buf = SpeculativeCaptureBuffer(clock=lambda: now[0], keyframe_ring=ring)
    def _live() -> CapturedWindow:
        calls[0] += 1
        return _cap((200, 120, 40))
    buf.start_prefetch(_live, OpenDiveConfig(), app_name="Chrome")
    frame = buf.consume_fresh(max_age_s=8.0, wait_s=2.0)
    assert frame is not None and frame.from_ring is False and calls[0] == 1
    assert len(ring) == 2 and ring.latest() is not None and ring.latest().trigger_event == "speech_onset"  # type: ignore[union-attr]


def test_pending_watcher_debounce_falls_back_to_live_capture() -> None:
    now, ring, sched, calls = [100.0], KeyframeRingBuffer(capacity=6), _ManualScheduler(), [0]
    ring.push(_img((20, 20, 20)), trigger_event="mouse_up", app_id="Chrome", timestamp=100.0, force=True)
    watcher = KeyframeWatcher(ring, lambda: None, clock_fn=lambda: now[0], schedule_fn=sched.schedule, cancel_fn=sched.cancel)
    watcher.on_mouse_up()
    assert watcher.has_pending_debounce is True
    buf = SpeculativeCaptureBuffer(clock=lambda: now[0], keyframe_ring=ring, keyframe_watcher=watcher)
    buf.start_prefetch(lambda: (calls.__setitem__(0, calls[0] + 1) or _cap((180, 90, 30))), OpenDiveConfig(), app_name="Chrome")
    frame = buf.consume_fresh(max_age_s=8.0, wait_s=2.0)
    assert frame is not None and frame.from_ring is False and calls[0] == 1


def test_mismatched_app_ring_entry_falls_back_to_live_capture() -> None:
    now, ring, calls = [100.0], KeyframeRingBuffer(capacity=6), [0]
    ring.push(_img((20, 20, 20)), trigger_event="mouse_up", app_id="Chrome", timestamp=100.0, force=True)
    buf = SpeculativeCaptureBuffer(clock=lambda: now[0], keyframe_ring=ring)
    buf.start_prefetch(lambda: (calls.__setitem__(0, calls[0] + 1) or _cap((80, 120, 160))), OpenDiveConfig(), app_name="Slack")
    frame = buf.consume_fresh(max_age_s=8.0, wait_s=2.0)
    assert frame is not None and frame.from_ring is False and calls[0] == 1


def test_idle_ring_handoff_within_idle_window_when_no_new_triggers() -> None:
    now, ring = [200.0], KeyframeRingBuffer(capacity=6)
    ring.push(_img((50, 70, 90)), trigger_event="mouse_up", app_id="Chrome", timestamp=200.0, force=True)
    watcher = KeyframeWatcher(ring, lambda: None, clock_fn=lambda: now[0])
    now[0] = 205.0
    buf = SpeculativeCaptureBuffer(clock=lambda: now[0], keyframe_ring=ring, keyframe_watcher=watcher)
    buf.start_prefetch(lambda: (_ for _ in ()).throw(AssertionError("should not capture")), OpenDiveConfig(), app_name="Chrome")
    frame = buf.consume_fresh(max_age_s=8.0, wait_s=2.0)
    assert frame is not None and frame.from_ring is True


@pytest.mark.asyncio
async def test_vanished_error_toast_fr_ca_temporal_query_passes_frames_to_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    ring, now = KeyframeRingBuffer(capacity=6), time.monotonic()
    ring.push(_img((20, 20, 20), stripe=(220, 40, 40)), trigger_event="browser_nav", app_id="Chrome", timestamp=now - 4.0, force=True)
    ring.push(_img((20, 20, 20)), trigger_event="mouse_up", app_id="Chrome", timestamp=now - 0.5, force=True)
    planner = _TemporalPlanner([VisualPlanStep(action="done", text="L'erreur était 502")])
    ex = VisualActionExecutor(visual_planner=planner, config=OpenDiveConfig(), capture_fn=lambda _: _cap((20, 20, 20)), keyframe_ring=ring, max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0)  # type: ignore[arg-type]
    goal = "c'était quoi l'erreur tantôt?"
    res = await ex.run(goal, ContextProbe(utterance=goal, active_app="Chrome"), max_steps=2)
    assert res.status == "ok" and len(ex.last_temporal_frames) == 2
    t_sent = planner.calls[0]["temporal_frames"]
    assert t_sent is not None and len(t_sent) == 2 and t_sent[0].timestamp < t_sent[1].timestamp


@pytest.mark.asyncio
async def test_temporal_query_prepends_history_note_for_legacy_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    ring, now = KeyframeRingBuffer(capacity=6), time.monotonic()
    ring.push(_img((10, 10, 10), stripe=(240, 20, 20)), trigger_event="browser_nav", app_id="Chrome", timestamp=now - 3.0, force=True)
    ring.push(_img((10, 10, 10)), trigger_event="mouse_up", app_id="Chrome", timestamp=now - 0.5, force=True)
    planner = _LegacyPlanner([VisualPlanStep(action="done", text="Saw toast")])
    ex = VisualActionExecutor(visual_planner=planner, config=OpenDiveConfig(), capture_fn=lambda _: _cap((10, 10, 10)), keyframe_ring=ring, max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0)  # type: ignore[arg-type]
    res = await ex.run("what just flashed on screen?", ContextProbe(utterance="what just flashed on screen?"), max_steps=2)
    assert res.status == "ok" and any("[Temporal context: 2 keyframes]" in h for h in planner.histories[0])


@pytest.mark.asyncio
async def test_non_temporal_query_skips_temporal_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    ring, now = KeyframeRingBuffer(capacity=6), time.monotonic()
    ring.push(_img((10, 10, 10)), trigger_event="mouse_up", timestamp=now - 2.0, force=True)
    ring.push(_img((200, 200, 200)), trigger_event="mouse_up", timestamp=now - 0.5, force=True)
    assert select_temporal_frames_v36(ring, "click submit") == []
    planner = _TemporalPlanner([VisualPlanStep(action="done", text="Clicked")])
    ex = VisualActionExecutor(visual_planner=planner, config=OpenDiveConfig(), capture_fn=lambda _: _cap((200, 200, 200)), keyframe_ring=ring, max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0)  # type: ignore[arg-type]
    res = await ex.run("click submit", ContextProbe(utterance="click submit"), max_steps=2)
    assert res.status == "ok" and ex.last_temporal_frames == [] and planner.calls[0]["temporal_frames"] is None


def test_blindfold_incognito_browser_trigger_zeros_ring_in_place_and_emits_status() -> None:
    ring, emitted = KeyframeRingBuffer(capacity=6), []
    entry = ring.push(_img((100, 50, 25), stripe=(250, 250, 250)), trigger_event="browser_nav", force=True)
    assert entry is not None and any(b != 0 for b in entry.jpeg_buf)
    assert handle_client_v36_event(ev.BrowserStateTriggerEvent(reason="tab_activated", is_incognito=True), keyframe_ring=ring, emit=emitted.append) is True
    assert len(ring) == 0 and ring.ram_bytes() == 0 and all(b == 0 for b in entry.jpeg_buf)
    assert any(isinstance(e, ev.VisualMemoryStatusEvent) and e.status == "blindfold_purged" for e in emitted)


def test_blindfold_speculative_capture_purges_ring_and_emits_status() -> None:
    ring, emitted = KeyframeRingBuffer(capacity=6), []
    entry = ring.push(_img((80, 90, 100)), trigger_event="app_switch", force=True)
    assert entry is not None
    loop = LiveAgentLoop(OpenDiveConfig(), keyframe_ring=ring, on_event=emitted.append)
    assert loop.start_speculative_capture(ContextProbe(utterance="", active_app="1Password")) is False
    assert len(ring) == 0 and all(b == 0 for b in entry.jpeg_buf)
    assert any(isinstance(e, ev.VisualMemoryStatusEvent) and e.status == "blindfold_purged" for e in emitted)


def test_headless_daemon_learning_runtime_prepare_and_outcome_emit_proposal(tmp_path: Path) -> None:
    events: list[Any] = []
    with LearningRuntime(tmp_path / "skills", known_apps=["Spotify", "Slack"]) as rt:
        daemon = HeadlessDaemon(OpenDiveConfig(), dry_run=True, learning_runtime=rt, on_event=events.append)
        out = daemon.on_utterance("pause", ev.TriggerSource.VOICE)
        assert out.status == "executed" and daemon._last_prepared_turn is not None
        props = record_turn_outcome_v36(
            rt, daemon._last_prepared_turn,
            TurnOutcome(app_id="Spotify", intent_verb="click", tier_used=SkillTier.HOTKEY, failed_tier=SkillTier.DOM_MAP, verified=True, reason_code="TARGET_STALE"),
            events.append,
        )
        assert len(props) == 1 and isinstance(props[0], ev.SkillProposalEvent)


def test_headless_override_cmd_k_save_toml_promotion_and_undo_rollback(tmp_path: Path) -> None:
    class _ActiveSlack:
        def get_active_window(self) -> Any:
            return type("W", (), {"app_name": "Slack", "window_title": "Slack", "url": None, "os_name": "darwin", "session_type": "aqua"})()
        def list_installed_apps(self) -> list[Any]:
            return []

    events, skills_dir = [], tmp_path / "skills"
    with LearningRuntime(skills_dir, known_apps=["Slack"]) as rt:
        daemon = HeadlessDaemon(OpenDiveConfig(), adapter=_ActiveSlack(), dry_run=True, learning_runtime=rt, on_event=events.append)  # type: ignore[arg-type]
        daemon.on_utterance("pause", ev.TriggerSource.VOICE)
        emitted = daemon.record_v36_override("hold", "Cmd+K")
        assert len(emitted) == 1 and isinstance(emitted[0], ev.SkillProposalEvent)
        skill_id = emitted[0].skill_id

        save_ev: list[Any] = []
        assert handle_client_v36_event(ev.SkillDecisionEvent(skill_id=skill_id, decision="save"), learning_runtime=rt, emit=save_ev.append) is True
        assert any(isinstance(e, ev.SkillProposalEvent) and e.variant == "receipt" for e in save_ev)
        assert list(skills_dir.rglob("*.toml"))

        undo_ev: list[Any] = []
        assert handle_client_v36_event(ev.SkillDecisionEvent(skill_id=skill_id, decision="undo"), learning_runtime=rt, emit=undo_ev.append) is True
        assert any(isinstance(e, ev.UndoResultEvent) and e.ok is True for e in undo_ev)


def test_agent_loop_notify_override_and_headless_ring_sync(tmp_path: Path) -> None:
    ring, events = KeyframeRingBuffer(capacity=6), []
    watcher = KeyframeWatcher(ring, lambda: None)
    with LearningRuntime(tmp_path / "skills") as rt:
        loop = LiveAgentLoop(OpenDiveConfig(), on_event=events.append)
        daemon = HeadlessDaemon(OpenDiveConfig(), agent_loop=loop, keyframe_ring=ring, keyframe_watcher=watcher, learning_runtime=rt, on_event=events.append)
        assert loop.keyframe_ring is ring and loop.speculative_capture.keyframe_ring is ring and loop.keyframe_watcher is watcher
        turn = rt.prepare_turn("open search", app_id="Slack", intent_verb="search")
        res = loop.notify_user_override("undo", "Cmd+K", turn)
        assert len(res) == 1 and isinstance(res[0], ev.SkillProposalEvent) and daemon.learning_runtime is rt


@pytest.mark.asyncio
async def test_live_loopback_ws_server_routes_browser_trigger_and_skill_decision(tmp_path: Path) -> None:
    assert ev.BrowserStateTriggerEvent in CLIENT_EVENT_TYPES
    ring, sched = KeyframeRingBuffer(capacity=6), _ManualScheduler()
    entry = ring.push(_img((40, 80, 120), stripe=(200, 200, 20)), trigger_event="mouse_up", force=True)
    assert entry is not None
    watcher = KeyframeWatcher(ring, lambda: None, schedule_fn=sched.schedule, cancel_fn=sched.cancel)
    with LearningRuntime(tmp_path / "skills") as rt:
        turn = rt.prepare_turn("quick switcher", app_id="Slack", intent_verb="search")
        skill_id = handle_override_v36(rt, "hold", "Cmd+K", turn)[0].skill_id
        srv = LoopbackWsServer(port=0, keyframe_watcher=watcher, learning_runtime=rt, keyframe_ring=ring)
        await srv.start()
        try:
            async with ws_client_mod.connect(f"{srv.url}/events?token={srv.token}") as ws:
                await ws.send(ev.WsEnvelope(seq=1, timestamp_ms=1000, event=ev.BrowserStateTriggerEvent(reason="nav_completed", etld_plus_1="github.com")).model_dump_json())
                await asyncio.sleep(0.05)
                assert watcher.has_pending_debounce is True

                await ws.send(ev.WsEnvelope(seq=2, timestamp_ms=1001, event=ev.BrowserStateTriggerEvent(reason="tab_activated", is_incognito=True)).model_dump_json())
                status_env = ev.WsEnvelope.model_validate_json(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert isinstance(status_env.event, ev.VisualMemoryStatusEvent) and status_env.event.status == "blindfold_purged"
                assert len(ring) == 0 and all(b == 0 for b in entry.jpeg_buf)

                await ws.send(ev.WsEnvelope(seq=3, timestamp_ms=1002, event=ev.SkillDecisionEvent(skill_id=skill_id, decision="save")).model_dump_json())
                save_ack = ev.WsEnvelope.model_validate_json(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert isinstance(save_ack.event, ev.SkillProposalEvent) and save_ack.event.variant == "receipt"
                assert list((tmp_path / "skills").rglob("*.toml"))

                await ws.send(ev.WsEnvelope(seq=4, timestamp_ms=1003, event=ev.SkillDecisionEvent(skill_id=skill_id, decision="undo")).model_dump_json())
                undo_ack = ev.WsEnvelope.model_validate_json(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert isinstance(undo_ack.event, ev.UndoResultEvent) and undo_ack.event.ok is True
        finally:
            await srv.stop()


def test_idle_housekeeping_runs_when_idle_and_skips_when_battery_paused(tmp_path: Path) -> None:
    class _Guard:
        def __init__(self, verdict: _gbg.PauseVerdict) -> None:
            self._v = verdict
        def should_pause(self) -> _gbg.PauseVerdict:
            return self._v

    with LearningRuntime(tmp_path / "skills", min_idle_seconds=120.0) as rt:
        turn = rt.prepare_turn("submit", app_id="Chrome", etld_plus_1="app.example.com", intent_verb="submit")
        for i in range(3):
            rt.record_turn_outcome(turn, TurnOutcome(app_id="Chrome", etld_plus_1="app.example.com", intent_verb="submit", tier_used=SkillTier.VISION, failed_tier=SkillTier.DOM_MAP, verified=True, reason_code="TARGET_STALE", episode_id=f"ep_{i}"))
        called = [0]
        def _reflect(_p: str) -> str:
            called[0] += 1
            return json.dumps({"skill_id": "sk_idle_submit", "app_id": "Chrome", "etld_plus_1": "app.example.com", "intent_verb": "submit", "preferred_tier": "VISION", "provenance": "IDLE_REFLECTOR"})

        paused = run_idle_housekeeping_v36(rt, idle_seconds=300.0, battery_guard=_Guard(_gbg.PauseVerdict(True, "paused_battery", "battery_12pct")), reflector_fn=_reflect)
        assert paused.ran is False and paused.reason == "battery_paused" and called[0] == 0

        emitted: list[Any] = []
        ok = run_idle_housekeeping(rt, idle_seconds=300.0, battery_guard=_Guard(_gbg.PauseVerdict(False, "ok")), emit=emitted.append, reflector_fn=_reflect)
        assert ok.ran is True and called[0] == 1 and any(isinstance(e, ev.SkillProposalEvent) and e.provenance == "IDLE_REFLECTOR" for e in emitted)


@pytest.mark.asyncio
async def test_live_mog_grounder_renders_som_overlay_on_live_executor_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    mog, planner = _StubMog(), _TemporalPlanner([VisualPlanStep(action="done", text="Done")])
    ex = VisualActionExecutor(visual_planner=planner, config=OpenDiveConfig(), capture_fn=lambda _: _cap((30, 30, 30)), mog_grounder=mog, max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0)  # type: ignore[arg-type]
    res = await ex.run("click button", ContextProbe(utterance="click button", active_app="Chrome"), max_steps=2)
    assert res.status == "ok" and mog.calls == 1 and len(ex.last_mog_marks) == 1


def test_make_memory_status_event_reports_counts_and_handles_none() -> None:
    empty = make_memory_status_event(None, status="disabled", reason="off")
    assert empty.frame_count == 0 and empty.ram_bytes == 0 and empty.status == "disabled"
    ring = KeyframeRingBuffer(capacity=4)
    ring.push(_img((90, 120, 150)), trigger_event="mouse_up", force=True)
    ready = make_memory_status_event(ring, status="ready", reason="warm")
    assert ready.frame_count == 1 and ready.ram_bytes > 0 and ready.reason == "warm"
