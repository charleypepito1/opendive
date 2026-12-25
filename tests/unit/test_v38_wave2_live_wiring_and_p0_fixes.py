"""Wave 2 live wiring & P0/P1 regression tests (Tracks 1-5 + P0-01..P1-06)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest
from PIL import Image

from opendive_daemon import desktop_gbuffer as _gb
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.direct_hit_resolver import DirectHitResolver
from opendive_daemon.v37_runtime_wiring import (
    _snapshot_is_fresh,
    refresh_desktop_gbuffer,
    try_direct_hit_stage,
    verify_visual_click_stencil,
)
from opendive_daemon.v38_overlay_feedback import emit_action_animation
from opendive_daemon.visual_executor import VisualActionExecutor, _execute_visual_action
from opendive_mcp import visual_planner as _vp
from opendive_mcp.foveated_escalation import EscalationDecision
from opendive_mcp.pixel_stencil_guard import verify_pre_click_stencil
from opendive_mcp.system1_grounded_planner import System1GroundedPlanner
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_os.base import ActiveWindowInfo, AdapterResult
from opendive_os.native_ocr import OcrElement
from opendive_os.win_native_rpc import OcrLine, OcrResult, UiaActResult, UiaNode, UiaSnapshotResult
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig, VisionConfig
from opendive_protocol.events import OverlayHighlightEvent, ScreenRect

HELIUM = _vp.VisionEndpoint("gemini", "gemini-helium", "https://gemini.test/generate", "mock", "gemini_native")


class _StubAdapter:
    def __init__(self, app: str = "obs64.exe", title: str = "OBS Studio") -> None:
        self.app, self.title = app, title
        self.typed: list[str] = []
        self.managed: list[tuple[str, str | None]] = []

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(os_name="windows", session_type="desktop", app_name=self.app, window_title=self.title)

    def inject_text(self, text: str) -> AdapterResult:
        self.typed.append(text)
        return AdapterResult(ok=True, code="ok", message=text)

    def window_manage(self, cmd: Any, target: str | None = None) -> AdapterResult:
        self.managed.append((str(cmd), target))
        return AdapterResult(ok=True, code="ok", message=f"managed {cmd}")

    def focus_app(self, name: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"focused {name}")


class _SpyPlanner:
    def __init__(self, steps: list[_vp.VisualPlanStep]) -> None:
        self._steps = list(steps)
        self.calls: list[dict[str, Any]] = []

    async def plan_visual_step(self, goal: str, **kwargs: Any) -> _vp.VisualPlanOutcome:
        self.calls.append({"goal": goal, **kwargs})
        step = self._steps.pop(0) if self._steps else _vp.VisualPlanStep(action="done", text="Done")
        return _vp.VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="stub", latency_ms=5.0)

    async def close(self) -> None:
        return None


def _ok_click(*_: Any, **__: Any) -> AdapterResult:
    return AdapterResult(ok=True, code="ok", message="clicked")


def test_p0_01_direct_hit_approved_red_executes_instead_of_escalating() -> None:
    gbuf = _gb.DesktopGBuffer()
    gbuf.update_from_sources(app_id="obs64.exe", window_title="OBS Studio", ocr_elements=[OcrElement(text="Delete", x=400, y=300, width=90, height=30)])
    clicks: list[tuple[float, float]] = []
    probe = ContextProbe(utterance="click Delete", active_app="obs64.exe", active_window_title="OBS Studio")

    res_unapproved, _ = asyncio.run(try_direct_hit_stage(
        "click Delete", probe, gbuffer=gbuf, resolver=DirectHitResolver(), config=OpenDiveConfig(),
        human_approved=False, click_fn=lambda x, y, **_: clicks.append((x, y)) or _ok_click(),
    ))
    assert res_unapproved is not None and res_unapproved.status == "needs_confirmation" and not clicks

    res_approved, esc = asyncio.run(try_direct_hit_stage(
        "click Delete", probe, gbuffer=gbuf, resolver=DirectHitResolver(), config=OpenDiveConfig(),
        human_approved=True, click_fn=lambda x, y, **_: clicks.append((x, y)) or _ok_click(),
    ))
    assert res_approved is not None and res_approved.status == "ok" and esc is None
    assert clicks == [(445.0, 315.0)]
    assert not gbuf.snapshot().elements  # P1-03: invalidated after mutation


@pytest.mark.parametrize("reason_code", ["blindfold_blocked", "no_permission", "element_disabled", "uia_timeout", "PERM_DENIED"])
def test_p0_03_uia_denial_never_falls_back_to_physical_click(reason_code: str) -> None:
    gbuf = _gb.DesktopGBuffer()
    gbuf.update_from_sources(app_id="obs64.exe", window_title="OBS Studio", uia_nodes=[UiaNode("n1", "Play", "btn-play", 50000, (300, 300, 100, 36), True, False, False, True, False)])

    class _DenyingRpc:
        def uia_act(self, action: str, **_: Any) -> UiaActResult:
            return UiaActResult(ok=False, action=action, reason_code=reason_code, error=f"denied:{reason_code}")

    clicked = False
    res, esc = asyncio.run(try_direct_hit_stage(
        "click Play",
        ContextProbe(utterance="click Play", active_app="obs64.exe", active_window_title="OBS Studio"),
        gbuffer=gbuf, resolver=DirectHitResolver(), config=OpenDiveConfig(),
        win_native_rpc=_DenyingRpc(),  # type: ignore[arg-type]
        click_fn=lambda *_, **__: (_ for _ in ()).throw(AssertionError("physical click forbidden")),
    ))
    assert not clicked and esc is None and res is not None
    assert res.status in {"blocked", "error"} and reason_code in res.message
    if reason_code == "blindfold_blocked":
        assert not gbuf.snapshot().elements


def test_p0_04_vision_disabled_skips_visual_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    visual_built = False

    def _boom_build(*_: Any, **__: Any) -> Any:
        nonlocal visual_built
        visual_built = True
        return _SpyPlanner([])

    class _StubTextPlanner:
        async def plan_step(self, *_: Any, **__: Any) -> Any:
            from types import SimpleNamespace
            return SimpleNamespace(step=SimpleNamespace(action="done", text="text-planner-done", reasoning=""))

    monkeypatch.setattr("opendive_daemon.agent_loop.build_visual_planner_client", _boom_build)
    cfg = OpenDiveConfig(vision=VisionConfig(enabled=False))
    loop = LiveAgentLoop(config=cfg, adapter=_StubAdapter())  # type: ignore[arg-type]
    loop._planner = _StubTextPlanner()  # type: ignore[assignment]
    loop._visual_planner = _SpyPlanner([])  # type: ignore[assignment]  # cached, NOT explicit
    res = asyncio.run(loop.run_task("do something", ContextProbe(utterance="do something", active_app="obs64.exe")))
    assert not visual_built and res.status == "ok" and res.message == "text-planner-done"


def test_p0_06_password_region_ocr_exclusion_and_private_window_title_filter() -> None:
    gbuf = _gb.DesktopGBuffer()
    pw_node = UiaNode("pw1", "hunter2", "txtPw", 50004, (100, 100, 400, 40), True, True, True, False, True)
    snap = gbuf.update_from_sources(
        app_id="brave.exe", window_title="Account",
        open_windows=[
            "Steam", "Brave - Incognito", "Edge InPrivate", "1Password", "Bitwarden",
            "Keychain Access", "KeePassXC", "Sign in to Account", "Change Password",
        ],
        uia_nodes=[pw_node],
        ocr_elements=[
            {"label": "SYNTHETIC", "bounds": (110, 110, 60, 15)},  # inside password rect!
            {"label": "Continue", "bounds": (100, 220, 120, 32)},
        ],
        mog_marks=[{"label": "pw_eye", "bounds": (460, 108, 24, 24)}],
    )
    assert snap.open_windows == ("Steam",)
    labels = [e.label for e in snap.elements]
    assert "SYNTHETIC" not in labels and "pw_eye" not in labels and "Continue" in labels
    summary = gbuf.format_scene_summary()
    for forbidden in ("SYNTHETIC", "Incognito", "InPrivate", "1Password", "Bitwarden", "Keychain", "KeePass", "Sign in", "Password"):
        assert forbidden not in summary


def test_p0_08_failed_focus_click_aborts_type_without_inject_or_enter(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _StubAdapter()
    enter_calls: list[str] = []
    monkeypatch.setattr("opendive_daemon.visual_executor.click_point", lambda *_, **__: AdapterResult(ok=False, code="denied", message="click_blocked"))
    monkeypatch.setattr("opendive_daemon.visual_executor.press_hotkey", lambda k: enter_calls.append(k) or AdapterResult(ok=True, code="ok", message=k))
    step = _vp.VisualPlanStep(action="type", x=500.0, y=500.0, text="hello", submit=True)
    ok, msg = _execute_visual_action(step, logical_xy=(200.0, 300.0), adapter=adapter, abort_check=None)  # type: ignore[arg-type]
    assert not ok and msg == "click_blocked" and adapter.typed == [] and enter_calls == []


def test_p1_01_foveated_nested_recrop_exact_left_monitor_coords_and_p1_06_low_res(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    left_bounds = ScreenRect(x=-1600.0, y=0.0, width=1600.0, height=1000.0, display_scale=1.0)
    base_img = Image.new("RGB", (1600, 1000), (30, 30, 34))
    esc = EscalationDecision("level1_foveated", "spatial_anchor", ((-450.0, 580.0, 100.0, 40.0),), 1.0, 448)
    planner = _SpyPlanner([
        _vp.VisualPlanStep(action="click", x=500.0, y=500.0, label="Dots"),  # Step 1 foveated -> (-400, 600), misses
        _vp.VisualPlanStep(action="click", x=500.0, y=500.0, label="Dots"),  # Nested recrop -> must ALSO be (-400, 600)!
        _vp.VisualPlanStep(action="done", text="Clicked"),
    ])
    clicked_pts: list[tuple[float, float] | None] = []
    encoded_sizes: list[tuple[int, int]] = []
    ex = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=base_img, window_bounds=left_bounds, backend="stub"),
        action_runner=lambda _s, logical_xy=None, **__: (clicked_pts.append(logical_xy) or True, "ok"),
        escalation=esc, max_recrop_retries=1, batch_delay_s=0.0, step_delay_s=0.0,
    )
    orig_encode = ex._encode_frame

    def _spy_encode(im: Image.Image) -> tuple[bytes, str]:
        encoded_sizes.append(im.size)
        return orig_encode(im)

    ex._encode_frame = _spy_encode  # type: ignore[method-assign]
    res = asyncio.run(ex.run("click dots next to play", ContextProbe(utterance="click dots next to play", active_app="GeForceNOW.exe"), max_steps=2))
    assert res.status == "ok" and len(clicked_pts) == 2
    assert planner.calls[0].get("media_resolution") == "low"
    assert encoded_sizes[0] == (448, 448)  # P1-06: skipped redundant 1024px full-frame encode on step 1!
    for pt in clicked_pts:
        assert pt is not None and abs(pt[0] - (-400.0)) <= 1.0 and abs(pt[1] - 600.0) <= 1.0


def test_p1_02_moved_window_rejected_by_stencil_guard() -> None:
    img = Image.new("RGB", (1280, 720), (50, 50, 50))
    b_before = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0)
    b_moved = ScreenRect(x=40.0, y=0.0, width=1280.0, height=720.0)
    verif = verify_pre_click_stencil(img, img.copy(), (400.0, 300.0), before_bounds=b_before, after_bounds=b_moved)
    assert not verif.passed and verif.l1_drift == 1.0 and verif.max_delta == 1.0 and verif.reason == "window_moved"
    sv = verify_visual_click_stencil(
        img, (400.0, 300.0), action="click", window_bounds=b_before, config=OpenDiveConfig(),
        capture_fn=lambda: CapturedWindow(image=img.copy(), window_bounds=b_moved, backend="stub"),
    )
    assert sv is not None and not sv.passed and sv.reason == "window_moved"


def test_p1_03_zero_area_rejection_title_freshness_and_invalidation() -> None:
    gbuf = _gb.DesktopGBuffer()
    snap = gbuf.update_from_sources(
        app_id="obs64.exe", window_title="OBS Main",
        ocr_elements=[{"label": "Play", "bounds": (0, 0, 0, 24)}, {"label": "Cancel", "bounds": (50, 50, 80, 30)}],
    )
    assert [e.label for e in snap.elements] == ["Cancel"]
    manual = _gb.GBufferSnapshot(1, time.monotonic(), "obs64.exe", "OBS Main", (), (_gb.GBufferElement("z", "Play", "button", "ocr", (0, 0, 0, 0)),), 1.0, ("ocr",))
    assert _gb.query_snapshot_candidates(manual, "Play") == []
    now = time.monotonic()
    assert _snapshot_is_fresh(snap, "obs64.exe", now, window_title="OBS Main") is True
    assert _snapshot_is_fresh(snap, "obs64.exe", now, window_title="OBS Settings") is False
    gbuf.invalidate()
    assert _snapshot_is_fresh(gbuf.snapshot(), "obs64.exe", now, window_title="OBS Main") is False


def test_p1_04_foreign_app_skips_browser_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    class _SpyBridge:
        is_connected = True
        called = False

        async def try_fast_browser_goal(self, *_: Any, **__: Any) -> Any:
            self.called = True
            return (True, "should not run")

    bounds = ScreenRect(x=0.0, y=0.0, width=640.0, height=360.0)
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    monkeypatch.setattr("opendive_daemon.visual_executor.capture_active_window_ram", lambda *_, **__: CapturedWindow(image=Image.new("RGB", (640, 360), (20, 20, 20)), window_bounds=bounds, backend="stub"))
    bridge = _SpyBridge()
    planner = _SpyPlanner([_vp.VisualPlanStep(action="done", text="visual handled")])
    loop = LiveAgentLoop(config=OpenDiveConfig(), browser_bridge=bridge, visual_planner=planner)  # type: ignore[arg-type]
    probe = ContextProbe(utterance="click Play on GeForce NOW", active_app="Brave Browser", active_window_title="YouTube", active_url="https://youtube.com")
    res = asyncio.run(loop.run_task("click Play on GeForce NOW", probe))
    assert not bridge.called and res.status == "ok"


def test_tracks_1_2_5_spatial_anchor_text_only_sys1_prewarm_and_speech_onset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    gbuf = _gb.DesktopGBuffer()
    gbuf.update_from_sources(app_id="GeForceNOW.exe", window_title="Games", ocr_elements=[OcrElement("Play", 600, 300, 84, 30)])
    probe = ContextProbe(utterance="Can you click the dots next to play?", active_app="GeForceNOW.exe", active_window_title="Games")

    # Track 1: 0 ms spatial anchor crop on "dots next to play".
    res, esc = asyncio.run(try_direct_hit_stage("Can you click the dots next to play?", probe, gbuffer=gbuf, resolver=DirectHitResolver(), config=OpenDiveConfig()))
    assert res is None and esc is not None and esc.level == "level1_foveated" and esc.reason == "spatial_anchor" and esc.crop_size == 448

    # Track 1/2: 0-image text-only G-Buffer planning + HTTP/2 prewarm.
    reqs: list[httpx.Request] = []

    def _handle(req: httpx.Request) -> httpx.Response:
        reqs.append(req)
        if req.method == "HEAD":
            return httpx.Response(405)
        body = json.loads(req.content)
        assert "inlineData" not in str(body) and "image_url" not in str(body)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"decision":"window_manage","action_arg":"minimize","label":"Games"}'}]}}]})

    v_client = _vp.VisualPlannerClient(HELIUM, transport=httpx.MockTransport(_handle))
    adapter = _StubAdapter("GeForceNOW.exe", "Games")
    emitted: list[Any] = []
    loop = LiveAgentLoop(config=OpenDiveConfig(), adapter=adapter, desktop_gbuffer=gbuf, visual_planner=v_client, system1_planner=System1GroundedPlanner(v_client), on_event=emitted.append)  # type: ignore[arg-type]
    assert asyncio.run(loop.warm_start_vision()) is True and reqs[0].method == "HEAD"
    out = asyncio.run(loop.run_task("minimize this window", ContextProbe(utterance="minimize this window", active_app="GeForceNOW.exe", active_window_title="Games")))
    assert out.status == "ok" and adapter.managed and any(isinstance(e, OverlayHighlightEvent) and e.style == "window_manage" for e in emitted)
    asyncio.run(v_client.close())

    # Track 5: parallel 0-VRAM UIA + OCR refresh on speech_onset.
    class _FakeRpc:
        def uia_snapshot(self, **_: Any) -> UiaSnapshotResult:
            return UiaSnapshotResult(ok=True, hwnd=1, nodes=(UiaNode("u1", "Launch", "btn-l", 50000, (10, 10, 80, 30), True, False, False, True, False),))

        def ocr_screen(self, **_: Any) -> OcrResult:
            return OcrResult(ok=True, width=1280, height=720, lines=(OcrLine("Settings", 200, 10, 90, 28),))

    gbuf2 = _gb.DesktopGBuffer()
    snap2 = refresh_desktop_gbuffer(gbuf2, ContextProbe(utterance="", active_app="Steam", active_window_title="Library"), config=OpenDiveConfig(), win_native_rpc=_FakeRpc())  # type: ignore[arg-type]
    assert {e.label for e in snap2.elements} == {"Launch", "Settings"}

    gbuf3 = _gb.DesktopGBuffer()
    monkeypatch.setattr("opendive_daemon.agent_loop.capture_active_window_ram", lambda *_, **__: CapturedWindow(image=Image.new("RGB", (640, 360), (20, 20, 20)), window_bounds=ScreenRect(x=0.0, y=0.0, width=640.0, height=360.0), backend="stub"))
    loop3 = LiveAgentLoop(config=OpenDiveConfig(), desktop_gbuffer=gbuf3, win_native_rpc=_FakeRpc())  # type: ignore[arg-type]
    assert loop3.start_speculative_capture(ContextProbe(utterance="", active_app="Steam", active_window_title="Library")) is True
    assert loop3._last_gbuffer_refresh_thread is not None
    loop3._last_gbuffer_refresh_thread.join(timeout=2.0)
    assert {e.label for e in gbuf3.snapshot().elements} == {"Launch", "Settings"}


def test_tracks_3_4_all_eleven_bone_plate_overlay_animation_styles() -> None:
    emitted: list[OverlayHighlightEvent] = []
    cases: list[tuple[str, dict[str, Any], str]] = [
        ("click", {"logical_xy": (100.0, 200.0)}, "click"),
        ("double_click", {"logical_xy": (100.0, 200.0)}, "double_click"),
        ("right_click", {"logical_xy": (100.0, 200.0)}, "right_click"),
        ("click", {"logical_xy": (100.0, 200.0), "direct_hit": True}, "direct_hit"),
        ("scroll", {"direction": "down"}, "scroll_down"),
        ("scroll", {"direction": "up"}, "scroll_up"),
        ("slow_scroll", {"direction": "down"}, "slow_scroll"),
        ("type", {"logical_xy": (150.0, 220.0)}, "type"),
        ("focus_app", {"label": "OBS"}, "focus"),
        ("window_manage", {"label": "tile_left"}, "window_manage"),
        ("seeing", {"label": "screen"}, "seeing"),
    ]
    for action, kw, expected in cases:
        evt = emit_action_animation(emitted.append, action, **kw)
        assert evt is not None and evt.style == expected
    assert {e.style for e in emitted} == {
        "click", "double_click", "right_click", "direct_hit", "scroll_down", "scroll_up",
        "slow_scroll", "type", "focus", "window_manage", "seeing",
    }
