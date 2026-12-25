"""End-to-end integration tests for OpenDive v3.7 System-1 G-Buffer, Direct-Hit & Foveated Escalation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw

from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.desktop_gbuffer import DesktopGBuffer
from opendive_daemon.direct_hit_resolver import DirectHitResolver
from opendive_daemon.v37_runtime_wiring import (
    format_v37_visual_context,
    prepare_foveated_step_frame,
    try_direct_hit_stage,
)
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.foveated_escalation import EscalationDecision
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os.base import ActiveWindowInfo, AdapterResult
from opendive_os.native_ocr import OcrElement
from opendive_os.win_native_rpc import UiaActResult, UiaNode
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionMode, ScreenRect


@dataclass
class _FakeClick:
    x: float
    y: float
    button: str
    clicks: int


class _FakeAdapter:
    def __init__(self, active_app: str = "obs64.exe", active_title: str = "OBS Studio") -> None:
        self.active_app = active_app
        self.active_title = active_title
        self.focused: list[str] = []

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(os_name="windows", session_type="desktop", app_name=self.active_app, window_title=self.active_title)

    def focus_app(self, query: str) -> AdapterResult:
        self.focused.append(query)
        self.active_app = "obs64.exe" if "obs" in query.lower() else query
        self.active_title = "OBS Studio" if "obs" in query.lower() else query
        return AdapterResult(ok=True, code="ok", message=f"Focused {query}")

    def list_open_windows(self) -> list[str]:
        return ["Brave Browser", "OBS Studio - Already Running", "NVIDIA GeForce NOW"]


class _SpyVisualPlanner:
    def __init__(self, steps: list[VisualPlanStep] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._steps = list(steps or [VisualPlanStep(action="done", text="Done")])

    async def plan_visual_step(self, goal: str, **kwargs: Any) -> VisualPlanOutcome:
        self.calls.append({"goal": goal, **kwargs})
        step = self._steps.pop(0) if self._steps else VisualPlanStep(action="done", text="Done")
        return VisualPlanOutcome(step=step, provider="stub", model="stub-vlm", latency_ms=10.0)

    async def close(self) -> None:
        return None


class _FakeUiaRpc:
    def __init__(self) -> None:
        self.invoked: list[tuple[str | None, str | None]] = []

    def uia_act(self, action: str, *, automation_id: str | None = None, name: str | None = None, **_: Any) -> UiaActResult:
        self.invoked.append((automation_id, name))
        return UiaActResult(ok=True, action=action, pattern_used="InvokePattern")


def _make_screen(color: tuple[int, int, int] = (24, 24, 28), *, box: tuple[int, int, int, int] | None = None) -> Image.Image:
    img = Image.new("RGB", (1280, 720), color)
    if box is not None:
        ImageDraw.Draw(img).rectangle(box, fill=(240, 240, 240))
    return img


def test_direct_hit_clicks_obs_cancel_with_zero_vlm_calls() -> None:
    gbuf = DesktopGBuffer()
    gbuf.update_from_sources(
        app_id="obs64.exe",
        window_title="OBS Studio - Already Running",
        ocr_elements=[
            OcrElement(text="Launch Anyway", x=420, y=420, width=130, height=32),
            OcrElement(text="Cancel", x=590, y=420, width=80, height=32),
        ],
    )
    recorded_clicks: list[_FakeClick] = []
    emitted: list[Any] = []

    def _click(x: float, y: float, *, button: str = "left", clicks: int = 1) -> AdapterResult:
        recorded_clicks.append(_FakeClick(x, y, button, clicks))
        return AdapterResult(ok=True, code="ok", message="clicked")

    res, esc = asyncio.run(
        try_direct_hit_stage(
            'Can you click "Cancel"?',
            ContextProbe(utterance='Can you click "Cancel"?', active_app="obs64.exe", active_window_title="OBS Studio"),
            gbuffer=gbuf, resolver=DirectHitResolver(), config=OpenDiveConfig(),
            emit=emitted.append, click_fn=_click,
        )
    )
    assert res is not None and res.status == "ok" and esc is None
    assert "Direct-Hit OCR" in res.message
    assert len(recorded_clicks) == 1 and recorded_clicks[0].x == 630.0 and recorded_clicks[0].y == 436.0
    assert any(getattr(e, "type", "") == "overlay_highlight" for e in emitted)


def test_direct_hit_uses_zero_mouse_uia_invoke_when_supported() -> None:
    gbuf = DesktopGBuffer()
    gbuf.update_from_sources(
        app_id="GeForceNOW.exe",
        window_title="NVIDIA GeForce NOW",
        uia_nodes=[
            UiaNode(
                id="n1", name="Play", automation_id="btn-play", control_type=50000,
                bounds=(300, 400, 120, 40), is_enabled=True, is_password=False,
                supports_value=False, supports_invoke=True, supports_legacy_value=False,
            )
        ],
    )
    rpc = _FakeUiaRpc()
    res, _ = asyncio.run(
        try_direct_hit_stage(
            "click Play",
            ContextProbe(utterance="click Play", active_app="GeForceNOW.exe", active_window_title="NVIDIA GeForce NOW"),
            gbuffer=gbuf, resolver=DirectHitResolver(), config=OpenDiveConfig(),
            win_native_rpc=rpc,  # type: ignore[arg-type]
        )
    )
    assert res is not None and res.status == "ok" and "Direct-Hit UIA" in res.message
    assert rpc.invoked == [("btn-play", "Play")]


def test_direct_hit_cross_app_focuses_obs_before_clicking() -> None:
    gbuf = DesktopGBuffer()
    gbuf.update_from_sources(
        app_id="brave.exe",
        window_title="Brave - YouTube",
        ocr_elements=[OcrElement(text="Open", x=100, y=100, width=60, height=24)],
    )
    adapter = _FakeAdapter(active_app="brave.exe", active_title="Brave - YouTube")
    recorded_clicks: list[_FakeClick] = []

    def _refresh(p: ContextProbe) -> Any:
        return gbuf.update_from_sources(
            app_id=p.active_app, window_title=p.active_window_title,
            ocr_elements=[OcrElement(text="Launch Anyway", x=420, y=420, width=130, height=32)],
        )

    def _click(x: float, y: float, *, button: str = "left", clicks: int = 1) -> AdapterResult:
        recorded_clicks.append(_FakeClick(x, y, button, clicks))
        return AdapterResult(ok=True, code="ok", message="clicked")

    res, _ = asyncio.run(
        try_direct_hit_stage(
            "click Launch Anyway on OBS",
            ContextProbe(utterance="click Launch Anyway on OBS", active_app="brave.exe", active_window_title="Brave - YouTube"),
            gbuffer=gbuf, resolver=DirectHitResolver(), config=OpenDiveConfig(),
            adapter=adapter, click_fn=_click, refresh_fn=_refresh,  # type: ignore[arg-type]
        )
    )
    assert adapter.focused == ["OBS"]
    assert res is not None and res.status == "ok"
    assert len(recorded_clicks) == 1 and recorded_clicks[0].x == 485.0 and recorded_clicks[0].y == 436.0


def test_direct_hit_stencil_drift_vetoes_stale_click() -> None:
    gbuf = DesktopGBuffer()
    gbuf.update_from_sources(
        app_id="obs64.exe", window_title="OBS Studio",
        ocr_elements=[OcrElement(text="Cancel", x=590, y=420, width=80, height=32)],
    )
    before_img = _make_screen((24, 24, 28), box=(590, 420, 670, 452))
    shifted_img = _make_screen((24, 24, 28))  # Popup vanished!
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0)
    clicked = False

    def _click(*_: Any, **__: Any) -> AdapterResult:
        nonlocal clicked
        clicked = True
        return AdapterResult(ok=True, code="ok", message="clicked")

    res, esc = asyncio.run(
        try_direct_hit_stage(
            "click Cancel",
            ContextProbe(utterance="click Cancel", active_app="obs64.exe", active_window_title="OBS Studio"),
            gbuffer=gbuf, resolver=DirectHitResolver(), config=OpenDiveConfig(),
            before_img=before_img, before_bounds=bounds,
            capture_fn=lambda: CapturedWindow(image=shifted_img, window_bounds=bounds, backend="stub"),
            click_fn=_click,
        )
    )
    assert res is None and not clicked
    assert esc is not None and esc.level == "level2_global"


def test_ambiguous_direct_hit_triggers_level1_foveated_crop_and_gbuffer_prompt() -> None:
    gbuf = DesktopGBuffer()
    gbuf.update_from_sources(
        app_id="GeForceNOW.exe", window_title="NVIDIA GeForce NOW",
        ocr_elements=[
            OcrElement(text="Play", x=200, y=300, width=80, height=32),
            OcrElement(text="Play", x=420, y=300, width=80, height=32),
        ],
    )
    probe = ContextProbe(utterance="click Play", active_app="GeForceNOW.exe", active_window_title="NVIDIA GeForce NOW")
    res, esc = asyncio.run(
        try_direct_hit_stage(
            "click Play", probe, gbuffer=gbuf, resolver=DirectHitResolver(), config=OpenDiveConfig(),
        )
    )
    assert res is None and esc is not None
    assert esc.level == "level1_foveated" and len(esc.candidate_boxes) == 2

    img = _make_screen()
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0)
    cap = CapturedWindow(image=img, window_bounds=bounds, backend="stub")
    fov = prepare_foveated_step_frame(
        img, cap, OpenDiveConfig(), escalation=esc, encode_fn=lambda im: (im.tobytes(), "image/png")
    )
    assert fov is not None and fov[2].canvas_size == 448

    ctx = format_v37_visual_context(_FakeAdapter(), gbuf, esc)  # type: ignore[arg-type]
    assert "Play" in ctx and "level1_foveated" in ctx


def test_visual_executor_vetoes_click_on_pre_click_stencil_drift() -> None:
    before = _make_screen((20, 20, 24), box=(600, 320, 680, 400))
    shifted = _make_screen((20, 20, 24))
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0)
    planner = _SpyVisualPlanner([
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Continue"),
        VisualPlanStep(action="done", text="Re-evaluated after drift"),
    ])
    acted: list[str] = []
    ex = VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _r: CapturedWindow(image=before, window_bounds=bounds, backend="stub"),
        stencil_capture_fn=lambda: CapturedWindow(image=shifted, window_bounds=bounds, backend="stub"),
        action_runner=lambda step, **_: (acted.append(step.action) or True, "ok"),
        batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = asyncio.run(
        ex.run(
            "click Continue",
            ContextProbe(utterance="click Continue", active_app="obs64.exe"),
            mode=ExecutionMode.BACKGROUND, max_steps=3,
        )
    )
    assert res.status == "ok"
    assert acted == []  # Stale click was VETOED before reaching the OS!
    assert any("STENCIL DRIFT" in h for h in res.history)


def test_live_agent_loop_blindfold_purges_gbuffer() -> None:
    gbuf = DesktopGBuffer()
    gbuf.update_from_sources(
        app_id="obs64.exe", window_title="OBS Studio",
        ocr_elements=[OcrElement(text="Cancel", x=590, y=420, width=80, height=32)],
    )
    loop = LiveAgentLoop(config=OpenDiveConfig(), desktop_gbuffer=gbuf, visual_planner=_SpyVisualPlanner())  # type: ignore[arg-type]
    assert len(gbuf.snapshot().elements) == 1
    started = loop.start_speculative_capture(
        ContextProbe(utterance="", active_app="1Password", active_window_title="1Password Vault")
    )
    assert started is False
    assert len(gbuf.snapshot().elements) == 0


def test_visual_executor_uses_foveated_escalation_and_gbuffer_context() -> None:
    gbuf = DesktopGBuffer()
    gbuf.update_from_sources(
        app_id="obs64.exe", window_title="OBS Studio",
        ocr_elements=[OcrElement(text="Launch Anyway", x=420, y=420, width=130, height=32)],
    )
    planner = _SpyVisualPlanner([VisualPlanStep(action="done", text="Verified")])
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0)
    esc = EscalationDecision(level="level1_foveated", reason="ambiguous_candidates_crop", candidate_boxes=((420.0, 420.0, 130.0, 32.0),))
    ex = VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _r: CapturedWindow(image=_make_screen(), window_bounds=bounds, backend="stub"),
        desktop_gbuffer=gbuf, escalation=esc, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = asyncio.run(
        ex.run("click Launch Anyway", ContextProbe(utterance="click Launch Anyway", active_app="obs64.exe"), max_steps=2)
    )
    assert res.status == "ok" and len(planner.calls) == 1
    assert "Launch Anyway" in planner.calls[0]["ax_text"]


def test_spatial_icon_click_skips_direct_hit_and_gemini_empty_thought_retries() -> None:
    import json as _json

    import httpx

    from opendive_daemon.direct_hit_resolver import parse_direct_click_intent
    from opendive_mcp.visual_planner import VisionEndpoint, VisualPlannerClient

    assert parse_direct_click_intent("Can you click the dots next to play?") is None
    assert parse_direct_click_intent("Can you click operator?") is not None

    seen_budgets: list[int] = []
    seen_mimes: list[str | None] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = _json.loads(req.content.decode("utf-8"))
        gen = body["generationConfig"]
        seen_budgets.append(int(gen["maxOutputTokens"]))
        seen_mimes.append(gen.get("responseMimeType"))
        if len(seen_budgets) == 1:
            return httpx.Response(200, json={"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "thinking...", "thought": True}]}}]})
        return httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"action": "click", "x": 640, "y": 510, "label": "three dots"}'}]}}]})

    ep = VisionEndpoint("gemini", "gemini-helium", "https://generativelanguage.googleapis.com/v1beta/models/gemini-helium:generateContent", "test-key", "gemini_native")
    client = VisualPlannerClient(ep, transport=httpx.MockTransport(_handler))
    out = asyncio.run(client.plan_visual_step("Can you click the dots next to play?", screenshot_png=b"\xff\xd8\xff", image_mime="image/jpeg"))
    assert seen_budgets == [1024, 2048]
    assert seen_mimes == ["application/json", "application/json"]
    assert out.step.action == "click" and out.step.x == 640.0 and out.step.y == 510.0

