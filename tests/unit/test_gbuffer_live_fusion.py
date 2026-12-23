"""Unit tests for parallel live Desktop G-Buffer fusion (DOM + OCR/UIA) and [0..1000] coordinate formatting."""

from __future__ import annotations

import asyncio
from typing import Any

from PIL import Image

from opendive_daemon.desktop_gbuffer import DesktopGBuffer
from opendive_daemon.gbuffer_live import (
    extract_dom_gbuffer_elements,
    format_gbuffer_for_vlm,
    refresh_gbuffer_for_visual_step,
)
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


def test_extract_dom_gbuffer_elements_enforces_browser_frontmost_guard() -> None:
    snap = {
        "items": [
            {"ref": "e1", "tag": "input", "role": "searchbox", "text": "Search YouTube", "rect": {"x": 400, "y": 80, "width": 420, "height": 36}},
            {"ref": "e2", "tag": "a", "role": "link", "text": "Latest Video", "rect": {"x": 80, "y": 240, "width": 300, "height": 180}},
            {"ref": "e3", "tag": "input", "role": "textbox", "text": "secret", "inputType": "password", "rect": {"x": 100, "y": 100, "width": 200, "height": 30}},
        ]
    }
    # Native app focused -> MUST return empty so background browser DOM never hijacks native apps
    assert extract_dom_gbuffer_elements(snap, active_app="Steam") == ()
    assert extract_dom_gbuffer_elements(snap, active_app="Notes") == ()

    # Browser focused -> normalizes elements cleanly with password redaction flag
    elems = extract_dom_gbuffer_elements(snap, active_app="Brave Browser")
    assert len(elems) == 3
    assert elems[0]["label"] == "Search YouTube" and elems[0]["role"] == "searchbox"
    assert elems[2]["is_password"] is True


def test_format_gbuffer_for_vlm_emits_exact_normalized_canvas_centers() -> None:
    gbuf = DesktopGBuffer()
    gbuf.update_from_sources(
        app_id="Brave Browser",
        dom_elements=[
            {"id": "e1", "label": "Search YouTube", "role": "searchbox", "rect": {"x": 500, "y": 90, "width": 440, "height": 40}},
            {"id": "e2", "label": "Latest Video", "role": "link", "rect": {"x": 60, "y": 240, "width": 320, "height": 180}},
        ],
        ocr_elements=[
            {"text": "History", "x": 30, "y": 320, "width": 80, "height": 24},
        ],
    )
    img = Image.new("RGB", (1440, 900), color=(20, 20, 20))
    bounds = ScreenRect(x=0.0, y=0.0, width=1440.0, height=900.0)
    _, tx = _vt.letterbox_pad_image(img, canvas_size=1024, window_bounds=bounds)

    ctx = format_gbuffer_for_vlm(None, gbuf, transform=tx)
    assert "exact [0..1000] centers" in ctx
    assert '[dom:searchbox] "Search YouTube" @(' in ctx
    assert '[dom:link] "Latest Video" @(' in ctx
    assert '[ocr:text] "History" @(' in ctx
    # Center of Search YouTube is x=720 (exact midpoint of 1440 -> nx=500)
    assert '"Search YouTube" @(500,' in ctx


def test_visual_executor_parallel_gbuffer_refresh_injects_exact_dom_coords_into_vlm() -> None:
    gbuf = DesktopGBuffer()
    seen_ax_texts: list[str] = []

    class _FakeBridge:
        is_connected = True

        async def call(self, method: str, _params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            if method == "get_active_tab":
                return {"title": "YouTube", "url": "https://www.youtube.com/"}
            return {}

        async def dom_snapshot(self, **_kw: Any) -> dict[str, Any]:
            return {
                "items": [
                    {"ref": "e1", "tag": "input", "role": "searchbox", "text": "Search", "rect": {"x": 520, "y": 72, "width": 400, "height": 36}},
                ]
            }

    class _RecordingPlanner:
        async def plan_visual_step(self, _goal: str, *, ax_text: str = "", **_kw: Any) -> VisualPlanOutcome:
            seen_ax_texts.append(ax_text)
            step = VisualPlanStep(action="done", text="Done")
            return VisualPlanOutcome(step=step, steps=(step,), provider="gemini", model="gemini-helium", latency_ms=10.0)

    img = Image.new("RGB", (1440, 900), color=(24, 24, 24))
    bounds = ScreenRect(x=0.0, y=0.0, width=1440.0, height=900.0)
    ex = VisualActionExecutor(
        visual_planner=_RecordingPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        desktop_gbuffer=gbuf,
        browser_bridge=_FakeBridge(),
        capture_fn=lambda _r: _vt.CapturedWindow(image=img, window_bounds=bounds, backend="stub"),
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = asyncio.run(
        ex.run(
            "search cyprien",
            ContextProbe(utterance="search cyprien", active_app="Brave Browser"),
            max_steps=4,
        )
    )
    assert res.status == "ok"
    assert seen_ax_texts and '[dom:searchbox] "Search" @(500,' in seen_ax_texts[0]

    # Direct helper call with no bridge/rpc stays a 0ms no-op
    asyncio.run(
        refresh_gbuffer_for_visual_step(
            gbuffer=gbuf, probe=ContextProbe(utterance="x"), active_app="Notes", config=OpenDiveConfig(),
        )
    )
