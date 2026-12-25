"""Regression tests for all 8 P0/P1 findings from the final v3.8 branch review."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import Mock

from PIL import Image

from opendive_daemon.desktop_gbuffer import DesktopGBuffer
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.v37_runtime_wiring import try_system1_grounded_stage
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.system1_grounded_planner import System1TextDecision
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os.base import ActiveWindowInfo
from opendive_os.native_ocr import OcrElement
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import ModelThresholds, OpenDiveConfig, RouterConfig
from opendive_protocol.events import ScreenRect, TriggerSource
from opendive_protocol.systemone import ChoiceResult, ScoreResult, SystemOneResult

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dom_map_blocks_fuzzy_red_destructive_click() -> None:
    dom_map_js = (REPO_ROOT / "apps/browser-extension/dom_map.js").read_text(encoding="utf-8")
    script = f"""
    const globalThisRef = globalThis;
    {dom_map_js}
    let clicked = false;
    const btn = {{
      tagName: "BUTTON", nodeType: 1, innerText: "Delete account", textContent: "Delete account",
      getAttribute: () => null, getBoundingClientRect: () => ({{ left: 10, top: 10, width: 120, height: 32, right: 130, bottom: 42 }}),
      click: () => {{ clicked = true; }}, scrollIntoView: () => {{}},
    }};
    const doc = {{ body: {{ nodeType: 1, tagName: "BODY", children: [btn] }}, elementsFromPoint: () => [btn] }};
    globalThis.document = doc;
    globalThis.window = {{ innerWidth: 1280, innerHeight: 720 }};
    const res = globalThisRef.OpenDiveDomMap.clickInteractiveInPage("account settings");
    console.log(JSON.stringify({{ res, clicked }}));
    """
    out = json.loads(subprocess.check_output(["node", "-e", script], text=True))
    assert out["clicked"] is False
    assert out["res"]["clicked"] is False and out["res"]["blocked_red"] is True


def test_gbuffer_rejects_stale_in_flight_write_after_blindfold_purge() -> None:
    gbuf = DesktopGBuffer()
    start_gen = gbuf.purge_generation
    gbuf.purge_blindfold()
    assert gbuf.purge_generation == start_gen + 1
    snap = gbuf.update_from_sources(
        app_id="obs64.exe", ocr_elements=[OcrElement(text="Cancel", x=10, y=10, width=60, height=24)],
        expected_purge_gen=start_gen,
    )
    assert snap.elements == () and gbuf.snapshot().elements == ()


def test_system1_skips_stale_click_when_purged_during_await() -> None:
    gbuf = DesktopGBuffer()
    snap = gbuf.update_from_sources(
        app_id="obs64.exe", ocr_elements=[OcrElement(text="Cancel", x=100, y=100, width=60, height=24)],
    )
    el_id = snap.elements[0].id

    class _PurgingPlanner:
        async def plan(self, *_: Any, **__: Any) -> System1TextDecision:
            gbuf.purge_blindfold()
            return System1TextDecision(decision="click_element", element_id=el_id, label="Cancel")

    clicked = False

    def _click(*_: Any, **__: Any) -> Any:
        nonlocal clicked
        clicked = True
        return type("_R", (), {"ok": True, "message": "ok"})()

    res, esc = asyncio.run(
        try_system1_grounded_stage(
            "click cancel", ContextProbe(utterance="click cancel", active_app="obs64.exe"),
            gbuffer=gbuf, snap=snap, config=OpenDiveConfig(), click_fn=_click,
            system1_planner=_PurgingPlanner(),  # type: ignore[arg-type]
        )
    )
    assert res is None and esc is None and clicked is False


def test_visual_executor_blocks_mid_task_switch_to_1password_and_submit_type_red() -> None:
    class _SwitchingAdapter:
        def get_active_window(self) -> ActiveWindowInfo:
            return ActiveWindowInfo("darwin", "desktop", "1Password", "1Password Vault")

    planner = Mock()
    ex = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(), adapter=_SwitchingAdapter(),  # type: ignore[arg-type]
        capture_fn=lambda _r: CapturedWindow(image=Image.new("RGB", (640, 480)), window_bounds=ScreenRect(x=0, y=0, width=640, height=480), backend="stub"),
        batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = asyncio.run(ex.run("click continue", ContextProbe(utterance="click continue", active_app="Safari"), max_steps=2))
    assert res.status == "blocked" and "blindfold" in res.message.lower()
    planner.plan_visual_step.assert_not_called()

    class _SubmitPlanner:
        async def plan_visual_step(self, *_: Any, **__: Any) -> VisualPlanOutcome:
            return VisualPlanOutcome(step=VisualPlanStep(action="type", text="hello", submit=True, label="Message"), provider="stub", model="m", latency_ms=5.0)

    ex2 = VisualActionExecutor(
        visual_planner=_SubmitPlanner(), config=OpenDiveConfig(),  # type: ignore[arg-type]
        capture_fn=lambda _r: CapturedWindow(image=Image.new("RGB", (640, 480)), window_bounds=ScreenRect(x=0, y=0, width=640, height=480), backend="stub"),
        batch_delay_s=0.0, step_delay_s=0.0,
    )
    res2 = asyncio.run(ex2.run("type hello", ContextProbe(utterance="type hello", active_app="Slack"), max_steps=1))
    assert res2.status == "needs_confirmation"


def test_systemone_red_other_or_unclear_pauses_instead_of_fallback() -> None:
    client = Mock()
    client.route_sync.return_value = type("_O", (), {
        "result": SystemOneResult(
            noul_answers={"is_directed_command": 0.9},
            choice_answers={
                "intent": ChoiceResult(
                    choice="other_or_unclear", confidence=0.1,
                    probabilities={"other_or_unclear": 0.6, "scroll": 0.4},
                    top1_prob=0.6, top2_prob=0.4, margin=0.2,
                ),
            },
            score_answers={
                "risk_level": ScoreResult(
                    score=2.0, level_index=2, probabilities=[0.02, 0.03, 0.95],
                ),
            },
        ),
        "thresholds": ModelThresholds(directed_min=0.7, choice_min=0.6, margin_min=0.2),
    })()
    loop = Mock()
    cfg = OpenDiveConfig(router=RouterConfig(skip_systemone_on_explicit_trigger=False))
    daemon = HeadlessDaemon(cfg, systemone_client=client, agent_loop=loop)
    out = daemon.on_utterance("do that risky thing", TriggerSource.HOTKEY)
    assert out.status == "awaiting_confirm"
    loop.run_task.assert_not_called()


def test_overlay_canvas_scales_windows_physical_bounds_by_dpr() -> None:
    js = (REPO_ROOT / "apps/overlay-tauri/ui/js/overlay_canvas.js").read_text(encoding="utf-8")
    script = f"""
    Object.defineProperty(globalThis, "navigator", {{ value: {{ platform: "Win32", userAgent: "Windows" }}, configurable: true }});
    globalThis.ResizeObserver = class {{ observe() {{}} disconnect() {{}} }};
    globalThis.window = {{ devicePixelRatio: 1.5, screenX: 0, screenY: 0, innerWidth: 1280, innerHeight: 720, setTimeout: () => 1, clearTimeout: () => {{}} }};
    const mkNode = (tag) => ({{
      tag, attrs: {{}}, style: {{ setProperty() {{}} }}, dataset: {{}}, children: [],
      setAttribute(k, v) {{ this.attrs[k] = String(v); }},
      append(...xs) {{ this.children.push(...xs); }},
      remove() {{}}, getBoundingClientRect() {{ return {{ width: 40, height: 16 }}; }},
    }});
    globalThis.document = {{
      createElementNS: (_ns, tag) => mkNode(tag),
      createElement: (tag) => mkNode(tag),
    }};
    {js}
    const svg = mkNode("svg");
    const root = {{ querySelector: () => svg, append() {{}}, getBoundingClientRect: () => ({{ width: 1280, height: 720 }}) }};
    const ov = createOverlay(root, globalThis.window);
    ov.dispatchEvent({{ type: "overlay_highlight", target_id: "t1", style: "preview", bounds: {{ x: 1500, y: 750, width: 90, height: 30, display_scale: 1.5 }}, label: "Play", ttl_ms: 0 }});
    console.log(JSON.stringify(svg.children[0].attrs.transform));
    """
    tf = json.loads(subprocess.check_output(["node", "-e", script], text=True))
    assert tf == "translate(1030 510)"
