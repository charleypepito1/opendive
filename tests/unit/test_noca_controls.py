"""Unit tests for NOCA-inspired controls: local zoom, compact ledger, state_id binding, evidence gate."""

from __future__ import annotations

from typing import Any

import pytest
from PIL import Image

from opendive_daemon.noca_controls import (
    CompactStepLedger,
    build_local_zoom_frame,
    capture_state_token,
    verify_state_token_fresh,
)
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


def _img(size: tuple[int, int], rgb: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", size, rgb)


def _encode(img: Image.Image) -> tuple[bytes, str]:
    from io import BytesIO

    buf = BytesIO()
    img.save(buf, format="PNG")
    return (buf.getvalue(), "image/png")


def test_local_zoom_maps_crop_center_back_to_exact_logical_screen_coords_on_hidpi() -> None:
    # Retina 2x display: 2880x1800 raw image over 1440x900 logical window bounds.
    bounds = ScreenRect(x=0.0, y=0.0, width=1440.0, height=900.0, display_scale=2.0)
    raw_img = _img((2880, 1800), (24, 24, 24))
    _, base_tx = _vt.letterbox_pad_image(raw_img, canvas_size=1024, window_bounds=bounds)

    # Pick logical target (1080, 450) -> compute its normalized coordinates on the base canvas.
    x0, y0, x1, y1 = _vt.content_bounds_normalized(base_tx)
    norm_x = x0 + (1080.0 - bounds.x) / bounds.width * (x1 - x0)
    norm_y = y0 + (450.0 - bounds.y) / bounds.height * (y1 - y0)

    z_bytes, z_mime, z_tx, note = build_local_zoom_frame(
        raw_img,
        norm_x=norm_x,
        norm_y=norm_y,
        end_x=None,
        end_y=None,
        active_transform=base_tx,
        window_bounds=bounds,
        canvas_size=1024,
        encode_fn=_encode,
    )
    assert z_bytes and z_mime == "image/png" and "LOCAL ZOOM" in note
    # Clicking the exact center (500, 500) of the enlarged crop maps straight back to ~(1080, 450).
    mapped = _vt.unmap_normalized_point(500.0, 500.0, z_tx, strict_content_bounds=True)
    assert abs(mapped.x - 1080.0) <= 2.0
    assert abs(mapped.y - 450.0) <= 2.0


def test_compact_step_ledger_bounds_long_multi_step_history() -> None:
    ledger = CompactStepLedger()
    raw_history: list[str] = []
    for idx in range(1, 7):
        msg = f"Clicked button {idx} " + ("x" * 260)
        raw_history.append(msg)
        ledger.record(
            step_index=idx,
            obs_id=f"obs-{idx}-g0",
            action="click",
            label=f"Btn{idx}",
            outcome=msg,
            changed=True,
            major_jump=(idx == 2),
        )
    rendered = ledger.render_history(raw_history)
    # 1 compact summary of steps 1..3 + 3 recent full entries = 4 bounded lines total.
    assert len(rendered) == 4
    assert rendered[0].startswith("[Ledger steps 1..3]:")
    assert all(len(line) <= 220 for line in rendered)
    assert "[obs-6-g0 VERIFIED]" in rendered[-1]


@pytest.mark.asyncio
async def test_visual_executor_zoom_runs_locally_and_blocks_nested_zoom() -> None:
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    f0, f1 = _img((1280, 720), (15, 15, 15)), _img((1280, 720), (210, 210, 210))
    captures = [f0, f1]
    capture_count = 0
    clicked_xy: list[tuple[float, float]] = []

    def _cap(_: ScreenRect | None) -> _vt.CapturedWindow:
        nonlocal capture_count
        capture_count += 1
        img = captures.pop(0) if captures else f1
        return _vt.CapturedWindow(image=img, window_bounds=bounds, backend="test")

    class _ZoomPlanner:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []
            self._steps = [
                VisualPlanStep(action="zoom", x=750.0, y=500.0, label="Dots menu"),
                VisualPlanStep(action="click", x=500.0, y=500.0, label="Dots menu"),
                VisualPlanStep(action="done", text="Clicked dots"),
            ]

        async def plan_visual_step(self, _g: str, **kw: Any) -> VisualPlanOutcome:
            self.calls.append(list(kw.get("history") or []))
            s = self._steps.pop(0)
            return VisualPlanOutcome(step=s, steps=(s,), provider="stub", model="stub", latency_ms=1.0)

    def _act(step: VisualPlanStep, **kw: Any) -> tuple[bool, str]:
        if kw.get("logical_xy") is not None:
            clicked_xy.append(kw["logical_xy"])
        return (True, f"{step.action} {step.label}")

    planner = _ZoomPlanner()
    res = await VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=_cap,
        action_runner=_act,
        max_recrop_retries=0,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    ).run("click dots next to play", ContextProbe(utterance="click dots next to play", active_app="GeForce NOW"), max_steps=3)

    assert res.status == "ok"
    assert len(clicked_xy) == 1
    # Zoom ran locally on the retained frame (2nd planner call saw [LOCAL ZOOM ...]) without extra pre-click OS capture.
    assert any("LOCAL ZOOM" in line for line in planner.calls[1])
    assert abs(clicked_xy[0][0] - 960.0) <= 5.0
    assert abs(clicked_xy[0][1] - 360.0) <= 5.0

    # Nested zoom (zoom -> zoom) is cleanly rejected without infinite loop.
    class _NestedZoomPlanner:
        async def plan_visual_step(self, _g: str, **_kw: Any) -> VisualPlanOutcome:
            s = VisualPlanStep(action="zoom", x=500.0, y=500.0)
            return VisualPlanOutcome(step=s, steps=(s,), provider="stub", model="stub", latency_ms=1.0)

    res_nested = await VisualActionExecutor(
        visual_planner=_NestedZoomPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _: _vt.CapturedWindow(image=f0, window_bounds=bounds, backend="test"),
        action_runner=_act,
        max_recrop_retries=0,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    ).run("click tiny icon", ContextProbe(utterance="click tiny icon", active_app="App"), max_steps=1)
    assert any("nested zoom" in h for h in res_nested.history)


@pytest.mark.asyncio
async def test_state_id_rejects_stale_click_when_foreground_shifts_mid_inference() -> None:
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    f0 = _img((1280, 720), (30, 30, 30))

    class _PopupAdapter:
        def __init__(self) -> None:
            self.app_name = "Brave Browser"

        def get_active_window(self) -> Any:
            return type("W", (), {"app_name": self.app_name, "window_title": self.app_name, "url": None})()

    adapter = _PopupAdapter()
    dispatched: list[str] = []

    class _MidShiftPlanner:
        async def plan_visual_step(self, _g: str, **_kw: Any) -> VisualPlanOutcome:
            # Simulate a foreign popup stealing foreground focus while the VLM was thinking!
            adapter.app_name = "SystemAlert"
            s = VisualPlanStep(action="click", x=500.0, y=500.0, label="Play")
            return VisualPlanOutcome(step=s, steps=(s,), provider="stub", model="stub", latency_ms=1.0)

    res = await VisualActionExecutor(
        visual_planner=_MidShiftPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        adapter=adapter,  # type: ignore[arg-type]
        capture_fn=lambda _: _vt.CapturedWindow(image=f0, window_bounds=bounds, backend="test"),
        action_runner=lambda step, **_: dispatched.append(step.action) or (True, "clicked"),
        max_recrop_retries=0,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    ).run("click Play", ContextProbe(utterance="click Play", active_app="Brave Browser"), max_steps=1)

    assert dispatched == []
    assert any("STALE STATE" in h and "SystemAlert" in h for h in res.history)

    # Also verify purge_generation drift rejects stale actions directly.
    from types import SimpleNamespace

    gbuf = SimpleNamespace(purge_generation=1)
    tok = capture_state_token(step_index=1, adapter=adapter, fallback_app="SystemAlert", desktop_gbuffer=gbuf, bounds=bounds)
    gbuf.purge_generation = 2
    stale = verify_state_token_fresh(tok, action="click", adapter=adapter, desktop_gbuffer=gbuf)
    assert stale is not None and "STALE STATE" in stale


@pytest.mark.asyncio
async def test_evidence_gate_vetoes_premature_done_after_zero_change_click() -> None:
    bounds = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0, display_scale=1.0)
    f0, f1 = _img((1280, 720), (20, 20, 20)), _img((1280, 720), (220, 220, 220))
    # Step 1 click: f0 -> f0 (no visual change). Step 2: planner tries premature done -> vetoed!
    # Step 3: planner retries click -> f0 -> f1 (verified change), then Step 4 done succeeds!
    frames = [f0, f0, f0, f0, f1, f1]

    class _PrematureDonePlanner:
        def __init__(self) -> None:
            self.histories: list[list[str]] = []
            self._steps = [
                VisualPlanStep(action="click", x=500.0, y=500.0, label="Play"),
                VisualPlanStep(action="done", text="False done"),
                VisualPlanStep(action="click", x=510.0, y=510.0, label="Play"),
                VisualPlanStep(action="done", text="Verified done"),
            ]

        async def plan_visual_step(self, _g: str, **kw: Any) -> VisualPlanOutcome:
            self.histories.append(list(kw.get("history") or []))
            s = self._steps.pop(0)
            return VisualPlanOutcome(step=s, steps=(s,), provider="stub", model="stub", latency_ms=1.0)

    planner = _PrematureDonePlanner()
    res = await VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _: _vt.CapturedWindow(image=frames.pop(0) if frames else f1, window_bounds=bounds, backend="test"),
        action_runner=lambda step, **_: (True, f"{step.action} {step.label}"),
        max_recrop_retries=0,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    ).run("click Play", ContextProbe(utterance="click Play", active_app="GeForce NOW"), max_steps=5)

    assert res.status == "ok" and res.message == "Verified done"
    assert any("EVIDENCE GATE" in h for h in res.history)
    assert len(planner.histories) == 4


def test_multi_step_goal_detection_and_single_step_bypass() -> None:
    from opendive_daemon.fastpath_guards import (
        decompose_multi_step_plan,
        is_multi_step_goal,
        should_skip_system1,
    )

    yt_goal = "can you open youtube, open history and open the latest video I watched"
    assert decompose_multi_step_plan(yt_goal) == (
        "open youtube",
        "open history",
        "open the latest video I watched",
    )
    assert is_multi_step_goal(yt_goal) is True
    assert is_multi_step_goal("go to github and search opendive") is True
    assert is_multi_step_goal("ouvre youtube puis clique sur historique") is True
    assert should_skip_system1(yt_goal, ax_coverage_ratio=1.0, element_count=50) is True

    # Must NOT false-positive on single-step utterances containing 'and' in nouns/filters.
    assert is_multi_step_goal("search cats and dogs") is False
    assert is_multi_step_goal("open Barnes and Noble") is False
    assert is_multi_step_goal("close all tabs except YouTube and GitHub") is False
    assert is_multi_step_goal("click Play") is False
    assert is_multi_step_goal("what is on my screen?") is False


class _BatchScriptedPlanner:
    def __init__(self, batches: list[tuple[VisualPlanStep, ...]]) -> None:
        self._batches = list(batches)
        self.histories: list[list[str]] = []

    async def plan_visual_step(self, _goal: str, **kwargs: Any) -> VisualPlanOutcome:
        self.histories.append(list(kwargs.get("history") or []))
        steps = self._batches.pop(0) if self._batches else (VisualPlanStep(action="done", text="done"),)
        return VisualPlanOutcome(step=steps[0], steps=steps, provider="test", model="test", latency_ms=1.0)


@pytest.mark.asyncio
async def test_multi_step_plan_tracker_defers_premature_done_after_open_url() -> None:
    """NOCA MultiStepPlanTracker keeps Step 1 [open_url, done] from aborting before Step 2 clicks the video."""
    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=600.0)
    f_start = Image.new("RGB", (1000, 600), (20, 20, 25))
    f_history = Image.new("RGB", (1000, 600), (60, 60, 80))
    f_video = Image.new("RGB", (1000, 600), (220, 180, 90))
    frames = [f_start, f_history, f_history, f_video]
    executed: list[str] = []
    hud_statuses: list[str] = []

    planner = _BatchScriptedPlanner(
        [
            # Step 1: planner batches [open_url, done] - Plan Gate MUST defer done and continue to Step 2!
            (
                VisualPlanStep(action="open_url", text="https://www.youtube.com/feed/history", label="YouTube History"),
                VisualPlanStep(action="done", text="Opened history"),
            ),
            # Step 2: planner sees loaded history page, clicks latest video, then finishes!
            (
                VisualPlanStep(action="click", x=300.0, y=300.0, label="Latest watched video"),
                VisualPlanStep(action="done", text="Opened latest watched video"),
            ),
        ]
    )

    def _run_action(step: VisualPlanStep, **_: Any) -> tuple[bool, str]:
        executed.append(f"{step.action}:{step.text or step.label}")
        return (True, f"{step.action} {step.text or step.label}")

    goal = "can you open youtube, open history and open the latest video I watched"
    res = await VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        emit=lambda evt: hud_statuses.append(str(getattr(evt, "detail", ""))) if getattr(evt, "phase", None) == "seeing" else None,
        capture_fn=lambda _: _vt.CapturedWindow(image=frames.pop(0) if frames else f_video, window_bounds=bounds, backend="test"),
        action_runner=_run_action,
        max_recrop_retries=0,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    ).run(goal, ContextProbe(utterance=goal, active_app="Brave Browser"), max_steps=5)

    assert res.status == "ok" and res.message == "Opened latest watched video"
    assert executed == [
        "open_url:https://www.youtube.com/feed/history",
        "click:Latest watched video",
    ]
    assert any("MULTI-STEP PLAN (3 steps)" in line for line in planner.histories[0])
    assert any("PLAN GATE" in h for h in res.history)
    assert any(s.startswith("Plan 1/3") for s in hud_statuses)
    assert any(s.startswith("Plan 2/3") for s in hud_statuses)


@pytest.mark.asyncio
async def test_live_agent_loop_bypasses_single_step_direct_hit_for_multi_step_goal() -> None:
    """Multi-step goals must bypass single-step Direct-Hit/System-1 and execute through VisualActionExecutor."""
    from opendive_daemon.agent_loop import LiveAgentLoop
    from opendive_daemon.desktop_gbuffer import DesktopGBuffer, GBufferElement
    from opendive_os.native_ocr import OcrElement

    gbuffer = DesktopGBuffer()
    gbuffer.update_from_sources(
        app_id="Brave Browser",
        window_title="New Tab",
        open_windows=["Brave Browser"],
        ocr_elements=(OcrElement(text="YouTube", x=100.0, y=20.0, width=80.0, height=24.0, confidence=0.99),),
    )
    assert gbuffer.snapshot().elements and isinstance(gbuffer.snapshot().elements[0], GBufferElement)

    planner = _BatchScriptedPlanner(
        [
            (VisualPlanStep(action="open_url", text="https://www.youtube.com/feed/history"),),
            (VisualPlanStep(action="done", text="Opened latest video"),),
        ]
    )
    loop = LiveAgentLoop(
        OpenDiveConfig(),
        visual_planner=planner,  # type: ignore[arg-type]
        desktop_gbuffer=gbuffer,
    )
    goal = "can you open youtube, open history and open the latest video I watched"
    # Patch run_visual_task so we assert LiveAgentLoop bypassed single-step shortcuts and reached it directly.
    import opendive_daemon.agent_loop as _al

    called_goals: list[str] = []
    orig = _al.run_visual_task

    async def _fake_visual(g: str, *args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        called_goals.append(g)
        from opendive_daemon.agent_backends import AgentRunResult
        from opendive_protocol.events import ExecutionTier

        return AgentRunResult(status="ok", message="Full multi-step visual plan ran", tier=ExecutionTier.TIER3A, steps_taken=2)

    _al.run_visual_task = _fake_visual
    try:
        res = await loop.run_task(goal, ContextProbe(utterance=goal, active_app="Brave Browser"))
    finally:
        _al.run_visual_task = orig

    assert called_goals == [goal]
    assert res.status == "ok" and res.message == "Full multi-step visual plan ran"


@pytest.mark.asyncio
async def test_stuck_detector_blocks_third_identical_open_url_and_forces_strategy_pivot() -> None:
    """Allow 2 attempts of the same action; block the 3rd repeat and inject a concrete STRATEGY PIVOT."""
    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=600.0)
    unchanged = Image.new("RGB", (1000, 600), (25, 25, 30))
    executed: list[str] = []
    hud_statuses: list[str] = []

    planner = _BatchScriptedPlanner(
        [
            (VisualPlanStep(action="open_url", text="https://www.youtube.com/feed/history"),),
            (VisualPlanStep(action="open_url", text="https://www.youtube.com/feed/history"),),
            # 3rd identical open_url must be blocked without executing and force a pivot!
            (VisualPlanStep(action="open_url", text="https://www.youtube.com/feed/history"),),
            # Step 4 receives [STRATEGY PIVOT: ...] and switches to focus_app + done.
            (
                VisualPlanStep(action="focus_app", text="Brave Browser", label="Brave Browser"),
                VisualPlanStep(action="done", text="Switched strategy and opened YouTube"),
            ),
        ]
    )

    def _run_action(step: VisualPlanStep, **_: Any) -> tuple[bool, str]:
        executed.append(f"{step.action}:{step.text or step.label}")
        return (True, f"{step.action} {step.text or step.label}")

    res = await VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        emit=lambda evt: hud_statuses.append(str(getattr(evt, "detail", ""))) if getattr(evt, "type", None) == "status_update" else None,
        capture_fn=lambda _: _vt.CapturedWindow(image=unchanged, window_bounds=bounds, backend="test"),
        action_runner=_run_action,
        max_recrop_retries=0,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    ).run("open youtube", ContextProbe(utterance="open youtube", active_app="Finder"), max_steps=6)

    assert res.status == "ok" and res.message == "Switched strategy and opened YouTube"
    assert executed.count("open_url:https://www.youtube.com/feed/history") == 2, (
        f"Expected exactly 2 open_url attempts before pivot, got {executed}"
    )
    assert "focus_app:Brave Browser" in executed
    assert any("STRATEGY PIVOT" in line for line in planner.histories[3])
    assert any("different approach" in s.lower() for s in hud_statuses)
