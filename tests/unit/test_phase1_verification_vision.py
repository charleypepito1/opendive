"""Phase 1 Workstream B unit tests: Verification Engine, ROI ChangeGate, Letterbox Geometry, Recrop, Owner Propagation."""

from __future__ import annotations

from typing import Any

import pytest
from PIL import Image, ImageDraw

from opendive_daemon.agent_backends import ObservationSnapshot, dispatch_mcp_step
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.verification import (
    OutcomeCode,
    OutcomeLedger,
    RoiChangeGate,
    WhylineLog,
    WhylineReasonCode,
    verify_visual_transition,
)
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.ax_pruner import prune_ax_snapshot
from opendive_mcp.ocu_client import OcuActionResult, OcuStateResult
from opendive_mcp.planner_llm import PlannerLlmClient, PlannerOutcome, PlannerStep
from opendive_mcp.supervisor import McpCallResult
from opendive_mcp.vision_helpers import ChangeGate
from opendive_mcp.vision_tier3 import (
    CapturedWindow,
    OutOfContentBoundsError,
    content_bounds_normalized,
    is_within_content_bounds,
    letterbox_pad_image,
    unmap_normalized_point,
)
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionMode, ScreenRect


def _make_frame(size: tuple[int, int] = (1920, 1080), bg: tuple[int, int, int] = (30, 30, 30)) -> Image.Image:
    return Image.new("RGB", size, bg)


def _draw_checkbox_toggle(img: Image.Image, cx: int, cy: int, half: int = 8) -> Image.Image:
    out = img.copy()
    ImageDraw.Draw(out).rectangle([cx - half, cy - half, cx + half, cy + half], fill=(245, 245, 245))
    return out


class _StubVisualPlanner:
    def __init__(self, steps: list[VisualPlanStep]) -> None:
        self._steps = list(steps)
        self.calls: list[dict[str, Any]] = []

    async def plan_visual_step(
        self, goal: str, *, screenshot_png: bytes, ax_text: str = "",
        history: Any = (), active_app: str = "", image_mime: str = "image/png",
    ) -> VisualPlanOutcome:
        _ = ax_text
        self.calls.append({"goal": goal, "bytes_len": len(screenshot_png), "history": list(history), "active_app": active_app, "image_mime": image_mime})
        step = self._steps.pop(0) if self._steps else VisualPlanStep(action="click", x=500.0, y=500.0, label="Btn")
        return VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="stub-vlm", latency_ms=5.0)


def test_outcome_code_whyline_log_and_sanitization() -> None:
    assert len(OutcomeCode) == 8
    assert len(WhylineReasonCode) == 12
    with pytest.raises(ValueError):
        OutcomeCode("not_a_valid_outcome")
    with pytest.raises(ValueError):
        WhylineReasonCode("invented_llm_guess")

    log = WhylineLog()
    missing = log.query_why_not("task-missing")
    assert missing.reason_code == WhylineReasonCode.UNKNOWN
    assert missing.reason_code == "unknown"
    assert missing.outcome == OutcomeCode.UNKNOWN
    assert missing.evidence_fields["matched_receipts"] == 0

    log.record(
        task_id="task-1", epoch=3, step_index=1, component="visual_executor",
        outcome=OutcomeCode.VERIFIED_TRANSITION, reason_code=WhylineReasonCode.UNKNOWN,
        evidence_fields={"global_mad": 12.4},
    )
    rec = log.record(
        task_id="task-1", epoch=3, step_index=2, component="actuator_gate",
        outcome=OutcomeCode.NO_PERMISSION, reason_code=WhylineReasonCode.UIPI_NO_PERMISSION,
        evidence_fields={
            "target_il": "high", "password": "super-secret-password", "raw_text": "user private text",
            "api_key": "sk-1234567890", "note": "failed with sk-live-secret-token-9999",
        },
    )
    assert "password" not in rec.evidence_fields
    assert "raw_text" not in rec.evidence_fields
    assert "api_key" not in rec.evidence_fields
    assert rec.evidence_fields["target_il"] == "high"
    assert "sk-live-secret-token-9999" not in str(rec.evidence_fields.get("note", ""))

    ans = log.query_why_not("task-1")
    assert ans.reason_code == WhylineReasonCode.UIPI_NO_PERMISSION
    assert ans.step_index == 2
    assert log.query_why_not("task-1", step_index=1).outcome == OutcomeCode.VERIFIED_TRANSITION
    assert log.query_why_not("task-1", step_index=99).reason_code == WhylineReasonCode.UNKNOWN


def test_outcome_ledger_tracks_codes_separately() -> None:
    ledger = OutcomeLedger()
    ledger.record(OutcomeCode.VERIFIED_TRANSITION, task_id="t1", step_index=1, component="vis")
    ledger.record(OutcomeCode.ALREADY_TRUE, task_id="t1", step_index=2, component="dom")
    ledger.record(OutcomeCode.READBACK_MISSING, task_id="t2", step_index=1, component="vis")
    ledger.record(OutcomeCode.TARGET_STALE, task_id="t2", step_index=2, component="gate")

    assert ledger.total() == 4
    assert ledger.count(OutcomeCode.VERIFIED_TRANSITION) == 1
    assert ledger.count(OutcomeCode.READBACK_MISSING) == 1
    assert ledger.count(OutcomeCode.TOOL_ERROR) == 0
    assert len(ledger.records(OutcomeCode.TARGET_STALE)) == 1
    summary = ledger.summary()
    assert summary["total"] == 4
    assert summary["verified_rate"] == 0.5
    assert set(summary["counts"].keys()) == {c.value for c in OutcomeCode}

    ledger.reset()
    assert ledger.total() == 0


def test_roi_change_gate_detects_small_localized_ui_change_missed_by_global_mad() -> None:
    # 1) Full HD screen with a small 16x16 checkbox toggle (invisible to 96x60 global MAD).
    before = _make_frame((1920, 1080), (25, 25, 25))
    after = _draw_checkbox_toggle(before, 640, 420, half=8)

    global_only_gate = ChangeGate(diff_threshold=1.5, heartbeat_s=10.0)
    assert global_only_gate.check(before, now_s=1.0).reason == "first_frame"
    missed = global_only_gate.check(after, now_s=1.2)
    assert missed.changed is False
    assert missed.reason == "static_frame"
    assert missed.global_diff_score < 1.5

    roi_gate = ChangeGate(diff_threshold=1.5, heartbeat_s=10.0)
    assert roi_gate.check(before, now_s=1.0).reason == "first_frame"
    detected = roi_gate.check(after, now_s=1.2, focus_xy=(640, 420), roi_size=128)
    assert detected.changed is True
    assert detected.reason == "roi_visual_change"
    assert detected.global_diff_score < 1.5
    assert detected.roi_changed_pixels >= 100

    # 2) Exact audit case: 33 max-changed pixels on a 96x60 image -> 33*255/5760 = 1.46 < 1.5 global MAD.
    small_before = Image.new("RGB", (96, 60), (0, 0, 0))
    small_after = small_before.copy()
    for i in range(33):
        small_after.putpixel((20 + (i % 11), 20 + (i // 11)), (255, 255, 255))
    verif = verify_visual_transition(small_before, small_after, focus_xy=(25, 21), roi_size=32)
    assert verif.global_mad < 1.5
    assert verif.changed is True
    assert verif.outcome == OutcomeCode.VERIFIED_TRANSITION
    assert verif.reason == "roi_change"

    # 3) Static identical frame -> honest READBACK_MISSING.
    static_verif = RoiChangeGate().verify_transition(before, before, focus_xy=(640, 420))
    assert static_verif.changed is False
    assert static_verif.outcome == OutcomeCode.READBACK_MISSING
    assert static_verif.reason == "no_visual_change"


def test_letterbox_unmap_rejects_padding_points_and_preserves_valid_edges() -> None:
    bounds = ScreenRect(x=0.0, y=0.0, width=1920.0, height=1080.0, display_scale=1.0)
    _, tx = letterbox_pad_image(_make_frame((1920, 1080)), canvas_size=1024, window_bounds=bounds)
    min_nx, min_ny, max_nx, max_ny = content_bounds_normalized(tx)
    assert pytest.approx(min_ny, abs=0.01) == 218.75
    assert pytest.approx(max_ny, abs=0.01) == 781.25

    # Points inside top or bottom black letterbox bars MUST raise OutOfContentBoundsError.
    assert is_within_content_bounds(500.0, 50.0, tx) is False
    assert is_within_content_bounds(500.0, 950.0, tx) is False
    with pytest.raises(OutOfContentBoundsError) as exc_top:
        unmap_normalized_point(500.0, 50.0, tx)
    assert exc_top.value.reason_code == "out_of_content_bounds"
    assert exc_top.value.norm_y == 50.0

    with pytest.raises(OutOfContentBoundsError) as exc_bot:
        unmap_normalized_point(500.0, 950.0, tx)
    assert exc_bot.value.reason_code == "out_of_content_bounds"

    # Valid exact border edges (including tiny epsilon tolerance) succeed without false rejection.
    assert is_within_content_bounds(min_nx, min_ny, tx) is True
    assert is_within_content_bounds(max_nx, max_ny, tx) is True
    assert is_within_content_bounds(min_nx, min_ny - 5e-4, tx) is True
    pt_top = unmap_normalized_point(min_nx, min_ny, tx)
    assert pt_top.x == 0.0 and pt_top.y == 0.0

    # Opt-in legacy non-strict clamping remains available if explicitly requested.
    clamped = unmap_normalized_point(500.0, 50.0, tx, strict_content_bounds=False)
    assert clamped.y == 0.0


@pytest.mark.asyncio
async def test_visual_executor_verifies_roi_and_returns_honest_max_steps_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1920.0, height=1080.0, display_scale=1.0)
    f0 = _make_frame((1920, 1080))
    f1 = _draw_checkbox_toggle(f0, 960, 540, half=8)
    frames = [f0, f1, f1, f1, f1]

    def _cap(_: ScreenRect | None) -> CapturedWindow:
        img = frames.pop(0) if frames else f1
        return CapturedWindow(image=img, window_bounds=bounds, backend="test")

    clicks: list[tuple[float, float]] = []

    def _runner(step: VisualPlanStep, *, logical_xy: tuple[float, float] | None, **__: Any) -> tuple[bool, str]:
        if logical_xy is not None:
            clicks.append(logical_xy)
        return (True, f"clicked {step.label}")

    planner = _StubVisualPlanner([
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Toggle"),
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Toggle again"),
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Recrop toggle"),
    ])
    ledger = OutcomeLedger()
    whyline = WhylineLog()
    executor = VisualActionExecutor(
        visual_planner=planner, config=OpenDiveConfig(), outcome_ledger=ledger, whyline_log=whyline,  # type: ignore[arg-type]
        capture_fn=_cap, action_runner=_runner, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = await executor.run(
        "toggle checkbox", ContextProbe(utterance="toggle checkbox", active_app="Settings"),
        mode=ExecutionMode.BACKGROUND, max_steps=2, task_id="task-exhaust", epoch=5,
    )
    assert res.status == "max_steps_exhausted"
    assert res.ok is False
    assert res.whyline_receipt is not None
    assert res.whyline_receipt.reason_code == WhylineReasonCode.MAX_STEPS_EXHAUSTED
    assert whyline.query_why_not("task-exhaust").reason_code == WhylineReasonCode.MAX_STEPS_EXHAUSTED
    assert ledger.count(OutcomeCode.VERIFIED_TRANSITION) >= 1
    assert len(clicks) >= 1


@pytest.mark.asyncio
async def test_visual_executor_bounded_native_recrop_on_oob_and_no_visual_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1920.0, height=1080.0, display_scale=1.0)
    base = _make_frame((1920, 1080))
    changed_after = _draw_checkbox_toggle(base, 960, 270, half=10)

    # Case A: First step emits letterbox padding (500, 40) -> rejected, bounded 2x2 recrop succeeds -> click verifies!
    cap_seq_a = [base, changed_after, changed_after]
    clicks_a: list[tuple[float, float]] = []
    planner_a = _StubVisualPlanner([
        VisualPlanStep(action="click", x=500.0, y=40.0, label="OOB Header"),
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Refined Header"),
        VisualPlanStep(action="done", text="Header clicked"),
    ])
    ledger_a, whyline_a = OutcomeLedger(), WhylineLog()
    exec_a = VisualActionExecutor(
        visual_planner=planner_a, config=OpenDiveConfig(), outcome_ledger=ledger_a, whyline_log=whyline_a,  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=cap_seq_a.pop(0) if cap_seq_a else changed_after, window_bounds=bounds, backend="test"),
        action_runner=lambda s, *, logical_xy, **__: (clicks_a.append(logical_xy) if logical_xy else None) or (True, f"click {s.label}"),
        max_recrop_retries=1, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res_a = await exec_a.run(
        "click header", ContextProbe(utterance="click header", active_app="Chrome"),
        max_steps=2, task_id="task-oob", epoch=1,
    )
    assert res_a.status == "ok" and res_a.ok is True
    assert len(clicks_a) == 1
    assert any(r.reason_code == WhylineReasonCode.OUT_OF_CONTENT_BOUNDS for r in whyline_a.receipts_for("task-oob"))
    assert ledger_a.count(OutcomeCode.VERIFIED_TRANSITION) == 1

    # Case B: Initial click causes zero visual change -> triggers exactly 1 bounded recrop -> refined click changes ROI!
    toggled_center = _draw_checkbox_toggle(base, 960, 540, half=10)
    cap_seq_b = [base, base, toggled_center, toggled_center]
    clicks_b: list[tuple[float, float]] = []
    planner_b = _StubVisualPlanner([
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Coarse button"),
        VisualPlanStep(action="click", x=500.0, y=500.0, label="Zoomed button"),
        VisualPlanStep(action="done", text="Button activated"),
    ])
    ledger_b, whyline_b = OutcomeLedger(), WhylineLog()
    exec_b = VisualActionExecutor(
        visual_planner=planner_b, config=OpenDiveConfig(), outcome_ledger=ledger_b, whyline_log=whyline_b,  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=cap_seq_b.pop(0) if cap_seq_b else toggled_center, window_bounds=bounds, backend="test"),
        action_runner=lambda s, *, logical_xy, **__: (clicks_b.append(logical_xy) if logical_xy else None) or (True, f"click {s.label}"),
        max_recrop_retries=1, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res_b = await exec_b.run(
        "click button", ContextProbe(utterance="click button", active_app="Chrome"),
        max_steps=2, task_id="task-recrop", epoch=2,
    )
    assert res_b.status == "ok"
    assert len(clicks_b) == 2
    assert ledger_b.count(OutcomeCode.READBACK_MISSING) == 1
    assert ledger_b.count(OutcomeCode.VERIFIED_TRANSITION) == 1
    assert any(r.reason_code == WhylineReasonCode.READBACK_MISMATCH for r in whyline_b.receipts_for("task-recrop"))
    assert any("recrop" in " ".join(c["history"]).lower() for c in planner_b.calls)


@pytest.mark.asyncio
async def test_visual_executor_epoch_guard_and_hold_gate_veto_mid_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1920.0, height=1080.0, display_scale=1.0)
    frame = _make_frame((1920, 1080))
    clicks: list[tuple[float, float]] = []

    # 1) Stale epoch guard stops before any click fires.
    whyline_epoch = WhylineLog()
    exec_epoch = VisualActionExecutor(
        visual_planner=_StubVisualPlanner([VisualPlanStep(action="click", x=500.0, y=500.0, label="Go")]),  # type: ignore[arg-type]
        config=OpenDiveConfig(), whyline_log=whyline_epoch, epoch_guard=lambda: False,
        capture_fn=lambda _: CapturedWindow(image=frame, window_bounds=bounds, backend="test"),
        action_runner=lambda _s, *, logical_xy, **__: (clicks.append(logical_xy) if logical_xy else None) or (True, "ok"),
        batch_delay_s=0.0, step_delay_s=0.0,
    )
    res_epoch = await exec_epoch.run(
        "click go", ContextProbe(utterance="click go", active_app="Chrome"), max_steps=3, task_id="task-epoch", epoch=9,
    )
    assert res_epoch.status == "aborted" and res_epoch.ok is False and clicks == []
    assert whyline_epoch.query_why_not("task-epoch").reason_code == WhylineReasonCode.EPOCH_STALE

    whyline_hold = WhylineLog()
    exec_hold = VisualActionExecutor(
        visual_planner=_StubVisualPlanner([VisualPlanStep(action="click", x=500.0, y=500.0, label="Go")]),  # type: ignore[arg-type]
        config=OpenDiveConfig(), whyline_log=whyline_hold,
        gate_check=lambda step, _idx: "hold" if step is not None else "allow",
        capture_fn=lambda _: CapturedWindow(image=frame, window_bounds=bounds, backend="test"),
        action_runner=lambda _s, *, logical_xy, **__: (clicks.append(logical_xy) if logical_xy else None) or (True, "ok"),
        batch_delay_s=0.0, step_delay_s=0.0,
    )
    res_hold = await exec_hold.run(
        "click go", ContextProbe(utterance="click go", active_app="Chrome"),
        max_steps=3, task_id="task-hold", epoch=10,
    )
    assert res_hold.status == "held" and res_hold.ok is False
    assert clicks == []
    assert whyline_hold.query_why_not("task-hold").reason_code == WhylineReasonCode.HELD_BY_USER


@pytest.mark.asyncio
async def test_observation_snapshot_owner_identity_propagation_to_dispatch_mcp_step() -> None:
    snap = prune_ax_snapshot({
        "role": "window",
        "name": "Finder",
        "children": [{"role": "button", "name": "Downloads", "ref": "btn-dl", "bounds": {"x": 20, "y": 20, "width": 80, "height": 28}}],
    })

    class _OwnerSpyOcu:
        def __init__(self) -> None:
            self.acted: list[dict[str, Any]] = []
            self.supervisor = type("_Sup", (), {"is_running": True})()

        async def list_apps(self) -> list[dict[str, Any]]:
            return [
                {"name": "OpenDive", "pid": 111, "title": "HUD"},
                {"name": "Finder", "pid": 4242, "title": "Downloads"},
            ]

        async def get_app_state(self, app_name: str) -> OcuStateResult:
            assert app_name == "Finder"
            return OcuStateResult(raw=McpCallResult(content=[{"type": "text", "text": "ok"}]), snapshot=snap, bounds=[])

        async def act(
            self, action: str, *, app_name: str | None = None, ref: str | None = None, params: dict[str, Any] | None = None
        ) -> OcuActionResult:
            self.acted.append({"action": action, "app_name": app_name, "ref": ref, "params": params or {}})
            return OcuActionResult(raw=McpCallResult(content=[{"type": "text", "text": "ok"}]), ok=True, text="Clicked")

    class _TwoStepPlanner(PlannerLlmClient):
        def __init__(self) -> None:
            super().__init__(OpenDiveConfig())
            self._steps = [
                PlannerStep(action="click", target_ref="#1", reasoning="Click Downloads"),
                PlannerStep(action="done", text="Opened Downloads"),
            ]

        async def plan_step(self, goal: str, ui_state: str, *, history: Any = (), max_tokens: int = 256) -> PlannerOutcome:
            _ = (goal, ui_state, history, max_tokens)
            return PlannerOutcome(step=self._steps.pop(0), provider="stub", model="stub", latency_ms=2.0)

    ocu = _OwnerSpyOcu()
    probe = ContextProbe(utterance="open downloads", active_app="OpenDive")
    loop = LiveAgentLoop(OpenDiveConfig(), planner=_TwoStepPlanner(), ocu_client=ocu)  # type: ignore[arg-type]

    obs = await loop.observe(probe)
    assert obs.source == "ax"
    assert obs.owner_app == "Finder"
    assert obs.owner_pid == 4242

    run_res = await loop.run_task("open downloads", probe)
    assert run_res.status == "ok"
    assert len(ocu.acted) == 1
    assert ocu.acted[0]["app_name"] == "Finder"
    assert ocu.acted[0]["ref"] == "btn-dl"

    # Direct dispatch_mcp_step pins obs.owner_app over probe.active_app.
    direct_obs = ObservationSnapshot(source="ax", snapshot=snap, owner_app="Slack", owner_pid=9001)
    ok, _, _ = await dispatch_mcp_step(
        PlannerStep(action="click", target_ref="#1"),
        ContextProbe(utterance="click", active_app="OpenDive"),
        direct_obs,
        ExecutionMode.BACKGROUND,
        ocu=ocu,  # type: ignore[arg-type]
        playwright=None,
    )
    assert ok is True
    assert ocu.acted[-1]["app_name"] == "Slack"
