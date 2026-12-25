"""Regression tests for v3.8 RED approvals, capture scope, and diagnostic privacy."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from opendive_daemon import diag_log, v36_runtime_wiring
from opendive_daemon import speculative_capture as capture
from opendive_daemon.agent_backends import AgentRunResult, ObservationSnapshot
from opendive_daemon.headless import HeadlessDaemon
from opendive_mcp.ax_pruner import prune_ax_snapshot
from opendive_mcp.planner_llm import PlannerStep
from opendive_os import ActiveWindowInfo
from opendive_os.win_native_rpc import NativeCaptureResult
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import DaemonState, ExecutionTier, ScreenRect, TriggerSource


@pytest.mark.parametrize("reason", ["PERM_DENIED", "no_permission", "blindfold_blocked", "ram_only_required"])
def test_permission_denial_never_reaches_display_fallback(reason: str) -> None:
    rpc, fallback = Mock(), Mock()
    rpc.capture_window.return_value = NativeCaptureResult(ok=False, reason_code=reason)
    for fn in (capture.capture_via_win_rpc_checked, capture.capture_via_win_rpc):
        with pytest.raises(capture.CapturePermissionError, match=reason):
            _ = fn(rpc, OpenDiveConfig()) or fallback()
    fallback.assert_not_called()


def test_unavailable_rpc_is_still_optional() -> None:
    rpc = Mock()
    rpc.capture_window.return_value = NativeCaptureResult(ok=False, reason_code="rpc_unavailable")
    for fn in (capture.capture_via_win_rpc_checked, capture.capture_via_win_rpc):
        assert fn(rpc, OpenDiveConfig()) is None
        assert fn(None, OpenDiveConfig()) is None


def test_live_sample_never_retries_denial_as_a_display_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    rpc, fallback = Mock(), Mock()
    rpc.capture_window.return_value = NativeCaptureResult(ok=False, reason_code="PERM_DENIED")
    monkeypatch.setattr(v36_runtime_wiring, "capture_active_window_ram", fallback)
    sample = v36_runtime_wiring.make_live_capture_sample_fn(OpenDiveConfig(), win_native_rpc=rpc)
    assert sample() is None
    rpc.capture_window.assert_called_once()
    fallback.assert_not_called()


def test_agent_capture_denial_rejects_task_and_clears_executing_state() -> None:
    loop = Mock()
    loop.run_task = AsyncMock(side_effect=capture.CapturePermissionError("blindfold_blocked"))
    daemon = HeadlessDaemon(OpenDiveConfig(), agent_loop=loop)
    out = daemon.on_utterance("press the first button", TriggerSource.HOTKEY)
    assert out.status == "rejected" and out.message == "capture_permission_denied"
    assert daemon.fsm.state == DaemonState.IDLE


def test_prefetch_preserves_denial_without_caching_a_frame() -> None:
    buf = capture.SpeculativeCaptureBuffer()
    buf.start_prefetch(Mock(side_effect=capture.CapturePermissionError("PERM_DENIED")), OpenDiveConfig())
    with pytest.raises(capture.CapturePermissionError, match="PERM_DENIED"):
        buf.consume_fresh(wait_s=2.0)
    buf.clear()
    assert buf.consume_fresh(wait_s=0) is None


def test_ocr_crop_requires_validated_hwnd_and_uipi_before_bitblt() -> None:
    path = Path(__file__).resolve().parents[2] / "apps/overlay-tauri/src-tauri/src/capture_win.rs"
    src = path.read_text(encoding="utf-8")
    region = src.split("pub fn capture_region_bgra_impl(", 1)[1].split("pub fn capture_window_impl(", 1)[0]
    assert (region.index("resolve_target_hwnd(explicit_hwnd)?") < region.index("check_uipi_capture_access(")
            < region.index("= crop_rect {") < region.index("capture_dc_bgra(None, x, y"))
    assert "panel_macos::capture_display_macos(" not in src
    panel_src = (Path(__file__).resolve().parents[2] / "apps/overlay-tauri/src-tauri/src/panel_macos.rs").read_text(encoding="utf-8")
    assert "screencapture" not in panel_src and "capture_display_macos_ram" in panel_src


def test_only_diagnostic_metadata_reaches_the_log(monkeypatch: pytest.MonkeyPatch) -> None:
    metrics = "obs_ms=10.2 inf_ms=93 stt_ms=50 direct_hit=True provider=gemini tier=tier3a status=ok"
    raw = (
        f"visual_step: {metrics} API_KEY=hidden Authorization: Bearer token.canary "
        "sk-proj-syntheticSecret123 password='multi word' SECRET: private "
        "person@example.invalid 4111-1111-1111-1111 https://example.invalid/private "
        "msg='Send private mail' error=" + "raw_body" * 1000 + "\nforged log"
    )
    clean = diag_log.redact_diag_line(raw)
    assert clean == f"visual_step: {metrics}"
    output = io.StringIO()
    monkeypatch.setattr(diag_log, "_LOG_FH", output)
    diag_log.log_diag(raw)
    assert output.getvalue().split("] ", 1)[1] == clean + "\n"


def test_payloads_and_secrets_disguised_as_metadata_are_dropped() -> None:
    for line in (
        "event_in: command {'text': 'canary', 'title': 'private'}",
        "audio: transcript='canary provider=private' stt_ms=42",
        "dispatch_done: status=canary tier=private provider=sk-test-canary",
        "direct_hit: method=uia_invoke score=0.99 ms=4 label='private'",
        "error: Bearer canary password=private 4111 1111 1111 1111",
    ):
        clean = diag_log.redact_diag_line(line)
        assert not any(token in clean for token in ("canary", "private", "4111"))
    assert "direct_hit: method=uia_invoke score=0.99 ms=4" in diag_log.redact_diag_line(
        "direct_hit: method=uia_invoke score=0.99 ms=4 label='private'"
    )


def _pause(*, with_step: bool = True, observed_label: str = "Send") -> tuple[HeadlessDaemon, Mock, Mock, str]:
    adapter, loop = Mock(), Mock()
    adapter.get_active_window.return_value = ActiveWindowInfo("windows", "desktop", "Mail", "Draft")
    bounds = ScreenRect(x=-120, y=40, width=90, height=30)
    loop.run_task = AsyncMock(return_value=AgentRunResult(
        status="needs_confirmation", message="Confirm irreversible action: click Send",
        tier=ExecutionTier.TIER2 if with_step else ExecutionTier.TIER3A,
        pending_step=PlannerStep(action="click", target_ref="#1") if with_step else None,
        target_bounds=bounds,
    ))
    loop.observe = AsyncMock(return_value=ObservationSnapshot(source="ax", snapshot=prune_ax_snapshot({
        "role": "window", "name": "Mail",
        "children": [{"role": "button", "name": observed_label, "ref": "button"}],
    })))
    loop._ensure_ocu = AsyncMock()
    daemon = HeadlessDaemon(OpenDiveConfig(), adapter=adapter, agent_loop=loop)
    paused = daemon.on_utterance("press the first button", TriggerSource.HOTKEY)
    assert paused.status == "awaiting_confirm" and paused.action_id
    return daemon, adapter, loop, paused.action_id


def test_approval_is_canonical_and_redeemed_with_exact_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    daemon, _, loop, aid = _pause()
    fields = {
        "action_summary": "Confirm irreversible action: click Send",
        "target_bounds": ScreenRect(x=-120, y=40, width=90, height=30).model_dump(),
        "active_app": "Mail", "window_title": "Draft",
    }
    expected = hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    approval = daemon.control_plane.get_approval(aid)
    assert approval and approval.params_hash == expected
    gate = daemon.control_plane.gate
    authorize = Mock(wraps=gate.authorize)
    monkeypatch.setattr(gate, "authorize", authorize)
    dispatch = AsyncMock(return_value=(True, "sent", ExecutionTier.TIER2))
    monkeypatch.setattr("opendive_daemon.headless_dispatch.dispatch_mcp_step", dispatch)
    assert daemon.confirm_red(aid, approved=True).status == "executed"
    assert authorize.call_args.kwargs["params_hash"] == expected and approval.redeemed
    assert daemon.confirm_red(aid, approved=True).status == "rejected"
    dispatch.assert_awaited_once()
    loop.run_task.assert_awaited_once()


@pytest.mark.parametrize(
    "change", ["hash", "empty_hash", "summary", "card", "bounds", "app", "title", "step", "label", "missing"],
)
def test_mismatched_redemption_never_dispatches(change: str, monkeypatch: pytest.MonkeyPatch) -> None:
    daemon, adapter, loop, aid = _pause(with_step=change != "missing", observed_label="Delete" if change == "label" else "Send")
    approval = daemon.control_plane.get_approval(aid)
    pending: Any = daemon.pending_confirmation
    assert approval and pending
    if change in {"hash", "empty_hash"}:
        approval.params_hash = "0" * 64 if change == "hash" else ""
    elif change == "summary":
        pending.plan.summary = "Confirm irreversible action: click Delete"
    elif change == "card":
        approval.target = "Delete"
    elif change == "bounds":
        pending.target_bounds.x += 1
    elif change in {"app", "title"}:
        adapter.get_active_window.return_value = ActiveWindowInfo(
            "windows", "desktop", "Chat" if change == "app" else "Mail", "Inbox" if change == "title" else "Draft",
        )
    elif change == "step":
        daemon._pending_gated_step = PlannerStep(action="click", target_ref="#2")
    dispatch = AsyncMock(return_value=(True, "deleted", ExecutionTier.TIER2))
    monkeypatch.setattr("opendive_daemon.headless_dispatch.dispatch_mcp_step", dispatch)
    assert daemon.confirm_red(aid, approved=True).status == "rejected"
    assert daemon.fsm.state == DaemonState.IDLE
    dispatch.assert_not_awaited()
    loop.run_task.assert_awaited_once()
