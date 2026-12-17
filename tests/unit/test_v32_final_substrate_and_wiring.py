"""End-to-end tests for OpenDive v3.2 Track 7 substrate, live Whyline, runtime toggles & WinNativeRpc wiring."""

from __future__ import annotations

import asyncio
import io
import json
from dataclasses import dataclass, field
from typing import Any

import pytest
import websockets
from PIL import Image
from pydantic import ValidationError

from opendive_daemon import substrate as sub
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.runner import RuntimeSettingsController, build_win_native_rpc_from_env
from opendive_daemon.verification import OutcomeCode, WhylineReasonCode
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_daemon.ws_server import CLIENT_EVENT_TYPES, LoopbackWsServer
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_os.win_native_rpc import (
    NativeCaptureBounds,
    NativeCaptureResult,
    UiaNode,
    UiaSnapshotResult,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    ActionResultEvent,
    ExecutionMode,
    QaAnswerEvent,
    RuntimeSettingsEvent,
    ScreenRect,
    StatusUpdateEvent,
    SurfaceCardEvent,
    TriggerSource,
    UpdateRuntimeSettingsEvent,
    WsEnvelope,
)


def _sample_ref(quote: str = "Total: $42.00") -> sub.SourceRef:
    return sub.SourceRef(
        tab_id="tab-7", document_id="doc-abc", origin="https://example.com",
        href="https://example.com/pr/1", quote=quote, quote_hash=sub.compute_quote_hash(quote), captured_at_ms=1_700_000_000_000,
    )


def _make_jpeg_bytes(color: tuple[int, int, int] = (20, 120, 200), size: tuple[int, int] = (64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_sourced_record_enforces_explicit_unavailable_and_frozen() -> None:
    ref = _sample_ref()
    verified = sub.SourcedCell(field="price", value=42.0, status="verified", source_ref=ref, original_unit="USD")
    missing = sub.SourcedCell(field="tax", value=None, status="unavailable", note="not listed")
    rec = sub.SourcedRecord(record_id="rec-1", title="Invoice", cells=[verified, missing])
    assert rec.verified_fields() == {"price": 42.0}

    with pytest.raises(ValidationError):
        sub.SourcedCell(field="tax", value=None, status="verified")
    with pytest.raises(ValidationError):
        sub.SourcedCell(field="tax", value="   ", status="stale")
    with pytest.raises(ValidationError):
        sub.SourcedCell(field="tax", value=10.0, status="unavailable")
    with pytest.raises(ValidationError):
        sub.SourcedCell(field="tax", value=10.0, status="verified", extra_field=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        verified.value = 99.0  # type: ignore[misc]


def test_kleene_three_valued_logic_and_taught_term_read_only_authority() -> None:
    ci_ok = sub.PredicateAtom(field="ci_passed", op="eq", value=True)
    small = sub.PredicateAtom(field="diff_lines", op="lte", value=200)
    has_label = sub.PredicateAtom(field="labels", op="contains", value="ready")
    missing_review = sub.PredicateAtom(field="reviewer", op="is_missing")

    ast_all = sub.PredicateNode(op="all", children=[ci_ok, small])
    ast_any = sub.PredicateNode(op="any", children=[ci_ok, small])
    ast_not = sub.PredicateNode(op="not", children=[small])

    assert sub.evaluate_kleene(ast_all, {"ci_passed": True}) == "unknown"
    assert sub.evaluate_kleene(ast_all, {"ci_passed": False}) == "false"
    assert sub.evaluate_kleene(ast_all, {"ci_passed": True, "diff_lines": 120}) == "true"
    assert sub.evaluate_kleene(ast_any, {"ci_passed": True}) == "true"
    assert sub.evaluate_kleene(ast_any, {"ci_passed": False}) == "unknown"
    assert sub.evaluate_kleene(ast_any, {"ci_passed": False, "diff_lines": 500}) == "false"
    assert sub.evaluate_kleene(ast_not, {}) == "unknown"
    assert sub.evaluate_kleene(ast_not, {"diff_lines": 100}) == "false"
    assert sub.evaluate_kleene(has_label, {"labels": ["ready", "ui"]}) == "true"
    assert sub.evaluate_kleene(missing_review, {}) == "true"
    assert sub.evaluate_kleene(missing_review, {"reviewer": "alex"}) == "false"

    rec = sub.SourcedRecord(
        record_id="pr-1", title="PR #1",
        cells=[sub.SourcedCell(field="ci_passed", value=True, status="verified"), sub.SourcedCell(field="diff_lines", value=None, status="unavailable")],
    )
    term = sub.TaughtTerm(
        term_id="clean_pr", aliases={"en": ["clean PR"], "fr-CA": ["PR propre"]}, ast=ast_all,
        positive_examples=[{"ci_passed": True, "diff_lines": 50}], negative_counterexamples=[{"ci_passed": False, "diff_lines": 10}],
    )
    assert term.authority == "read_only_label"
    assert term.evaluate(rec) == "unknown"

    with pytest.raises(ValidationError):
        sub.TaughtTerm(term_id="bad", ast=ci_ok, authority="click")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        term.authority = "merge"  # type: ignore[misc]


def test_disambiguate_candidates_finds_max_disagreement_and_eliminates() -> None:
    cands = {
        "strict": sub.PredicateNode(op="all", children=[sub.PredicateAtom(field="ci", op="eq", value=True), sub.PredicateAtom(field="approvals", op="gte", value=2)]),
        "lenient": sub.PredicateAtom(field="ci", op="eq", value=True),
        "reviews_only": sub.PredicateAtom(field="approvals", op="gte", value=1),
    }
    rows = [
        {"ci": True, "approvals": 2},   # all 3 agree -> true (score 0)
        {"ci": True, "approvals": 0},   # false / true / false (score 2)
        {"ci": False, "approvals": 1},  # false / false / true (score 2)
        {"ci": True},                   # unknown / true / unknown (score 2)
        {"ci": None, "approvals": 1},   # strict=false, lenient=unknown, reviews_only=true (3-way split, score 3!)
    ]
    probe = sub.disambiguate_candidates(cands, rows)
    assert probe.row_index == 4
    assert probe.disagreement_score == 3
    assert set(probe.distinct_answers) == {"true", "false", "unknown"}

    after = sub.disambiguate_candidates(cands, rows, selected_answer="true", selected_row_index=probe.row_index)
    assert after.remaining_candidates == ["reviews_only"]
    assert set(after.eliminated_candidates) == {"strict", "lenient"}


def test_a2ui_six_primitive_catalog_accepts_valid_and_rejects_xss_or_unknown() -> None:
    ref = _sample_ref()
    prims = [
        sub.AnchoredHighlightPrimitive(target_id="row-1", label="Clean PR", source_ref=ref),
        sub.SourcedTablePrimitive(columns=["field", "value"], rows=[sub.SourcedRecord(record_id="r1", title="R1", cells=[sub.SourcedCell(field="x", value=1, status="verified")])]),
        sub.ComparisonRowPrimitive(label="Total CAD", before=100, after=136, delta="+36", unit="CAD"),
        sub.TypedSliderTogglePrimitive(control_id="fx", label="USD to CAD", control_type="slider", value=1.36, min_value=1.0, max_value=2.0, step=0.01, formula="usd * fx", missing_count=0),
        sub.QuoteLinkPrimitive(quote="Total: $42.00", source_ref=ref, href=ref.href, captured_at_ms=ref.captured_at_ms, quote_hash=ref.quote_hash),
        sub.StaleBadgePrimitive(reason="domRevision changed", stale_since_ms=1_700_000_001_000),
    ]
    assert len(sub.validate_a2ui_primitives(prims)) == 6
    card = sub.build_surface_card_event(card_id="card-1", title="Live Lens", primitives=prims, task_id="t1", epoch=2)
    assert isinstance(card, SurfaceCardEvent)
    env = WsEnvelope(seq=1, timestamp_ms=1000, event=card)
    assert WsEnvelope.model_validate_json(env.model_dump_json()).event == card

    for bad in (
        [{"kind": "raw_html", "html": "<div>hi</div>"}],
        [{"kind": "stale_badge", "reason": "<script>alert(1)</script>"}],
        [{"kind": "quote_link", "quote": "click", "href": "javascript:alert(1)"}],
        [{"kind": "anchored_highlight", "target_id": "x", "label": "img onerror=alert(1)"}],
        [{"kind": "stale_badge", "reason": "ok", "undeclared": True}],
    ):
        with pytest.raises(ValueError):
            sub.validate_a2ui_primitives(bad)


def test_project_capsule_roundtrip_and_security_rejections() -> None:
    cap = sub.ProjectCapsule(
        capsule_id="cap-mac-win-1", saved_at_ms=1_700_000_000_500,
        last_verified_result="3 of 4 vendors support Apache-2.0",
        unresolved_question="Does Vendor D charge per-seat?", next_check="Check Vendor D pricing PDF",
        ruled_out_evidence=[sub.RuledOutEvidence(quote="CC-BY-NC only", source_ref=_sample_ref("CC-BY-NC only"), reason="non-commercial license", saved_at_ms=1_700_000_000_100)],
        redacted_draft="Draft summary without credentials",
    )
    raw = sub.export_capsule_json(cap)
    assert sub.import_capsule_json(raw) == cap
    md = sub.export_capsule_markdown(cap)
    assert "# Project Capsule: cap-mac-win-1" in md and "CC-BY-NC only" in md

    base = json.loads(raw)
    for bad in (
        {**base, "cookies": "sid=abc"},
        {**base, "actions": [{"op": "click", "target": "#1"}]},
        {**base, "steps": ["open chrome"]},
        {**base, "next_check": "Send Authorization: Bearer secret-token-12345"},
        {**base, "redacted_draft": "Use key sk-live-secret123456"},
        {**base, "unresolved_question": "<script>steal()</script>"},
        {**base, "next_check": "run eval(payload)"},
    ):
        with pytest.raises(ValueError):
            sub.import_capsule_json(json.dumps(bad))


class _FailIfCalledRouter:
    def __init__(self) -> None:
        self.calls = 0

    def route_sync(self, probe: ContextProbe) -> Any:
        self.calls += 1
        raise AssertionError(f"LLM router must NEVER be called for whyline query: {probe.utterance}")


@pytest.mark.parametrize(
    "query",
    ["why didn't it", "why did it stop?", "why didn't you click", "pourquoi ça a pas marché", "pourquoi t'as arrêté?"],
)
def test_whyline_queries_are_deterministic_and_never_call_llm(query: str) -> None:
    assert sub.is_whyline_query(query)
    router, events = _FailIfCalledRouter(), []
    daemon = HeadlessDaemon(systemone_client=router, on_event=events.append, dry_run=True)  # type: ignore[arg-type]

    out_empty = daemon.on_utterance(query, TriggerSource.TYPED)
    assert out_empty.status == "executed" and router.calls == 0
    qa_events = [e for e in events if isinstance(e, QaAnswerEvent)]
    card_events = [e for e in events if isinstance(e, SurfaceCardEvent)]
    assert qa_events and qa_events[-1].answer == "unknown (no logged failure receipt found)"
    assert card_events and card_events[-1].primitives[0]["kind"] == "sourced_table"

    events.clear()
    ep = daemon.control_plane.begin_task("task-bf")
    daemon._active_task_id = ep.task_id
    daemon.control_plane.record_receipt(
        task_id=ep.task_id, epoch=ep.epoch, step_index=1, component="ActuatorGate",
        outcome="denied", reason_code="blindfold_blocked",
        evidence_fields={"app": "1Password", "password": "super-secret-value", "token": "sk-1234567890"},
    )
    out_cp = daemon.on_utterance(query, TriggerSource.TYPED)
    assert out_cp.status == "executed" and router.calls == 0
    qa_cp = [e for e in events if isinstance(e, QaAnswerEvent)][-1]
    card_cp = [e for e in events if isinstance(e, SurfaceCardEvent)][-1]
    assert "blindfold_blocked" in qa_cp.answer and "super-secret-value" not in qa_cp.answer
    assert "sk-1234567890" not in json.dumps(card_cp.model_dump())


def test_whyline_query_reads_agent_loop_whyline_log() -> None:
    events: list[Any] = []
    loop = LiveAgentLoop(config=OpenDiveConfig())
    loop.whyline_log.record(
        task_id="vis-99", epoch=3, step_index=2, component="visual_executor",
        outcome=OutcomeCode.TARGET_STALE, reason_code=WhylineReasonCode.OUT_OF_CONTENT_BOUNDS,
        evidence_fields={"norm_x": 995.0, "norm_y": 5.0},
    )
    router = _FailIfCalledRouter()
    daemon = HeadlessDaemon(agent_loop=loop, systemone_client=router, on_event=events.append, dry_run=True)  # type: ignore[arg-type]
    daemon._active_task_id = "vis-99"
    out = daemon.on_utterance("pourquoi t'as arrêté", TriggerSource.VOICE)
    assert out.status == "executed" and router.calls == 0
    assert "out_of_content_bounds" in [e for e in events if isinstance(e, QaAnswerEvent)][-1].answer


@dataclass
class _FakeAudioRunner:
    mic_privacy_mode: str = "mic_only_on_trigger"
    mic_hardware_open: bool = False
    calls: list[str] = field(default_factory=list)

    def set_mic_privacy_mode(self, mode: str) -> None:
        self.mic_privacy_mode = mode
        self.mic_hardware_open = mode == "standby_gated"
        self.calls.append(mode)


def test_runtime_settings_controller_toggles_mic_and_gemini_live() -> None:
    events: list[Any] = []
    daemon = HeadlessDaemon(on_event=events.append, dry_run=True)
    fake_audio = _FakeAudioRunner()
    ctrl = RuntimeSettingsController(daemon, audio_runner_ref=[fake_audio], emit=events.append, environ={})  # type: ignore[list-item]

    snap = ctrl.apply_update(UpdateRuntimeSettingsEvent(mic_privacy_mode="standby_gated"))
    assert snap.mic_privacy_mode == "standby_gated" and snap.mic_hardware_open is True and fake_audio.calls == ["standby_gated"]

    events.clear()
    snap_nokey = ctrl.apply_update(UpdateRuntimeSettingsEvent(live_mode_enabled=True))
    assert snap_nokey.live_mode_enabled is False
    assert any(isinstance(e, ActionResultEvent) and e.status == "rejected" for e in events)
    assert any(isinstance(e, StatusUpdateEvent) for e in events) and any(isinstance(e, RuntimeSettingsEvent) for e in events)

    ctrl_key = RuntimeSettingsController(daemon, audio_runner_ref=[fake_audio], emit=events.append, environ={"GEMINI_API_KEY": "test-paid-key"})  # type: ignore[list-item]
    snap_on = ctrl_key.apply_update(UpdateRuntimeSettingsEvent(live_mode_enabled=True))
    assert snap_on.live_mode_enabled is True and snap_on.active_brain == "gemini-4-live"
    assert ctrl_key.live_client is not None and ctrl_key.live_tool_bridge is not None

    res_ok = asyncio.run(ctrl_key.live_tool_bridge.handle_tool_call({"id": "c1", "name": "ping", "args": {}}))
    assert res_ok.executed is True and res_ok.ok is True
    daemon.control_plane.latch_hold("mouse_override", task_id="gemini-live")
    res_held = asyncio.run(ctrl_key.live_tool_bridge.handle_tool_call({"id": "c2", "name": "ping", "args": {}}))
    assert res_held.executed is False and res_held.reason_code == "held_by_user"

    snap_off = ctrl_key.apply_update(UpdateRuntimeSettingsEvent(live_mode_enabled=False))
    assert snap_off.live_mode_enabled is False and ctrl_key.live_tool_bridge is None


def test_ws_server_accepts_update_runtime_settings_and_broadcasts_on_connect() -> None:
    assert UpdateRuntimeSettingsEvent in CLIENT_EVENT_TYPES

    async def _run() -> None:
        received, tasks = [], set()
        daemon = HeadlessDaemon(dry_run=True)
        server_box: list[LoopbackWsServer] = []

        def _emit(evt: Any) -> None:
            if server_box:
                task = asyncio.create_task(server_box[0].broadcast(evt))
                tasks.add(task)
                task.add_done_callback(tasks.discard)

        ctrl = RuntimeSettingsController(daemon, emit=_emit, environ={})

        async def _on_evt(evt: Any) -> None:
            received.append(evt)
            if isinstance(evt, UpdateRuntimeSettingsEvent):
                ctrl.apply_update(evt)

        async with LoopbackWsServer(port=0, on_client_event=_on_evt, on_client_connect=ctrl.broadcast_runtime_settings) as srv:
            server_box.append(srv)
            async with websockets.connect(f"{srv.url}/events?token={srv.token}") as ws:
                first_env = WsEnvelope.model_validate_json(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert isinstance(first_env.event, RuntimeSettingsEvent)
                upd = WsEnvelope(seq=1, timestamp_ms=1000, event=UpdateRuntimeSettingsEvent(mic_privacy_mode="standby_gated"))
                await ws.send(upd.model_dump_json())
                second_env = WsEnvelope.model_validate_json(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert isinstance(second_env.event, RuntimeSettingsEvent)
                assert second_env.event.mic_privacy_mode == "standby_gated"
        assert any(isinstance(e, UpdateRuntimeSettingsEvent) for e in received)

    asyncio.run(_run())


def test_build_win_native_rpc_from_env() -> None:
    assert build_win_native_rpc_from_env({}) is None
    assert build_win_native_rpc_from_env({"OPENDIVE_NATIVE_RPC_URL": "http://192.168.1.5:9000", "OPENDIVE_NATIVE_RPC_TOKEN": "tok"}) is None
    client = build_win_native_rpc_from_env({"OPENDIVE_NATIVE_RPC_URL": "http://127.0.0.1:45123", "OPENDIVE_NATIVE_RPC_TOKEN": "secret-tok"})
    assert client is not None and client.base_url == "http://127.0.0.1:45123"


class _FakeWinRpc:
    def __init__(self, *, capture_res: NativeCaptureResult | None = None, uia_res: UiaSnapshotResult | None = None, raise_err: bool = False) -> None:
        self.capture_res, self.uia_res, self.raise_err = capture_res, uia_res, raise_err
        self.capture_calls, self.uia_calls = 0, 0

    def capture_window(self, hwnd: int | None = None, *, max_dim: int = 1280, jpeg_quality: float = 0.80) -> NativeCaptureResult:
        _ = (hwnd, max_dim, jpeg_quality)
        self.capture_calls += 1
        if self.raise_err:
            raise OSError("rpc down")
        assert self.capture_res is not None
        return self.capture_res

    def uia_snapshot(self, hwnd: int | None = None, *, max_nodes: int = 150) -> UiaSnapshotResult:
        _ = (hwnd, max_nodes)
        self.uia_calls += 1
        if self.raise_err:
            raise OSError("uia down")
        assert self.uia_res is not None
        return self.uia_res


def test_visual_executor_uses_win_native_rpc_capture_and_falls_back() -> None:
    fallback_calls = 0

    def _fallback(_bounds: ScreenRect | None) -> CapturedWindow:
        nonlocal fallback_calls
        fallback_calls += 1
        return CapturedWindow(image=Image.new("RGB", (32, 32), (1, 2, 3)), window_bounds=ScreenRect(x=0, y=0, width=32, height=32), backend="mss_fallback")

    rpc_ok = _FakeWinRpc(
        capture_res=NativeCaptureResult(
            ok=True, jpeg_bytes=_make_jpeg_bytes((10, 200, 30), (80, 60)), width=80, height=60,
            bounds=NativeCaptureBounds(10, 20, 80, 60), dpi_scale=1.5, backend="wgc",
        )
    )
    exec_ok = VisualActionExecutor(visual_planner=None, config=OpenDiveConfig(), capture_fn=_fallback, win_native_rpc=rpc_ok)  # type: ignore[arg-type]
    cap, img = exec_ok._capture_screen()
    assert rpc_ok.capture_calls == 1 and fallback_calls == 0 and cap.backend == "rust_wgc" and img.size == (80, 60)
    assert cap.window_bounds.x == 10.0 and cap.window_bounds.display_scale == 1.5

    rpc_err = _FakeWinRpc(capture_res=NativeCaptureResult(ok=False, reason_code="rpc_unavailable", error="down"))
    exec_fb = VisualActionExecutor(visual_planner=None, config=OpenDiveConfig(), capture_fn=_fallback, win_native_rpc=rpc_err)  # type: ignore[arg-type]
    cap_fb, _ = exec_fb._capture_screen()
    assert rpc_err.capture_calls == 1 and fallback_calls == 1 and cap_fb.backend == "mss_fallback"


def test_agent_loop_observe_uses_background_uia_snapshot_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _none(_self: Any) -> None:
        return None

    monkeypatch.setattr(LiveAgentLoop, "_ensure_ocu", _none)
    monkeypatch.setattr(LiveAgentLoop, "_ensure_playwright", _none)
    uia_nodes = (
        UiaNode(id="n1", name="Search", automation_id="SearchBox", control_type=50004, bounds=(10, 20, 200, 30), is_enabled=True, is_password=False, supports_value=True, supports_invoke=False, supports_legacy_value=True),
        UiaNode(id="n2", name="MyPassword123", automation_id="PwdBox", control_type=50004, bounds=(10, 60, 200, 30), is_enabled=True, is_password=True, supports_value=True, supports_invoke=False, supports_legacy_value=False),
    )
    rpc_ok = _FakeWinRpc(uia_res=UiaSnapshotResult(ok=True, hwnd=1234, nodes=uia_nodes))
    loop = LiveAgentLoop(config=OpenDiveConfig(), win_native_rpc=rpc_ok)  # type: ignore[arg-type]
    probe = ContextProbe(utterance="search docs", active_app="Notepad", active_window_title="Untitled")

    obs = asyncio.run(loop.observe(probe, mode=ExecutionMode.BACKGROUND))
    assert rpc_ok.uia_calls == 1 and obs.source == "ax" and len(obs.bounds) == 2
    assert "Search" in obs.snapshot.text and "MyPassword123" not in obs.snapshot.text and "[REDACTED]" in obs.snapshot.text

    obs_drive = asyncio.run(loop.observe(probe, mode=ExecutionMode.DRIVE))
    assert rpc_ok.uia_calls == 1 and obs_drive.source == "empty"

    rpc_fail = _FakeWinRpc(raise_err=True)
    loop_fb = LiveAgentLoop(config=OpenDiveConfig(), win_native_rpc=rpc_fail)  # type: ignore[arg-type]
    obs_fb = asyncio.run(loop_fb.observe(probe, mode=ExecutionMode.BACKGROUND))
    assert rpc_fail.uia_calls == 1 and obs_fb.source == "empty"
