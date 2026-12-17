"""Unit tests for Phase 0 fixes: headless split, Playwright MCP, persistent loop, STT worker, Q&A/Guide, routing."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest
from PIL import Image

from opendive_audio.finalizer_worker import SttFinalizerWorker, UtteranceResult
from opendive_audio.speech_branch import SpeechBranch
from opendive_daemon import agent_backends
from opendive_daemon.agent_backends import (
    ObservationSnapshot,
    dispatch_mcp_step,
    find_guide_highlight_target,
    run_qa_turn,
)
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.dispatch_helpers import get_daemon_loop, run_coro_sync, shutdown_daemon_loop
from opendive_daemon.headless import HeadlessDaemon
from opendive_mcp.ax_pruner import prune_ax_snapshot
from opendive_mcp.ocu_client import OcuActionResult
from opendive_mcp.planner_llm import PlannerLlmClient, PlannerStep
from opendive_mcp.playwright_client import PlaywrightClient
from opendive_mcp.qa_steer import QA_SYSTEM_PROMPT, ScreenQaEngine
from opendive_mcp.supervisor import McpCallResult, McpError, McpRpcError, McpToolInfo
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_os.base import ActiveWindowInfo, AdapterResult, AppEntry, OSAdapter
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    ActionResultEvent,
    DaemonState,
    ExecutionMode,
    ExecutionTier,
    OverlayHighlightEvent,
    ScreenRect,
    TriggerSource,
)
from opendive_router import match_fastpath, match_parametric, match_tier0
from opendive_router.tier0_fastpath import find_fuzzy_launch_ties


class _RecordingAdapter(OSAdapter):
    os_name: Any = "darwin"

    def __init__(self, apps: list[AppEntry] | None = None) -> None:
        self._apps, self.calls = list(apps or []), []

    def detect_session_type(self) -> str: return "aqua"
    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(os_name="darwin", session_type="aqua", app_name="Notes", window_title="Doc")
    def list_installed_apps(self) -> list[AppEntry]: return list(self._apps)
    def _rec(self, name: str, arg: Any) -> AdapterResult:
        self.calls.append((name, arg))
        return AdapterResult(ok=True, code="ok", message="ok")
    def open_app(self, app_name_or_path: str) -> AdapterResult: return self._rec("open_app", app_name_or_path)
    def focus_app(self, app_name: str) -> AdapterResult: return self._rec("focus_app", app_name)
    def open_url(self, url: str) -> AdapterResult: return self._rec("open_url", url)
    def media_control(self, command: Any) -> AdapterResult: return self._rec("media_control", command)
    def volume_control(self, command: Any, level: int | None = None) -> AdapterResult: return self._rec("volume_control", (command, level))
    def window_manage(self, command: Any, target: str | None = None) -> AdapterResult: return self._rec("window_manage", (command, target))
    def clipboard_read(self) -> AdapterResult: return AdapterResult(ok=True, code="ok", message="")
    def clipboard_write(self, text: str) -> AdapterResult: return AdapterResult(ok=True, code="ok", message=text)
    def inject_text(self, text: str) -> AdapterResult: return AdapterResult(ok=True, code="ok", message=text)


def test_strip_goodbye_modality_gated_preserves_typed_and_cli_literals() -> None:
    adapter = _RecordingAdapter()
    daemon = HeadlessDaemon(OpenDiveConfig(), adapter=adapter)

    out_typed = daemon.on_utterance("search YouTube for Dido Thank You", TriggerSource.TYPED)
    assert out_typed.status == "executed"
    assert adapter.calls[-1] == ("open_url", "https://www.youtube.com/results?search_query=Dido+Thank+You")

    out_cli = daemon.on_utterance("search YouTube for Dido Thank You", TriggerSource.CLI)
    assert out_cli.status == "executed"
    assert adapter.calls[-1] == ("open_url", "https://www.youtube.com/results?search_query=Dido+Thank+You")

    # Voice triggers still strip trailing "thank you" / "thanks" goodbye cues.
    out_voice = daemon.on_utterance("mute, thank you.", TriggerSource.VOICE)
    assert out_voice.status == "executed" and adapter.calls[-1][0] == "volume_control"

    out_hotkey = daemon.on_utterance("volume up thanks!", TriggerSource.HOTKEY)
    assert out_hotkey.status == "executed" and adapter.calls[-1][0] == "volume_control"


class _FakeSupervisor:
    def __init__(self, tools: list[McpToolInfo], result: McpCallResult | Exception) -> None:
        self._tools, self._result = tools, result
        self.calls: list[tuple[str, dict[str, Any] | None]] = []
        self.is_running = True

    async def start(self) -> dict[str, Any]:
        return {}

    async def stop(self) -> None:
        self.is_running = False

    async def ping(self) -> bool:
        return True

    async def list_tools(self) -> list[McpToolInfo]:
        return list(self._tools)

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None, **_: Any) -> McpCallResult:
        self.calls.append((name, arguments))
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


@pytest.mark.asyncio
async def test_playwright_client_schema_negotiation_and_error_handling() -> None:
    sup_target = _FakeSupervisor(
        tools=[McpToolInfo("browser_click", input_schema={"properties": {"target": {"type": "string"}}})],
        result=McpCallResult(content=[{"type": "text", "text": "clicked"}]),
    )
    pw_target = PlaywrightClient(supervisor=sup_target)  # type: ignore[arg-type]
    await pw_target.click("e42", element="Submit")
    assert sup_target.calls[-1] == ("browser_click", {"target": "e42"})
    await pw_target.hover("e9", element="Menu")
    assert sup_target.calls[-1] == ("browser_hover", {"target": "e9", "element": "Menu"})

    sup_ref = _FakeSupervisor(
        tools=[
            McpToolInfo(
                "browser_type",
                input_schema={"properties": {"ref": {"type": "string"}, "element": {"type": "string"}}},
            )
        ],
        result=McpCallResult(content=[{"type": "text", "text": "typed"}]),
    )
    pw_ref = PlaywrightClient(supervisor=sup_ref)  # type: ignore[arg-type]
    await pw_ref.type_text("e7", "hello", submit=True, element="Search")
    assert sup_ref.calls[-1] == ("browser_type", {"ref": "e7", "text": "hello", "submit": True, "element": "Search"})

    sup_err = _FakeSupervisor(
        tools=[], result=McpCallResult(content=[{"type": "text", "text": "Target closed"}], is_error=True)
    )
    with pytest.raises(McpError, match="Target closed"):
        await PlaywrightClient(supervisor=sup_err).snapshot()  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_dispatch_mcp_step_reports_truthful_playwright_and_ocu_failures() -> None:
    snap = prune_ax_snapshot('  - button "Submit" [ref=e1] bounds=(10,10,80,30)')
    obs = ObservationSnapshot(source="dom", snapshot=snap, bounds=[])
    probe = ContextProbe(utterance="click submit", active_app="Chrome")

    pw_err = PlaywrightClient(
        supervisor=_FakeSupervisor(  # type: ignore[arg-type]
            tools=[], result=McpCallResult(content=[{"type": "text", "text": "Element e1 not found"}], is_error=True)
        )
    )
    for step in (
        PlannerStep(action="click", target_ref="#1"),
        PlannerStep(action="type", target_ref="#1", text="hi"),
        PlannerStep(action="navigate", text="https://example.com"),
    ):
        ok, msg, _ = await dispatch_mcp_step(step, probe, obs, ExecutionMode.BACKGROUND, ocu=None, playwright=pw_err)
        assert ok is False and "Element e1 not found" in msg

    pw_rpc = PlaywrightClient(supervisor=_FakeSupervisor(tools=[], result=McpRpcError(-32000, "Stale ref")))  # type: ignore[arg-type]
    ok_rpc, msg_rpc, _ = await dispatch_mcp_step(
        PlannerStep(action="click", target_ref="#1"), probe, obs, ExecutionMode.BACKGROUND, ocu=None, playwright=pw_rpc
    )
    assert ok_rpc is False and "Stale ref" in msg_rpc

    class _FailingOcu:
        async def act(self, *_: Any, **__: Any) -> OcuActionResult:
            return OcuActionResult(
                raw=McpCallResult(content=[{"type": "text", "text": "AX error"}], is_error=True),
                ok=True, text="AX error",
            )

    ok_ocu, msg_ocu, _ = await dispatch_mcp_step(
        PlannerStep(action="click", target_ref="#1"), probe, ObservationSnapshot(source="ax", snapshot=snap),
        ExecutionMode.BACKGROUND, ocu=_FailingOcu(), playwright=None,  # type: ignore[arg-type]
    )
    assert ok_ocu is False and "AX error" in msg_ocu


def test_persistent_daemon_loop_survives_across_turns_and_handles_reentrancy() -> None:
    shutdown_daemon_loop()
    try:
        async def _get_loop_id() -> int:
            return id(asyncio.get_running_loop())

        id1, id2 = run_coro_sync(_get_loop_id()), run_coro_sync(_get_loop_id())
        assert id1 == id2 == id(get_daemon_loop())

        q: asyncio.Queue[str] | None = None
        worker_task: asyncio.Task[None] | None = None

        async def _start_worker() -> None:
            nonlocal q, worker_task
            q = asyncio.Queue()

            async def _echo_loop() -> None:
                assert q is not None
                item = await q.get()
                q.task_done()
                await q.put(f"pong:{item}")

            worker_task = asyncio.create_task(_echo_loop())

        async def _talk_to_worker() -> str:
            assert q is not None and worker_task is not None and not worker_task.done()
            await q.put("ping")
            await worker_task
            return await q.get()

        run_coro_sync(_start_worker())
        assert run_coro_sync(_talk_to_worker()) == "pong:ping"

        async def _from_external_loop() -> int:
            return run_coro_sync(_get_loop_id())

        assert asyncio.run(_from_external_loop()) == id1

        async def _reentrant() -> str:
            async def _inner() -> str:
                return "reentrant-ok"

            return run_coro_sync(_inner())

        assert run_coro_sync(_reentrant()) == "reentrant-ok"
    finally:
        shutdown_daemon_loop()


class _SeqVad:
    def __init__(self, probs: list[float]) -> None:
        self._probs = list(probs)

    def reset(self) -> None:
        return None

    def process_chunk(self, _chunk: np.ndarray) -> float:
        return self._probs.pop(0) if self._probs else 0.0


class _SlowTranscriber:
    def __init__(self, text: str, delay_s: float = 0.12) -> None:
        self.text, self.delay_s = text, delay_s
        self.finalize_thread_id: int | None = None
        self.last_debug = ""

    def set_keyterms(self, terms: Any) -> None:
        _ = terms

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        _ = (chunk, sample_rate)

    def finalize_stream(self) -> tuple[str, float]:
        self.finalize_thread_id = threading.get_ident()
        time.sleep(self.delay_s)
        return (self.text, self.delay_s * 1000.0)

    def stop(self) -> None:
        return None


def test_stt_finalizer_worker_non_blocking_and_bounded_drop() -> None:
    received: list[UtteranceResult] = []
    worker = SttFinalizerWorker(on_utterance=received.append, max_pending=2)
    try:
        gate = threading.Event()

        def _wait_first() -> tuple[str, float]:
            gate.wait(1.0)
            return ("first", 10.0)

        worker.submit(_wait_first)
        time.sleep(0.02)
        worker.submit(lambda: ("dropped", 5.0))
        worker.submit(lambda: ("kept-1", 5.0))
        worker.submit(lambda: ("kept-2", 5.0))
        assert worker.dropped_count == 1
        gate.set()
        assert worker.drain(timeout_s=2.0) is True
        assert [u.text for u in received] == ["first", "kept-1", "kept-2"]
    finally:
        worker.stop()


def test_audio_runner_decouples_slow_stt_finalization_from_pump() -> None:
    adapter = _RecordingAdapter()
    daemon = HeadlessDaemon(OpenDiveConfig(), adapter=adapter)
    slow = _SlowTranscriber("mute", delay_s=0.12)
    branch = SpeechBranch(
        vad=_SeqVad([0.9, 0.9, 0.0, 0.0]),  # type: ignore[arg-type]
        transcriber=slow, silence_chunks_for_turn_check=2, enable_noise_escape=False,
    )
    runner = AudioPipelineRunner(daemon, speech_branch=branch, enable_earcons=False, async_finalize=True)
    try:
        daemon.fsm.arm(TriggerSource.HOTKEY, reason="hotkey")
        runner.reset_arm_timer()
        frame, zeros = np.full(160, 500, dtype=np.int16), np.zeros(160, dtype=np.int16)
        caller_tid = threading.get_ident()
        t0 = time.perf_counter()
        for _ in range(13):
            runner.process_frame_pair(frame, zeros)
        assert (time.perf_counter() - t0) * 1000.0 < 80.0
        assert runner.finalizer_worker is not None and runner.finalizer_worker.drain(timeout_s=2.0) is True
        deadline = time.monotonic() + 2.0
        while not adapter.calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert slow.finalize_thread_id is not None and slow.finalize_thread_id != caller_tid
        assert adapter.calls and adapter.calls[0][0] == "volume_control"
        assert daemon.fsm.state == DaemonState.IDLE
    finally:
        runner.stop()


class _SpyPlanner(PlannerLlmClient):
    def __init__(self, sink: list[list[Mapping[str, Any]]]) -> None:
        super().__init__(OpenDiveConfig())
        self._sink = sink

    async def chat_completion(
        self, messages: Sequence[Mapping[str, Any]], *, max_tokens: int = 256,
        temperature: float = 0.0, response_format_json: bool = False,
    ) -> tuple[str, str, str, list[dict[str, Any]]]:
        _ = (max_tokens, temperature, response_format_json)
        self._sink.append(list(messages))
        return ("There is a New Note button.", "stub", "stub", [])


@pytest.mark.asyncio
async def test_screen_qa_turn_passes_correct_system_and_user_prompts_and_vision_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_msgs: list[list[Mapping[str, Any]]] = []
    monkeypatch.setattr(agent_backends, "resolve_vlm_endpoint", lambda: None)
    snap = prune_ax_snapshot(
        {"role": "window", "name": "Notes", "children": [{"role": "button", "name": "New Note", "ref": "b1"}]}
    )
    events: list[Any] = []
    res = await run_qa_turn(
        "What buttons are visible?", ContextProbe(utterance="What buttons are visible?", active_app="Notes"),
        ObservationSnapshot(source="ax", snapshot=snap),
        config=OpenDiveConfig(), planner_fn=lambda: _SpyPlanner(captured_msgs), qa_engine=None, emit=events.append,
    )
    assert res.status == "ok" and res.qa_event is not None and res.qa_event.source == "ax"
    assert captured_msgs[0][0]["content"] == QA_SYSTEM_PROMPT
    assert "What buttons are visible?" in str(captured_msgs[0][1]["content"])
    assert "<untrusted_ui_state>" in str(captured_msgs[0][1]["content"])

    vision_calls: list[tuple[str, int]] = []

    async def _fake_vlm_call(**kwargs: Any) -> str:
        vision_calls.append((str(kwargs["user_prompt"]), len(kwargs.get("png_bytes") or b"")))
        return "The chart is blue."

    monkeypatch.setattr(
        agent_backends, "resolve_vlm_endpoint",
        lambda: ("openai", "gpt-6.1-terra", "https://api.openai.com/v1/chat/completions", "sk-test", "openai"),
    )
    monkeypatch.setattr(agent_backends, "call_text_or_vision_qa", _fake_vlm_call)
    fake_cap = CapturedWindow(
        image=Image.new("RGB", (32, 32), (0, 0, 255)),
        window_bounds=ScreenRect(x=0, y=0, width=32, height=32), backend="test",
    )
    vis_res = await run_qa_turn(
        "What color is the chart?", ContextProbe(utterance="What color?", active_app="Preview"),
        ObservationSnapshot(source="empty", snapshot=prune_ax_snapshot("")),
        config=OpenDiveConfig(), planner_fn=lambda: _SpyPlanner(captured_msgs), qa_engine=None,
        emit=events.append, capture_provider=lambda _p: fake_cap,
    )
    assert vis_res.status == "ok" and vis_res.qa_event is not None and vis_res.qa_event.source == "vision"
    assert vision_calls and vision_calls[0][0] == "What color is the chart?" and vision_calls[0][1] > 0


@pytest.mark.asyncio
async def test_guide_mode_matches_target_element_and_never_blindly_pulses_bounds_zero() -> None:
    snap = prune_ax_snapshot({
        "role": "window", "name": "Notes",
        "children": [
            {"role": "button", "name": "New Note", "ref": "b1", "bounds": {"x": 100, "y": 50, "width": 80, "height": 30}},
            {"role": "button", "name": "Delete Account", "ref": "b2", "bounds": {"x": 220, "y": 50, "width": 110, "height": 30}},
            {"role": "textbox", "name": "Search", "ref": "t1", "bounds": {"x": 10, "y": 10, "width": 200, "height": 28}},
        ],
    })
    obs = ObservationSnapshot(
        source="ax", snapshot=snap, bounds=[e.bounds for e in snap.elements.values() if e.bounds is not None]
    )
    qa = ScreenQaEngine(ax_provider=lambda _p: snap.text, text_llm=lambda _q, _c, _s: "Look at the highlighted item.")

    search_events: list[Any] = []
    await run_qa_turn(
        "where is the search box?", ContextProbe(utterance="where is the search box?", active_app="Notes"), obs,
        config=OpenDiveConfig(), planner_fn=lambda: PlannerLlmClient(OpenDiveConfig()),
        qa_engine=qa, emit=search_events.append, guide_highlight=True,
    )
    highlights = [e for e in search_events if isinstance(e, OverlayHighlightEvent)]
    assert len(highlights) == 1 and highlights[0].bounds.x == 10.0 and highlights[0].label == "Search"

    miss_events: list[Any] = []
    await run_qa_turn(
        "how do I export to PDF?", ContextProbe(utterance="how do I export to PDF?", active_app="Notes"), obs,
        config=OpenDiveConfig(), planner_fn=lambda: PlannerLlmClient(OpenDiveConfig()),
        qa_engine=qa, emit=miss_events.append, guide_highlight=True,
    )
    assert [e for e in miss_events if isinstance(e, OverlayHighlightEvent)] == []
    assert find_guide_highlight_target("where is the export button?", obs) is None


@pytest.mark.parametrize(
    "utterance",
    ["please set volume to 40%", "could you set the volume to 40%", "can you set volume to 40%?", "hey opendive, set volume to 40%"],
)
def test_polite_prefix_set_volume_matches_tier15(utterance: str) -> None:
    plan = match_parametric(utterance)
    assert plan is not None and plan.tier == ExecutionTier.TIER1_5
    assert plan.steps[0].params == {"command": "set", "level": 40}
    assert match_fastpath("please set volume to 40% and open chrome") is None


def test_tier0_rejects_short_fuzzy_queries_and_surfaces_fuzzy_ties() -> None:
    apps = [
        AppEntry(name="Mail", path="/System/Applications/Mail.app"),
        AppEntry(name="Android Studio", path="/Applications/Android Studio.app"),
        AppEntry(name="Visual Studio Code", path="/Applications/Visual Studio Code.app"),
    ]
    assert match_tier0("open AI", apps=apps) is None
    exact_ai = match_tier0("open AI", apps=[*apps, AppEntry(name="AI", path="/Applications/AI.app")])
    assert exact_ai is not None and exact_ai.steps[0].target == "AI"
    assert match_tier0("open studio", apps=apps) is None
    assert {name for name, _ in find_fuzzy_launch_ties("open studio", apps=apps)} == {"Android Studio", "Visual Studio Code"}

    adapter = _RecordingAdapter(apps=apps)
    events: list[Any] = []
    daemon = HeadlessDaemon(OpenDiveConfig(), adapter=adapter, apps=apps, on_event=events.append)
    out = daemon.on_utterance("open studio", TriggerSource.TYPED)
    assert out.status == "rejected" and "Android Studio" in out.message and "Visual Studio Code" in out.message
    assert adapter.calls == []
    assert any(isinstance(e, ActionResultEvent) and "Android Studio" in e.message for e in events)
