"""Tests for incremental SSE JSON step parsing and early streaming action execution."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from PIL import Image

from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.streaming_actions import (
    IncrementalStepParser,
    StreamedStepChunk,
    gemini_sse_url,
    stream_gemini_native_steps,
)
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisionEndpoint, VisualPlanOutcome, VisualPlanStep
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


def test_incremental_step_parser_emits_step1_before_step2_arrives() -> None:
    parser = IncrementalStepParser(step_model=VisualPlanStep)
    # Chunk 1: opens array and closes step 1 (including braces/quotes inside text!).
    chunk1 = '```json\n[{"action":"type","x":500,"y":200,"text":"hello {world} \\"ok\\"","label":"Search"}'
    steps1 = parser.feed(chunk1)
    assert len(steps1) == 1
    assert steps1[0].action == "type" and steps1[0].text == 'hello {world} "ok"'

    # Chunk 2: partial step 2 (not closed yet -> emits nothing).
    assert parser.feed(', {"action":"click","x":600,"y":') == []

    # Chunk 3: closes step 2 and step 3.
    steps23 = parser.feed('200,"label":"Go"}, {"action":"done","text":"Searched"}]\n```')
    assert [s.action for s in steps23] == ["click", "done"]
    assert parser.emitted_count == 3


def test_incremental_step_parser_enforces_max_4_steps() -> None:
    parser = IncrementalStepParser(step_model=VisualPlanStep)
    valid4 = "[" + ",".join('{"action":"wait"}' for _ in range(4))
    assert len(parser.feed(valid4)) == 4
    with pytest.raises(ValueError, match="Exceeded maximum"):
        parser.feed(',{"action":"wait"}]')


def test_gemini_sse_url_conversion() -> None:
    assert gemini_sse_url(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-helium:generateContent"
    ) == "https://generativelanguage.googleapis.com/v1beta/models/gemini-helium:streamGenerateContent?alt=sse"


@pytest.mark.asyncio
async def test_stream_gemini_native_steps_parses_sse_deltas() -> None:
    chunks = [
        '[{"action":"open_url","text":"https://example.com"}',
        ', {"action":"click","x":500,"y":500,"label":"Start"}]',
    ]
    sse_lines = "".join(
        f"data: {json.dumps({'candidates': [{'content': {'parts': [{'text': c}]}}]})}\n\n"
        for c in chunks
    )

    def _handler(req: httpx.Request) -> httpx.Response:
        assert ":streamGenerateContent" in str(req.url) and "alt=sse" in str(req.url)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_lines.encode("utf-8"))

    ep = VisionEndpoint(
        provider="gemini",
        model="gemini-helium",
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-helium:generateContent",
        api_key="test-key",
        wire_format="gemini_native",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        got = [
            item
            async for item in stream_gemini_native_steps(
                client,
                endpoint=ep,
                system_prompt="sys",
                user_prompt="user",
                screenshot_bytes=b"\x89PNG\r\n\x1a\n",
                image_mime="image/png",
                step_model=VisualPlanStep,
            )
        ]
    assert [g.step.action for g in got] == ["open_url", "click"]
    assert got[0].index == 0 and got[1].index == 1


@pytest.mark.asyncio
async def test_streaming_executor_fires_step1_while_step2_is_still_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove early execution overlap: Step 1 executes BEFORE Step 2 finishes streaming."""
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    events_log: list[tuple[str, float]] = []
    t0 = time.perf_counter()

    class _StreamingPlanner:
        async def plan_visual_steps_stream(self, _goal: str, **_kw: Any) -> AsyncIterator[StreamedStepChunk[VisualPlanStep]]:
            await asyncio.sleep(0.02)
            events_log.append(("stream_emit_1", time.perf_counter() - t0))
            yield StreamedStepChunk(
                step=VisualPlanStep(action="click", x=400, y=300, label="Search Box"),
                index=0, provider="gemini", model="gemini-helium", elapsed_ms=20.0,
            )
            # Simulate Step 2 still generating on the server for 140 ms!
            await asyncio.sleep(0.14)
            events_log.append(("stream_emit_2", time.perf_counter() - t0))
            yield StreamedStepChunk(
                step=VisualPlanStep(action="done", text="Done early"),
                index=1, provider="gemini", model="gemini-helium", elapsed_ms=160.0,
            )

        async def plan_visual_step(self, *_a: Any, **_kw: Any) -> VisualPlanOutcome:
            raise AssertionError("Should use streaming path")

    frame_i = [0]

    def _cap(_r: ScreenRect | None) -> CapturedWindow:
        v = (frame_i[0] * 80) % 240
        frame_i[0] += 1
        return CapturedWindow(image=Image.new("RGB", (800, 600), (v, 40, 80)), window_bounds=ScreenRect(x=0.0, y=0.0, width=800.0, height=600.0), backend="test")

    def _runner(step: VisualPlanStep, **_kw: Any) -> tuple[bool, str]:
        events_log.append((f"exec_{step.action}", time.perf_counter() - t0))
        return (True, f"ran {step.action}")

    ex = VisualActionExecutor(
        visual_planner=_StreamingPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=_cap,
        action_runner=_runner,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = await ex.run("click search", ContextProbe(utterance="click search", active_app="Safari"), max_steps=3)
    assert res.status == "ok"
    times = dict(events_log)
    # Step 1 MUST execute BEFORE Step 2 even arrives from the SSE stream!
    assert times["exec_click"] < times["stream_emit_2"]
    assert ex.last_stream_stats["steps"] == 2.0


@pytest.mark.asyncio
async def test_streaming_cancels_producer_immediately_on_red_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """If Step 1 hits a RED Send gate, trailing streamed Step 2 is cancelled and never executes."""
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    step2_emitted = [False]
    executed: list[str] = []

    class _RedStreamingPlanner:
        async def plan_visual_steps_stream(self, _goal: str, **_kw: Any) -> AsyncIterator[StreamedStepChunk[VisualPlanStep]]:
            yield StreamedStepChunk(
                step=VisualPlanStep(action="click", x=500, y=500, label="Send"),
                index=0, provider="gemini", model="gemini-helium", elapsed_ms=10.0,
            )
            await asyncio.sleep(0.25)
            step2_emitted[0] = True
            yield StreamedStepChunk(
                step=VisualPlanStep(action="click", x=520, y=520, label="Confirm"),
                index=1, provider="gemini", model="gemini-helium", elapsed_ms=260.0,
            )

        async def plan_visual_step(self, *_a: Any, **_kw: Any) -> VisualPlanOutcome:
            raise AssertionError("Should not fall back")

    ex = VisualActionExecutor(
        visual_planner=_RedStreamingPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _r: CapturedWindow(image=Image.new("RGB", (800, 600), (20, 20, 20)), window_bounds=ScreenRect(x=0.0, y=0.0, width=800.0, height=600.0), backend="test"),
        action_runner=lambda s, **_kw: (executed.append(s.label) or True, s.label),
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = await ex.run("send email", ContextProbe(utterance="send email", active_app="Mail"), max_steps=3)
    assert res.status == "needs_confirmation"
    assert executed == []
    assert step2_emitted[0] is False
