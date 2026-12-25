"""Unit tests for Local Vision Layer-1 (qwen3-vl / gemma4) -> Cloud Layer-2 (Gemini Helium) cascade."""

from __future__ import annotations

from typing import Any

import pytest

from opendive_mcp import byom as _byom
from opendive_mcp import cascading_vision as cv
from opendive_mcp.visual_planner import (
    VisionEndpoint,
    VisualPlannerClient,
    VisualPlanOutcome,
    VisualPlanStep,
)


def test_resolve_local_vision_endpoint_ranks_qwen3_vl_and_ignores_text_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_rt = _byom.LocalRuntimeInfo(
        runtime="ollama",
        base_url="http://127.0.0.1:11434",
        chat_url="http://127.0.0.1:11434/v1/chat/completions",
        reachable=True,
        models=("qwen3:1.7b", "nomic-embed-text", "gemma4:e2b", "qwen3-vl:4b", "llava:7b"),
    )
    monkeypatch.setattr(_byom, "probe_local_runtimes", lambda **_kw: [fake_rt])

    ep = cv.resolve_local_vision_endpoint(env={})
    assert ep is not None
    assert ep.provider == "ollama" and ep.model == "qwen3-vl:4b" and ep.wire_format == "ollama"

    # Opt-out env disables Layer-1 cleanly.
    assert cv.resolve_local_vision_endpoint(env={"OPENDIVE_LOCAL_VISION_L1": "0"}) is None


@pytest.mark.asyncio
async def test_cascading_vision_uses_l1_when_confident_and_escalates_to_l2_on_miss_or_uncertainty() -> None:
    class _StubClient(VisualPlannerClient):
        def __init__(self, ep: VisionEndpoint, handler: Any) -> None:
            super().__init__(ep)
            self._handler = handler
            self.calls = 0

        async def plan_visual_step(self, goal: str, **kw: Any) -> VisualPlanOutcome:
            self.calls += 1
            return self._handler(goal, kw)

    l1_ep = VisionEndpoint("ollama", "qwen3-vl:2b", "http://127.0.0.1:11434/v1/chat/completions", None, "ollama")
    l2_ep = VisionEndpoint("gemini", "gemini-helium", "https://generativelanguage.googleapis.com/v1beta/models/gemini-helium:generateContent", "gm-key", "gemini_native")

    l1_mode = "click"

    def _l1_handler(goal: str, _kw: dict[str, Any]) -> VisualPlanOutcome:
        if l1_mode == "click":
            s = VisualPlanStep(action="click", x=420.0, y=510.0, label="Launch Anyway")
            return VisualPlanOutcome(step=s, steps=(s,), provider="ollama", model="qwen3-vl:2b", latency_ms=280.0)
        if l1_mode == "ask_user":
            s = VisualPlanStep(action="ask_user", text="Which button?")
            return VisualPlanOutcome(step=s, steps=(s,), provider="ollama", model="qwen3-vl:2b", latency_ms=220.0)
        if l1_mode == "false_done":
            s = VisualPlanStep(action="done", text="Done")
            return VisualPlanOutcome(step=s, steps=(s,), provider="ollama", model="qwen3-vl:2b", latency_ms=200.0)
        if l1_mode == "missing_xy":
            s = VisualPlanStep(action="click", label="Launch Anyway")
            return VisualPlanOutcome(step=s, steps=(s,), provider="ollama", model="qwen3-vl:2b", latency_ms=200.0)
        raise RuntimeError("ollama timeout")

    def _l2_handler(goal: str, _kw: dict[str, Any]) -> VisualPlanOutcome:
        s = VisualPlanStep(action="click", x=430.0, y=515.0, label=f"Helium:{goal}")
        return VisualPlanOutcome(step=s, steps=(s,), provider="gemini", model="gemini-helium", latency_ms=750.0)

    l1 = _StubClient(l1_ep, _l1_handler)
    l2 = _StubClient(l2_ep, _l2_handler)
    cascade = cv.CascadingVisualPlannerClient(l1, l2)

    # 1. Confident L1 click stays 100% local ($0 cloud calls!).
    out1 = await cascade.plan_visual_step("click launch anyway", screenshot_png=b"jpg")
    assert out1.provider == "ollama" and out1.model == "qwen3-vl:2b"
    assert l1.calls == 1 and l2.calls == 0

    # 2. L1 ask_user / false step-1 done / missing coords / error all auto-escalate to L2 Helium!
    for mode in ("ask_user", "false_done", "missing_xy", "error"):
        l1_mode = mode
        out = await cascade.plan_visual_step("click launch anyway", screenshot_png=b"jpg")
        assert out.provider == "gemini" and out.model == "gemini-helium"
    assert l2.calls == 4

    # 3. After a ChangeGate miss ("[NO visual change]"), bypass L1 straight to L2 Helium!
    l1_mode = "click"
    l1_before = l1.calls
    out_retry = await cascade.plan_visual_step(
        "click launch anyway",
        screenshot_png=b"jpg",
        history=["click Launch Anyway [NO visual change - click may have missed]"],
    )
    assert out_retry.provider == "gemini" and l1.calls == l1_before


def test_build_visual_planner_client_returns_cascade_when_both_exist(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_rt = _byom.LocalRuntimeInfo(
        runtime="ollama",
        base_url="http://127.0.0.1:11434",
        chat_url="http://127.0.0.1:11434/v1/chat/completions",
        reachable=True,
        models=("qwen3-vl:2b",),
    )
    monkeypatch.setattr(_byom, "probe_local_runtimes", lambda **_kw: [fake_rt])
    monkeypatch.setattr("opendive_mcp.visual_planner.find_codex_binary", lambda: None)

    client = cv.build_visual_planner_client(env={"GEMINI_API_KEY": "gm-key", "OPENDIVE_VISION_MODEL": "gemini:gemini-helium"})
    assert isinstance(client, cv.CascadingVisualPlannerClient)
    assert client.local_client.endpoint.model == "qwen3-vl:2b"
    assert client.cloud_client.endpoint.model == "gemini-helium"
