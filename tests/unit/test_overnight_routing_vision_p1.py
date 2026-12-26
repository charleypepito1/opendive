"""Regression unit tests for Wave 2C Audit A P1/P2 fixes (F06-F12)."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image

from opendive_daemon import agent_backends
from opendive_daemon.agent_backends import ObservationSnapshot, resolve_vlm_endpoint, run_qa_turn
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.browser_bridge import BrowserBridgeServer
from opendive_daemon.desktop_gbuffer import DesktopGBuffer
from opendive_daemon.direct_hit_resolver import DirectHitResolver, parse_direct_click_intent
from opendive_daemon.form_executor import try_resolve_command_form
from opendive_daemon.headless_dispatch import _is_screen_qa_utterance
from opendive_daemon.overlay_prefs_voice import parse_overlay_pref_command
from opendive_daemon.v37_runtime_wiring import try_direct_hit_stage
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.ax_pruner import prune_ax_snapshot
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import (
    VisionEndpoint,
    VisualPlannerClient,
    VisualPlanOutcome,
    VisualPlanStep,
    _parse_visual_steps_json,
    resolve_vision_planner_endpoint,
)
from opendive_os.base import ActiveWindowInfo, AdapterResult
from opendive_os.native_ocr import OcrElement
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig, SafetyConfig
from opendive_protocol.events import ScreenRect
from opendive_protocol.overlay_prefs import OverlayPrefs
from opendive_router.command_form_filler import CommandFormFiller

_BOUNDS = ScreenRect(x=0.0, y=0.0, width=640.0, height=360.0)


def _cap(rgb: tuple[int, int, int]) -> CapturedWindow:
    return CapturedWindow(image=Image.new("RGB", (640, 360), rgb), window_bounds=_BOUNDS, backend="stub")


class _FocusSwitchAdapter:
    def __init__(self, app: str = "PowerShell", title: str = "Windows PowerShell") -> None:
        self.app, self.title = app, title
        self.focused: list[str] = []
        self.opened_urls: list[str] = []
        self.typed: list[str] = []

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo("windows", "desktop", self.app, self.title)

    def focus_app(self, app_name: str) -> AdapterResult:
        self.focused.append(app_name)
        self.app = self.title = app_name
        return AdapterResult(ok=True, code="ok", message=f"Focused {app_name}")

    def open_url(self, url: str) -> AdapterResult:
        self.opened_urls.append(url)
        return AdapterResult(ok=True, code="ok", message=f"Opened {url}")

    def inject_text(self, text: str) -> AdapterResult:
        self.typed.append(text)
        return AdapterResult(ok=True, code="ok", message="typed")


# --- F06: Cross-app focus invalidates speculative_capture & updates probe/expected_app ---


def test_f06_cross_app_direct_hit_miss_clears_speculative_capture_and_keeps_vision_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    adapter = _FocusSwitchAdapter(app="PowerShell", title="PowerShell")
    gbuf = DesktopGBuffer()
    gbuf.update_from_sources(app_id="PowerShell", window_title="PowerShell", ocr_elements=[OcrElement("PS>", 20, 20, 40, 20)])

    seen_apps: list[str] = []
    step_plan = [VisualPlanStep(action="click", x=500.0, y=500.0, label="Play"), VisualPlanStep(action="done", text="Started game")]

    class _TwoStepPlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan_visual_step(self, _goal: str, *, active_app: str = "", **_: Any) -> VisualPlanOutcome:
            seen_apps.append(active_app)
            step = step_plan[min(self.calls, len(step_plan) - 1)]
            self.calls += 1
            return VisualPlanOutcome(step=step, provider="stub", model="m", latency_ms=1.0)

    ps_frame, gfn_a, gfn_b = _cap((220, 20, 20)), _cap((20, 200, 20)), _cap((20, 20, 220))
    cap_calls = 0

    def _live_capture(_rect: Any = None) -> CapturedWindow:
        nonlocal cap_calls
        cap_calls += 1
        return gfn_a if cap_calls == 1 else gfn_b

    monkeypatch.setattr("opendive_daemon.visual_executor.capture_active_window_ram", _live_capture)
    monkeypatch.setattr("opendive_daemon.visual_executor.click_point", lambda *_, **__: AdapterResult(ok=True, code="ok", message="clicked"))

    loop = LiveAgentLoop(config=OpenDiveConfig(), adapter=adapter, desktop_gbuffer=gbuf, visual_planner=_TwoStepPlanner())  # type: ignore[arg-type]
    loop.speculative_capture.start_prefetch(lambda: ps_frame, loop.config, app_name="PowerShell")
    time.sleep(0.05)

    res = asyncio.run(loop.run_task("click Play on GeForce NOW", ContextProbe(utterance="click Play on GeForce NOW", active_app="PowerShell")))
    assert adapter.focused == ["GeForce NOW"]
    assert res.status == "ok" and "Paused - you switched" not in res.message
    assert cap_calls >= 2 and seen_apps and seen_apps[0] == "GeForce NOW"


# --- F07: DirectHitResolver keyboard key guard ---


@pytest.mark.parametrize(
    "utterance",
    [
        "press enter", "press return", "press escape", "press esc", "press tab",
        "hit space", "hit spacebar", "press backspace", "press delete", "press up",
        "press page down", "press f1", "press f11", "press f12",
        "press ctrl+v", "press alt+tab", "press cmd+w", "press shift+tab", "appuie sur enter",
    ],
)
def test_f07_direct_hit_rejects_keyboard_key_press_commands(utterance: str) -> None:
    assert parse_direct_click_intent(utterance) is None


def test_f07_direct_hit_still_accepts_ui_buttons_and_explicit_click() -> None:
    play_btn = parse_direct_click_intent("press the Play button")
    assert play_btn is not None and play_btn.action == "click" and play_btn.target_text == "Play"
    click_enter = parse_direct_click_intent("click Enter")
    assert click_enter is not None and click_enter.action == "click" and click_enter.target_text == "Enter"
    quoted = parse_direct_click_intent('press "Enter"')
    assert quoted is not None and quoted.action == "click" and quoted.target_text == "Enter"


# --- F08: overlay_prefs_voice generic noun guard & 115% rounding ---


@pytest.mark.parametrize(
    "utterance",
    [
        "put a dot here", "move the card to the left", "hide labels", "show tags",
        "hide badges", "move the bar to the top", "make the bar bigger",
        "hide the popup", "move the notification to the top", "hide cursor", "faster animations",
    ],
)
def test_f08_overlay_prefs_ignores_generic_app_nouns_without_self_qualifier(utterance: str) -> None:
    assert parse_overlay_pref_command(utterance, OverlayPrefs(), pointer_xy=(500.0, 400.0)) is None


def test_f08_overlay_prefs_self_qualified_and_115_percent_rounding() -> None:
    base = OverlayPrefs()
    here = parse_overlay_pref_command("put your HUD here", base, pointer_xy=(500.0, 400.0))
    assert here is not None and here[0].hud_anchor == "custom"
    dot = parse_overlay_pref_command("turn into a dot", base)
    assert dot is not None and dot[0].hud_form == "dot"
    lbl = parse_overlay_pref_command("hide action labels", base)
    assert lbl is not None and lbl[0].show_action_labels is False
    bigger = parse_overlay_pref_command("make the HUD bigger", base)
    assert bigger is not None and bigger[0].hud_scale == 1.15 and "115%" in bigger[1] and "114%" not in bigger[1]


# --- F09: Critical-path latency fixes ---


def test_f09_fast_browser_goal_skips_rpc_on_non_matching_and_generic_targets() -> None:
    bridge = BrowserBridgeServer(port=0, pairing_token="tok-" + "a" * 32)
    bridge._client = object()  # type: ignore[assignment]
    called: list[str] = []

    async def _spy_call(method: str, *_: Any, **__: Any) -> dict[str, Any]:
        called.append(method)
        return {"ok": True}

    bridge.call = _spy_call  # type: ignore[method-assign]
    probe = ContextProbe(utterance="drag the slider", active_app="Brave Browser", active_url="https://youtube.com")
    for utt in ("drag the slider", "open that video", "click the link", "play the first video"):
        assert asyncio.run(bridge.try_fast_browser_goal(utt, probe, safety=SafetyConfig())) is None
    assert called == []


def test_f09_command1_resolves_v_planner_before_direct_hit_and_skips_sys1_for_visual_verbs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ep = VisionEndpoint("gemini", "gemini-helium", "https://example.invalid", "k", "gemini_native")
    v_client = VisualPlannerClient(ep)
    seen_sys1: list[Any] = []

    async def _spy_direct_hit(*_: Any, system1_planner: Any = None, **__: Any) -> tuple[Any, Any]:
        seen_sys1.append(system1_planner)
        return (agent_backends.AgentRunResult(status="ok", message="done", tier=agent_backends.ExecutionTier.TIER1_5), None)

    monkeypatch.setattr("opendive_daemon.agent_loop.build_visual_planner_client", lambda *_, **__: v_client)
    monkeypatch.setattr("opendive_daemon.v37_runtime_wiring.try_direct_hit_stage", _spy_direct_hit)
    gbuf = DesktopGBuffer()
    gbuf.update_from_sources(app_id="Code", uia_nodes=[{"id": "u1", "label": "Run", "role": "button", "bounds": (10, 10, 50, 20)}])
    loop = LiveAgentLoop(config=OpenDiveConfig(), desktop_gbuffer=gbuf)
    res = asyncio.run(loop.run_task("press escape", ContextProbe(utterance="press escape", active_app="Code")))
    assert res.status == "ok" and seen_sys1 == [v_client]

    plan_called = False

    class _SpySys1:
        async def plan(self, *_: Any, **__: Any) -> Any:
            nonlocal plan_called
            plan_called = True
            return None

    low_gbuf = DesktopGBuffer()
    low_gbuf.update_from_sources(app_id="Paint", ocr_elements=[OcrElement("Brush", 10, 10, 40, 20)])
    out_draw, _ = asyncio.run(
        try_direct_hit_stage(
            "draw a circle", ContextProbe(utterance="draw a circle", active_app="Paint"),
            gbuffer=low_gbuf, resolver=DirectHitResolver(), config=OpenDiveConfig(),
            system1_planner=_SpySys1(),  # type: ignore[arg-type]
        )
    )
    assert out_draw is None and plan_called is False


def test_f09_concurrent_local_discovery_and_bridge_context_fetch() -> None:
    async def _slow_local_handler(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.06)
        return httpx.Response(200, json={"data": [{"id": "qwen3-1.7b"}]}) if req.url.port == 8080 else httpx.Response(503)

    filler = CommandFormFiller(transport=httpx.MockTransport(_slow_local_handler), env={})
    t0 = time.perf_counter()
    backend = asyncio.run(filler._discover_local())
    assert backend is not None and backend.model == "qwen3-1.7b" and (time.perf_counter() - t0) < 0.15

    class _ConcurrentBridge:
        is_connected = True

        def __init__(self) -> None:
            self.in_flight = 0
            self.peak_in_flight = 0

        async def call(self, method: str, *_: Any, **__: Any) -> dict[str, Any]:
            assert method == "list_tabs"
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
            try:
                await asyncio.sleep(0.12)
                return {"tabs": [{"id": 1, "title": "YouTube", "url": "https://youtube.com"}]}
            finally:
                self.in_flight -= 1

        async def dom_snapshot(self, *_: Any, **__: Any) -> dict[str, Any]:
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
            try:
                await asyncio.sleep(0.12)
                return {"elements": [{"ref": 1, "text": "Home"}]}
            finally:
                self.in_flight -= 1

    bridge = _ConcurrentBridge()
    t1 = time.perf_counter()
    form, _ = asyncio.run(
        try_resolve_command_form(
            "click Home", probe=ContextProbe(utterance="click Home", active_app="Brave Browser", active_url="https://youtube.com"),
            browser_bridge=bridge, adapter=None, safety=SafetyConfig(), dry_run=True,  # type: ignore[arg-type]
        )
    )
    assert form is not None and bridge.peak_in_flight == 2 and (time.perf_counter() - t1) < 0.23


# --- F10: Vision parser resilience, Gemini MAX_TOKENS/401, override fallback, trailing done after recrop ---


def test_f10_visual_parser_fences_nulls_and_integral_amount() -> None:
    fenced = '```json\n{"action":"click","x":500,"y":500,"options":null,"label":null,"reasoning":null}\n```'
    steps = _parse_visual_steps_json(fenced)
    assert len(steps) == 1 and steps[0].action == "click" and steps[0].options == [] and steps[0].label == ""
    assert _parse_visual_steps_json('{"action":"scroll","direction":"down","amount":360.0}')[0].amount == 360
    with pytest.raises(ValueError):
        _parse_visual_steps_json('prefix {"action":"done"}')
    with pytest.raises(ValueError):
        _parse_visual_steps_json('{"action":"done"} trailing')


def test_f10_gemini_max_tokens_retry_401_fast_fail_and_ollama_json_format(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def _max_tokens_handler(req: httpx.Request) -> httpx.Response:
        calls.append(json.loads(req.content))
        if len(calls) == 1:
            return httpx.Response(200, json={"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": '{"action":"click","x":50'}]}}]})
        return httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"action":"done","text":"ok"}'}]}}]})

    ep = VisionEndpoint("gemini", "gemini-2.5-flash-lite", "https://example.invalid/m1", "k", "gemini_native", escalation_model="gemini-3-flash")
    out = asyncio.run(VisualPlannerClient(ep, transport=httpx.MockTransport(_max_tokens_handler)).plan_visual_step("finish", screenshot_png=b"png"))
    assert out.step.action == "done" and len(calls) == 2 and calls[1]["generationConfig"]["maxOutputTokens"] == 2048

    auth_calls = 0

    def _auth_fail(_req: httpx.Request) -> httpx.Response:
        nonlocal auth_calls
        auth_calls += 1
        return httpx.Response(401, text="bad key")

    with pytest.raises(RuntimeError, match="401"):
        asyncio.run(VisualPlannerClient(ep, transport=httpx.MockTransport(_auth_fail)).plan_visual_step("finish", screenshot_png=b"png"))
    assert auth_calls == 1

    ollama_payloads: list[dict[str, Any]] = []

    def _ollama_handler(req: httpx.Request) -> httpx.Response:
        ollama_payloads.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"action":"done","text":"ok"}'}}]})

    ollama_ep = VisionEndpoint("ollama", "qwen3-vl", "http://127.0.0.1:11434/v1/chat/completions", None, "ollama")
    assert asyncio.run(VisualPlannerClient(ollama_ep, transport=httpx.MockTransport(_ollama_handler)).plan_visual_step("finish", screenshot_png=b"png")).step.action == "done"
    assert ollama_payloads[0]["format"] == "json"

    monkeypatch.setattr("opendive_mcp.visual_planner.find_codex_binary", lambda: None)
    resolved = resolve_vision_planner_endpoint(OpenDiveConfig(), env={"OPENDIVE_VISION_MODEL": "gemini:gemini-helium", "OPENAI_API_KEY": "sk-test"}, probe_local=False)
    assert resolved is not None and resolved.provider == "openai" and ":" not in resolved.model


def test_f10_trailing_done_honored_immediately_after_successful_recrop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    outer_calls = 0

    class _RecropPlanner:
        async def plan_visual_step(self, _goal: str, *, history: list[str], **_: Any) -> VisualPlanOutcome:
            nonlocal outer_calls
            if any("recrop" in h.lower() for h in history):
                return VisualPlanOutcome(step=VisualPlanStep(action="click", x=500.0, y=500.0, label="Target"), provider="stub", model="m", latency_ms=1.0)
            outer_calls += 1
            batch = (VisualPlanStep(action="click", x=500.0, y=500.0, label="Target"), VisualPlanStep(action="done", text="Clicked after recrop"))
            return VisualPlanOutcome(step=batch[0], steps=batch, provider="stub", model="m", latency_ms=1.0)

    frames, idx = [_cap((30, 30, 30)), _cap((30, 30, 30)), _cap((230, 230, 230))], 0

    def _cap_seq(_r: Any = None) -> CapturedWindow:
        nonlocal idx
        out = frames[min(idx, len(frames) - 1)]
        idx += 1
        return out

    ex = VisualActionExecutor(
        visual_planner=_RecropPlanner(), config=OpenDiveConfig(), capture_fn=_cap_seq,  # type: ignore[arg-type]
        action_runner=lambda *_, **__: (True, "clicked"), batch_delay_s=0.0, step_delay_s=0.0,
    )
    res = asyncio.run(ex.run("click Target", ContextProbe(utterance="click Target", active_app="Safari"), max_steps=3))
    assert res.status == "ok" and res.message == "Clicked after recrop" and outer_calls == 1


# --- F11: Blindfold inside Vision multi-step batches and open_url / focus_app ---


def test_f11_vision_blocks_sensitive_open_url_and_mid_batch_blindfold_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    adapter = _FocusSwitchAdapter(app="Safari", title="Docs")
    gbuf = DesktopGBuffer()
    gbuf.update_from_sources(app_id="Safari", ocr_elements=[OcrElement("Docs", 10, 10, 40, 20)])

    class _BatchPlanner:
        def __init__(self, steps: tuple[VisualPlanStep, ...]) -> None:
            self._steps = steps

        async def plan_visual_step(self, *_: Any, **__: Any) -> VisualPlanOutcome:
            return VisualPlanOutcome(step=self._steps[0], steps=self._steps, provider="stub", model="m", latency_ms=1.0)

    ex_url = VisualActionExecutor(
        visual_planner=_BatchPlanner((VisualPlanStep(action="open_url", text="https://chase.com/login"),)),  # type: ignore[arg-type]
        config=OpenDiveConfig(), adapter=adapter, desktop_gbuffer=gbuf, capture_fn=lambda _r: _cap((40, 40, 40)),  # type: ignore[arg-type]
        batch_delay_s=0.0, step_delay_s=0.0,
    )
    res_url = asyncio.run(ex_url.run("open bank", ContextProbe(utterance="open bank", active_app="Safari"), max_steps=1))
    assert res_url.status == "blocked" and "blindfold" in res_url.message.lower()
    assert adapter.opened_urls == [] and gbuf.snapshot().elements == ()

    def _click_switches_to_1password(step: VisualPlanStep, **_: Any) -> tuple[bool, str]:
        if step.action == "click":
            adapter.app, adapter.title = "1Password", "1Password Vault"
            return (True, "clicked Sign In")
        adapter.inject_text(step.text or "")
        return (True, "typed")

    ex_batch = VisualActionExecutor(
        visual_planner=_BatchPlanner((VisualPlanStep(action="click", x=500.0, y=500.0, label="Sign In"), VisualPlanStep(action="type", text="super-secret"))),  # type: ignore[arg-type]
        config=OpenDiveConfig(), adapter=adapter, capture_fn=lambda _r: _cap((50, 50, 50)),  # type: ignore[arg-type]
        action_runner=_click_switches_to_1password, batch_delay_s=0.0, step_delay_s=0.0,
    )
    res_batch = asyncio.run(ex_batch.run("sign in", ContextProbe(utterance="sign in", active_app="Safari"), max_steps=1))
    assert res_batch.status == "blocked" and "sensitive_app_blindfold" in res_batch.message and adapter.typed == []


# --- F12: Spoken action guard on _is_screen_qa_utterance & consistent Q&A VLM + redactor ---


def test_f12_screen_qa_guard_vlm_priority_and_redacted_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    for action_utt in ("read the video description", "read the comments", "check what's in the comments and scroll down", "where is the Play button and click it"):
        assert _is_screen_qa_utterance(action_utt) is False
    for qa_utt in ("what is on my screen?", "summarize this page"):
        assert _is_screen_qa_utterance(qa_utt) is True

    monkeypatch.setattr("opendive_mcp.visual_planner.find_codex_binary", lambda: None)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "OPENDIVE_VISION_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "free-key")
    monkeypatch.setenv("GEMINI_PAID_API_KEY", "paid-key")
    monkeypatch.setenv("OPENDIVE_VISION_MODEL", "gemini:gemini-helium")
    vlm = resolve_vlm_endpoint(OpenDiveConfig())
    assert vlm is not None and vlm[1] == "gemini-helium" and vlm[3] == "paid-key" and vlm[4] == "gemini_native"

    redacted_called, rpc_called = False, False

    class _FakeRedactor:
        ready = True

        def redact_image(self, _img: Image.Image) -> Any:
            nonlocal redacted_called
            redacted_called = True
            return SimpleNamespace(applied=True, image=Image.new("RGB", (64, 64), (10, 200, 10)))

    def _fake_win_rpc(rpc: Any, _cfg: Any) -> CapturedWindow | None:
        nonlocal rpc_called
        if rpc is not None:
            rpc_called = True
            return _cap((90, 90, 90))
        return None

    async def _fake_qa_call(**kwargs: Any) -> str:
        assert kwargs.get("png_bytes")
        return "Screen shows green box."

    monkeypatch.setattr(agent_backends, "capture_via_win_rpc", _fake_win_rpc)
    monkeypatch.setattr(agent_backends, "call_text_or_vision_qa", _fake_qa_call)
    res = asyncio.run(
        run_qa_turn(
            "what is on screen?", ContextProbe(utterance="what is on screen?", active_app="Notes"),
            ObservationSnapshot(source="empty", snapshot=prune_ax_snapshot("")), config=OpenDiveConfig(),
            planner_fn=lambda: None, qa_engine=None, emit=lambda _e: None,  # type: ignore[arg-type,return-value]
            win_native_rpc=object(), visual_redactor=_FakeRedactor(),
        )
    )
    assert res.status == "ok" and rpc_called is True and redacted_called is True
