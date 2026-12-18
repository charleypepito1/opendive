"""Isolated unit tests for v3.6.1 multi-frame planner wiring and zero-keylogging input watcher."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from typing import Any

import httpx
import pytest
from PIL import Image

from opendive_daemon.keyframe_ring import KeyframeRingBuffer
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp import mouse_guard as _mg
from opendive_mcp import mouse_hook as _mh
from opendive_mcp import temporal_vision as _tv
from opendive_mcp.codex_app_server import CodexAppServerClient
from opendive_mcp.fast_vision import gemini_native_url
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisionEndpoint, VisualPlannerClient
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


def _make_jpeg(size: tuple[int, int] = (1920, 1080), color: tuple[int, int, int] = (30, 50, 70)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _jpeg_size(raw: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(raw)) as img:
        return img.size


def _sample_frames(size: tuple[int, int] = (1920, 1080)) -> list[_tv.TemporalFrameSpec]:
    return [
        _tv.TemporalFrameSpec(_make_jpeg(size, (15, 25, 35)), 4.2, "browser_nav", "Chrome"),
        _tv.TemporalFrameSpec(_make_jpeg(size, (65, 75, 85)), 1.4, "mouse_up", "Chrome"),
        _tv.TemporalFrameSpec(_make_jpeg(size, (125, 135, 145)), 0.0, "key_esc", "Chrome", is_current=True),
    ]


def _gem_resp(text: str = '{"action":"done","text":"Saw 502 toast"}') -> httpx.Response:
    return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})


def _oai_resp(text: str = '{"action":"done","text":"Saw 502 toast"}') -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


async def _run_plan(ep: VisionEndpoint, resp_fn: Any, *, goal: str = "what error just flashed?", now_bytes: bytes, frames: Any) -> tuple[Any, dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    client = VisualPlannerClient(ep, transport=httpx.MockTransport(lambda r: (seen.append(json.loads(r.content)) or resp_fn())))
    try:
        out = await client.plan_visual_step(goal, screenshot_png=now_bytes, image_mime="image/jpeg", temporal_frames=frames)
    finally:
        await client.close()
    assert len(seen) == 1
    return out, seen[0]


@pytest.mark.asyncio
async def test_gemini_35_multiframe_planner_per_part_res_and_now_verbatim() -> None:
    now_bytes = _make_jpeg((1024, 1024), (240, 180, 40))
    ep = VisionEndpoint("gemini", "gemini-3.5-flash-lite", gemini_native_url("gemini-3.5-flash-lite"), "k", "gemini_native")
    out, body = await _run_plan(ep, _gem_resp, now_bytes=now_bytes, frames=_sample_frames())
    assert out.step.action == "done"
    imgs = [p for p in body["contents"][0]["parts"] if "inlineData" in p]
    assert len(imgs) == 3
    assert imgs[0]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_LOW"}
    assert imgs[1]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_LOW"}
    assert imgs[2]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_MEDIUM"}
    assert base64.b64decode(imgs[2]["inlineData"]["data"]) == now_bytes
    gen = body["generationConfig"]
    assert gen["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert "thinkingBudget" not in gen["thinkingConfig"] and "temperature" not in gen


@pytest.mark.asyncio
async def test_gemini_25_multiframe_planner_downscales_history_and_budget_zero() -> None:
    now_bytes = _make_jpeg((1024, 1024), (90, 190, 90))
    ep = VisionEndpoint("gemini", "gemini-2.5-flash-lite", gemini_native_url("gemini-2.5-flash-lite"), "k", "gemini_native")
    _, body = await _run_plan(ep, _gem_resp, goal="what changed?", now_bytes=now_bytes, frames=_sample_frames((1920, 1080)))
    imgs = [p for p in body["contents"][0]["parts"] if "inlineData" in p]
    assert len(imgs) == 3 and all("mediaResolution" not in p for p in imgs)
    assert max(_jpeg_size(base64.b64decode(imgs[0]["inlineData"]["data"]))) <= 768
    assert max(_jpeg_size(base64.b64decode(imgs[1]["inlineData"]["data"]))) <= 768
    assert base64.b64decode(imgs[2]["inlineData"]["data"]) == now_bytes
    gen = body["generationConfig"]
    assert gen["thinkingConfig"] == {"thinkingBudget": 0} and "thinkingLevel" not in gen["thinkingConfig"]


@pytest.mark.asyncio
async def test_openai_gpt61_terra_multiframe_chat_completions() -> None:
    now_bytes = _make_jpeg((1024, 1024), (210, 120, 60))
    ep = VisionEndpoint("openai", "gpt-6.1-terra", "https://api.openai.com/v1/chat/completions", "sk", "openai")
    out, body = await _run_plan(ep, _oai_resp, now_bytes=now_bytes, frames=_sample_frames((1920, 1080)))
    assert out.step.action == "done" and body["reasoning_effort"] == "none"
    content = body["messages"][1]["content"]
    imgs = [b for b in content if b["type"] == "image_url"]
    txts = [b["text"] for b in content if b["type"] == "text"]
    assert len(imgs) == 3
    assert any("[HISTORY T-2" in t for t in txts) and any("[HISTORY T-1" in t for t in txts) and any("[CURRENT SCREEN NOW" in t for t in txts)
    assert imgs[0]["image_url"]["detail"] == "low" and imgs[1]["image_url"]["detail"] == "low" and imgs[2]["image_url"]["detail"] == "high"
    for hist in imgs[:2]:
        w, h = _jpeg_size(base64.b64decode(hist["image_url"]["url"].split(",", 1)[1]))
        assert w <= 768 and h <= 432
    assert base64.b64decode(imgs[2]["image_url"]["url"].split(",", 1)[1]) == now_bytes


@pytest.mark.asyncio
async def test_openrouter_and_ollama_multiframe_chat_completions() -> None:
    now_bytes = _make_jpeg((640, 360), (40, 80, 160))
    for ep, expect_think in (
        (VisionEndpoint("openrouter", "openai/gpt-6.1-terra", "https://openrouter.ai/api/v1/chat/completions", "or", "openai"), None),
        (VisionEndpoint("ollama", "qwen3-vl:8b", "http://127.0.0.1:11434/v1/chat/completions", None, "ollama", disable_thinking=True), False),
    ):
        _, body = await _run_plan(ep, _oai_resp, goal="what changed?", now_bytes=now_bytes, frames=_sample_frames((1280, 720)))
        imgs = [b for b in body["messages"][1]["content"] if b["type"] == "image_url"]
        assert len(imgs) == 3 and imgs[0]["image_url"]["detail"] == "low" and imgs[2]["image_url"]["detail"] == "high"
        if expect_think is not None:
            assert body["think"] is expect_think


@pytest.mark.asyncio
async def test_codex_cli_multiframe_passes_extra_input_items(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeCodex:
        async def run_visual_turn(self, **kwargs: Any) -> str:
            calls.append(kwargs)
            return '{"action":"done","text":"Codex saw history"}'

    monkeypatch.setattr("opendive_mcp.visual_planner.get_shared_codex_client", lambda _u: _FakeCodex())
    client = VisualPlannerClient(VisionEndpoint("chatgpt", "gpt-6.1-terra", "/usr/local/bin/codex", None, "codex_cli"))
    out = await client.plan_visual_step("what just flashed?", screenshot_png=_make_jpeg((1024, 1024)), image_mime="image/jpeg", temporal_frames=_sample_frames((1920, 1080)))
    extra = calls[0]["extra_input_items"]
    assert out.step.action == "done" and len(extra) == 5
    assert "[HISTORY T-2" in extra[0]["text"] and extra[1]["type"] == "image"
    assert "[HISTORY T-1" in extra[2]["text"] and extra[3]["type"] == "image"
    assert extra[4]["text"] == "[CURRENT SCREEN NOW | 0.0s | CLICKABLE TARGETS ON THIS FRAME ONLY]"
    for idx in (1, 3):
        w, h = _jpeg_size(base64.b64decode(extra[idx]["url"].split(",", 1)[1]))
        assert w <= 768 and h <= 432


@pytest.mark.asyncio
async def test_codex_app_server_run_visual_turn_prepends_extra_input_items() -> None:
    client, sent = CodexAppServerClient("fake-codex"), []

    async def _noop_start(*, timeout_s: float = 20.0) -> None:
        _ = timeout_s

    async def _fake_req(method: str, params: dict[str, Any], *, timeout_s: float = 30.0) -> Any:
        _ = timeout_s
        sent.append((method, params))
        if method == "thread/start":
            return {"thread": {"id": "thr-1"}}
        if method == "turn/start":
            q = client._threads["thr-1"]
            q.put_nowait({"method": "item/completed", "params": {"threadId": "thr-1", "item": {"type": "agentMessage", "text": '{"action":"done"}'}}})
            q.put_nowait({"method": "turn/completed", "params": {"threadId": "thr-1"}})
        return {}

    client.start, client.request = _noop_start, _fake_req  # type: ignore[method-assign]
    extra = _tv.build_codex_multiframe_history_items(_sample_frames((1280, 720)))
    res = await client.run_visual_turn(model="gpt-6.1-terra", system_prompt="s", user_prompt="what changed?", image_bytes=_make_jpeg((640, 360)), extra_input_items=extra)
    turn_input = next(p["input"] for m, p in sent if m == "turn/start")
    assert res == '{"action":"done"}' and len(turn_input) == len(extra) + 2
    assert turn_input[: len(extra)] == extra and turn_input[-2]["type"] == "image" and turn_input[-1]["text"] == "what changed?"


@pytest.mark.asyncio
async def test_single_frame_preserves_existing_behavior_across_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    now_bytes, seen_cdx = _make_jpeg((640, 360), (20, 40, 60)), []
    _, gem_body = await _run_plan(VisionEndpoint("gemini", "gemini-3.5-flash-lite", gemini_native_url("gemini-3.5-flash-lite"), "k", "gemini_native"), _gem_resp, goal="click save", now_bytes=now_bytes, frames=None)
    _, oai_body = await _run_plan(VisionEndpoint("openai", "gpt-6.1-terra", "https://api.openai.com/v1/chat/completions", "sk", "openai"), _oai_resp, goal="click save", now_bytes=now_bytes, frames=None)

    class _StrictCodex:
        async def run_visual_turn(self, *, model: str, system_prompt: str, user_prompt: str, image_bytes: bytes, image_mime: str = "image/jpeg", timeout_s: float = 30.0) -> str:
            seen_cdx.append((model, image_bytes, image_mime))
            return '{"action":"done"}'

    monkeypatch.setattr("opendive_mcp.visual_planner.get_shared_codex_client", lambda _u: _StrictCodex())
    await VisualPlannerClient(VisionEndpoint("chatgpt", "gpt-6.1-terra", "/usr/bin/codex", None, "codex_cli")).plan_visual_step("click save", screenshot_png=now_bytes, image_mime="image/jpeg", temporal_frames=None)
    assert sum("inlineData" in p for p in gem_body["contents"][0]["parts"]) == 1
    assert sum(b["type"] == "image_url" for b in oai_body["messages"][1]["content"]) == 1
    assert len(seen_cdx) == 1 and seen_cdx[0][1] == now_bytes


def test_multiframe_helpers_now_downscale_and_single_frame_codex_empty() -> None:
    frames = _sample_frames((1920, 1080))
    imgs = [b for b in _tv.build_openai_chat_multiframe_content(frames, "inspect") if b["type"] == "image_url"]
    assert _jpeg_size(base64.b64decode(imgs[2]["image_url"]["url"].split(",", 1)[1])) == (1280, 720)
    assert _tv.build_codex_multiframe_history_items([frames[2]]) == []


@pytest.mark.asyncio
async def test_visual_action_executor_real_planner_fr_ca_temporal_sends_3_frames_over_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    ring, now, captured = KeyframeRingBuffer(capacity=6), time.monotonic(), []
    for col, age, trig in [((20, 20, 20), 4.5, "browser_nav"), ((180, 30, 30), 2.0, "mouse_up"), ((25, 25, 25), 0.3, "key_esc")]:
        ring.push(Image.new("RGB", (640, 360), col), trigger_event=trig, app_id="Chrome", timestamp=now - age, force=True)

    ep = VisionEndpoint("gemini", "gemini-3.5-flash-lite", gemini_native_url("gemini-3.5-flash-lite"), "k", "gemini_native")
    planner = VisualPlannerClient(ep, transport=httpx.MockTransport(lambda r: (captured.append(json.loads(r.content)) or _gem_resp('{"action":"done","text":"Erreur 502"}'))))
    cap = CapturedWindow(image=Image.new("RGB", (640, 360), (25, 25, 25)), window_bounds=ScreenRect(x=0.0, y=0.0, width=640.0, height=360.0, display_scale=1.0), backend="test")
    ex = VisualActionExecutor(visual_planner=planner, config=OpenDiveConfig(), capture_fn=lambda _: cap, keyframe_ring=ring, max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0)
    assert ex._supports_temporal_frames is True
    try:
        res = await ex.run("c'était quoi l'erreur tantôt?", ContextProbe(utterance="c'était quoi l'erreur tantôt?", active_app="Chrome"), max_steps=2)
    finally:
        await planner.close()

    imgs = [p for p in captured[0]["contents"][0]["parts"] if "inlineData" in p]
    assert res.status == "ok" and len(imgs) == 3
    assert imgs[0]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_LOW"} and imgs[2]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_MEDIUM"}


def test_watcher_mouse_up_from_win32_ll_buttons_and_injected_flags() -> None:
    for msg in (_mh.WM_LBUTTONUP, _mh.WM_RBUTTONUP, _mh.WM_MBUTTONUP):
        assert _mh.watcher_mouse_up_from_win32_ll(wparam=msg, flags=0, extra_info=0) == (True, False)
        assert _mh.watcher_mouse_up_from_win32_ll(wparam=msg, flags=_mg.LLMHF_INJECTED, extra_info=0) == (True, True)
        assert _mh.watcher_mouse_up_from_win32_ll(wparam=msg, flags=0, extra_info=_mg.OPENDIVE_SYNTHETIC_EVENT_TAG) == (True, True)
    assert _mh.watcher_mouse_up_from_win32_ll(wparam=_mh.WM_MOUSEMOVE, flags=0, extra_info=0) is None
    assert _mh.watcher_mouse_up_from_win32_ll(wparam=0x0201, flags=0, extra_info=0) is None


def test_watcher_key_from_win32_ll_allowlist_and_zero_keylogging() -> None:
    expected = [(0x1B, "esc"), (0x0D, "enter"), (0x09, "tab"), (0x7A, "f11"), (0x21, "pageup"), (0x22, "pagedown"), (0xB3, "mediaplaypause"), (0x46, "f")]
    for vk, tok in expected:
        assert _mh.watcher_key_from_win32_ll(wparam=_mh.WM_KEYUP, vk_code=vk, flags=0) == (tok, False)
    assert _mh.watcher_key_from_win32_ll(wparam=_mh.WM_SYSKEYUP, vk_code=0x0D, flags=_mg.LLKHF_INJECTED) == ("enter", True)
    assert _mh.watcher_key_from_win32_ll(wparam=_mh.WM_KEYDOWN, vk_code=_mh.VK_ESCAPE, flags=0) is None
    for ch in ("A", "P", "S", "L", "T", "W", "K", "Z", "0", "5", "9"):
        assert _mh.watcher_key_from_win32_ll(wparam=_mh.WM_KEYUP, vk_code=ord(ch), flags=0) is None


def test_watcher_key_from_win32_ll_modifier_nav_chords_only_with_modifier() -> None:
    for vk, tok in ((0x4C, "l"), (0x54, "t"), (0x57, "w"), (0x4B, "k")):
        assert _mh.watcher_key_from_win32_ll(wparam=_mh.WM_KEYUP, vk_code=vk, flags=0) is None
        assert _mh.watcher_key_from_win32_ll(wparam=_mh.WM_KEYUP, vk_code=vk, flags=0, modifiers=frozenset({"alt"})) is None
        assert _mh.watcher_key_from_win32_ll(wparam=_mh.WM_KEYUP, vk_code=vk, flags=0, modifiers=frozenset({"ctrl"})) == (tok, False)
        assert _mh.watcher_key_from_win32_ll(wparam=_mh.WM_KEYUP, vk_code=vk, flags=0, modifiers=frozenset({"cmd"})) == (tok, False)
    assert _mh.watcher_key_from_win32_ll(wparam=_mh.WM_KEYUP, vk_code=ord("A"), flags=0, modifiers=frozenset({"ctrl"})) is None


def test_live_input_guard_dispatch_loop_delivers_watcher_callbacks_off_thread() -> None:
    aborts, mouse_ev, key_ev = [], [], []
    guard = _mg.PhysicalOverrideGuard(on_abort=aborts.append)
    live = _mh.LiveInputGuard(
        guard,
        on_watcher_mouse_up=lambda inj: mouse_ev.append((inj, threading.get_ident())),
        on_watcher_key_event=lambda tok, mods, inj: key_ev.append((tok, mods, inj, threading.get_ident())),
    )
    main_tid, t = threading.get_ident(), threading.Thread(target=live._run_dispatch_loop, daemon=True)
    t.start()
    for item in [("watcher_mouse_up", False), ("watcher_mouse_up", (True, True)), ("watcher_key", ("f", frozenset(), False)), ("watcher_key", ("l", frozenset({"ctrl"}), False)), None]:
        live._event_q.put(item)
    t.join(timeout=2.0)

    assert not t.is_alive() and aborts == [] and guard.active is False
    assert [m[0] for m in mouse_ev] == [False, True] and all(m[1] != main_tid for m in mouse_ev)
    assert [(k[0], k[1], k[2]) for k in key_ev] == [("f", frozenset(), False), ("l", frozenset({"ctrl"}), False)]
    assert all(k[3] != main_tid for k in key_ev)
