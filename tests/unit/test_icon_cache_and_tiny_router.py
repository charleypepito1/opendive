"""Unit tests for Light/Dark-invariant IconCache and TinyRouterRuntime integration."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw

from opendive_daemon.desktop_gbuffer import DesktopGBuffer, GBufferElement
from opendive_daemon.icon_cache import (
    IconCacheStore,
    match_icon_in_image,
    maybe_learn_verified_icon_click,
)
from opendive_daemon.tiny_router_runtime import (
    TinyRouterDecision,
    TinyRouterRuntime,
    _extract_pre_grammar_probs,
    discover_tiny_router_gguf,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig


def _draw_toolbar(dark: bool, *, duplicate: bool = False) -> Image.Image:
    bg = 18 if dark else 242
    fg = 235 if dark else 24
    img = Image.new("RGB", (640, 200), (bg, bg, bg))
    d = ImageDraw.Draw(img)
    # Icon 1 (Play triangle inside rounded rect) around (120, 60)
    d.rectangle((104, 44, 136, 76), outline=(fg, fg, fg), width=2)
    d.polygon([(115, 52), (115, 68), (129, 60)], fill=(fg, fg, fg))
    # Distractor 2 (Circle + cross) around (240, 60)
    d.ellipse((224, 44, 256, 76), outline=(fg, fg, fg), width=2)
    d.line((232, 60, 248, 60), fill=(fg, fg, fg), width=2)
    # Distractor 3 (Hamburger menu) around (360, 60)
    for y in (50, 60, 70):
        d.line((346, y, 374, y), fill=(fg, fg, fg), width=2)
    if duplicate:
        d.rectangle((144, 44, 176, 76), outline=(fg, fg, fg), width=2)
        d.polygon([(155, 52), (155, 68), (169, 60)], fill=(fg, fg, fg))
    return img


def test_icon_cache_survives_light_to_dark_inversion_and_dpi_scaling(tmp_path: Path) -> None:
    store = IconCacheStore(db_path=tmp_path / "icons.sqlite")
    light_img = _draw_toolbar(dark=False)
    entry = store.save_patch(
        app_id="Brave Browser",
        label="YouTube Play",
        screen_img=light_img,
        click_xy=(120.0, 60.0),
    )
    assert entry is not None

    # Test on inverted DARK MODE image scaled 1.25x!
    dark_img = _draw_toolbar(dark=True)
    dark_125 = dark_img.resize((800, 250), Image.Resampling.BILINEAR)
    res = match_icon_in_image(dark_125, entry, scales=(1.0, 1.25, 1.5))
    assert res.matched is True, f"Expected match under Dark+1.25x, got {res}"
    assert abs(res.center_xy[0] - 150.0) <= 3.0
    assert abs(res.center_xy[1] - 75.0) <= 3.0
    assert res.score >= 0.62
    assert res.margin >= 0.18


def test_icon_cache_rejects_duplicates_and_respects_blindfold(tmp_path: Path) -> None:
    store = IconCacheStore(db_path=tmp_path / "icons.sqlite")
    light_img = _draw_toolbar(dark=False)
    assert store.save_patch(app_id="1Password", label="unlock", screen_img=light_img, click_xy=(120.0, 60.0), blindfold_active=True) is None
    assert store.list_for_app("1Password") == []

    entry = store.save_patch(app_id="Brave Browser", label="play_icon", screen_img=light_img, click_xy=(120.0, 60.0))
    assert entry is not None
    # Two identical icons inside the ROI must fail the peak-to-sidelobe margin gate!
    dup_dark = _draw_toolbar(dark=True, duplicate=True)
    res_dup = match_icon_in_image(dup_dark, entry, scales=(1.0,))
    assert res_dup.matched is False

    # Unlabeled click helper skips clicks that already fall inside a DOM/OCR text box.
    covered = maybe_learn_verified_icon_click(
        store,
        app_id="Brave Browser",
        label="History",
        before_img=light_img,
        logical_xy=(120.0, 60.0),
        window_bounds=None,
        gbuffer_elements=(GBufferElement(id="e1", label="History", role="link", source="dom", bounds=(100.0, 40.0, 60.0, 40.0)),),
    )
    assert covered is None


def test_discover_tiny_router_gguf_and_pre_grammar_probs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENDIVE_TINY_ROUTER_GGUF", raising=False)
    f = tmp_path / "opendive-qwen3-0.6b-v2.gguf"
    f.write_bytes(b"gguf")
    assert discover_tiny_router_gguf(tmp_path) == f

    body = {
        "completion_probabilities": [
            {"token": '{"a":"', "logprob": -0.01},
            {
                "token": "click",
                "logprob": math.log(0.97),
                "top_logprobs": [{"token": "click", "logprob": math.log(0.97)}, {"token": "vis", "logprob": math.log(0.02)}],
            },
            {"token": '","', "logprob": -0.01},
            {"token": "r", "logprob": -0.01},
            {"token": '":"', "logprob": -0.01},
            {"token": "e", "logprob": math.log(0.95)},
            {"token": "2", "logprob": math.log(0.59)},
            {"token": '"}', "logprob": -0.01},
        ]
    }
    ap, am, marg = _extract_pre_grammar_probs(body)
    assert ap > 0.95 and am > 3.0 and 0.55 < marg < 0.63


@pytest.mark.asyncio
async def test_tiny_router_vetoes_low_arg_prob_destructive_and_executes_confident_click(tmp_path: Path) -> None:
    rt = TinyRouterRuntime(base_url="http://127.0.0.1:9999", icon_cache=IconCacheStore(tmp_path / "ic.sqlite"), min_arg_prob=0.70)
    gb = DesktopGBuffer()
    gb.update_from_sources(
        app_id="Brave Browser",
        window_title="YouTube",
        open_windows=["Brave Browser"],
        dom_elements=[{"id": "1", "label": "History", "role": "link", "rect": {"x": 20, "y": 80, "width": 80, "height": 24}}],
    )
    snap = gb.snapshot()
    probe = ContextProbe(utterance="click history", active_app="Brave Browser", active_window_title="YouTube")

    # 1) Destructive utterance short-circuits BEFORE any HTTP call!
    dec_dng, _, _ = await rt.infer("delete my account permanently", active_app="Brave Browser", open_windows=["Brave Browser"], elements=snap.elements)
    assert dec_dng is None

    # 2) Habit cache hit returns immediately without HTTP!
    rt.record_habit("Brave Browser", "open youtube history", TinyRouterDecision(action="nav", target="https://www.youtube.com/feed/history"))
    dec_hab, _, _ = await rt.infer("open youtube history", active_app="Brave Browser", open_windows=["Brave Browser"], elements=snap.elements)
    assert dec_hab is not None and dec_hab.from_habit_cache is True and dec_hab.target.endswith("/feed/history")

    # 3) Pre-grammar min_arg_prob=0.59 (< 0.70) vetoes hallucinated click!
    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._p = payload
        def raise_for_status(self) -> None:
            return None
        def json(self) -> dict[str, Any]:
            return self._p

    low_arg_payload = {
        "content": '{"a":"click","r":"e1"}',
        "completion_probabilities": [
            {"token": '{"a":"', "logprob": -0.01},
            {"token": "click", "logprob": math.log(0.97), "top_logprobs": [{"token": "click", "logprob": math.log(0.97)}, {"token": "vis", "logprob": math.log(0.02)}]},
            {"token": '","r":"', "logprob": -0.01},
            {"token": "e1", "logprob": math.log(0.59)},
            {"token": '"}', "logprob": -0.01},
        ],
    }
    high_arg_payload = {
        "content": '{"a":"click","r":"e1"}',
        "completion_probabilities": [
            {"token": '{"a":"', "logprob": -0.01},
            {"token": "click", "logprob": math.log(0.98), "top_logprobs": [{"token": "click", "logprob": math.log(0.98)}, {"token": "vis", "logprob": math.log(0.01)}]},
            {"token": '","r":"', "logprob": -0.01},
            {"token": "e1", "logprob": math.log(0.96)},
            {"token": '"}', "logprob": -0.01},
        ],
    }

    async def _fake_post_low(_self: Any, _url: str, **_kw: Any) -> _FakeResp:
        return _FakeResp(low_arg_payload)

    async def _fake_post_high(_self: Any, _url: str, **_kw: Any) -> _FakeResp:
        return _FakeResp(high_arg_payload)

    with patch("httpx.AsyncClient.post", _fake_post_low):
        res_vetoed = await rt.try_route_and_execute("turn on closed captions", probe, gbuffer=gb, snap=snap, config=OpenDiveConfig())
        assert res_vetoed is None

    class _OkClick:
        ok = True
        message = "clicked"

    with patch("httpx.AsyncClient.post", _fake_post_high), patch("opendive_daemon.tiny_router_runtime.click_point", return_value=_OkClick()):
        res_ok = await rt.try_route_and_execute("click history", probe, gbuffer=gb, snap=snap, config=OpenDiveConfig())
        assert res_ok is not None and res_ok.status == "ok" and "History" in res_ok.message
