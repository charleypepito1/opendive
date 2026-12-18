"""Isolated unit tests for bilingual temporal detection and multi-frame vision payloads."""

from __future__ import annotations

import base64
import io
import json
from typing import Any, Literal

import httpx
import pytest
from PIL import Image

from opendive_daemon.keyframe_ring import KeyframeRingBuffer
from opendive_mcp.fast_vision import build_multiframe_vision_payload, call_fast_gemini_vision
from opendive_mcp.temporal_vision import (
    TEMPORAL_CUE_PATTERNS,
    TemporalFrameSpec,
    build_multiframe_request,
    downscale_jpeg_bytes,
    match_temporal_cue,
    needs_temporal_frames,
)


def _make_jpeg(size: tuple[int, int] = (1920, 1080), color: tuple[int, int, int] = (30, 40, 50)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _jpeg_size(raw: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(raw)) as img:
        return img.size


def _sample_frames(size: tuple[int, int] = (1920, 1080)) -> list[TemporalFrameSpec]:
    return [
        TemporalFrameSpec(_make_jpeg(size, (10, 20, 30)), 3.8, "mouse_up", "Chrome"),
        TemporalFrameSpec(_make_jpeg(size, (60, 70, 80)), 1.1, "browser_nav", "Chrome"),
        TemporalFrameSpec(_make_jpeg(size, (120, 130, 140)), 0.0, "key_esc", "Chrome", is_current=True),
    ]


BILINGUAL_24_CASES: list[tuple[str, bool]] = [
    # English positives (6) & traps (6)
    ("what error just flashed?", True),
    ("what's changed on the screen?", True),
    ("what was there a moment ago?", True),
    ("click the button that was just there", True),
    ("read the banner that just disappeared", True),
    ("go back to what I was watching a second ago", True),
    ("just click the submit button", False),
    ("click the back button in Chrome", False),
    ("go back", False),
    ("open the previous tab", False),
    ("scroll down and click save", False),
    ("wait a minute and reload", False),
    # Quebec French (fr-CA) & Franglais positives (6) & traps (6)
    ("c'était quoi l'erreur tantôt?", True),
    ("qu'est-ce qui vient de flasher en bas?", True),
    ("reviens à ce que je checkais v'là deux secondes", True),
    ("qu'est-ce qui a changé dans le terminal?", True),
    ("clique sur le bouton qui était là y'a 3 secondes", True),
    ("montre l'écran d'avant, le popup qui vient de disparaître", True),
    ("je viens de Montréal, cherche la météo", False),
    ("clique juste sur envoyer", False),
    ("bouton précédent", False),
    ("reviens en arrière", False),
    ("ferme cette fenêtre s'il te plaît", False),
    ("ouvre le menu d'options", False),
]


def test_pattern_count_and_empty_inputs() -> None:
    assert len(TEMPORAL_CUE_PATTERNS) == 18
    assert match_temporal_cue("") is None and match_temporal_cue("   ") is None
    assert needs_temporal_frames("") is False


@pytest.mark.parametrize(("utterance", "expected"), BILINGUAL_24_CASES)
def test_bilingual_24_utterances_zero_errors(utterance: str, expected: bool) -> None:
    assert needs_temporal_frames(utterance) is expected
    assert (match_temporal_cue(utterance) is not None) is expected


def test_remaining_en_patterns_and_curly_apostrophe() -> None:
    assert needs_temporal_frames("what\u2019s changed here") is True
    assert needs_temporal_frames("show the previous modal") is True
    assert needs_temporal_frames("read it before it closed") is True
    assert needs_temporal_frames("what happened two seconds ago") is True


def test_remaining_fr_ca_patterns_and_curly_apostrophe() -> None:
    assert needs_temporal_frames("tout à l\u2019heure il y avait un toast") is True
    assert needs_temporal_frames("il y a quelques secondes le message est parti") is True
    assert needs_temporal_frames("c'est quoi qui vient de popper?") is True
    assert needs_temporal_frames("quoi qui a changé?") is True
    assert needs_temporal_frames("le toast qui vient de partir") is True
    assert needs_temporal_frames("reviens à ce que je regardais") is True


def test_downscale_jpeg_bytes_preserves_aspect_ratio_in_ram() -> None:
    assert _jpeg_size(downscale_jpeg_bytes(_make_jpeg((1920, 1080)), max_width=768, max_height=432, quality=68)) == (768, 432)
    assert _jpeg_size(downscale_jpeg_bytes(_make_jpeg((1080, 1920)), max_width=768, max_height=768, quality=68)) == (432, 768)


def test_downscale_jpeg_bytes_accepts_bytearray_and_rejects_bad_bounds() -> None:
    buf = bytearray(_make_jpeg((1280, 720)))
    out = downscale_jpeg_bytes(buf, max_width=640, max_height=640, quality=68)
    assert isinstance(out, bytes) and _jpeg_size(out) == (640, 360)
    with pytest.raises(ValueError, match="max_width"):
        downscale_jpeg_bytes(buf, max_width=0, max_height=400)


def test_gemini_35_flash_lite_per_part_media_resolution_and_minimal_thinking() -> None:
    payload = build_multiframe_request(
        _sample_frames((1280, 720)), "what error just flashed?",
        model="gemini-3.5-flash-lite", provider="gemini", system_prompt="Return compact JSON.", max_output_tokens=256,
    )
    parts = payload["contents"][0]["parts"]
    assert len(parts) == 7
    assert parts[0]["text"] == "[HISTORY T-2 | -3.8s | trigger=mouse_up | app=Chrome | READ-ONLY CONTEXT]"
    assert parts[1]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_LOW"}
    assert parts[2]["text"] == "[HISTORY T-1 | -1.1s | trigger=browser_nav | app=Chrome | READ-ONLY CONTEXT]"
    assert parts[3]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_LOW"}
    assert parts[4]["text"] == "[CURRENT SCREEN NOW | 0.0s | trigger=key_esc | app=Chrome | CLICKABLE SoM MARKS ON THIS FRAME ONLY]"
    assert parts[5]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_MEDIUM"}
    assert parts[6]["text"] == "what error just flashed?"

    gen_cfg = payload["generationConfig"]
    assert gen_cfg["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert "thinkingBudget" not in gen_cfg["thinkingConfig"] and "temperature" not in gen_cfg
    assert gen_cfg["responseMimeType"] == "application/json" and gen_cfg["maxOutputTokens"] == 256
    assert payload["systemInstruction"] == {"parts": [{"text": "Return compact JSON."}]}


def test_gemini_35_high_res_now_upgrades_only_current_frame() -> None:
    parts = build_multiframe_request(
        _sample_frames((1280, 720)), "inspect terminal", model="gemini-3.5-flash-lite", high_res_now=True
    )["contents"][0]["parts"]
    assert parts[1]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_LOW"}
    assert parts[3]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_LOW"}
    assert parts[5]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_HIGH"}


@pytest.mark.parametrize("model_name", ["gemini-3.7-flash", "gemini-3.8-flash"])
def test_gemini_37_and_38_use_low_thinking_level(model_name: str) -> None:
    gen_cfg = build_multiframe_request(_sample_frames((640, 360)), "what changed?", model=model_name)["generationConfig"]
    assert gen_cfg["thinkingConfig"] == {"thinkingLevel": "LOW"}
    assert "thinkingBudget" not in gen_cfg["thinkingConfig"] and "temperature" not in gen_cfg


def test_gemini_4_uses_per_part_media_resolution_and_minimal_thinking() -> None:
    payload = build_multiframe_request(_sample_frames((640, 360)), "what changed?", model="gemini-4-flash")
    parts = payload["contents"][0]["parts"]
    assert parts[1]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_LOW"}
    assert parts[5]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_MEDIUM"}
    assert payload["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert "temperature" not in payload["generationConfig"]


def test_gemini_25_fallback_downscales_history_and_uses_thinking_budget_zero() -> None:
    payload = build_multiframe_request(_sample_frames((1920, 1080)), "what flashed?", model="gemini-2.5-flash-lite")
    parts = payload["contents"][0]["parts"]
    for idx in (1, 3, 5):
        assert "mediaResolution" not in parts[idx]
    assert max(_jpeg_size(base64.b64decode(parts[1]["inlineData"]["data"]))) <= 768
    assert max(_jpeg_size(base64.b64decode(parts[3]["inlineData"]["data"]))) <= 768
    assert _jpeg_size(base64.b64decode(parts[5]["inlineData"]["data"])) == (1920, 1080)

    gen_cfg = payload["generationConfig"]
    assert gen_cfg["mediaResolution"] == "MEDIA_RESOLUTION_MEDIUM"
    assert gen_cfg["thinkingConfig"] == {"thinkingBudget": 0}
    assert "thinkingLevel" not in gen_cfg["thinkingConfig"]


def test_codex_gpt61_terra_downscales_history_and_keeps_now_crisp() -> None:
    payload = build_multiframe_request(
        _sample_frames((1920, 1080)), "what error just flashed?",
        model="gpt-6.1-terra", provider="codex", system_prompt="System instructions", max_output_tokens=200,
    )
    assert payload["model"] == "gpt-6.1-terra" and payload["max_output_tokens"] == 200
    assert payload["instructions"] == "System instructions"

    content = payload["input"][0]["content"]
    assert len(content) == 7 and content[0]["type"] == "input_text"
    assert content[1]["detail"] == "low" and content[3]["detail"] == "low" and content[5]["detail"] == "high"
    assert content[6] == {"type": "input_text", "text": "what error just flashed?"}

    def _sz(block: dict[str, Any]) -> tuple[int, int]:
        assert block["image_url"].startswith("data:image/jpeg;base64,")
        return _jpeg_size(base64.b64decode(block["image_url"].split(",", 1)[1]))

    t2_w, t2_h = _sz(content[1])
    t1_w, t1_h = _sz(content[3])
    assert t2_w <= 768 and t2_h <= 432 and t1_w <= 768 and t1_h <= 432
    assert _sz(content[5]) == (1280, 720)


def test_openai_keeps_already_720p_now_without_blurring() -> None:
    frames = _sample_frames((1280, 720))
    payload = build_multiframe_request(frames, "click target", model="gpt-6.1-terra", provider="openai")
    now_raw = base64.b64decode(payload["input"][0]["content"][5]["image_url"].split(",", 1)[1])
    assert now_raw == frames[2].jpeg_bytes


@pytest.mark.parametrize(
    ("model", "provider"),
    [("gemini-3.5-flash-lite", "gemini"), ("gemini-2.5-flash-lite", "gemini"), ("gpt-6.1-terra", "codex")],
)
def test_now_only_som_overlay_invoked_once_exclusively_on_now(
    model: str, provider: Literal["gemini", "openai", "codex"]
) -> None:
    frames = _sample_frames((1280, 720))
    som_tagged_now = _make_jpeg((1280, 720), (224, 163, 59))
    seen_inputs: list[bytes] = []

    def _som_overlay(raw: bytes) -> bytes:
        seen_inputs.append(raw)
        return som_tagged_now

    payload = build_multiframe_request(
        frames, "click the button that was just there", model=model, provider=provider, now_som_overlay_fn=_som_overlay
    )
    assert seen_inputs == [frames[2].jpeg_bytes]
    now_out = (
        base64.b64decode(payload["input"][0]["content"][5]["image_url"].split(",", 1)[1])
        if provider == "codex"
        else base64.b64decode(payload["contents"][0]["parts"][5]["inlineData"]["data"])
    )
    assert now_out == som_tagged_now


def test_duck_typed_keyframe_entries_ordered_chronologically_and_capped_at_3() -> None:
    ring = KeyframeRingBuffer(capacity=6, max_dim=640)
    entries = []
    for idx, (col, ts) in enumerate(zip([(10, 10, 10), (70, 70, 70), (130, 130, 130), (190, 190, 190)], [100.0, 101.0, 103.7, 104.8], strict=True)):
        entry = ring.push(Image.new("RGB", (640, 360), col), trigger_event=f"evt_{idx}", app_id="Arc", timestamp=ts, force=True)
        assert entry is not None
        entries.append(entry)

    parts = build_multiframe_request(list(reversed(entries)), "what changed?", model="gemini-3.5-flash-lite")["contents"][0]["parts"]
    assert len(parts) == 7
    assert parts[0]["text"] == "[HISTORY T-2 | -3.8s | trigger=evt_1 | app=Arc | READ-ONLY CONTEXT]"
    assert parts[2]["text"] == "[HISTORY T-1 | -1.1s | trigger=evt_2 | app=Arc | READ-ONLY CONTEXT]"
    assert parts[4]["text"] == "[CURRENT SCREEN NOW | 0.0s | trigger=evt_3 | app=Arc | CLICKABLE SoM MARKS ON THIS FRAME ONLY]"


def test_two_frame_single_frame_and_empty_error() -> None:
    frames = _sample_frames((320, 180))
    two_parts = build_multiframe_request(frames[1:], "what changed?")["contents"][0]["parts"]
    assert len(two_parts) == 5 and two_parts[0]["text"].startswith("[HISTORY T-1 | -1.1s")
    one_parts = build_multiframe_request([frames[2]], "check now")["contents"][0]["parts"]
    assert len(one_parts) == 3 and one_parts[0]["text"].startswith("[CURRENT SCREEN NOW | 0.0s")
    with pytest.raises(ValueError, match="at least one frame"):
        build_multiframe_request([], "empty")


def test_fast_vision_build_multiframe_vision_payload_delegation() -> None:
    payload = build_multiframe_vision_payload(_sample_frames((640, 360)), "what flashed?", model="gemini-3.5-flash-lite")
    assert payload["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert len(payload["contents"][0]["parts"]) == 7


@pytest.mark.asyncio
async def test_call_fast_gemini_vision_with_temporal_frames_mock_transport() -> None:
    frames = _sample_frames((640, 360))
    som_calls: list[bytes] = []
    captured_body: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"summary":"toast 502"}'}]}}]})

    text, used_model = await call_fast_gemini_vision(
        system_prompt="JSON only", user_prompt="what error just flashed?", api_key="test-key",
        model="gemini-3.5-flash-lite", escalation_model=None, max_output_tokens=256,
        transport=httpx.MockTransport(_handler), temporal_frames=frames,
        now_som_overlay_fn=lambda b: (som_calls.append(b) or b),
    )
    assert used_model == "gemini-3.5-flash-lite" and json.loads(text) == {"summary": "toast 502"}
    assert som_calls == [frames[2].jpeg_bytes]
    assert captured_body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert "temperature" not in captured_body["generationConfig"]
    assert captured_body["contents"][0]["parts"][1]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_LOW"}
    assert captured_body["contents"][0]["parts"][5]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_MEDIUM"}


@pytest.mark.asyncio
async def test_call_fast_gemini_vision_temporal_escalation_switches_wire_family() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        if len(seen_payloads) == 1:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"m": 4}'}]}}]})

    text, used_model = await call_fast_gemini_vision(
        system_prompt="Locate", user_prompt="click the button that was just there", api_key="test-key",
        model="gemini-2.5-flash-lite", escalation_model="gemini-3-flash",
        transport=httpx.MockTransport(_handler), temporal_frames=_sample_frames((1280, 720)),
    )
    assert text == '{"m": 4}' and used_model == "gemini-3-flash" and len(seen_payloads) == 2
    assert seen_payloads[0]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert seen_payloads[1]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert seen_payloads[1]["contents"][0]["parts"][5]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_MEDIUM"}
