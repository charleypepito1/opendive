"""Unit tests for dark-mode letterbox boundary framing, content bounds prompt, and honest local-change notes."""

from __future__ import annotations

import io
import json
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw

from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.vision_helpers import (
    LETTERBOX_CYAN_RGB,
    LETTERBOX_SLATE_RGB,
    LETTERBOX_TICK_RGB,
    annotate_letterbox_for_vlm,
)
from opendive_mcp.vision_tier3 import (
    CapturedWindow,
    content_bounds_normalized,
    letterbox_pad_image,
)
from opendive_mcp.visual_planner import (
    VISUAL_PLANNER_SYSTEM_PROMPT,
    VisionEndpoint,
    VisualPlannerClient,
    VisualPlanOutcome,
    VisualPlanStep,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig, VisionConfig
from opendive_protocol.events import ScreenRect


def _make_dark_mode_screen(size: tuple[int, int] = (1440, 900)) -> Image.Image:
    """Create a dark-mode macOS-like image with subtle non-uniform dark pixels."""
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = 14
    arr[:, :, 1] = 16
    arr[:, :, 2] = 20
    # Add subtle markers near top & bottom screen edges to prove zero edge corruption.
    arr[0:4, :, :] = (28, 30, 36)
    arr[h - 4 : h, :, :] = (22, 24, 30)
    arr[100:120, 40:60, :] = (255, 95, 86)  # macOS red close dot
    return Image.fromarray(arr, mode="RGB")


def _roi_toggled(img: Image.Image, cx: int = 720, cy: int = 450, half: int = 8) -> Image.Image:
    out = img.copy()
    ImageDraw.Draw(out).rectangle([cx - half, cy - half, cx + half, cy + half], fill=(245, 245, 245))
    return out


def test_annotate_letterbox_for_vlm_1440x900_dark_mode_preserves_content_pixels() -> None:
    raw = _make_dark_mode_screen((1440, 900))
    bounds = ScreenRect(x=0.0, y=0.0, width=1440.0, height=900.0, display_scale=1.0)
    padded, transform = letterbox_pad_image(raw, canvas_size=1024, window_bounds=bounds)

    # Pure letterbox_pad_image remains untouched (pure black padding).
    assert padded.getpixel((512, 0)) == (0, 0, 0)
    assert padded.getpixel((512, 1023)) == (0, 0, 0)

    annotated = annotate_letterbox_for_vlm(padded, transform)
    assert annotated is not padded
    assert annotated.size == (1024, 1024)
    # Input image is not mutated.
    assert padded.getpixel((512, 0)) == (0, 0, 0)

    # ZERO pixels inside real content rectangle [0, 192, 1024, 832) are modified.
    orig_content = np.asarray(padded.crop((0, 192, 1024, 832)), dtype=np.uint8)
    ann_content = np.asarray(annotated.crop((0, 192, 1024, 832)), dtype=np.uint8)
    assert np.array_equal(orig_content, ann_content)

    # Padding bars strictly outside content become matte neutral slate (54, 56, 66).
    for pt in ((0, 0), (512, 0), (512, 100), (1023, 170), (0, 1023), (512, 950), (1023, 1023)):
        assert annotated.getpixel(pt) == LETTERBOX_SLATE_RGB == (54, 56, 66), pt

    # Crisp 2px bright cyan border (0, 229, 255) on rows 190..191 and 832..833 across full width.
    ann_arr = np.asarray(annotated, dtype=np.uint8)
    expected_cyan = np.array(LETTERBOX_CYAN_RGB, dtype=np.uint8)
    assert LETTERBOX_CYAN_RGB == (0, 229, 255)
    for row in (190, 191, 832, 833):
        assert np.all(ann_arr[row, :, :] == expected_cyan), f"row {row} not pure cyan"

    # Subtle 100-unit tick marks exist strictly in padding strips (outside cyan and content).
    for n in range(100, 1000, 100):
        tx = round((n / 1000.0) * 1024)
        assert annotated.getpixel((tx, 185)) == LETTERBOX_TICK_RGB
        assert annotated.getpixel((tx, 838)) == LETTERBOX_TICK_RGB


def test_annotate_letterbox_for_vlm_square_and_portrait_screens() -> None:
    # Square screen (pad_x == 0 and pad_y == 0) returns padded unchanged.
    sq_raw = Image.new("RGB", (1024, 1024), (20, 25, 30))
    sq_padded, sq_tx = letterbox_pad_image(sq_raw, canvas_size=1024)
    assert sq_tx.pad_x == 0.0 and sq_tx.pad_y == 0.0
    assert annotate_letterbox_for_vlm(sq_padded, sq_tx) is sq_padded

    # Tall portrait window (pad_x >= 16) gets left/right slate bars, 2px cyan borders, and y ticks.
    tall_raw = Image.new("RGB", (512, 1024), (18, 20, 24))
    tall_padded, tall_tx = letterbox_pad_image(tall_raw, canvas_size=1024)
    assert tall_tx.pad_x == 256.0 and tall_tx.pad_y == 0.0
    tall_ann = annotate_letterbox_for_vlm(tall_padded, tall_tx)

    assert np.array_equal(
        np.asarray(tall_padded.crop((256, 0, 768, 1024)), dtype=np.uint8),
        np.asarray(tall_ann.crop((256, 0, 768, 1024)), dtype=np.uint8),
    )
    assert tall_ann.getpixel((20, 512)) == LETTERBOX_SLATE_RGB
    assert tall_ann.getpixel((1000, 512)) == LETTERBOX_SLATE_RGB
    assert tall_ann.getpixel((254, 512)) == LETTERBOX_CYAN_RGB
    assert tall_ann.getpixel((255, 512)) == LETTERBOX_CYAN_RGB
    assert tall_ann.getpixel((768, 512)) == LETTERBOX_CYAN_RGB
    assert tall_ann.getpixel((769, 512)) == LETTERBOX_CYAN_RGB
    assert tall_ann.getpixel((250, round(0.5 * 1024))) == LETTERBOX_TICK_RGB
    assert tall_ann.getpixel((774, round(0.5 * 1024))) == LETTERBOX_TICK_RGB


@pytest.mark.asyncio
async def test_visual_planner_prompt_includes_content_bounds_os_and_backward_compat() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"action": "press", "text": "cmd+w", "label": "Close window", "reasoning": "Close Finder"}
                            )
                        }
                    }
                ]
            },
        )

    ep = VisionEndpoint("openai", "gpt-6.1-terra", "https://api.openai.com/v1/chat/completions", "sk-test", "openai")
    client = VisualPlannerClient(ep, transport=httpx.MockTransport(_handler))
    try:
        _, tx = letterbox_pad_image(Image.new("RGB", (1440, 900), (15, 15, 18)), canvas_size=1024)
        bounds_norm = content_bounds_normalized(tx)
        assert bounds_norm == (0.0, 187.5, 1000.0, 812.5)

        # With explicit content_bounds + darwin platform.
        await client.plan_visual_step(
            "close the open window",
            screenshot_png=b"\x89PNG\r\n\x1a\n",
            active_app="Finder",
            content_bounds=bounds_norm,
            platform_name="darwin",
        )
        # Backward-compatible call with content_bounds omitted + Windows platform.
        await client.plan_visual_step(
            "open new tab",
            screenshot_png=b"\x89PNG\r\n\x1a\n",
            active_app="Chrome",
            platform_name="win32",
        )
    finally:
        await client.close()

    assert len(seen_payloads) == 2
    sys_msg = seen_payloads[0]["messages"][0]["content"]
    user_with_bounds = seen_payloads[0]["messages"][1]["content"][0]["text"]
    user_no_bounds = seen_payloads[1]["messages"][1]["content"][0]["text"]

    assert sys_msg == VISUAL_PLANNER_SYSTEM_PROMPT
    assert "cmd+w" in sys_msg and "ctrl+w" in sys_msg
    assert "[LOCAL UI CHANGE]" in sys_msg
    assert "vertical center" in sys_msg
    assert "Dock/Taskbar" in sys_msg

    assert "OS: macOS" in user_with_bounds
    assert "Active screen area inside [0,1000] canvas: x=[0..1000], y=[188..812]" in user_with_bounds
    assert "slate bars + cyan edge mark screen borders" in user_with_bounds

    assert "OS: Windows" in user_no_bounds
    assert "Active screen area inside [0,1000] canvas:" not in user_no_bounds


@pytest.mark.asyncio
async def test_visual_executor_compat_annotated_frame_bounds_and_local_change_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1440.0, height=900.0, display_scale=1.0)
    dark = _make_dark_mode_screen((1440, 900))
    local_focus = _roi_toggled(dark, cx=720, cy=450, half=8)

    # 1) Legacy _StubVisualPlanner (no content_bounds kwarg) keeps working with zero breakage.
    class _LegacyStubPlanner:
        def __init__(self) -> None:
            self.histories: list[list[str]] = []
            self._steps = [
                VisualPlanStep(action="click", x=500.0, y=500.0, label="Red Close Dot"),
                VisualPlanStep(action="done", text="Closed"),
            ]

        async def plan_visual_step(
            self, goal: str, *, screenshot_png: bytes, ax_text: str = "",
            history: Any = (), active_app: str = "", image_mime: str = "image/png",
        ) -> VisualPlanOutcome:
            _ = (goal, screenshot_png, ax_text, active_app, image_mime)
            self.histories.append(list(history))
            step = self._steps.pop(0)
            return VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="legacy", latency_ms=1.0)

    legacy_frames = [dark, local_focus, local_focus]
    legacy_planner = _LegacyStubPlanner()
    legacy_exec = VisualActionExecutor(
        visual_planner=legacy_planner, config=OpenDiveConfig(vision=VisionConfig(prefer_jpeg=False)),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=legacy_frames.pop(0) if legacy_frames else local_focus, window_bounds=bounds, backend="test"),
        action_runner=lambda s, **__: (True, f"click {s.label}"),
        max_recrop_retries=0, batch_delay_s=0.0, step_delay_s=0.0,
    )
    legacy_res = await legacy_exec.run(
        "close Finder window", ContextProbe(utterance="close Finder window", active_app="Finder"), max_steps=3,
    )
    assert legacy_res.status == "ok"
    assert any(
        "[LOCAL UI CHANGE (roi_mad=" in h and "verify goal on current screenshot before done]" in h
        for h in legacy_planner.histories[1]
    )
    assert not any("[VERIFIED: UI changed" in h for h in legacy_planner.histories[1])

    # 2) Modern planner accepting content_bounds receives exact bounds AND annotated slate/cyan frame.
    class _BoundsAwarePlanner:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._steps = [
                VisualPlanStep(action="click", x=500.0, y=500.0, label="Close Dot"),
                VisualPlanStep(action="click", x=500.0, y=500.0, label="Refined Close Dot"),
                VisualPlanStep(action="done", text="Closed"),
            ]

        async def plan_visual_step(
            self, goal: str, *, screenshot_png: bytes, ax_text: str = "",
            history: Any = (), active_app: str = "", image_mime: str = "image/png",
            content_bounds: tuple[float, float, float, float] | None = None,
        ) -> VisualPlanOutcome:
            _ = (goal, ax_text, active_app, image_mime)
            with Image.open(io.BytesIO(screenshot_png)) as im:
                sent_img = im.convert("RGB")
            self.calls.append({"content_bounds": content_bounds, "history": list(history), "image": sent_img})
            step = self._steps.pop(0)
            return VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="modern", latency_ms=1.0)

    # First click misses (dark -> dark) -> triggers recrop; recrop click produces local ROI change.
    modern_frames = [dark, dark, local_focus, local_focus]
    modern_planner = _BoundsAwarePlanner()
    modern_exec = VisualActionExecutor(
        visual_planner=modern_planner, config=OpenDiveConfig(vision=VisionConfig(prefer_jpeg=False)),  # type: ignore[arg-type]
        capture_fn=lambda _: CapturedWindow(image=modern_frames.pop(0) if modern_frames else local_focus, window_bounds=bounds, backend="test"),
        action_runner=lambda s, **__: (True, f"click {s.label}"),
        max_recrop_retries=1, batch_delay_s=0.0, step_delay_s=0.0,
    )
    modern_res = await modern_exec.run(
        "close Finder window", ContextProbe(utterance="close Finder window", active_app="Finder"), max_steps=3,
    )
    assert modern_res.status == "ok"
    assert len(modern_planner.calls) == 3  # full-screen + recrop + follow-up
    # Both full-screen and recrop calls received exact 16:10 content bounds and annotated slate/cyan frames!
    for idx in (0, 1):
        call = modern_planner.calls[idx]
        assert call["content_bounds"] == (0.0, 187.5, 1000.0, 812.5)
        img = call["image"]
        assert img.getpixel((512, 0)) == LETTERBOX_SLATE_RGB
        assert img.getpixel((512, 191)) == LETTERBOX_CYAN_RGB
        assert img.getpixel((512, 832)) == LETTERBOX_CYAN_RGB
    assert any(
        "[LOCAL UI CHANGE (roi_mad=" in h and "verify goal on current screenshot before done]" in h
        for h in modern_planner.calls[2]["history"]
    )
