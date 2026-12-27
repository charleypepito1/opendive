"""Unit & integration tests for the Stateful Multi-Step Vision Engine (Change-Wait, Text-Delta, ROI)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from PIL import Image, ImageDraw

from opendive_daemon.desktop_gbuffer import DesktopGBuffer, GBufferElement, GBufferSnapshot
from opendive_daemon.stateful_vision import (
    MAX_TEXT_ONLY_STREAK,
    WorldStateTracker,
    build_gbuffer_delta_text,
    compute_changed_roi_box,
    prepare_roi_observation,
    wait_for_screen_response,
)
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp import fast_vision as _fv
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.visual_planner import (
    VisionEndpoint,
    VisualPlannerClient,
    VisualPlanOutcome,
    VisualPlanStep,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


def _mk_snap(epoch: int, labels: list[str], *, coverage: float = 0.6) -> GBufferSnapshot:
    elems = tuple(
        GBufferElement(
            id=f"e{i}",
            label=lbl,
            role="button",
            source="dom",
            bounds=(100.0 + i * 80.0, 200.0, 60.0, 30.0),
            app_id="Brave Browser",
            supports_invoke=True,
        )
        for i, lbl in enumerate(labels)
    )
    return GBufferSnapshot(
        epoch=epoch,
        captured_at=float(epoch),
        app_id="Brave Browser",
        window_title="App",
        open_windows=("Brave Browser",),
        elements=elems,
        ax_coverage_ratio=coverage,
        sources_used=("dom",),
    )


@pytest.mark.asyncio
async def test_local_change_wait_breaks_early_on_change_and_honors_abort() -> None:
    base = Image.new("RGB", (400, 300), (20, 20, 20))
    changed_img = base.copy()
    ImageDraw.Draw(changed_img).rectangle((100, 100, 300, 250), fill=(220, 220, 220))
    bounds = ScreenRect(x=0.0, y=0.0, width=400.0, height=300.0)
    calls = [0]

    def _cap() -> tuple[_vt.CapturedWindow, Image.Image]:
        calls[0] += 1
        img = changed_img if calls[0] >= 2 else base
        return (_vt.CapturedWindow(image=img, window_bounds=bounds, backend="test"), img)

    ok, wait_ms, s_cap, s_img = await wait_for_screen_response(
        base, _cap, max_wait_s=1.2, poll_interval_s=0.02, settle_s=0.01,
    )
    assert ok is True and wait_ms < 500.0 and s_cap is not None and s_img is changed_img

    # Immediate abort returns without polling.
    ok2, _, cap2, _ = await wait_for_screen_response(
        base, _cap, max_wait_s=1.0, poll_interval_s=0.02, abort_check=lambda: True,
    )
    assert ok2 is False and cap2 is None


def test_world_state_text_only_gating_streak_cap_and_blindfold_clear() -> None:
    ws = WorldStateTracker()
    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=800.0)
    img1 = Image.new("RGB", (1000, 800), (15, 15, 15))
    _, tx = _vt.letterbox_pad_image(img1, canvas_size=1024, window_bounds=bounds)
    snap1 = _mk_snap(1, ["Submit", "Cancel"])
    snap2 = _mk_snap(2, ["Submit", "Cancel", "1. e4 e5"])

    # Step 1 is always full vision.
    mode1, _ = ws.decide_mode(
        step_idx=1, active_app="Brave Browser", active_url="https://example.com/game",
        window_bounds=bounds, curr_snap=snap1, delta_count=0, curr_frame=img1,
    )
    assert mode1 == "full"
    ws.commit_observation(
        mode="full", active_app="Brave Browser", active_url="https://example.com/game",
        window_bounds=bounds, curr_snap=snap1, curr_frame=img1, transform=tx,
    )
    ws.record_step_hints("Board anchored at (200,140)-(800,740)", "text_only")
    assert ws.build_state_banner() == "[LIVE STATE: Board anchored at (200,140)-(800,740)]"

    # Step 2 with DOM delta in same app/origin qualifies for zero-image text_only!
    delta_txt, delta_n = build_gbuffer_delta_text(snap1, snap2, transform=tx)
    assert delta_n >= 1 and "1. e4 e5" in delta_txt
    for step_i in range(2, 2 + MAX_TEXT_ONLY_STREAK):
        mode, _ = ws.decide_mode(
            step_idx=step_i, active_app="Brave Browser", active_url="https://example.com/game",
            window_bounds=bounds, curr_snap=snap2, delta_count=delta_n, curr_frame=img1,
        )
        assert mode == "text_only"
        ws.commit_observation(
            mode="text_only", active_app="Brave Browser", active_url="https://example.com/game",
            window_bounds=bounds, curr_snap=snap2, curr_frame=img1, transform=tx,
        )

    # After MAX_TEXT_ONLY_STREAK consecutive text-only turns, forces visual sync!
    mode_cap, _ = ws.decide_mode(
        step_idx=2 + MAX_TEXT_ONLY_STREAK, active_app="Brave Browser", active_url="https://example.com/game",
        window_bounds=bounds, curr_snap=snap2, delta_count=delta_n, curr_frame=img1,
    )
    assert mode_cap != "text_only"

    # App switch or URL origin jump forces full vision.
    ws.text_only_streak = 0
    mode_switch, _ = ws.decide_mode(
        step_idx=3, active_app="Notes", active_url="",
        window_bounds=bounds, curr_snap=snap2, delta_count=delta_n, curr_frame=img1,
    )
    assert mode_switch == "full"

    # Adaptive external-response learning turns on after action->wait and turns off after 2 timeouts.
    ws.note_action_outcome(changed=True)
    ws.note_model_wait()
    assert ws.expect_external_response is True
    ws.note_change_wait_result(changed=False)
    assert ws.expect_external_response is True
    ws.note_change_wait_result(changed=False)
    assert ws.expect_external_response is False

    # Blindfold clear wipes everything.
    ws.clear()
    assert ws.state_summary == "" and ws.prev_frame is None and ws.prev_gbuffer_snap is None


def test_changed_roi_crop_unmaps_to_exact_full_screen_coordinates() -> None:
    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=800.0, display_scale=2.0)
    before = Image.new("RGB", (2000, 1600), (16, 16, 16))
    after = before.copy()
    # Localized change inside native pixel box (600, 400)-(1000, 800) -> logical (300, 200)-(500, 400).
    ImageDraw.Draw(after).rectangle((600, 400, 1000, 800), fill=(230, 180, 60))

    roi_box = compute_changed_roi_box(before, after)
    assert roi_box is not None
    raw_bytes, mime, roi_tx = prepare_roi_observation(
        after, bounds, roi_box, encode_fn=lambda im: (_fv.encode_fast_vision_jpeg(im), "image/jpeg"),
    )
    assert len(raw_bytes) > 0 and mime == "image/jpeg"
    # Center of the ROI canvas (500, 500) must unmap back near logical center (400, 300) of the changed square!
    pt = _vt.unmap_normalized_point(500.0, 500.0, roi_tx, strict_content_bounds=True)
    assert 350.0 <= pt.x <= 450.0 and 250.0 <= pt.y <= 350.0


@pytest.mark.asyncio
async def test_gemini_text_only_turn_omits_inline_image_data() -> None:
    seen_bodies: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"action":"done","text":"OK"}'}]}}]},
        )

    ep = VisionEndpoint(
        provider="gemini",
        model="gemini-helium",
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-helium:generateContent",
        api_key="test-key",
        wire_format="gemini_native",
    )
    client = VisualPlannerClient(ep, transport=httpx.MockTransport(_handler))
    assert client.supports_text_only_turns is True
    out = await client.plan_visual_step("continue game", screenshot_png=None, ax_text="[STATE DELTA]")
    assert out.step.action == "done"
    parts = seen_bodies[0]["contents"][0]["parts"]
    assert len(parts) == 1 and "inlineData" not in parts[0]
    assert "mediaResolution" not in seen_bodies[0]["generationConfig"]
    await client.close()


@pytest.mark.asyncio
async def test_executor_uses_text_only_delta_on_step2_with_saved_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    gbuf = DesktopGBuffer()
    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=800.0)
    gbuf.update_from_sources(
        app_id="Brave Browser", window_title="Game",
        dom_elements=(GBufferElement("e1", "Play", "button", "dom", (200.0, 200.0, 80.0, 32.0), "Brave Browser", supports_invoke=True),),
    )

    seen_calls: list[tuple[bool, list[str]]] = []

    class _StatefulPlanner:
        supports_text_only_turns = True

        async def plan_visual_step(self, _goal: str, *, screenshot_png: bytes | None, history: list[str], **_kw: Any) -> VisualPlanOutcome:
            seen_calls.append((screenshot_png is not None, list(history)))
            if len(seen_calls) == 1:
                return VisualPlanOutcome(
                    step=VisualPlanStep(
                        action="click", x=240.0, y=216.0, label="Play",
                        state_summary="Game active; move=1", next_obs="text_only",
                    ),
                    provider="gemini", model="gemini-helium", latency_ms=10.0,
                )
            return VisualPlanOutcome(
                step=VisualPlanStep(action="done", text="Finished fast via text delta"),
                provider="gemini", model="gemini-helium", latency_ms=5.0,
            )

    frame_idx = [0]

    def _cap(_r: ScreenRect | None) -> _vt.CapturedWindow:
        frame_idx[0] += 1
        img = Image.new("RGB", (1000, 800), (20 * frame_idx[0], 25, 30))
        if frame_idx[0] >= 2:
            gbuf.update_from_sources(
                app_id="Brave Browser", window_title="Game",
                dom_elements=(
                    GBufferElement("e1", "Play", "button", "dom", (200.0, 200.0, 80.0, 32.0), "Brave Browser", supports_invoke=True),
                    GBufferElement("e2", "Next Move", "button", "dom", (400.0, 300.0, 90.0, 32.0), "Brave Browser", supports_invoke=True),
                ),
            )
        return _vt.CapturedWindow(image=img, window_bounds=bounds, backend="test")

    ex = VisualActionExecutor(
        visual_planner=_StatefulPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        desktop_gbuffer=gbuf,
        capture_fn=_cap,
        action_runner=lambda _s, **_kw: (True, "Clicked Play"),
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = await ex.run("play chess", ContextProbe(utterance="play chess", active_app="Brave Browser"), max_steps=4)
    assert res.status == "ok"
    assert len(seen_calls) == 2
    assert seen_calls[0][0] is True  # Step 1 sent image
    assert seen_calls[1][0] is False  # Step 2 ran zero-image text_only!
    assert any("[LIVE STATE: Game active; move=1]" in h for h in seen_calls[1][1])


def test_full_board_guard_and_compact_history() -> None:
    from opendive_daemon.stateful_vision import compact_visual_history

    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=800.0)
    f0 = Image.new("RGB", (1000, 800), (20, 20, 20))
    f1 = f0.copy()
    for x in range(360, 440):
        for y in range(260, 340):
            f1.putpixel((x, y), (220, 180, 40))

    ws = WorldStateTracker()
    ws.commit_observation(
        mode="full", active_app="Brave Browser", active_url="https://www.chess.com/play",
        window_bounds=bounds, curr_snap=None, curr_frame=f0, transform=None,
    )
    ws.note_action_outcome(changed=True, action_kind="drag")
    # After a drag or when allow_roi=False (board games), keep full board view instead of tiny 1-square ROI.
    mode_drag, box_drag = ws.decide_mode(
        step_idx=2, active_app="Brave Browser", active_url="https://www.chess.com/play",
        window_bounds=bounds, curr_snap=None, delta_count=0, curr_frame=f1, allow_roi=True,
    )
    assert mode_drag == "full" and box_drag is None

    ws.note_action_outcome(changed=True, action_kind="click")
    mode_game, box_game = ws.decide_mode(
        step_idx=2, active_app="Brave Browser", active_url="https://www.chess.com/play",
        window_bounds=bounds, curr_snap=None, delta_count=0, curr_frame=f1, allow_roi=False,
    )
    assert mode_game == "full" and box_game is None

    # compact_visual_history preserves [LIVE STATE] and [PLAN] headers while capping long action logs.
    lines = ["[LIVE STATE: move 12]", "[PLAN: play chess]", *[f"Step {i}: Drag piece" for i in range(1, 16)]]
    compacted = compact_visual_history(lines, max_recent=6)
    assert compacted[0] == "[LIVE STATE: move 12]"
    assert compacted[1] == "[PLAN: play chess]"
    assert len(compacted) == 8 and compacted[-1] == "Step 15: Drag piece"


@pytest.mark.asyncio
async def test_executor_retries_once_on_transient_gemini_parse_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_daemon.visual_executor.restore_non_hud_focus", lambda: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=800.0, height=600.0)
    attempts = [0]

    class _FlakyOncePlanner:
        supports_text_only_turns = True

        async def plan_visual_step(self, _goal: str, **_kw: Any) -> VisualPlanOutcome:
            attempts[0] += 1
            if attempts[0] == 1:
                raise RuntimeError("Vision planner response did not contain JSON: ")
            return VisualPlanOutcome(
                step=VisualPlanStep(action="done", text="Recovered after retry"),
                provider="gemini", model="gemini-helium", latency_ms=10.0,
            )

    ex = VisualActionExecutor(
        visual_planner=_FlakyOncePlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _r: _vt.CapturedWindow(image=Image.new("RGB", (800, 600), (15, 15, 15)), window_bounds=bounds, backend="test"),
        action_runner=lambda _s, **_kw: (True, "ok"),
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = await ex.run("play chess", ContextProbe(utterance="play chess", active_app="Brave Browser"), max_steps=3)
    assert res.status == "ok" and "Recovered after retry" in res.message
    assert attempts[0] == 2


def test_premature_game_done_veto_and_media_press_verification() -> None:
    from opendive_daemon.stateful_vision import check_premature_game_done
    from opendive_daemon.visual_batch_runner import (
        record_enter_hint_and_typed_focus,
        should_verify_step_action,
    )

    # Mid-game "done" after 1 move on "play chess" MUST be vetoed.
    veto = check_premature_game_done("play chess", "Made opening move e4", step_idx=3, max_steps=28, consecutive_vetoes=0)
    assert veto is not None and "GAME STILL IN PROGRESS" in veto
    # Explicit game-over or single-move request is allowed to finish.
    assert check_premature_game_done("play chess", "Checkmate! White won the game.", step_idx=12, max_steps=28) is None
    assert check_premature_game_done("play one move of chess", "Played e4", step_idx=2, max_steps=28) is None
    assert check_premature_game_done("play chess", "Stopped", step_idx=12, max_steps=28, consecutive_vetoes=2) is None

    # Media keypresses ('space', 'k', 'f') MUST be visually verified and diagnose no-op misses.
    space_step = VisualPlanStep(action="press", text="space", label="unpause video")
    k_step = VisualPlanStep(action="press", text="k", label="play video")
    assert should_verify_step_action(space_step, "unpause the video and play chess", False) is True
    assert should_verify_step_action(k_step, "unpause the video", False) is True
    hist: list[str] = []
    record_enter_hint_and_typed_focus(space_step, None, None, [None], False, hist)
    assert any("KEYPRESS HAD NO VISUAL EFFECT" in h for h in hist)
