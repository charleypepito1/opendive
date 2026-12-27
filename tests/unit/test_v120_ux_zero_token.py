"""Unit tests for v1.2.0 UX & Zero-Token features:
1. Top-left corner fling abort + co-work free-mouse mode (mouse_guard.py)
2. Shareable Zero-Token Workflow Bundles (workflow_bundles.py)
3. On-device Speaker Verification / Voice Lock (speaker_lock.py)
4. Circle-to-Ask region crop, Blindfold enforcement, and callout emission (circle_to_ask.py)
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from opendive_audio.speaker_lock import SpeakerLockStore
from opendive_daemon.circle_to_ask import crop_circled_region, handle_circle_ask
from opendive_daemon.workflow_bundles import export_workflow_bundle, import_workflow_bundle
from opendive_daemon.workflow_compiler import CompiledStep, CompiledWorkflow, WorkflowStore
from opendive_mcp.mouse_guard import MouseEventSample, PhysicalOverrideGuard
from opendive_mcp.qa_steer import ScreenQaEngine
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe


def _make_voice_signal(f0_hz: float, *, duration_s: float = 0.8, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    sig = (
        0.35 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.22 * np.sin(2.0 * np.pi * (f0_hz * 2.0) * t)
        + 0.14 * np.sin(2.0 * np.pi * (f0_hz * 3.0) * t)
        + 0.08 * np.sin(2.0 * np.pi * (f0_hz * 4.5) * t)
    )
    return sig.astype(np.float32)


def test_corner_fling_abort_and_cowork_free_mouse() -> None:
    reasons: list[str] = []
    guard = PhysicalOverrideGuard(reasons.append, corner_abort_enabled=True, corner_abort_px=12)
    guard.activate(anchor=(500.0, 500.0))
    guard.set_corner_only_mode(True)

    # Free mouse motion (e.g. playing Wordle during co-work) MUST NOT abort.
    assert not guard.handle_mouse_event(MouseEventSample(x=120.0, y=420.0, timestamp_ms=10.0))
    assert not guard.handle_mouse_event(MouseEventSample(x=380.0, y=640.0, timestamp_ms=30.0))
    assert reasons == []

    # Synthetic pointer at (0, 0) MUST NEVER self-abort.
    assert not guard.handle_mouse_event(MouseEventSample(x=0.0, y=0.0, timestamp_ms=50.0, is_injected=True))
    assert reasons == []

    # Physical fling into top-left corner (0, 0) MUST abort immediately.
    assert guard.handle_mouse_event(MouseEventSample(x=4.0, y=6.0, timestamp_ms=80.0))
    assert reasons == ["corner_abort"]
    assert guard.abort_reason == "corner_abort"


def test_zero_token_workflow_bundle_export_scrubs_and_import_validates(tmp_path: Path) -> None:
    src_store = WorkflowStore(path=tmp_path / "src_workflows.json")
    wf = CompiledWorkflow(
        workflow_id="cwf_yt_search01",
        template="search youtube for {query}",
        param_name="query",
        app_scope="Brave Browser",
        etld_scope="youtube.com",
        steps=(
            CompiledStep(action="open_url", target="https://www.youtube.com/results?search_query={query}"),
            CompiledStep(action="dom_click", target="first video result"),
        ),
        verified_runs=3,
        replay_hits=12,
    )
    src_store.save_workflow(wf)

    bundle_path = tmp_path / "shared.opendive.json"
    bundle = export_workflow_bundle(
        src_store,
        bundle_path,
        name="YouTube Pack by alice@example.com",
        description="Exported from /Users/alice/work",
    )
    assert bundle.zero_token is True
    assert "alice@example.com" not in bundle.name
    assert "/Users/alice" not in bundle.description
    assert bundle.workflows[0].replay_hits == 0

    dst_store = WorkflowStore(path=tmp_path / "dst_workflows.json")
    imported = import_workflow_bundle(dst_store, bundle_path)
    assert len(imported) == 1
    assert imported[0].workflow_id == "cwf_yt_search01"

    # Malicious bundle with destructive / shell step MUST be rejected on import.
    bad_bundle = tmp_path / "malicious.opendive.json"
    bad_bundle.write_text(json.dumps({
        "bundle_version": "1.0",
        "name": "bad",
        "zero_token": True,
        "workflows": [{
            "workflow_id": "cwf_bad_0001",
            "template": "delete stuff",
            "steps": [{"action": "dom_click", "target": "Delete Account", "submit": True}],
        }],
    }), encoding="utf-8")
    with pytest.raises(ValueError):
        import_workflow_bundle(dst_store, bad_bundle)


def test_speaker_lock_enrolls_matches_owner_and_rejects_other_voice(tmp_path: Path) -> None:
    vp_path = tmp_path / "voiceprint.json"
    store = SpeakerLockStore(path=vp_path, min_similarity=0.80)

    # Unenrolled fails open cleanly.
    owner_a = _make_voice_signal(130.0)
    assert store.verify(owner_a).accepted is True
    assert store.enrolled is False

    # Enroll owner voice & verify 0600 file persistence.
    assert store.enroll_sample(owner_a) is True
    assert store.enrolled is True
    assert vp_path.is_file()

    # Reloaded store matches owner voice (with slight pitch variation) and rejects starkly different voice.
    reloaded = SpeakerLockStore(path=vp_path, min_similarity=0.80)
    owner_b = _make_voice_signal(132.0)
    other_voice = _make_voice_signal(340.0)
    res_owner = reloaded.verify(owner_b)
    res_other = reloaded.verify(other_voice)
    assert res_owner.accepted is True
    assert res_owner.similarity > res_other.similarity
    assert res_other.accepted is False
    assert res_other.reason == "non_owner_voice"

    reloaded.reset()
    assert reloaded.enrolled is False
    assert not vp_path.exists()


@pytest.mark.asyncio
async def test_circle_to_ask_crops_emits_callout_and_respects_blindfold() -> None:
    # Build synthetic 320x200 PNG screen.
    img = Image.new("RGB", (320, 200), (20, 24, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_png = buf.getvalue()

    bounds = ev.ScreenRect(x=100, y=60, width=48, height=32)
    cropped = crop_circled_region(raw_png, bounds, screen_size=(320.0, 200.0), pad_px=20)
    crop_img = Image.open(io.BytesIO(cropped))
    assert crop_img.width == 88 and crop_img.height == 72

    emitted: list[ev.ServerEvent] = []
    seen_crops: list[bytes] = []

    def _fake_vision(query: str, img_bytes: bytes) -> str:
        seen_crops.append(img_bytes)
        return "Toggles mute for your microphone in this call."

    qa = ScreenQaEngine(vision_llm=_fake_vision)
    ans = await handle_circle_ask(
        ev.CircleAskEvent(bounds=bounds, question="What does this icon do?"),
        probe=ContextProbe(utterance="What does this icon do?", active_app="Discord", active_window_title="Voice Channel"),
        capture_screen_png=lambda: raw_png,
        qa_engine=qa,
        screen_size=(320.0, 200.0),
        emit=emitted.append,
    )
    assert "mute" in ans.answer.lower()
    assert len(seen_crops) == 1
    assert any(isinstance(e, ev.OverlayHighlightEvent) and e.target_id == "circle-ask-callout" for e in emitted)

    # Hard Blindfold on 1Password: zero capture, zero vision call!
    emitted.clear()
    seen_crops.clear()
    blocked = await handle_circle_ask(
        ev.CircleAskEvent(bounds=bounds, question="What is this?"),
        probe=ContextProbe(utterance="What is this?", active_app="1Password", active_window_title="Vault"),
        capture_screen_png=lambda: raw_png,
        qa_engine=qa,
        emit=emitted.append,
    )
    assert "blindfold" in blocked.answer.lower()
    assert seen_crops == []
    assert not any(isinstance(e, ev.OverlayHighlightEvent) for e in emitted)

    # Verify CSS scopes pointer-events:none via :not(.circle-ask-active) and wraps long circle callout labels.
    root = Path(__file__).resolve().parents[2]
    css = (root / "apps" / "overlay-tauri" / "ui" / "styles" / "overlay-canvas.css").read_text(encoding="utf-8")
    assert ".overlay-root:not(.circle-ask-active)" in css and ".overlay-root.circle-ask-active" in css
    assert '[data-target-id="circle-ask-callout"]' in css and "white-space: normal" in css

    # Verify JS uses important inline pointer-events override, restores on cancel, and sets inline lasso fill.
    js = (root / "apps" / "overlay-tauri" / "ui" / "js" / "overlay_circle_ask.js").read_text(encoding="utf-8")
    assert 'setProperty("pointer-events", "auto", "important")' in js
    assert 'removeProperty("pointer-events")' in js
    assert "setPointerCapture" in js

    # Verify macOS OverlayCanvasPanel can become key on click-through disable, dispatches on main thread,
    # registers both Option+D and Ctrl+Option+D, and exposes a Tray fallback item.
    panel_rs = (root / "apps" / "overlay-tauri" / "src-tauri" / "src" / "panel_macos.rs").read_text(encoding="utf-8")
    assert "panel!(OverlayCanvasPanel {\n            config: {\n                can_become_key_window: true," in panel_rs
    assert "run_on_main_thread" in panel_rs
    hotkey_rs = (root / "apps" / "overlay-tauri" / "src-tauri" / "src" / "hotkey_util.rs").read_text(encoding="utf-8")
    assert "Shortcut::new(Some(Modifiers::ALT), Code::KeyD)" in hotkey_rs
    assert "Shortcut::new(Some(Modifiers::CONTROL | Modifiers::ALT), Code::KeyD)" in hotkey_rs
    tray_rs = (root / "apps" / "overlay-tauri" / "src-tauri" / "src" / "tray.rs").read_text(encoding="utf-8")
    assert "Circle-to-Ask (Option+D)" in tray_rs and "trigger_circle_ask" in tray_rs
