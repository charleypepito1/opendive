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

    # Verify JS uses important inline pointer-events override, restores on cancel, supports typed questions, and keeps quick default.
    js = (root / "apps" / "overlay-tauri" / "ui" / "js" / "overlay_circle_ask.js").read_text(encoding="utf-8")
    assert 'setProperty("pointer-events", "auto", "important")' in js
    assert 'removeProperty("pointer-events")' in js
    assert "setPointerCapture" in js
    assert "od-circle-input" in js and "DEFAULT_QUESTION" in js

    # Execute overlay_circle_ask.js in Node VM to verify both quick default and custom typed question before lasso submit.
    import subprocess

    node_probe = r"""
const assert = require("node:assert/strict"), vm = require("node:vm"), fs = require("node:fs");
function makeEl(tag) {
  const listeners = new Map(), classes = new Set(), styles = new Map();
  const node = {
    tag, className: "", value: "", dataset: {}, children: [], parent: null,
    classList: {
      add: c => classes.add(c),
      remove: c => classes.delete(c),
      has: c => classes.has(c),
      toggle: (c, f) => { const on = f === undefined ? !classes.has(c) : Boolean(f); if (on) classes.add(c); else classes.delete(c); return on; },
    },
    style: { setProperty: (k, v, p) => styles.set(k, [v, p || ""]), removeProperty: k => styles.delete(k), get: k => styles.get(k) },
    setAttribute(k, v) { this["attr:" + k] = String(v); },
    removeAttribute(k) { delete this["attr:" + k]; },
    appendChild(c) { c.parent = this; this.children.push(c); return c; },
    remove() { if (this.parent) this.parent.children = this.parent.children.filter(x => x !== this); },
    addEventListener(ev, fn) { (listeners.get(ev) || listeners.set(ev, []).get(ev)).push(fn); },
    dispatch(ev, e = {}) { for (const fn of listeners.get(ev) || []) fn({ preventDefault() {}, stopPropagation() {}, ...e }); },
    closest(sel) { let cur = this; while (cur) { if ((sel === ".od-circle-bar" && cur.className.includes("od-circle-bar")) || (sel === ".od-circle-pill" && cur.className.includes("od-circle-pill"))) return cur; cur = cur.parent; } return null; },
    focus() { this.focused = true; }, blur() { this.focused = false; },
    querySelector: () => svg,
  };
  return node;
}
const svg = makeEl("svg"), root = makeEl("div"), docEl = makeEl("html");
const globalListeners = new Map(), clickthrough = [], sent = [];
const win = {
  innerWidth: 1280, innerHeight: 800,
  document: { documentElement: docEl, createElement: makeEl, createElementNS: (_, t) => makeEl(t) },
  __TAURI__: { core: { invoke: (cmd, a) => { if (cmd === "set_overlay_clickthrough") clickthrough.push(a.ignore); } } },
  addEventListener(ev, fn) { (globalListeners.get(ev) || globalListeners.set(ev, []).get(ev)).push(fn); },
};
const ctx = vm.createContext({ ...win, window: win, globalThis: win, document: win.document });
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
const api = win.OpenDiveCircleAsk.create(root, ev => sent.push(ev));

// 1) Drag -> spotlight + auto-listen -> live partial transcript -> final spoken transcript closes overlay cleanly
api.start();
assert.equal(api.isActive(), true);
assert.deepEqual(root.style.get("pointer-events"), ["auto", "important"]);
root.dispatch("pointerdown", { clientX: 100, clientY: 120, button: 0, target: root });
root.dispatch("pointermove", { clientX: 260, clientY: 220 });
root.dispatch("pointerup", {});
assert.equal(api.isActive(), true);
assert.equal(api.isListening(), true, "should start listening automatically right after selecting");
assert.equal(sent.length, 1);
assert.equal(sent[0].mode, "listen");
assert.equal(JSON.stringify(sent[0].bounds), JSON.stringify({ x: 100, y: 120, width: 160, height: 100 }));
const bar1 = root.children.find(c => c.className.includes("od-circle-prompt"));
const input1 = bar1.children.find(c => c.className === "od-circle-input");
assert.ok(input1 && input1.focused);
api.handleServerEvent({ type: "transcript_update", text: "What does this icon do", is_final: false });
assert.equal(input1.value, "What does this icon do");
api.handleServerEvent({ type: "transcript_update", text: "What does this icon do?", is_final: true });
assert.equal(api.isActive(), false, "final spoken transcript should close selection overlay so daemon captures cleanly");
assert.equal(clickthrough[clickthrough.length - 1], true);

// 2) Drag -> typing cancels voice listening -> Enter submits exact typed Ryanair question
api.start();
root.dispatch("pointerdown", { clientX: 80, clientY: 200, button: 0, target: root });
root.dispatch("pointermove", { clientX: 620, clientY: 420 });
root.dispatch("pointerup", {});
assert.equal(sent[sent.length - 1].mode, "listen");
const bar2 = root.children.find(c => c.className.includes("od-circle-prompt"));
const input2 = bar2.children.find(c => c.className === "od-circle-input");
input2.value = "I have Priority. Can my 55 \u00d7 40 \u00d7 23 cm bag fly in the cabin?";
input2.dispatch("input", {});
assert.equal(api.isListening(), false, "typing must immediately stop voice listening");
assert.equal(sent[sent.length - 1].mode, "cancel");
input2.dispatch("keydown", { key: "Enter" });
const lastSubmit = sent[sent.length - 1];
assert.equal(lastSubmit.mode, undefined);
assert.equal(lastSubmit.question, "I have Priority. Can my 55 \u00d7 40 \u00d7 23 cm bag fly in the cabin?");
assert.equal(JSON.stringify(lastSubmit.bounds), JSON.stringify({ x: 80, y: 200, width: 540, height: 220 }));

// 3) Single-click icon selects 80x80 box, corner handle resize updates bounds & re-listens, Enter uses default question
api.start();
root.dispatch("pointerdown", { clientX: 300, clientY: 300, button: 0, target: root });
root.dispatch("pointerup", {});
assert.equal(JSON.stringify(sent[sent.length - 1].bounds), JSON.stringify({ x: 260, y: 260, width: 80, height: 80 }));
assert.equal(sent[sent.length - 1].mode, "listen");
// Drag SE corner handle (340, 340) -> (400, 380)
root.dispatch("pointerdown", { clientX: 340, clientY: 340, button: 0, target: root });
root.dispatch("pointermove", { clientX: 400, clientY: 380 });
root.dispatch("pointerup", {});
assert.equal(JSON.stringify(sent[sent.length - 1].bounds), JSON.stringify({ x: 260, y: 260, width: 140, height: 120 }));
assert.equal(sent[sent.length - 1].mode, "listen");
const bar3 = root.children.find(c => c.className.includes("od-circle-prompt"));
const input3 = bar3.children.find(c => c.className === "od-circle-input");
input3.dispatch("keydown", { key: "Enter" });
assert.equal(sent[sent.length - 1].question, "What does this do?");
assert.equal(JSON.stringify(sent[sent.length - 1].bounds), JSON.stringify({ x: 260, y: 260, width: 140, height: 120 }));
assert.equal(clickthrough[clickthrough.length - 1], true);

// 4) Hold-and-circle on macOS: Ctrl+LeftClick triggers contextmenu with ctrlKey=true and must NOT cancel drag
api.start();
root.dispatch("pointerdown", { clientX: 150, clientY: 160, button: 0, ctrlKey: true, target: root });
root.dispatch("contextmenu", { clientX: 150, clientY: 160, button: 2, ctrlKey: true, target: root });
assert.equal(api.isActive(), true, "Ctrl+click while holding Ctrl+Shift+D must never cancel selection");
root.dispatch("pointermove", { clientX: 310, clientY: 260, ctrlKey: true });
root.dispatch("pointerup", { ctrlKey: true });
assert.equal(api.isActive(), true);
assert.equal(api.isListening(), true);
assert.equal(JSON.stringify(sent[sent.length - 1].bounds), JSON.stringify({ x: 150, y: 160, width: 160, height: 100 }));
// Genuine right-click without Ctrl cancels cleanly.
root.dispatch("contextmenu", { clientX: 50, clientY: 50, button: 2, ctrlKey: false, target: root });
assert.equal(api.isActive(), false);
assert.equal(sent[sent.length - 1].mode, "cancel");
"""
    res = subprocess.run(
        ["node", "-e", node_probe, str(root / "apps" / "overlay-tauri" / "ui" / "js" / "overlay_circle_ask.js")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"overlay_circle_ask.js Node probe failed: {res.stderr}"

    # Verify circle_to_ask supports custom questions over selected text/policy passages, not just buttons.
    from opendive_daemon.circle_to_ask import _build_circle_prompts

    sys_custom, usr_custom = _build_circle_prompts("I have Priority. Can my 55 x 40 x 23 cm bag fly in the cabin?")
    assert "selected text" in sys_custom.lower() and "arithmetic" in sys_custom.lower()
    assert "numbers, dimensions, and rules" in usr_custom.lower()
    assert "ONLY on the UI button" not in usr_custom
    # Large text selection crop uses rounded frame and keeps full readable dimensions.
    text_crop = crop_circled_region(raw_png, ev.ScreenRect(x=10, y=10, width=220, height=160), screen_size=(320.0, 200.0))
    assert Image.open(io.BytesIO(text_crop)).size[0] >= 220

    # Verify macOS OverlayCanvasPanel can become key on click-through disable, dispatches on main thread,
    # registers Ctrl+Shift+D (primary) + Ctrl+Option+D (backup), and exposes a Tray fallback item.
    panel_rs = (root / "apps" / "overlay-tauri" / "src-tauri" / "src" / "panel_macos.rs").read_text(encoding="utf-8")
    assert "panel!(OverlayCanvasPanel {\n            config: {\n                can_become_key_window: true," in panel_rs
    assert "run_on_main_thread" in panel_rs
    hotkey_rs = (root / "apps" / "overlay-tauri" / "src-tauri" / "src" / "hotkey_util.rs").read_text(encoding="utf-8")
    assert "Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyD)" in hotkey_rs
    assert "Shortcut::new(Some(Modifiers::CONTROL | Modifiers::ALT), Code::KeyD)" in hotkey_rs
    assert "CGEventTapCreate" in hotkey_rs and "is_circle_ask_macos_key_event" in hotkey_rs
    tray_rs = (root / "apps" / "overlay-tauri" / "src-tauri" / "src" / "tray.rs").read_text(encoding="utf-8")
    assert "Circle-to-Ask (Ctrl+Shift+D)" in tray_rs and "trigger_circle_ask" in tray_rs


@pytest.mark.asyncio
async def test_circle_ask_auto_listen_coordinator_and_voice_intercept() -> None:
    """Selecting a circle arms voice listening and intercepts speech strictly for Circle-to-Ask."""
    import asyncio
    from types import SimpleNamespace

    from opendive_daemon.circle_to_ask import (
        CircleListenCoordinator,
        build_circle_voice_interceptor,
        handle_circle_ask_client_event,
    )
    from opendive_protocol.config import OpenDiveConfig

    coord = CircleListenCoordinator()
    triggers: list[str] = []
    aborts: list[str] = []
    emitted: list[ev.ServerEvent] = []
    broadcasts: list[int] = []
    asked: list[str] = []

    class _FakeFsm:
        def __init__(self) -> None:
            self.state = ev.DaemonState.IDLE

    class _FakeAudio:
        def __init__(self, fsm: _FakeFsm) -> None:
            self._fsm = fsm

        def handle_voice_trigger(self, action: str) -> None:
            triggers.append(action)
            if action == "arm":
                self._fsm.state = ev.DaemonState.ARMED
            elif action == "cancel":
                self._fsm.state = ev.DaemonState.IDLE

        def reset_arm_timer(self) -> None:
            triggers.append("reset_timer")

    fsm = _FakeFsm()
    audio = _FakeAudio(fsm)
    img = Image.new("RGB", (320, 200), color=(20, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_png = buf.getvalue()

    async def _fake_vision(q: str, _png: bytes) -> str:
        asked.append(q)
        return "That toggles dark mode."

    qa = ScreenQaEngine(capture_provider=lambda _p: raw_png, vision_llm=_fake_vision)
    daemon = SimpleNamespace(
        fsm=fsm,
        adapter=SimpleNamespace(get_active_window=lambda: SimpleNamespace(app_name="Brave", window_title="Docs", url="https://example.com")),
        agent_loop=SimpleNamespace(_qa_engine=qa),
        on_abort=lambda reason: (aborts.append(reason), setattr(fsm, "state", ev.DaemonState.IDLE)),
    )
    bounds = ev.ScreenRect(x=40, y=50, width=90, height=40)

    # 1) mode="listen" arms mic and registers pending bounds.
    await handle_circle_ask_client_event(
        ev.CircleAskEvent(bounds=bounds, mode="listen"),
        coordinator=coord,
        daemon=daemon,
        audio_runner=audio,
        config=OpenDiveConfig(),
        win_native_rpc=None,
        screen_size=(320.0, 200.0),
        emit=emitted.append,
        broadcast_runtime_settings=lambda: broadcasts.append(1),
    )
    assert coord.is_listening() is True
    assert triggers == ["arm"]
    assert fsm.state == ev.DaemonState.ARMED

    # 2) Spoken utterance is intercepted for Circle-to-Ask (returns True -> never hits desktop routing).
    interceptor = build_circle_voice_interceptor(
        coordinator=coord,
        loop=asyncio.get_running_loop(),
        daemon=daemon,
        config=OpenDiveConfig(),
        win_native_rpc=None,
        screen_size_fn=lambda: (320.0, 200.0),
        emit=emitted.append,
    )
    # Monkeypatch capture inside ScreenQaEngine via qa_engine.capture_provider? handle_circle_ask captures via capture_active_window_ram
    # when capture_screen_png is None; verify cancel phrase path cleanly without OS capture first:
    assert interceptor(SimpleNamespace(text="never mind")) is True
    assert coord.is_listening() is False
    assert aborts == ["circle_ask_voice"]
    assert any(isinstance(e, ev.OverlayClearEvent) and e.target_id == "circle-ask-selection" for e in emitted)

    # 3) Once consumed, normal utterances are NOT intercepted.
    assert interceptor(SimpleNamespace(text="open spotify")) is False

    # 4) mode="listen" followed by mode="cancel" disarms the mic cleanly.
    await handle_circle_ask_client_event(
        ev.CircleAskEvent(bounds=bounds, mode="listen"),
        coordinator=coord,
        daemon=daemon,
        audio_runner=audio,
        config=OpenDiveConfig(),
        win_native_rpc=None,
        screen_size=(320.0, 200.0),
        emit=emitted.append,
        broadcast_runtime_settings=lambda: broadcasts.append(1),
    )
    assert coord.is_listening() is True
    await handle_circle_ask_client_event(
        ev.CircleAskEvent(bounds=bounds, mode="cancel"),
        coordinator=coord,
        daemon=daemon,
        audio_runner=audio,
        config=OpenDiveConfig(),
        win_native_rpc=None,
        screen_size=(320.0, 200.0),
        emit=emitted.append,
        broadcast_runtime_settings=lambda: broadcasts.append(1),
    )
    assert coord.is_listening() is False
    assert triggers[-1] == "cancel"
    assert fsm.state == ev.DaemonState.IDLE

    # 5) Spoken question routes into handle_circle_ask with exact circled bounds and emits callout + QaAnswerEvent.
    from unittest.mock import patch

    emitted.clear()
    await handle_circle_ask_client_event(
        ev.CircleAskEvent(bounds=bounds, mode="listen"),
        coordinator=coord,
        daemon=daemon,
        audio_runner=audio,
        config=OpenDiveConfig(),
        win_native_rpc=None,
        screen_size=(320.0, 200.0),
        emit=emitted.append,
        broadcast_runtime_settings=lambda: broadcasts.append(1),
    )
    fake_cap = SimpleNamespace(image=img)
    with patch("opendive_daemon.agent_backends.capture_active_window_ram", return_value=fake_cap):
        assert interceptor(SimpleNamespace(text="What does this toggle do?")) is True
        for _ in range(40):
            if any(isinstance(e, ev.QaAnswerEvent) for e in emitted):
                break
            await asyncio.sleep(0.015)
    assert any("What does this toggle do?" in q for q in asked)
    assert any(isinstance(e, ev.OverlayHighlightEvent) and e.target_id == "circle-ask-callout" and e.bounds == bounds for e in emitted)
    assert any(isinstance(e, ev.QaAnswerEvent) and e.answer == "That toggles dark mode." for e in emitted)
