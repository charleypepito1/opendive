"""Unit tests for Sprint 3: Transactional Undo Stack, Macro Learner, Protocol & Astra Bone Plate UI."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from opendive_daemon.macro_learner import (
    MacroLearner,
    is_macro_accept_utterance,
    is_macro_dismiss_utterance,
    normalize_intent_key,
)
from opendive_daemon.undo_stack import TransactionalUndoStack, UndoRecord, is_undo_utterance
from opendive_daemon.ws_server import CLIENT_EVENT_TYPES
from opendive_protocol import (
    MacroDecisionEvent,
    MacroSuggestionEvent,
    OverlayHighlightEvent,
    ScreenRect,
    UndoResultEvent,
    WsEnvelope,
    load_macros,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "ws_events.schema.json"
UI_ROOT = REPO_ROOT / "apps" / "overlay-tauri" / "ui"


def _run_node(script: str) -> dict[str, Any]:
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    return json.loads(res.stdout)


class _FakeBridge:
    def __init__(self, *, connected: bool = True, fail_methods: set[str] | None = None) -> None:
        self.is_connected = connected
        self.fail_methods = fail_methods or set()
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        self.calls.append((method, dict(params)))
        if method in self.fail_methods:
            return {"ok": False, "error": "unsupported"}
        return {"ok": True}


@pytest.mark.asyncio
async def test_undo_stack_ring_buffer_and_all_reverse_operations(tmp_path: Path) -> None:
    hotkeys: list[str] = []
    stack = TransactionalUndoStack(max_steps=10, hotkey_runner=lambda combo: (hotkeys.append(combo) or True))

    empty = await stack.undo_last()
    assert not empty.ok and empty.remaining == 0 and empty.description == "Nothing to undo"

    # Push 11 items -> oldest (#0) evicted, ring stays at 10.
    for i in range(11):
        stack.record(UndoRecord(action_id=f"a-{i}", kind="dictate", description=f"dictation #{i}"))
    assert stack.remaining == 10
    assert stack.history()[0].action_id == "a-1"
    top = stack.peek()
    assert top is not None and top.action_id == "a-10"

    # Clear and exercise every UndoKind across bridge + OS hotkeys.
    stack.clear()
    bridge = _FakeBridge(connected=True)

    # 1. close_tab via bridge open_url
    stack.record(action_id="ct-1", kind="close_tab", description="Close docs", url="https://docs.python.org", tab_title="Python Docs")
    r1 = await stack.undo_last(browser_bridge=bridge, platform="darwin")
    assert r1.ok and r1.kind == "close_tab" and r1.description == 'Reopened tab "Python Docs"' and r1.remaining == 0
    assert bridge.calls[-1] == ("open_url", {"url": "https://docs.python.org"})

    # 2. close_tab hotkey fallback (macOS vs Windows)
    stack.record(action_id="ct-2", kind="close_tab", description="Close tab", tab_title="News")
    r2_mac = await stack.undo_last(browser_bridge=None, platform="darwin")
    assert r2_mac.ok and hotkeys[-1] == "cmd+shift+t"
    stack.record(action_id="ct-3", kind="close_tab", description="Close tab", url="https://example.com")
    r2_win = await stack.undo_last(browser_bridge=_FakeBridge(connected=False), platform="win32")
    assert r2_win.ok and hotkeys[-1] == "ctrl+shift+t"

    # 3. navigate via bridge history_back + hotkey fallbacks
    stack.record(action_id="nav-1", kind="navigate", description="Open pricing", url="https://example.com/pricing")
    r3 = await stack.undo_last(browser_bridge=bridge, platform="darwin")
    assert r3.ok and r3.kind == "navigate" and "https://example.com/pricing" in r3.description
    assert bridge.calls[-1] == ("history_back", {})
    stack.record(action_id="nav-2", kind="navigate", description="Open docs", url="https://example.com/docs")
    r3_mac = await stack.undo_last(platform="darwin")
    assert r3_mac.ok and hotkeys[-1] == "cmd+["
    stack.record(action_id="nav-3", kind="navigate", description="Open docs", url="https://example.com/docs")
    r3_win = await stack.undo_last(platform="win32")
    assert r3_win.ok and hotkeys[-1] == "alt+left"

    # 4. type_dom (bridge + fallback) & dictate (macOS/Windows)
    stack.record(action_id="dom-1", kind="type_dom", description="typing reply")
    r4 = await stack.undo_last(browser_bridge=bridge, platform="darwin")
    assert r4.ok and r4.description == "Undid typing reply" and bridge.calls[-1] == ("undo_edit", {})
    stack.record(action_id="dom-2", kind="type_dom", description="typing search")
    r4_fb = await stack.undo_last(browser_bridge=_FakeBridge(connected=True, fail_methods={"undo_edit"}), platform="win32")
    assert r4_fb.ok and hotkeys[-1] == "ctrl+z"
    stack.record(action_id="dic-1", kind="dictate", description="dictated paragraph")
    r4_dic = await stack.undo_last(platform="darwin")
    assert r4_dic.ok and r4_dic.description == "Undid dictated paragraph" and hotkeys[-1] == "cmd+z"

    # 5. file_move safe reverse + overwrite protection
    src = tmp_path / "src_dir" / "notes.txt"
    dst = tmp_path / "dst_dir" / "notes.txt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("hello world", encoding="utf-8")
    stack.record(action_id="mv-1", kind="file_move", description="Move notes.txt", params={"src": str(src), "dst": str(dst)})
    r5 = await stack.undo_last()
    assert r5.ok and src.read_text(encoding="utf-8") == "hello world" and not dst.exists()

    # Refuse overwrite when src already exists
    dst.write_text("new copy", encoding="utf-8")
    stack.record(action_id="mv-2", kind="file_move", description="Move notes.txt", params={"src": str(src), "dst": str(dst)})
    r5_conflict = await stack.undo_last()
    assert not r5_conflict.ok and src.read_text(encoding="utf-8") == "hello world" and dst.exists()


def test_bilingual_undo_and_macro_voice_triggers() -> None:
    for phrase in ("undo", "Undo that!", "please undo last action", "annule ça", "Annule ca", "défais ça", "reviens en arrière"):
        assert is_undo_utterance(phrase), f"Expected undo match: {phrase!r}"
    for non_undo in ("", "open youtube", "undo button color", "save that"):
        assert not is_undo_utterance(non_undo), f"Unexpected undo match: {non_undo!r}"

    for accept in ("yes", "Save", "save it!", "oui", "enregistre"):
        assert is_macro_accept_utterance(accept)
    for dismiss in ("no", "Dismiss", "non", "ignore"):
        assert is_macro_dismiss_utterance(dismiss)


def test_macro_learner_sqlite_persistence_dismiss_and_toml_promotion(tmp_path: Path) -> None:
    assert normalize_intent_key("Hey OpenDive, please open daily standup!") == "open daily standup"
    assert normalize_intent_key("  S'il te plaît ouvre mon agenda  ") == "ouvre mon agenda"

    db_path = tmp_path / "db" / "macros.sqlite3"
    learner = MacroLearner(db_path, promote_threshold=3)
    chain = [{"action": "open_url", "target": "https://meet.example.com/standup"}, {"action": "click", "label": "Join"}]

    # 1st and 2nd repeats produce no suggestion.
    assert learner.record_workflow(app_or_domain="Chrome", utterance="Please open daily standup", action_chain=chain, kind="open_url", target="https://meet.example.com/standup") is None
    # Reload fresh instance to confirm SQLite persistence & clean connection closing.
    learner2 = MacroLearner(db_path, promote_threshold=3)
    assert learner2.record_workflow(app_or_domain="chrome", utterance="open daily standup!", action_chain=chain, kind="open_url", target="https://meet.example.com/standup") is None

    # 3rd identical repeat returns MacroSuggestion.
    suggestion = learner2.record_workflow(app_or_domain="CHROME", utterance="Open daily standup", action_chain=chain, kind="open_url", target="https://meet.example.com/standup")
    assert suggestion is not None
    assert suggestion.trigger_phrase == "open daily standup"
    assert suggestion.step_count == 2
    assert suggestion.estimated_ms == 5

    # Promote into an existing macros.toml while preserving prior macros & avoiding duplicate names.
    macros_toml = tmp_path / "macros.toml"
    macros_toml.write_text(
        'version = 1\n\n[[macros]]\nname = "open_daily_standup"\ntriggers = ["existing standup"]\nkind = "open_app"\ntarget = "Calendar"\nrisk = "green"\n',
        encoding="utf-8",
    )
    promoted = learner2.accept_suggestion(suggestion.suggestion_id, macros_toml)
    assert promoted is not None
    assert promoted.name == "open_daily_standup_2"
    assert promoted.kind == "open_url"
    assert promoted.target == "https://meet.example.com/standup"

    loaded = load_macros(macros_toml)
    assert len(loaded.macros) == 2
    assert {m.name for m in loaded.macros} == {"open_daily_standup", "open_daily_standup_2"}

    # Once promoted, further repeats do NOT re-suggest.
    assert learner2.record_workflow(app_or_domain="chrome", utterance="open daily standup", action_chain=chain) is None

    # Dismissed workflow is never re-suggested.
    chain2 = [{"action": "open_app", "target": "Spotify"}]
    for _ in range(2):
        assert learner2.record_workflow(app_or_domain="macOS", utterance="launch music", action_chain=chain2, kind="open_app", target="Spotify") is None
    sug2 = learner2.record_workflow(app_or_domain="macOS", utterance="launch music", action_chain=chain2, kind="open_app", target="Spotify")
    assert sug2 is not None
    assert learner2.dismiss_suggestion(sug2.suggestion_id) is True
    assert learner2.record_workflow(app_or_domain="macOS", utterance="launch music", action_chain=chain2, kind="open_app", target="Spotify") is None


def test_sprint3_protocol_events_roundtrip_and_schema_validate() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    rect = ScreenRect(x=200.0, y=140.0, width=36.0, height=36.0)
    samples = [
        OverlayHighlightEvent(target_id="vis-1-0", bounds=rect, label="Submit", style="preview", ttl_ms=180),
        OverlayHighlightEvent(target_id="vis-dry", bounds=rect, label="[dry-run] Submit", style="preview", ttl_ms=0),
        MacroSuggestionEvent(suggestion_id="sig-123", trigger_phrase="open standup", step_count=2, app_or_domain="chrome", estimated_ms=5),
        UndoResultEvent(ok=True, description='Reopened tab "Docs"', remaining=4),
        MacroDecisionEvent(suggestion_id="sig-123", decision="save"),
    ]
    for idx, evt in enumerate(samples, start=1):
        env = WsEnvelope(seq=idx, timestamp_ms=1735000000000 + idx, event=evt)
        validator.validate(env.model_dump(mode="json"))
        assert WsEnvelope.model_validate_json(env.model_dump_json()) == env
    assert MacroDecisionEvent in CLIENT_EVENT_TYPES


def test_zero_blue_bone_plate_audit_and_node_syntax() -> None:
    targets = [
        UI_ROOT / "styles" / "v34-surfaces.css",
        UI_ROOT / "styles" / "overlay-canvas.css",
        UI_ROOT / "js" / "v34_surfaces.js",
        UI_ROOT / "js" / "overlay_canvas.js",
        UI_ROOT / "index.html",
    ]
    hex_re = re.compile(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b")
    rgb_re = re.compile(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
    blue_words_re = re.compile(r"\b(?:cyan|aqua|dodgerblue|deepskyblue|royalblue|cornflowerblue|skyblue|steelblue|teal)\b", re.IGNORECASE)

    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert blue_words_re.search(text) is None, f"Forbidden blue/cyan keyword in {path.name}"
        for m in hex_re.finditer(text):
            raw = m.group(1)
            r, g, b = (int(raw[0] * 2, 16), int(raw[1] * 2, 16), int(raw[2] * 2, 16)) if len(raw) == 3 else (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
            assert not (b > r + 15 and b >= g - 10), f"Forbidden blue/cyan hex #{raw} in {path.name}"
        for m in rgb_re.finditer(text):
            r, g, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
            assert not (b > r + 15 and b >= g - 10), f"Forbidden blue/cyan rgb({r},{g},{b}) in {path.name}"

    for js_file in (UI_ROOT / "js" / "v34_surfaces.js", UI_ROOT / "js" / "overlay_canvas.js", UI_ROOT / "js" / "hud_pill.js"):
        chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"node --check failed for {js_file.name}: {chk.stderr}"


def test_overlay_canvas_preview_ring_click_and_dry_run_in_node() -> None:
    ov_path = json.dumps(str(UI_ROOT / "js" / "overlay_canvas.js"))
    script = f"""
    const fs = require("fs");
    const vm = require("vm");
    const scheduled = [];
    function makeNode(tag) {{
      return {{
        tagName: tag, attrs: {{}}, dataset: {{}}, style: {{}}, children: [],
        textContent: "", className: "", offsetWidth: 46, offsetHeight: 16,
        setAttribute(k, v) {{ this.attrs[k] = String(v); if (k === "class") this.className = String(v); }},
        getAttribute(k) {{ return this.attrs[k] || ""; }},
        append(...nodes) {{ for (const n of nodes) this.children.push(n); }},
        replaceChildren(...nodes) {{ this.children = [...nodes]; }},
        remove() {{ this.removed = true; }},
      }};
    }}
    const svg = makeNode("svg");
    const root = {{
      clientWidth: 1280, clientHeight: 800, children: [svg],
      querySelector(sel) {{ return sel === "svg" ? svg : null; }},
      append(...nodes) {{ for (const n of nodes) this.children.push(n); }},
    }};
    const sandbox = {{
      window: {{}},
      ResizeObserver: class {{ observe() {{}} unobserve() {{}} }},
      document: {{
        createElementNS(_ns, tag) {{ return makeNode(tag); }},
        createElement(tag) {{ return makeNode(tag); }},
      }},
    }};
    vm.runInNewContext(fs.readFileSync({ov_path}, "utf8"), sandbox);
    const timers = {{
      setTimeout(fn, ms) {{ scheduled.push({{ fn, ms }}); return scheduled.length; }},
      clearTimeout() {{}},
    }};
    const ov = sandbox.createOverlay(root, timers);
    ov.dispatchEvent({{ type: "overlay_highlight", target_id: "p1", bounds: {{ x: 100.4, y: 200.6, width: 36, height: 36 }}, label: "Submit", style: "preview", ttl_ms: 180 }});
    const g1 = svg.children[0];
    const tag1 = root.children[1];

    // Dry-run near top edge (cy=20 -> flips below)
    ov.dispatchEvent({{ type: "overlay_highlight", target_id: "p2", bounds: {{ x: 50, y: 2, width: 36, height: 36 }}, label: "[dry-run] Save", style: "preview", ttl_ms: 0 }});
    const g2 = svg.children[1];
    const tag2 = root.children[2];

    console.log(JSON.stringify({{
      count: ov.getActiveCount(),
      g1Class: g1.attrs.class,
      g1Transform: g1.attrs.transform,
      g1AriaHidden: g1.attrs["aria-hidden"],
      lockClass: g1.children[0].attrs.class,
      lockPaths: g1.children[0].children.map(p => [p.attrs.class, p.attrs["stroke-width"]]),
      crossClass: g1.children[1].attrs.class,
      crossPaths: g1.children[1].children.map(p => [p.attrs.class, p.attrs["stroke-width"]]),
      centerClass: g1.children[2].attrs.class,
      tag1: {{ text: tag1.textContent, mode: tag1.dataset.mode, placement: tag1.dataset.placement, cls: tag1.className }},
      tag2: {{ text: tag2.textContent, mode: tag2.dataset.mode, placement: tag2.dataset.placement }},
      ttlScheduled: scheduled.map(s => s.ms),
      g2Transform: g2.attrs.transform,
    }}));
    """
    data = _run_node(script)
    assert data["count"] == 2
    assert data["g1Class"] == "style-preview" and data["g1Transform"] == "translate(118 219)" and data["g1AriaHidden"] == "true"
    assert data["lockClass"] == "od-lock" and data["lockPaths"] == [["od-casing", "3.5"], ["od-ink", "1.5"]]
    assert data["crossClass"] == "od-crosshair" and data["crossPaths"] == [["od-casing", "3"], ["od-amber", "1"]]
    assert data["centerClass"] == "od-center-mark"
    assert data["tag1"] == {"text": "CLICK", "mode": "click", "placement": "above", "cls": "od-preview-tag"}
    assert data["tag2"] == {"text": "DRY RUN", "mode": "dry-run", "placement": "below"}
    assert data["ttlScheduled"] == [180]


def test_v34_surfaces_macro_hotkey_undo_and_priority_suppression_in_node() -> None:
    v34_path = json.dumps(str(UI_ROOT / "js" / "v34_surfaces.js"))
    hud_path = json.dumps(str(UI_ROOT / "js" / "hud_pill.js"))
    script = f"""
    const fs = require("fs");
    const vm = require("vm");
    const macroDecisions = [];
    const tauriInvokes = [];
    const activeTimers = new Map();
    let nextTimerId = 1;
    const makeEl = () => ({{
      hidden: false, textContent: "", title: "", value: "", className: "",
      dataset: {{}}, style: {{}}, attrs: {{}}, children: [], scrollTop: 0, scrollLeft: 0, scrollWidth: 0,
      classList: {{ toggle() {{}} }}, setAttribute(k, v) {{ this.attrs[k] = String(v); }},
      getAttribute(k) {{ return this.attrs[k] || ""; }}, focus() {{}},
      appendChild(c) {{ this.children.push(c); return c; }}, replaceChildren(...kids) {{ this.children = [...kids]; }},
      getContext() {{ return {{ setTransform(){{}}, clearRect(){{}}, beginPath(){{}}, lineTo(){{}}, stroke(){{}}, translate(){{}}, scale(){{}}, arc(){{}}, fill(){{}} }}; }},
    }});
    const els = new Map();
    const getEl = (sel) => {{ const k = sel.replace(/^#/, ""); if (!els.has(k)) els.set(k, makeEl()); return els.get(k); }};
    const stage = {{ innerHTML: "", dataset: {{}}, querySelector: getEl }};
    const timers = {{
      setTimeout(fn, ms) {{ const id = nextTimerId++; activeTimers.set(id, {{ fn, ms }}); return id; }},
      clearTimeout(id) {{ activeTimers.delete(id); }},
    }};
    const sandbox = {{
      window: {{
        __TAURI__: {{ core: {{ invoke(cmd, arg) {{ tauriInvokes.push([cmd, arg ?? null]); return Promise.resolve(); }} }} }},
        addEventListener() {{}}, setTimeout: timers.setTimeout, clearTimeout: timers.clearTimeout,
      }},
      document: {{ hidden: true, hasFocus: () => false, addEventListener() {{}}, createElement: makeEl, createTextNode: (v) => ({{ data: v }}) }},
      navigator: {{ platform: "MacIntel", userAgent: "Mac" }},
      matchMedia: () => ({{ matches: true, addEventListener() {{}} }}),
      performance: {{ now: () => 0 }}, devicePixelRatio: 2, cancelAnimationFrame() {{}}, requestAnimationFrame: () => 0,
    }};
    sandbox.globalThis = sandbox;
    vm.runInNewContext(fs.readFileSync({v34_path}, "utf8"), sandbox);
    vm.runInNewContext(fs.readFileSync({hud_path}, "utf8"), sandbox);
    const client = {{
      sendMacroDecision(id, decision) {{ macroDecisions.push([id, decision]); return true; }},
      sendConfirmDecision() {{ return true; }}, sendAbortRequest() {{ return true; }},
      sendTypedCommand() {{ return true; }},
    }};
    const hud = sandbox.createHud(stage, client, timers);

    // 1. Macro suggestion toast + priority suppression during safety confirm
    hud.dispatchEvent({{ type: "macro_suggestion", suggestion_id: "m1", trigger_phrase: "open standup", step_count: 2, estimated_ms: 5 }});
    const macroVisible = !getEl("macro-toast").hidden;
    const macroTrigger = getEl("macro-toast-trigger").textContent;
    const macroMeta = getEl("macro-toast-meta").textContent;

    // 2. Undo pill (2400 ms timer + replacement without stacking)
    hud.dispatchEvent({{ type: "undo_result", ok: true, description: "Reopened tab Docs", remaining: 4 }});
    const undoFirstTimerIds = [...activeTimers.keys()];
    hud.dispatchEvent({{ type: "undo_result", ok: true, description: "Undid typing", remaining: 3 }});
    const undoSecondTimers = [...activeTimers.values()].map(t => t.ms);
    const undoDesc = getEl("undo-pill-desc").textContent;
    const undoLeft = getEl("undo-pill-left").textContent;

    // 3. Safety confirmation suppresses both #macro-toast and #undo-pill
    hud.dispatchEvent({{ type: "confirm_request", action_id: "red-9", risk: "red", title: "Delete", summary: "Delete file" }});
    const hiddenDuringConfirm = {{ macro: getEl("macro-toast").hidden, undo: getEl("undo-pill").hidden }};
    hud.handleEscape(); // cancels confirm -> v34 surfaces reappear
    const visibleAfterConfirm = {{ macro: !getEl("macro-toast").hidden, undo: !getEl("undo-pill").hidden }};

    // 4. Click Save on #macro-toast
    getEl("btn-macro-save").onclick();
    const afterSave = {{ hidden: getEl("macro-toast").hidden, decisions: [...macroDecisions] }};

    // 5. Second macro dismissed via Esc
    hud.dispatchEvent({{ type: "macro_suggestion", suggestion_id: "m2", trigger_phrase: "mute mic", step_count: 1, estimated_ms: 5 }});
    hud.handleEscape();
    const afterEscDismiss = {{ hidden: getEl("macro-toast").hidden, decisions: [...macroDecisions] }};

    // 6. Hotkey conflict banner -> Setup invokes open_setup_wizard
    hud.dispatchEvent({{ type: "hotkey_conflict", hotkey: "Ctrl+Space", fallback: "Win+Alt+Space", error: "in use" }});
    const hkShown = {{ hidden: getEl("hotkey-banner").hidden, cur: getEl("hotkey-current").textContent, fb: getEl("hotkey-fallback-key").textContent }};
    getEl("btn-hotkey-setup").onclick();
    const hkAfterSetup = {{ hidden: getEl("hotkey-banner").hidden, setupInvoked: tauriInvokes.some(([c]) => c === "open_setup_wizard") }};

    // 7. Firing the 2400 ms undo timer hides #undo-pill
    for (const [id, t] of [...activeTimers.entries()]) {{ if (t.ms === 2400) {{ activeTimers.delete(id); t.fn(); }} }}
    const undoHiddenAfterTtl = getEl("undo-pill").hidden;

    console.log(JSON.stringify({{
      macroVisible, macroTrigger, macroMeta,
      undoFirstTimerCount: undoFirstTimerIds.length, undoSecondTimers, undoDesc, undoLeft,
      hiddenDuringConfirm, visibleAfterConfirm, afterSave, afterEscDismiss,
      hkShown, hkAfterSetup, undoHiddenAfterTtl,
    }}));
    """
    data = _run_node(script)
    assert data["macroVisible"] is True
    assert data["macroTrigger"] == "\u201copen standup\u201d"
    assert data["macroMeta"] == "2 steps \u00b7 <5 ms"
    assert data["undoFirstTimerCount"] == 1 and data["undoSecondTimers"] == [2400]
    assert data["undoDesc"] == "Undid typing" and data["undoLeft"] == "3 left"
    assert data["hiddenDuringConfirm"] == {"macro": True, "undo": True}
    assert data["visibleAfterConfirm"] == {"macro": True, "undo": True}
    assert data["afterSave"] == {"hidden": True, "decisions": [["m1", "save"]]}
    assert data["afterEscDismiss"] == {"hidden": True, "decisions": [["m1", "save"], ["m2", "dismiss"]]}
    assert data["hkShown"] == {"hidden": False, "cur": "Ctrl+Space", "fb": "Win+Alt+Space"}
    assert data["hkAfterSetup"] == {"hidden": True, "setupInvoked": True}
    assert data["undoHiddenAfterTtl"] is True
