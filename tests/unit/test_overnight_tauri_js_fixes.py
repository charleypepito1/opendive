"""Unit tests for Wave 2D overlay JS reliability fixes (Audit B F07, F11)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
JS_ROOT = REPO_ROOT / "apps" / "overlay-tauri" / "ui" / "js"


def _run_node(script: str) -> dict[str, Any]:
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    return json.loads(res.stdout)


def _hud_harness_preamble(platform: str = "Win32") -> str:
    files = ", ".join(json.dumps(str(JS_ROOT / n)) for n in ("plan_card.js", "a2ui_cards.js", "v34_surfaces.js", "hud_pill.js"))
    return f"""
    const fs = require("fs");
    const vm = require("vm");
    const escCalls = [];
    const listeners = {{}};

    function makeEl(tag = "div") {{
      return {{
        tagName: tag.toUpperCase(),
        id: "", type: "", className: "", hidden: false, disabled: false,
        textContent: "", title: "", value: "", checked: false,
        dataset: {{}}, style: {{ setProperty() {{}} }}, attrs: {{}}, children: [],
        scrollTop: 0, scrollLeft: 0, scrollWidth: 0, width: 0, height: 0,
        classList: {{ toggle() {{}} }},
        setAttribute(k, v) {{ this.attrs[k] = String(v); }},
        getAttribute(k) {{ return this.attrs[k] || ""; }},
        focus() {{}}, addEventListener() {{}},
        appendChild(child) {{ this.children.push(child); if (child && child.id) els.set(child.id, child); return child; }},
        insertBefore(node) {{ this.children.push(node); return node; }},
        replaceChildren(...kids) {{ this.children = [...kids]; }},
        get firstChild() {{ return this.children[0] || null; }},
        get lastChild() {{ return this.children[this.children.length - 1] || null; }},
        getContext() {{ return {{ setTransform() {{}}, clearRect() {{}}, beginPath() {{}}, lineTo() {{}}, stroke() {{}}, translate() {{}}, scale() {{}}, arc() {{}}, fill() {{}} }}; }},
      }};
    }}

    const els = new Map();
    const getEl = (sel) => {{
      const key = sel.replace(/^#/, "");
      if (!els.has(key)) {{ const node = makeEl(); node.id = key; els.set(key, node); }}
      return els.get(key);
    }};
    const doc = {{
      hidden: true, hasFocus: () => false, addEventListener() {{}},
      createElement: (tag) => makeEl(tag), createTextNode: (v) => ({{ nodeType: 3, data: String(v) }}),
      createRange: () => ({{ selectNodeContents() {{}} }}),
    }};
    const stage = {{
      innerHTML: "", dataset: {{}}, ownerDocument: doc, querySelector: getEl,
      appendChild(child) {{ if (child && child.id) els.set(child.id, child); return child; }},
    }};
    const sandbox = {{
      window: {{
        __TAURI__: {{ core: {{ invoke(cmd, arg) {{ if (cmd === "set_escape_dismiss") escCalls.push(Boolean(arg?.active)); return Promise.resolve(); }} }} }},
        addEventListener(type, fn) {{ listeners[type] = fn; }}, setTimeout: () => 1, clearTimeout() {{}},
      }},
      document: doc, navigator: {{ platform: {json.dumps(platform)} }},
      matchMedia: () => ({{ matches: true, addEventListener() {{}} }}),
      performance: {{ now: () => 0 }}, devicePixelRatio: 1,
      cancelAnimationFrame() {{}}, requestAnimationFrame: () => 0, setTimeout: () => 1, clearTimeout() {{}},
      Date, Math, Number, String, Boolean, Array, Object, Set, Map,
    }};
    sandbox.globalThis = sandbox;
    for (const f of [{files}]) vm.runInNewContext(fs.readFileSync(f, "utf8"), sandbox);
    const client = {{
      sendTypedCommand: () => true, sendAbortRequest: () => true, sendConfirmDecision: () => true,
      sendResumeHold: () => true, sendRevisePlan: () => true, sendMacroDecision: () => true, sendSkillDecision: () => true,
    }};
    const hud = sandbox.createHud(stage, client, sandbox.window);
    const currentEsc = () => (escCalls.length ? escCalls[escCalls.length - 1] : false);
    """


def test_macos_hud_routes_circle_shortcut_without_toggling_command() -> None:
    data = _run_node(
        _hud_harness_preamble("MacIntel")
        + """
    let triggers = 0;
    sandbox.window.__TAURI__.core.invoke = cmd => { if (cmd === "trigger_circle_ask") triggers++; };
    const press = mods => {
      hud.focus();
      listeners.keydown({key: "D", code: "KeyD", preventDefault() {}, ...mods});
      return [triggers, hud.getState().commandOpen];
    };
    console.log(JSON.stringify([
      press({ctrlKey:true, shiftKey:true}),
      press({ctrlKey:true, shiftKey:true, repeat:true}),
      press({ctrlKey:true, altKey:true, key:"∂"}),
      press({metaKey:true}),
      press({ctrlKey:true, metaKey:true, shiftKey:true}),
      press({ctrlKey:true, shiftKey:true}),
    ]));
    """
    )
    assert data == [[1, False], [1, False], [2, False], [2, True], [2, True], [3, False]]


def test_macos_command_survives_focus_loss_until_explicit_dismissal() -> None:
    data = _run_node(
        _hud_harness_preamble("MacIntel")
        + """
    const input = getEl("command-input"), form = getEl("command-bar");
    const snapshot = () => [hud.getState().commandOpen, !form.hidden, currentEsc(), input.value];
    getEl("btn-command").onclick();
    input.value = "open notes";
    listeners.blur();
    const blur = snapshot();
    hud.focus();
    hud.resignKey();
    const resign = snapshot();
    hud.handleEscape();
    const escape = snapshot();
    hud.setCommand(true); input.value = "cancel this";
    getEl("command-close").onclick();
    const close = snapshot();
    hud.setCommand(true); input.value = "open notes";
    hud.resignKey();
    const sent = [];
    client.sendTypedCommand = text => { sent.push(text); return true; };
    form.onsubmit({ preventDefault() {} });
    hud.dispatchEvent({ type: "state_changed", state: "IDLE" });
    console.log(JSON.stringify({blur, resign, escape, close, sent, submitted: snapshot()}));
    """
    )
    assert data["blur"] == data["resign"] == [True, True, True, "open notes"]
    assert data["escape"] == data["close"] == data["submitted"] == [False, False, False, ""]
    assert data["sent"] == ["open notes"]


def test_f07_global_escape_excludes_windows_command_held_and_toasts() -> None:
    script = (
        _hud_harness_preamble()
        + """
    const results = {};

    // Enabled for ARMED
    hud.dispatchEvent({ type: "state_changed", state: "ARMED" });
    results.armed = currentEsc();

    // Routing and execution use double Escape. HELD has its own controls.
    hud.dispatchEvent({ type: "state_changed", state: "ROUTING" });
    results.routing = currentEsc();

    hud.dispatchEvent({ type: "state_changed", state: "EXECUTING" });
    results.executing = currentEsc();

    hud.dispatchEvent({ type: "state_changed", state: "HELD" });
    results.held = currentEsc();

    hud.dispatchEvent({ type: "state_changed", state: "IDLE" });
    results.idle = currentEsc();

    // Windows keeps its local command-bar Escape behavior.
    hud.setCommand(true);
    results.command = currentEsc();
    hud.setCommand(false);

    // Disabled for passive v34 toasts (undo_result, skill_proposal)
    hud.dispatchEvent({ type: "undo_result", ok: true, description: "Undid scroll", remaining: 1 });
    results.undoToast = currentEsc();

    hud.dispatchEvent({
      type: "skill_proposal",
      skill_id: "sk1",
      app_label: "Chrome",
      summary: "Press Ctrl+L",
      shortcut: "Ctrl+L",
      provenance: "USER_OVERRIDE",
      variant: "proposal",
    });
    results.skillToast = currentEsc();
    hud.reset();

    // Enabled for qa_answer, confirm_request, plan_card, surface_card
    hud.dispatchEvent({ type: "qa_answer", query: "Q", answer: "A", citations: [], source: "ax", speaking_tts: false });
    results.qaAnswer = currentEsc();
    hud.reset();

    hud.dispatchEvent({ type: "confirm_request", action_id: "a1", risk: "red", title: "Delete", summary: "Confirm" });
    results.confirm = currentEsc();
    hud.reset();

    hud.dispatchEvent({
      type: "plan_card", task_id: "t1", epoch: 1, approval_id: "ap1",
      scope: "File", target: "a.txt", pending_change: "rename", risk: "red",
    });
    results.planCard = currentEsc();
    hud.reset();

    hud.dispatchEvent({ type: "surface_card", card_id: "c1", title: "Summary", primitives: [] });
    results.surfaceCard = currentEsc();

    console.log(JSON.stringify(results));
    """
    )
    data = _run_node(script)
    assert data == {
        "armed": True,
        "routing": True,
        "executing": True,
        "held": False,
        "idle": False,
        "command": False,
        "undoToast": False,
        "skillToast": False,
        "qaAnswer": True,
        "confirm": True,
        "planCard": True,
        "surfaceCard": True,
    }


def test_f11_hud_clears_stale_plan_card_and_surface_card_on_state_change() -> None:
    script = (
        _hud_harness_preamble()
        + """
    // 1. Stale #plan-card cleared on IDLE and ARMED, preserved during AWAITING_CONFIRM / HELD
    hud.dispatchEvent({
      type: "plan_card", task_id: "t1", epoch: 2, approval_id: "ap1",
      scope: "Repo", target: "main", pending_change: "push", risk: "red",
    });
    const planOpen = hud.getState().activePlan !== null && !getEl("plan-card").hidden;

    hud.dispatchEvent({ type: "state_changed", state: "AWAITING_CONFIRM" });
    const planKeptInConfirm = hud.getState().activePlan !== null;

    hud.dispatchEvent({ type: "state_changed", state: "HELD" });
    const planKeptInHeld = hud.getState().activePlan !== null;

    hud.dispatchEvent({ type: "state_changed", state: "IDLE" });
    const planClearedOnIdle = hud.getState().activePlan === null && getEl("plan-card").hidden;

    hud.dispatchEvent({
      type: "plan_card", task_id: "t2", epoch: 3, approval_id: "ap2",
      scope: "Repo", target: "dev", pending_change: "tag", risk: "red",
    });
    hud.dispatchEvent({ type: "state_changed", state: "ARMED" });
    const planClearedOnArmed = hud.getState().activePlan === null && getEl("plan-card").hidden;

    // 2. Stale #surface-card dismissed when state !== IDLE so #hud-pill is visible
    hud.reset();
    hud.dispatchEvent({ type: "surface_card", card_id: "s1", title: "Live Lens", primitives: [] });
    const surfaceOpen = hud.getState().activeSurface !== null && !getEl("surface-card").hidden;

    hud.dispatchEvent({ type: "state_changed", state: "ARMED" });
    const surfaceClearedOnArmed = hud.getState().activeSurface === null && getEl("surface-card").hidden;
    const hudPillVisibleOnArmed = !getEl("hud-pill").hidden;

    console.log(JSON.stringify({
      planOpen,
      planKeptInConfirm,
      planKeptInHeld,
      planClearedOnIdle,
      planClearedOnArmed,
      surfaceOpen,
      surfaceClearedOnArmed,
      hudPillVisibleOnArmed,
    }));
    """
    )
    data = _run_node(script)
    assert all(data.values()), f"Expected all assertions true, got: {data}"


def test_f11_overlay_canvas_stops_orbiting_cursor_on_qa_answer_confirm_and_armed() -> None:
    cursor_js = json.dumps(str(JS_ROOT / "overlay_agent_cursor.js"))
    canvas_js = json.dumps(str(JS_ROOT / "overlay_canvas.js"))
    script = f"""
    const fs = require("fs");
    const vm = require("vm");
    const visCalls = [];
    const timersQueue = [];

    function makeNode(tag = "div") {{
      return {{
        tagName: tag, className: "", textContent: "",
        dataset: {{}}, style: {{ setProperty() {{}} }}, attrs: {{}}, children: [],
        setAttribute(k, v) {{ this.attrs[k] = String(v); }},
        append(...kids) {{ this.children.push(...kids); }},
        replaceChildren(...kids) {{ this.children = [...kids]; }},
        remove() {{}},
      }};
    }}

    const root = {{
      clientWidth: 1920, clientHeight: 1080, dataset: {{}},
      style: {{ setProperty() {{}} }},
      querySelector: () => makeNode("svg"),
      append() {{}},
    }};
    const timers = {{
      setTimeout(fn, ms) {{ const id = timersQueue.length + 1; timersQueue.push({{ id, fn, ms, cleared: false }}); return id; }},
      clearTimeout(id) {{ const item = timersQueue.find((t) => t.id === id); if (item) item.cleared = true; }},
    }};
    const sandbox = {{
      window: {{
        __TAURI__: {{ core: {{ invoke(cmd, arg) {{ if (cmd === "set_overlay_visible") visCalls.push(arg.visible); return Promise.resolve(); }} }} }},
        devicePixelRatio: 1, screenX: 0, screenY: 0,
      }},
      document: {{
        createElement: (t) => makeNode(t),
        createElementNS: (_ns, t) => makeNode(t),
      }},
      navigator: {{ platform: "Win32", userAgent: "Windows" }},
      matchMedia: () => ({{ matches: true, addEventListener() {{}} }}),
      ResizeObserver: class {{ observe() {{}} unobserve() {{}} }},
      performance: {{ now: () => 0 }},
      Map, Set, Symbol, Math, Number, String, Boolean, Array, Object, JSON,
    }};
    sandbox.globalThis = sandbox;
    vm.runInNewContext(fs.readFileSync({cursor_js}, "utf8"), sandbox);
    vm.runInNewContext(fs.readFileSync({canvas_js}, "utf8"), sandbox);

    const overlay = sandbox.createOverlay(root, timers);

    overlay.dispatchEvent({{ type: "status_update", phase: "thinking" }});
    const whileThinking = overlay.getActiveCount();

    overlay.dispatchEvent({{ type: "qa_answer", query: "Q", answer: "A" }});
    const afterQa = overlay.getActiveCount();

    overlay.dispatchEvent({{ type: "status_update", phase: "thinking" }});
    overlay.dispatchEvent({{ type: "confirm_request", action_id: "c1", risk: "red", title: "T", summary: "S" }});
    const afterConfirm = overlay.getActiveCount();

    overlay.dispatchEvent({{ type: "status_update", phase: "thinking" }});
    overlay.dispatchEvent({{ type: "state_changed", state: "AWAITING_CONFIRM" }});
    const afterAwaiting = overlay.getActiveCount();

    overlay.dispatchEvent({{ type: "status_update", phase: "thinking" }});
    overlay.dispatchEvent({{ type: "state_changed", state: "ARMED" }});
    const afterArmed = overlay.getActiveCount();

    console.log(JSON.stringify({{ whileThinking, afterQa, afterConfirm, afterAwaiting, afterArmed, visCalls }}));
    """
    data = _run_node(script)
    assert data["whileThinking"] == 1
    assert data["afterQa"] == 0
    assert data["afterConfirm"] == 0
    assert data["afterAwaiting"] == 0
    assert data["afterArmed"] == 0
    assert data["visCalls"][-1] is False


def test_f11_ws_client_connect_gen_prevents_duplicate_sockets_and_stale_messages() -> None:
    ws_js_url = (JS_ROOT / "ws_client.js").as_uri()
    script = f"""
    const pendingHandshakes = [];
    const sockets = [];
    const receivedEvents = [];

    class FakeWebSocket {{
      static OPEN = 1;
      constructor(url) {{
        this.url = url;
        this.readyState = 1;
        this.closed = false;
        this.listeners = new Map();
        sockets.push(this);
      }}
      addEventListener(type, fn) {{
        if (!this.listeners.has(type)) this.listeners.set(type, []);
        this.listeners.get(type).push(fn);
      }}
      emit(type, payload) {{
        for (const fn of this.listeners.get(type) || []) fn(payload);
      }}
      close() {{ this.closed = true; this.readyState = 3; }}
      send() {{}}
    }}

    globalThis.WebSocket = FakeWebSocket;
    globalThis.window = {{
      __TAURI__: {{
        core: {{
          invoke(cmd) {{
            if (cmd === "get_ws_handshake") {{
              return new Promise((resolve) => pendingHandshakes.push(resolve));
            }}
            return Promise.resolve(null);
          }},
        }},
      }},
      addEventListener() {{}},
      removeEventListener() {{}},
    }};

    (async () => {{
      const {{ OpenDiveWsClient }} = await import({json.dumps(ws_js_url)});
      const client = new OpenDiveWsClient({{
        onEvent: (ev) => receivedEvents.push(ev.type),
      }});

      // Start first connection (awaits handshake #1)
      const p1 = client.start();
      // Trigger reconnectNow() before handshake #1 resolves (starts handshake #2)
      client.reconnectNow();

      // Resolve handshake #2 first (newer generation)
      pendingHandshakes[1]({{ ws_url: "ws://127.0.0.1:40002/events", token: "tok2" }});
      await new Promise((r) => setTimeout(r, 0));

      // Resolve handshake #1 AFTER #2 (stale generation must bail out)
      pendingHandshakes[0]({{ ws_url: "ws://127.0.0.1:40001/events", token: "tok1" }});
      await p1;
      await new Promise((r) => setTimeout(r, 0));

      const afterRaceSocketCount = sockets.length;
      const liveUrl = sockets[0]?.url ?? null;

      // Trigger another reconnect to create socket #2 and verify stale socket #1 messages are ignored
      client.reconnectNow();
      pendingHandshakes[2]({{ ws_url: "ws://127.0.0.1:40003/events", token: "tok3" }});
      await new Promise((r) => setTimeout(r, 0));

      const staleSocket = sockets[0];
      const currentSocket = sockets[1];
      staleSocket.emit("message", {{
        data: JSON.stringify({{ protocol_version: "1.0", seq: 1, timestamp_ms: 1, event: {{ type: "stale_event" }} }}),
      }});
      currentSocket.emit("message", {{
        data: JSON.stringify({{ protocol_version: "1.0", seq: 2, timestamp_ms: 2, event: {{ type: "state_changed", state: "IDLE" }} }}),
      }});

      client.destroy();
      console.log(JSON.stringify({{
        afterRaceSocketCount,
        liveUrl,
        staleClosed: staleSocket.closed,
        receivedEvents,
      }}));
    }})();
    """
    data = _run_node(script)
    assert data["afterRaceSocketCount"] == 1
    assert data["liveUrl"] == "ws://127.0.0.1:40002/events?token=tok2"
    assert data["staleClosed"] is True
    assert data["receivedEvents"] == ["state_changed"]
