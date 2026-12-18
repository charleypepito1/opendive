"""v3.2 Final App UX tests: 1-Click Chrome Extension Pairing, Shadow DOM Live Lenses, HUD A2UI & Runtime Controls."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import websockets
from websockets.typing import Origin

from opendive_daemon.browser_bridge import (
    DEFAULT_EXTENSION_ID,
    BrowserBridgeServer,
    PinnedTabIdentity,
)
from opendive_protocol.events import (
    RuntimeSettingsEvent,
    SurfaceCardEvent,
    UpdateRuntimeSettingsEvent,
    WsEnvelope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = REPO_ROOT / "apps" / "browser-extension"
UI_DIR = REPO_ROOT / "apps" / "overlay-tauri" / "ui"
UI_JS_DIR = UI_DIR / "js"


def _run_node(script: str) -> dict[str, Any]:
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    return json.loads(res.stdout)


def test_chrome_extension_manifest_popup_and_pairing_flow_in_node() -> None:
    manifest = json.loads((EXT_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["action"] == {"default_popup": "popup.html", "default_title": "OpenDive Turbo Bridge"}

    popup_html = (EXT_DIR / "popup.html").read_text(encoding="utf-8")
    popup_js = (EXT_DIR / "popup.js").read_text(encoding="utf-8")
    assert "http://" not in popup_html and "https://" not in popup_html
    assert ".innerHTML" not in popup_js and "eval(" not in popup_js
    for dom_id in ("status-pill", "ext-id", "blindfold-status", "token-input", "btn-save-pair", "btn-reconnect"):
        assert f'id="{dom_id}"' in popup_html

    script = f"""
    const storage = {{}};
    let wsCreated = 0;
    globalThis.WebSocket = class {{
      static OPEN = 1; static CONNECTING = 0;
      constructor() {{ wsCreated += 1; this.readyState = 0; }}
      close() {{ this.readyState = 3; }}
      send() {{}}
    }};
    globalThis.chrome = {{
      runtime: {{ id: "{DEFAULT_EXTENSION_ID}", sendMessage: null }},
      storage: {{
        local: {{
          async get(keys) {{ const out = {{}}; for (const k of [].concat(keys)) out[k] = storage[k]; return out; }},
          async set(obj) {{ Object.assign(storage, obj); }},
        }},
      }},
    }};
    const bg = require({json.dumps(str(EXT_DIR / "background.js"))});
    globalThis.chrome.runtime.sendMessage = (msg, cb) => {{ bg.handleRuntimeMessage(msg).then((res) => cb(res)); }};
    const popup = require({json.dumps(str(EXT_DIR / "popup.js"))});

    const mk = (id) => ({{ id, textContent: "", value: "", disabled: false, dataset: {{}}, listeners: {{}}, addEventListener(t, fn) {{ this.listeners[t] = fn; }} }});
    const els = Object.fromEntries(["status-pill","ext-id","blindfold-status","ws-endpoint","token-input","pair-form","btn-save-pair","btn-reconnect","popup-feedback"].map((k) => [k, mk(k)]));
    const ctrl = popup.initPopup({{ getElementById: (id) => els[id] || null }}, {{ setTimeout() {{ return 1; }} }});

    (async () => {{
      await new Promise((r) => setTimeout(r, 20));
      const beforeStatus = {{ label: els["status-pill"].textContent, state: els["status-pill"].dataset.state, extId: els["ext-id"].textContent, bf: els["blindfold-status"].textContent }};
      const connPreview = ctrl.applyStatus({{ connected: true, authenticated: true, hasToken: true, extensionId: "{DEFAULT_EXTENSION_ID}", port: 18766, blindfold: {{ enabled: true, block_incognito: true }} }});
      els["token-input"].value = "  super-secret-256bit-pairing-token  ";
      const saveRes = await ctrl.saveAndPair({{ preventDefault() {{}} }});
      const reconRes = await ctrl.triggerReconnect();
      console.log(JSON.stringify({{ beforeStatus, connPreview, saveRes, reconRes, storedToken: storage.opendive_pairing_token, inputCleared: els["token-input"].value, wsCreated }}));
    }})();
    """
    data = _run_node(script)
    assert data["beforeStatus"]["label"] == "Pairing Token Needed" and data["beforeStatus"]["state"] == "needs_token"
    assert data["beforeStatus"]["extId"] == DEFAULT_EXTENSION_ID and "Incognito Blocked" in data["beforeStatus"]["bf"]
    assert data["connPreview"] == {"state": "connected", "label": "Connected · Authenticated"}
    assert data["saveRes"]["ok"] is True and data["reconRes"]["ok"] is True
    assert data["storedToken"] == "super-secret-256bit-pairing-token" and data["inputCleared"] == ""
    assert data["wsCreated"] >= 2


def test_shadow_dom_live_lens_tracks_resize_scroll_and_flips_stale_on_drift_in_node() -> None:
    script = f"""
    const domPin = require({json.dumps(str(EXT_DIR / "dom_pin.js"))});
    let resizeCb = null, resizeDisconnected = false, scrollListeners = 0;
    const winListeners = {{}};
    let rect = {{ left: 40, top: 60, width: 180, height: 32 }};

    function makeNode(tag) {{
      return {{
        tagName: tag.toUpperCase(), id: "", className: "", textContent: "",
        style: {{}}, dataset: {{}}, children: [], parentNode: null, shadowRoot: null,
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        replaceChildren(...kids) {{ this.children = []; for (const c of kids) this.appendChild(c); }},
        remove() {{ if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((x) => x !== this); }},
        attachShadow(opts) {{ this.shadowRoot = makeNode("shadow"); this.shadowRoot.mode = opts.mode; return this.shadowRoot; }},
      }};
    }}
    const docEl = makeNode("html");
    const targetEl = {{ tagName: "TR", getBoundingClientRect() {{ return rect; }} }};
    globalThis.window = globalThis;
    globalThis.location = {{ origin: "https://vendors.example", href: "https://vendors.example/pricing" }};
    globalThis.__odDomRev = 4;
    globalThis.addEventListener = (type, fn) => {{ (winListeners[type] ||= []).push(fn); if (type === "scroll") scrollListeners += 1; }};
    globalThis.removeEventListener = (type, fn) => {{ winListeners[type] = (winListeners[type] || []).filter((f) => f !== fn); }};
    globalThis.ResizeObserver = class {{ constructor(cb) {{ resizeCb = cb; }} observe() {{}} disconnect() {{ resizeDisconnected = true; }} }};
    globalThis.document = {{
      documentElement: docEl, createElement: makeNode,
      getElementById(id) {{ return docEl.children.find((c) => c.id === id) || null; }},
      querySelector(sel) {{ return sel === "#row-1" ? targetEl : null; }},
    }};

    const pin = {{ origin: "https://vendors.example", href: "https://vendors.example/pricing", domRevision: 4 }};
    const r1 = domPin.renderAnchoredHighlightsInPage([{{ selector: "#row-1", label: "Vendor Rate" }}], pin);
    const scrollAfterMount = scrollListeners;
    const host = docEl.children.find((c) => c.id === "__opendive_lens_host");
    const box = host.shadowRoot.children[1].children[0], badge = box.children[0];
    const initialSnap = {{
      hostPointerEvents: host.style.cssText.includes("pointer-events:none"),
      shadowMode: host.shadowRoot.mode, top: box.style.top, stale: badge.dataset.stale, text: badge.textContent,
    }};

    rect = {{ left: 40, top: 120, width: 180, height: 32 }};
    winListeners.scroll.forEach((fn) => fn());
    const afterScrollTop = box.style.top;

    // __odDomRev mutation flips badge to amber STALE automatically on ResizeObserver tick!
    globalThis.__odDomRev = 5;
    resizeCb();
    const afterRevDrift = {{ stale: badge.dataset.stale, text: badge.textContent, stateStale: globalThis.__odLensState.stale }};

    // Restore rev, test href drift flip!
    globalThis.__odDomRev = 4;
    globalThis.location.href = "https://vendors.example/checkout";
    winListeners.scroll.forEach((fn) => fn());
    const afterHrefDrift = {{ stale: badge.dataset.stale, text: badge.textContent }};

    const cleared = domPin.clearAnchoredHighlightsInPage();
    const hostAfterClear = docEl.children.find((c) => c.id === "__opendive_lens_host") || null;

    globalThis.location.href = "https://vendors.example/pricing";
    globalThis.chrome = {{
      tabs: {{ async query() {{ return [{{ id: 9, windowId: 1, url: "https://vendors.example/pricing", title: "Vendors", incognito: false }}]; }} }},
      scripting: {{ async executeScript({{ func, args = [] }}) {{ return [{{ result: await func(...args), documentId: "DOC-9", frameId: 0 }}]; }} }},
    }};
    const bg = require({json.dumps(str(EXT_DIR / "background.js"))});
    (async () => {{
      const rpcRender = await bg.handleRpc("render_lens_highlights", {{ items: [{{ bounds: {{ x: 1, y: 2, width: 50, height: 20 }}, label: "Match" }}] }});
      const rpcClear = await bg.handleRpc("clear_lens_highlights", {{}});
      console.log(JSON.stringify({{ r1, initialSnap, scrollAfterMount, afterScrollTop, afterRevDrift, afterHrefDrift, cleared, hostAfterClear, resizeDisconnected, rpcRender, rpcClear }}));
    }})();
    """
    data = _run_node(script)
    assert data["r1"]["ok"] is True and data["r1"]["count"] == 1 and data["r1"]["stale"] is False
    assert data["initialSnap"]["hostPointerEvents"] is True and data["initialSnap"]["shadowMode"] == "open"
    assert data["initialSnap"]["top"] == "60px" and data["initialSnap"]["stale"] == "false"
    assert data["scrollAfterMount"] == 1 and data["afterScrollTop"] == "120px"
    assert data["afterRevDrift"]["stale"] == "true" and data["afterRevDrift"]["text"].startswith("STALE · ")
    assert data["afterHrefDrift"]["stale"] == "true" and data["afterHrefDrift"]["text"].startswith("STALE · ")
    assert data["cleared"]["cleared"] is True and data["hostAfterClear"] is None and data["resizeDisconnected"] is True
    assert data["rpcRender"]["ok"] is True and data["rpcRender"]["count"] == 1 and data["rpcClear"]["cleared"] is True


@pytest.mark.asyncio
async def test_browser_bridge_pairing_info_and_lens_rpc_helpers(tmp_path: Path) -> None:
    bridge = BrowserBridgeServer(port=0, token_path=tmp_path / "bridge_tok")
    port = await bridge.start()
    pin = PinnedTabIdentity(window_id=2, tab_id=11, document_id="DOC-LENS", origin="https://docs.example", href="https://docs.example/spec", dom_revision=3)
    seen_rpcs: list[tuple[str, dict[str, Any]]] = []

    async def _fake_ext() -> None:
        async with websockets.connect(f"ws://127.0.0.1:{port}/browser", origin=Origin(f"chrome-extension://{DEFAULT_EXTENSION_ID}")) as ws:
            await ws.send(json.dumps({"type": "auth_hello", "token": bridge.pairing_token}))
            _ = await ws.recv()
            async for raw in ws:
                req = json.loads(raw)
                seen_rpcs.append((req["method"], req["params"]))
                res = {"ok": True, "count": len(req["params"]["items"]), "stale": False} if req["method"] == "render_lens_highlights" else {"ok": True, "cleared": True}
                await ws.send(json.dumps({"id": req["id"], "ok": True, "result": res}))

    info_before = bridge.get_pairing_info()
    assert info_before == {
        "token": bridge.pairing_token, "extension_id": DEFAULT_EXTENSION_ID,
        "ws_url": f"ws://127.0.0.1:{port}/browser", "connected": False, "token_path": str(tmp_path / "bridge_tok"),
    }

    task = asyncio.create_task(_fake_ext())
    try:
        for _ in range(30):
            if bridge.is_connected:
                break
            await asyncio.sleep(0.02)
        assert bridge.get_pairing_info()["connected"] is True

        r_out = await bridge.render_lens_highlights([{"selector": "#row-1", "label": "Match"}], pin=pin)
        c_out = await bridge.clear_lens_highlights(pin=pin)
        assert r_out["ok"] is True and r_out["count"] == 1 and c_out["cleared"] is True
        assert seen_rpcs[0][0] == "render_lens_highlights" and seen_rpcs[0][1]["pin"]["documentId"] == "DOC-LENS"
        assert seen_rpcs[1][0] == "clear_lens_highlights"
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await bridge.stop()


def test_hud_a2ui_six_primitives_and_live_runtime_controls_in_node() -> None:
    a2ui_src = (UI_JS_DIR / "a2ui_cards.js").read_text(encoding="utf-8")
    assert ".innerHTML" not in a2ui_src and "eval(" not in a2ui_src
    assert "./js/a2ui_cards.js" in (UI_DIR / "index.html").read_text(encoding="utf-8")

    surface_event = SurfaceCardEvent(
        card_id="card-1", task_id="task-7", epoch=2, title="Pricing Live Lens", subtitle="3 tabs pinned",
        primitives=[
            {"kind": "sourced_table", "columns": ["Vendor", "License", "Price"], "rows": [[{"value": "Acme", "quote": "Acme Pro $0.40/1M", "source_ref": "Tab 1"}, {"status": "unavailable"}, {"value": "$0.40"}]]},
            {"kind": "comparison_row", "label": "Nordic-CA", "raw": "0.002 CAD / 1K", "normalized": "$1.45 USD / 1M", "delta": "1000x + FX"},
            {"kind": "typed_slider_toggle", "label": "USD to CAD FX", "op": "fx", "base_value": 10, "min": 1.2, "max": 1.6, "step": 0.05, "value": 1.35, "unit_out": "CAD", "original_unit": "USD", "missing_count": 1, "toggle_label": "Apply 15% tax", "checked": False, "toggle_multiplier": 1.15},
            {"kind": "quote_link", "quote": "Rate changed to $1.25 per million tokens.", "source_ref": "Tab 2", "captured_at_ms": 1734000000000, "captured_hash": "abc123", "current_hash": "def456"},
            {"kind": "stale_badge", "reason": "Tab 2 DOM mutated", "reason_code": "tab_identity_changed"},
            {"kind": "anchored_highlight", "label": "Row #2", "dom_revision": 4, "stale": False},
        ],
    )
    rt_event = RuntimeSettingsEvent(
        mic_privacy_mode="standby_gated", mic_hardware_open=True, live_mode_enabled=True,
        active_brain="gemini", browser_bridge_connected=True, global_hotkey="Option+Space",
    )

    hud_src = (UI_JS_DIR / "hud_pill.js").read_text(encoding="utf-8")
    ws_uri = (UI_JS_DIR / "ws_client.js").as_uri()
    script = f"""
    const listeners = {{}}, stageChildren = [];
    function mkEl(tag, id = "") {{
      return {{
        id, tagName: tag.toUpperCase(), hidden: false, disabled: false, value: "", checked: false,
        textContent: "", title: "", className: "", dataset: {{}}, style: {{}}, attrs: {{}},
        children: [], evs: {{}}, scrollTop: 0, scrollLeft: 0, scrollWidth: 0,
        classList: {{ toggle() {{}} }}, focus() {{}},
        setAttribute(k, v) {{ this.attrs[k] = String(v); }}, getAttribute(k) {{ return this.attrs[k] || ""; }},
        appendChild(c) {{ this.children.push(c); return c; }},
        replaceChildren(...kids) {{ this.children = [...kids]; }},
        addEventListener(t, fn) {{ (this.evs[t] ||= []).push(fn); }},
        dispatch(t, ev = {{}}) {{ (this.evs[t] || []).forEach((fn) => fn({{ target: this, ...ev }})); }},
        getContext() {{ return {{ setTransform(){{}}, clearRect(){{}}, beginPath(){{}}, lineTo(){{}}, stroke(){{}}, translate(){{}}, scale(){{}}, arc(){{}}, fill(){{}} }}; }},
      }};
    }}
    const findAll = (root, pred, out = []) => {{
      if (!root) return out;
      if (pred(root)) out.push(root);
      for (const c of root.children || []) findAll(c, pred, out);
      return out;
    }};
    const baseIds = [
      ["btn-command","button"],["hud-pill","div"],["voice-trace","canvas"],["work-trace","canvas"],
      ["state-label","b"],["transcript-text","span"],["step-count","code"],["btn-abort","button"],
      ["result","div"],["result-message","b"],["result-meta","time"],["context-strip","div"],["context-text","span"],
      ["command-bar","form"],["btn-mode","button"],["command-input","input"],["command-close","button"],
      ["btn-mic-privacy","button"],["btn-live-mode","button"],["bridge-dot","span"],
      ["confirm-card","section"],["confirm-risk","strong"],["confirm-title","h2"],["countdown-label","time"],
      ["confirm-summary","p"],["confirm-details","pre"],["btn-veto","button"],["btn-cancel","button"],
      ["btn-approve","button"],["countdown-track","div"],["countdown-fill","div"],
      ["qa-card","article"],["qa-source","b"],["qa-tts","span"],["qa-close","button"],["qa-answer","p"],["qa-citations","div"],
      ["blindfold","section"],["blindfold-app","b"],["blindfold-message","p"],
    ];
    const els = Object.fromEntries(baseIds.map(([id, tag]) => [id, mkEl(tag, id)]));
    const confirmCopy = mkEl("div"), qaBody = mkEl("div");
    globalThis.document = {{ hidden: true, hasFocus: () => false, addEventListener() {{}}, createElement: (t) => mkEl(t) }};
    const stage = {{
      dataset: {{}}, innerHTML: "", ownerDocument: globalThis.document,
      appendChild(c) {{ stageChildren.push(c); return c; }},
      querySelector(sel) {{
        if (sel.startsWith("#")) {{
          const id = sel.slice(1);
          if (els[id]) return els[id];
          for (const root of stageChildren) {{ const hit = findAll(root, (n) => n.id === id)[0]; if (hit) return hit; }}
          return null;
        }}
        return sel === ".confirm-copy" ? confirmCopy : sel === ".qa-body" ? qaBody : null;
      }},
    }};
    Object.defineProperty(globalThis, "navigator", {{ value: {{ platform: "MacIntel" }}, configurable: true }});
    globalThis.devicePixelRatio = 2;
    globalThis.matchMedia = () => ({{ matches: true, addEventListener() {{}} }});
    globalThis.requestAnimationFrame = () => 0;
    globalThis.cancelAnimationFrame = () => {{}};
    globalThis.window = {{ addEventListener(t, fn) {{ (listeners[t] ||= []).push(fn); }}, setTimeout() {{ return 1; }}, clearTimeout() {{}} }};

    (async () => {{
      const ws = await import({json.dumps(ws_uri)});
      const sent = []; let seq = 0;
      const client = {{
        sendEvent(ev) {{ seq += 1; sent.push(ws.buildWsEnvelope(seq, ev, 1734000000000 + seq)); return true; }},
        sendTypedCommand(t, s) {{ return this.sendEvent(ws.createTypedCommandEvent(t, s)); }},
        sendConfirmDecision(id, d) {{ return this.sendEvent(ws.createConfirmDecisionEvent(id, d)); }},
        sendAbortRequest(r) {{ return this.sendEvent(ws.createAbortRequestEvent(r)); }},
        sendHudFocusChanged(f) {{ return this.sendEvent(ws.createHudFocusChangedEvent(f)); }},
        sendSetMode(m, a) {{ return this.sendEvent(ws.createSetModeEvent(m, a)); }},
        sendUpdateRuntimeSettings(o) {{ return this.sendEvent(ws.createUpdateRuntimeSettingsEvent(o)); }},
      }};
      new Function({json.dumps(a2ui_src)})();
      const createHud = new Function("stage", "client", "timers", {json.dumps(hud_src)} + "\\nreturn createHud(stage, client, timers);");
      const hud = createHud(stage, client, globalThis.window);

      const idleCommandHidden = els["command-bar"].hidden;
      hud.dispatchEvent({json.dumps(rt_event.model_dump())});
      const rtApplied = {{ micText: els["btn-mic-privacy"].textContent, liveText: els["btn-live-mode"].textContent, bridgeConnected: els["bridge-dot"].dataset.connected }};
      els["btn-mic-privacy"].onclick();
      els["btn-live-mode"].onclick();
      const rtAfterToggle = {{ micText: els["btn-mic-privacy"].textContent, liveText: els["btn-live-mode"].textContent }};

      const sentBeforeSlider = sent.length;
      hud.dispatchEvent({json.dumps(surface_event.model_dump())});
      const surfaceCard = stage.querySelector("#surface-card"), surfaceBody = stage.querySelector("#surface-body");
      const primitiveKinds = surfaceBody.children.map((c) => c.dataset.primitive);
      const unavailPills = findAll(surfaceBody, (n) => (n.className || "").includes("a2ui-pill-unavailable")).map((n) => n.textContent);

      const rangeInput = findAll(surfaceBody, (n) => n.className === "a2ui-range")[0];
      const chkInput = findAll(surfaceBody, (n) => n.className === "a2ui-checkbox")[0];
      const sliderOut = findAll(surfaceBody, (n) => n.className === "a2ui-slider-output")[0];
      const initialFormulaOut = sliderOut.textContent;
      rangeInput.value = "1.50"; rangeInput.dispatch("input");
      const afterSliderOut = sliderOut.textContent;
      chkInput.checked = true; chkInput.dispatch("change");
      const afterToggleOut = sliderOut.textContent;
      const sentAfterSlider = sent.length;

      findAll(surfaceBody, (n) => n.className === "a2ui-quote-chip")[0].dispatch("click");
      const previewVisible = !stage.querySelector("#surface-quote-preview").hidden;
      const quoteLinkStale = findAll(surfaceBody, (n) => n.dataset?.primitive === "quote_link")[0].dataset.stale;
      stage.querySelector("#btn-surface-dismiss").dispatch("click");
      const hiddenAfterDismiss = surfaceCard.hidden;

      console.log(JSON.stringify({{ idleCommandHidden, rtApplied, rtAfterToggle, primitiveKinds, unavailPills, initialFormulaOut, afterSliderOut, afterToggleOut, sentBeforeSlider, sentAfterSlider, previewVisible, quoteLinkStale, hiddenAfterDismiss, sent }}));
    }})();
    """
    data = _run_node(script)
    assert data["idleCommandHidden"] is True
    assert data["rtApplied"] == {"micText": "Mic: Always-On", "liveText": "Live: On", "bridgeConnected": "true"}
    assert data["rtAfterToggle"] == {"micText": "Mic: Trigger", "liveText": "Live: Off"}
    assert data["primitiveKinds"] == ["sourced_table", "comparison_row", "typed_slider_toggle", "quote_link", "stale_badge", "anchored_highlight"]
    assert data["unavailPills"] == ["unavailable"]
    assert (data["initialFormulaOut"], data["afterSliderOut"], data["afterToggleOut"]) == ("13.50 CAD", "15.00 CAD", "17.25 CAD")
    assert data["sentBeforeSlider"] == data["sentAfterSlider"]
    assert data["previewVisible"] is True and data["quoteLinkStale"] == "true" and data["hiddenAfterDismiss"] is True

    envelopes = [WsEnvelope.model_validate(f) for f in data["sent"]]
    assert isinstance(envelopes[0].event, UpdateRuntimeSettingsEvent) and envelopes[0].event.mic_privacy_mode == "mic_only_on_trigger"
    assert isinstance(envelopes[1].event, UpdateRuntimeSettingsEvent) and envelopes[1].event.live_mode_enabled is False


def test_setup_wizard_browser_extension_pairing_card_in_node() -> None:
    setup_html = (UI_DIR / "setup.html").read_text(encoding="utf-8")
    setup_js = (UI_JS_DIR / "setup.js").read_text(encoding="utf-8")
    assert "apps/browser-extension" in setup_html and 'id="btn-copy-bridge-token"' in setup_html
    assert "get_browser_pairing_token" in setup_js

    script = f"""
    const copied = [];
    let invokeMode = "ok";
    const mk = (id) => ({{ id, textContent: "", value: "", hidden: false, disabled: false, checked: false, className: "", style: {{}}, dataset: {{}}, evs: {{}}, replaceChildren(){{}}, appendChild(){{}}, addEventListener(t, fn) {{ (this.evs[t] ||= []).push(fn); }} }});
    const ids = [
      "error-message","error-panel","mic-select","bt-note","secrets-cloudflare","secrets-openrouter","secrets-byom",
      "byom-key-label","frontier-cap","frontier-key-wrap","groq-box","frontier-badge","btn-install","footer-summary",
      "router-grid","profile-grid","drive-chips","cache-dir-input","btn-rescan","scan-status","btn-test-mic",
      "btn-apply-dir","btn-launch","btn-copy-bridge-token","bridge-token-status","bridge-pair-badge",
    ];
    const els = Object.fromEntries(ids.map((id) => [id, mk(id)]));
    globalThis.document = {{ getElementById: (id) => els[id] || null, querySelectorAll: () => [], createElement: (t) => mk(t) }};
    Object.defineProperty(globalThis, "navigator", {{ value: {{ clipboard: {{ async writeText(txt) {{ copied.push(txt); }} }} }}, configurable: true }});
    globalThis.window = {{
      __TAURI__: {{
        core: {{
          async invoke(cmd) {{
            if (cmd === "scan_pc_setup") return new Promise(() => {{}});
            if (cmd === "get_browser_pairing_token") {{
              if (invokeMode === "ok") return {{ token: "tok-v32-abc123", extension_id: "{DEFAULT_EXTENSION_ID}" }};
              throw new Error("Token file not created yet");
            }}
            return null;
          }},
        }},
      }},
    }};
    new Function({json.dumps(setup_js)})();

    (async () => {{
      els["btn-copy-bridge-token"].evs.click[0]();
      await new Promise((r) => setTimeout(r, 20));
      const okState = {{ btn: els["btn-copy-bridge-token"].textContent, status: els["bridge-token-status"].textContent, copied: [...copied] }};
      invokeMode = "missing";
      els["btn-copy-bridge-token"].evs.click[0]();
      await new Promise((r) => setTimeout(r, 20));
      const fallbackState = {{ badge: els["bridge-pair-badge"].textContent, status: els["bridge-token-status"].textContent }};
      console.log(JSON.stringify({{ okState, fallbackState }}));
    }})();
    """
    data = _run_node(script)
    assert data["okState"]["btn"] == "Copied!" and data["okState"]["copied"] == ["tok-v32-abc123"]
    assert "Copied!" in data["okState"]["status"]
    assert data["fallbackState"]["badge"] == "Not Ready" and "Token file not created yet" in data["fallbackState"]["status"]
