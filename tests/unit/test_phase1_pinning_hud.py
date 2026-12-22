"""Phase 1 Workstream C tests: Pinned MV3 Document Identity, domRevision, Latched HOLD & Edit-the-Plan HUD."""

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
    BlindfoldBlockedError,
    BrowserBridgeServer,
    PinnedTabIdentity,
)
from opendive_protocol.events import (
    ConfirmDecisionEvent,
    ResumeHoldEvent,
    RevisePlanEvent,
    WsEnvelope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = REPO_ROOT / "apps" / "browser-extension"
UI_JS_DIR = REPO_ROOT / "apps" / "overlay-tauri" / "ui" / "js"
INDEX_HTML = REPO_ROOT / "apps" / "overlay-tauri" / "ui" / "index.html"


def _run_node(script: str) -> dict[str, Any]:
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    return json.loads(res.stdout)


def test_dom_pin_observer_fingerprint_and_verify_pinned_document_in_node() -> None:
    dom_pin_path = json.dumps(str(EXT_DIR / "dom_pin.js"))
    script = f"""
    const domPin = require({dom_pin_path});
    let observerCb = null, observeCount = 0;
    globalThis.MutationObserver = class {{
      constructor(cb) {{ observerCb = cb; }}
      observe() {{ observeCount += 1; }}
    }};
    globalThis.window = globalThis;
    globalThis.location = {{ origin: "https://app.example.com", href: "https://app.example.com/inbox" }};
    const btnEl = {{
      tagName: "BUTTON", id: "send-btn", innerText: "  Send   Now ",
      getAttribute(k) {{ return ({{ role: "button", name: "send", "aria-label": "Send Email" }})[k] || null; }},
    }};
    globalThis.document = {{
      documentElement: {{}},
      querySelector(sel) {{ return sel === "#send-btn" ? btnEl : null; }},
    }};

    const revInit1 = domPin.installDomRevisionObserver();
    const revInit2 = domPin.installDomRevisionObserver();

    // High-frequency noise must NOT bump __odDomRev.
    const videoNode = {{ tagName: "VIDEO", nodeType: 1, getAttribute: () => null }};
    const progressNode = {{ tagName: "DIV", nodeType: 1, getAttribute: (k) => k === "role" ? "progressbar" : null }};
    const plainDiv = {{ tagName: "DIV", nodeType: 1, getAttribute: () => null }};
    observerCb([
      {{ type: "attributes", target: videoNode, attributeName: "class" }},
      {{ type: "attributes", target: progressNode, attributeName: "aria-valuenow" }},
      {{ type: "attributes", target: plainDiv, attributeName: "class" }},
      {{ type: "attributes", target: btnEl, attributeName: "style" }},
      {{ type: "childList", target: plainDiv, addedNodes: [{{ nodeType: 3 }}], removedNodes: [] }},
    ]);
    const revAfterNoise = globalThis.__odDomRev;

    // Structural childList element addition bumps __odDomRev -> 2.
    observerCb([{{ type: "childList", target: plainDiv, addedNodes: [{{ tagName: "LI", nodeType: 1, getAttribute: () => null }}], removedNodes: [] }}]);
    const revAfterChild = globalThis.__odDomRev;

    // Interactive attribute mutation bumps __odDomRev -> 3.
    observerCb([{{ type: "attributes", target: btnEl, attributeName: "disabled" }}]);
    const revAfterAttr = globalThis.__odDomRev;

    const fp = domPin.computeElementFingerprint(btnEl);
    const basePin = {{ origin: "https://app.example.com", href: "https://app.example.com/inbox", domRevision: 3, strictRevision: true, selector: "#send-btn", elementFingerprint: fp }};
    const okCheck = domPin.verifyPinnedDocumentInPage(basePin);

    // SPA history.pushState URL drift -> target_stale.
    globalThis.location.href = "https://app.example.com/settings";
    const spaDrift = domPin.verifyPinnedDocumentInPage(basePin);

    // Cross-origin change -> tab_identity_changed.
    globalThis.location.origin = "https://evil.example.org";
    const originDrift = domPin.verifyPinnedDocumentInPage(basePin);

    // Restore URL, bump domRevision -> strict rejects, non-strict within drift allows.
    globalThis.location.origin = "https://app.example.com";
    globalThis.location.href = "https://app.example.com/inbox";
    globalThis.__odDomRev = 5;
    const revStrictFail = domPin.verifyPinnedDocumentInPage(basePin);
    const revLooseOk = domPin.verifyPinnedDocumentInPage({{ ...basePin, strictRevision: false, maxRevisionDrift: 2 }});

    // Element fingerprint mismatch -> target_stale.
    globalThis.__odDomRev = 3;
    btnEl.innerText = "Delete Account";
    const fpMismatch = domPin.verifyPinnedDocumentInPage(basePin);

    console.log(JSON.stringify({{
      observeCount, revInit1, revInit2, revAfterNoise, revAfterChild, revAfterAttr,
      fp, okCheck, spaDrift, originDrift, revStrictFail, revLooseOk, fpMismatch,
    }}));
    """
    data = _run_node(script)
    assert data["observeCount"] == 1 and data["revInit1"] == 1 and data["revInit2"] == 1
    assert (data["revAfterNoise"], data["revAfterChild"], data["revAfterAttr"]) == (1, 2, 3)
    assert data["fp"] == {"tag": "button", "role": "button", "id": "send-btn", "name": "send", "text": "Send Now", "ariaLabel": "Send Email"}
    assert data["okCheck"]["ok"] is True
    assert not data["spaDrift"]["ok"] and data["spaDrift"]["errorCode"] == "target_stale"
    assert not data["originDrift"]["ok"] and data["originDrift"]["errorCode"] == "tab_identity_changed"
    assert not data["revStrictFail"]["ok"] and data["revStrictFail"]["errorCode"] == "target_stale"
    assert data["revLooseOk"]["ok"] is True
    assert not data["fpMismatch"]["ok"] and data["fpMismatch"]["errorCode"] == "target_stale"


def test_background_mv3_pinned_execution_and_drift_rejection_in_node() -> None:
    bg_path = json.dumps(str(EXT_DIR / "background.js"))
    script = f"""
    const calls = {{ tabsGet: [], tabsQuery: 0, executeTargets: [] }};
    let mockTab = {{ id: 42, windowId: 7, url: "https://docs.example.com/page1", title: "Docs", incognito: false, discarded: false, frozen: false }};
    let pageState = {{ origin: "https://docs.example.com", href: "https://docs.example.com/page1", rev: 1, docId: "DOC-AAA" }};
    let rejectDocId = false;

    globalThis.window = globalThis;
    globalThis.location = {{ get origin() {{ return pageState.origin; }}, get href() {{ return pageState.href; }} }};
    Object.defineProperty(globalThis, "__odDomRev", {{ get() {{ return pageState.rev; }}, set(v) {{ pageState.rev = v; }}, configurable: true }});
    globalThis.MutationObserver = class {{ observe() {{}} }};
    const fakeBtn = {{
      tagName: "BUTTON", id: "go-btn", innerText: "Continue", clicked: 0,
      getBoundingClientRect() {{ return {{ x: 10, y: 20, width: 80, height: 30, bottom: 50, top: 20 }}; }},
      getAttribute(k) {{ return k === "role" ? "button" : null; }},
      scrollIntoView() {{}}, click() {{ this.clicked += 1; }},
    }};
    globalThis.innerHeight = 900;
    globalThis.scrollBy = () => {{}};
    globalThis.document = {{ documentElement: {{}}, querySelectorAll() {{ return [fakeBtn]; }}, querySelector() {{ return fakeBtn; }} }};

    globalThis.chrome = {{
      tabs: {{
        async query() {{ calls.tabsQuery += 1; return [mockTab]; }},
        async get(id) {{ calls.tabsGet.push(id); if (id !== mockTab.id) throw new Error("No tab"); return {{ ...mockTab }}; }},
      }},
      scripting: {{
        async executeScript({{ target, func, args = [] }}) {{
          calls.executeTargets.push(target);
          if (rejectDocId && target.documentIds && target.documentIds[0] !== pageState.docId) {{
            throw new Error("No document with id " + target.documentIds[0]);
          }}
          const result = await func(...args);
          return [{{ result, documentId: pageState.docId, frameId: 0 }}];
        }},
      }},
    }};

    const bg = require({bg_path});
    (async () => {{
      const snap = await bg.handleRpc("dom_snapshot", {{}});
      const queryCountAfterSnap = calls.tabsQuery;

      // 1. Valid pinned click uses chrome.tabs.get(42) and documentIds: ["DOC-AAA"], NEVER tabs.query!
      const clickOk = await bg.handleRpc("click_text", {{ query: "continue", pin: snap.pin }});
      const queryCountAfterPinnedClick = calls.tabsQuery;

      // 2. SPA pushState drift -> target_stale without mutating.
      pageState.href = "https://docs.example.com/page2";
      const clickSpaStale = await bg.handleRpc("click_text", {{ query: "continue", pin: snap.pin }});
      pageState.href = "https://docs.example.com/page1";

      // 3. Chromium documentId invalidation (navigation/reload) -> target_stale.
      pageState.docId = "DOC-BBB";
      rejectDocId = true;
      const docRejected = await bg.handleRpc("scroll_page", {{ direction: "down", pin: snap.pin }});
      pageState.docId = "DOC-AAA";
      rejectDocId = false;

      // 4. Discarded tab -> target_stale / tab_discarded_or_frozen.
      mockTab.discarded = true;
      const discardedRes = await bg.handleRpc("click_text", {{ query: "continue", pin: snap.pin }});
      mockTab.discarded = false;

      // 5. Window ID changed -> tab_identity_changed.
      mockTab.windowId = 99;
      const winChangedRes = await bg.handleRpc("click_text", {{ query: "continue", pin: snap.pin }});
      mockTab.windowId = 7;

      // 6. Pinned tab navigated to banking site -> BlindfoldBlockedError!
      mockTab.url = "https://chase.com/vault";
      let bfCode = null;
      try {{ await bg.handleRpc("click_text", {{ query: "continue", pin: snap.pin }}); }}
      catch (err) {{ bfCode = err.code || err.message; }}

      console.log(JSON.stringify({{
        snapPin: snap.pin, queryCountAfterSnap, queryCountAfterPinnedClick,
        clickOk, clickedTotal: fakeBtn.clicked, executeTargets: calls.executeTargets,
        clickSpaStale, docRejected, discardedRes, winChangedRes, bfCode,
      }}));
    }})();
    """
    data = _run_node(script)
    assert data["snapPin"] == {
        "windowId": 7, "tabId": 42, "frameId": 0, "documentId": "DOC-AAA",
        "origin": "https://docs.example.com", "href": "https://docs.example.com/page1", "domRevision": 1,
    }
    assert data["queryCountAfterSnap"] == 1 and data["queryCountAfterPinnedClick"] == 1
    assert data["clickOk"]["clicked"] is True and data["clickedTotal"] == 1
    assert any(t == {"tabId": 42, "documentIds": ["DOC-AAA"]} for t in data["executeTargets"])
    assert not data["clickSpaStale"]["ok"] and data["clickSpaStale"]["errorCode"] == "target_stale"
    assert not data["docRejected"]["ok"] and data["docRejected"]["errorCode"] == "target_stale"
    assert not data["discardedRes"]["ok"] and data["discardedRes"]["errorCode"] == "target_stale" and data["discardedRes"]["error"] == "tab_discarded_or_frozen"
    assert not data["winChangedRes"]["ok"] and data["winChangedRes"]["errorCode"] == "tab_identity_changed"
    assert data["bfCode"] == "blindfold_blocked"


@pytest.mark.asyncio
async def test_browser_bridge_pinned_identity_tracking_and_structured_error_codes(tmp_path: Path) -> None:
    pin_obj = PinnedTabIdentity(
        window_id=7, tab_id=42, document_id="DOC-123",
        origin="https://docs.example.com", href="https://docs.example.com/a",
        dom_revision=3, frame_id=0, element_fingerprint={"tag": "button", "id": "save"},
    )
    with pytest.raises(AttributeError):
        pin_obj.dom_revision = 9  # type: ignore[misc]
    assert PinnedTabIdentity.from_wire(pin_obj.to_wire()) == pin_obj
    with pytest.raises(ValueError, match="tabId"):
        PinnedTabIdentity.from_wire({"documentId": "DOC-1"})

    bridge = BrowserBridgeServer(port=0, token_path=tmp_path / "tok")
    port = await bridge.start()
    seen_pins: list[dict[str, Any] | None] = []

    async def _fake_ext() -> None:
        async with websockets.connect(
            f"ws://127.0.0.1:{port}/browser",
            origin=Origin(f"chrome-extension://{DEFAULT_EXTENSION_ID}"),
        ) as ws:
            await ws.send(json.dumps({"type": "auth_hello", "token": bridge.pairing_token}))
            _ = await ws.recv()
            async for raw in ws:
                req = json.loads(raw)
                method, params = req["method"], req.get("params", {})
                if method == "dom_snapshot":
                    await ws.send(json.dumps({"id": req["id"], "ok": True, "result": {"url": pin_obj.href, "title": "Docs", "pin": pin_obj.to_wire(), "elements": []}}))
                elif method == "click_text":
                    seen_pins.append(params.get("pin"))
                    q = params.get("query")
                    if q == "stale":
                        await ws.send(json.dumps({"id": req["id"], "ok": True, "result": {"ok": False, "errorCode": "target_stale", "error": "href_drift"}}))
                    elif q == "origin":
                        await ws.send(json.dumps({"id": req["id"], "ok": False, "code": "tab_identity_changed", "error": "origin_mismatch", "detail": "origin_mismatch"}))
                    elif q == "bank":
                        await ws.send(json.dumps({"id": req["id"], "ok": False, "code": "blindfold_blocked", "error": "blindfold_blocked", "detail": "Banking tab"}))
                    else:
                        await ws.send(json.dumps({"id": req["id"], "ok": True, "result": {"clicked": True, "label": "Save", "pin": pin_obj.to_wire()}}))

    task = asyncio.create_task(_fake_ext())
    try:
        for _ in range(30):
            if bridge.is_connected:
                break
            await asyncio.sleep(0.02)
        assert bridge.is_connected

        snap = await bridge.dom_snapshot()
        assert snap["pin"]["documentId"] == "DOC-123"
        assert bridge.last_pin == pin_obj
        assert bridge.get_pinned_identity(42) == pin_obj

        res_ok = await bridge.call("click_text", {"query": "save"}, pin=pin_obj)
        assert res_ok["clicked"] is True
        assert seen_pins[0] is not None and seen_pins[0]["documentId"] == "DOC-123"

        res_stale = await bridge.call("click_text", {"query": "stale"}, pin=pin_obj)
        assert res_stale["ok"] is False and res_stale["error_code"] == "target_stale"

        res_origin = await bridge.call("click_text", {"query": "origin"}, pin=pin_obj)
        assert res_origin["ok"] is False and res_origin["error_code"] == "tab_identity_changed"

        with pytest.raises(BlindfoldBlockedError) as bf_exc:
            await bridge.call("click_text", {"query": "bank"}, pin=pin_obj)
        assert bf_exc.value.error_code == "blindfold_blocked"
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await bridge.stop()


def test_hud_latched_hold_and_edit_the_plan_card_in_node() -> None:
    index_src = INDEX_HTML.read_text(encoding="utf-8")
    assert './js/plan_card.js' in index_src
    plan_src = (UI_JS_DIR / "plan_card.js").read_text(encoding="utf-8")
    hud_src = (UI_JS_DIR / "hud_pill.js").read_text(encoding="utf-8")
    ws_uri = (UI_JS_DIR / "ws_client.js").as_uri()

    script = f"""
    const listeners = {{}}, resizeCalls = [], scheduledTimers = [];
    const makeEl = (id, tag = "div") => ({{
      id, tagName: tag.toUpperCase(), hidden: false, disabled: false, value: "", textContent: "", title: "",
      dataset: {{}}, style: {{}}, scrollTop: 0, scrollLeft: 0, scrollWidth: 0, attrs: {{}},
      classList: {{ toggle() {{}} }}, focus() {{ this.focused = true; }}, replaceChildren() {{}},
      setAttribute(k, v) {{ this.attrs[k] = v; }}, getAttribute(k) {{ return this.attrs[k] || ""; }},
      getContext() {{ return {{ setTransform(){{}}, clearRect(){{}}, beginPath(){{}}, lineTo(){{}}, stroke(){{}}, translate(){{}}, scale(){{}}, arc(){{}}, fill(){{}} }}; }},
    }});
    const ids = [
      ["btn-command","button"],["hud-pill","div"],["voice-trace","canvas"],["work-trace","canvas"],
      ["state-label","b"],["transcript-text","span"],["step-count","code"],["btn-abort","button"],
      ["result","div"],["result-message","b"],["result-meta","time"],["context-strip","div"],["context-text","span"],
      ["command-bar","form"],["btn-mode","button"],["command-input","input"],["command-close","button"],
      ["confirm-card","section"],["confirm-risk","strong"],["confirm-title","h2"],["countdown-label","time"],
      ["confirm-summary","p"],["confirm-details","pre"],["btn-veto","button"],["btn-cancel","button"],
      ["btn-approve","button"],["countdown-track","div"],["countdown-fill","div"],
      ["qa-card","article"],["qa-source","b"],["qa-tts","span"],["qa-close","button"],["qa-answer","p"],["qa-citations","div"],
      ["blindfold","section"],["blindfold-app","b"],["blindfold-message","p"],
      ["hold-card","section"],["hold-badge","strong"],["hold-steps","code"],["hold-epoch","code"],
      ["hold-reason","p"],["hold-next-step","p"],["btn-hold-cancel","button"],["btn-hold-resume","button"],
      ["plan-card","section"],["plan-risk","strong"],["plan-title","h2"],["plan-expiry","time"],
      ["plan-summary","p"],["plan-scope-chip","span"],["plan-details","div"],["btn-plan-details","button"],
      ["plan-scope","span"],["plan-target","span"],["plan-pending-change","span"],["plan-verified-evidence","span"],
      ["plan-edit-scope","div"],["plan-input-scope","input"],["plan-save-scope","button"],
      ["plan-edit-target","div"],["plan-input-target","input"],["plan-save-target","button"],
      ["plan-edit-pending_change","div"],["plan-input-pending_change","input"],["plan-save-pending_change","button"],
      ["btn-plan-cancel","button"],["btn-plan-approve","button"],
    ];
    const els = Object.fromEntries(ids.map(([id, tag]) => [id, makeEl(id, tag)]));
    const confirmCopy = makeEl("confirm-copy"), qaBody = makeEl("qa-body");
    const stage = {{
      dataset: {{}}, innerHTML: "",
      querySelector(sel) {{ return sel.startsWith("#") ? (els[sel.slice(1)] || null) : sel === ".confirm-copy" ? confirmCopy : sel === ".qa-body" ? qaBody : null; }},
    }};
    globalThis.navigator = {{ platform: "MacIntel" }};
    globalThis.devicePixelRatio = 2;
    globalThis.matchMedia = () => ({{ matches: true, addEventListener() {{}} }});
    globalThis.requestAnimationFrame = () => 0;
    globalThis.cancelAnimationFrame = () => {{}};
    globalThis.document = {{ hidden: true, hasFocus: () => false, addEventListener() {{}} }};
    globalThis.window = {{
      __TAURI__: {{ core: {{ invoke(cmd, arg) {{ if (cmd === "resize_hud_pill") resizeCalls.push(arg); return Promise.resolve(); }} }} }},
      addEventListener(type, fn) {{ (listeners[type] ||= []).push(fn); }},
      setTimeout(fn, ms) {{ scheduledTimers.push(ms); return scheduledTimers.length; }},
      clearTimeout() {{}},
    }};

    (async () => {{
      const ws = await import({json.dumps(ws_uri)});
      const sent = [], voiceTriggers = [], focusEvents = [];
      let seq = 0;
      const client = {{
        sendEvent(ev) {{ seq += 1; sent.push(ws.buildWsEnvelope(seq, ev, 1734000000000 + seq)); return true; }},
        sendTypedCommand(t, s) {{ return this.sendEvent(ws.createTypedCommandEvent(t, s)); }},
        sendConfirmDecision(id, d) {{ return this.sendEvent(ws.createConfirmDecisionEvent(id, d)); }},
        sendAbortRequest(r) {{ return this.sendEvent(ws.createAbortRequestEvent(r)); }},
        sendHudFocusChanged(f) {{ focusEvents.push(f); return this.sendEvent(ws.createHudFocusChangedEvent(f)); }},
        sendSetMode(m, a) {{ return this.sendEvent(ws.createSetModeEvent(m, a)); }},
        sendVoiceTrigger(a) {{ voiceTriggers.push(a); return this.sendEvent(ws.createVoiceTriggerEvent(a)); }},
        sendResumeHold(t, e, a) {{ return this.sendEvent(ws.createResumeHoldEvent(t, e, a)); }},
        sendRevisePlan(t, e, s, v) {{ return this.sendEvent(ws.createRevisePlanEvent(t, e, s, v)); }},
      }};

      new Function({json.dumps(plan_src)})();
      const createHud = new Function("stage", "client", "timers", {json.dumps(hud_src)} + "\\nreturn createHud(stage, client, timers);");
      const hud = createHud(stage, client, globalThis.window);

      // 1. Latched HOLD banner: no auto-resume timers scheduled!
      const timersBeforeHold = scheduledTimers.length;
      hud.dispatchEvent({{ type: "hold_state", held: true, reason: "Mouse moved by user", task_id: "task-9", epoch: 3, completed_steps: 2, next_step: "Click Submit" }});
      const holdVisible = !els["hold-card"].hidden;
      const holdStateName = hud.getState().daemonState;
      const timersAddedByHold = scheduledTimers.length - timersBeforeHold;
      const holdReason = els["hold-reason"].textContent;
      const holdSteps = els["hold-steps"].textContent;
      const holdNext = els["hold-next-step"].textContent;
      els["btn-hold-resume"].onclick();
      const holdHiddenAfterResume = els["hold-card"].hidden;

      // 2. Edit-the-Plan Card: 4 rows, inline revision without mic arm or blur-wipe, RED blocks Enter!
      hud.focus();
      hud.dispatchEvent({{ type: "plan_card", task_id: "task-9", epoch: 4, approval_id: "appr-42", scope: "Chrome - Gmail", target: "alice@example.com", pending_change: "Send quarterly report", verified_evidence: "domRevision=3, attachment=report.pdf", risk: "red", expires_at_ms: Date.now() + 60000, editable_slots: ["target", "pending_change"] }});
      const planVisible = !els["plan-card"].hidden;
      const planDetailsCollapsedByDefault = els["plan-details"].hidden;
      els["btn-plan-details"].onclick();
      const planDetailsExpanded = !els["plan-details"].hidden;
      const planRows = [els["plan-scope"].textContent, els["plan-target"].textContent, els["plan-pending-change"].textContent, els["plan-verified-evidence"].textContent];
      const scopeEditHidden = els["plan-edit-scope"].hidden, targetEditVisible = !els["plan-edit-target"].hidden;
      els["plan-input-target"].onfocus();
      els["plan-input-target"].value = "bob@example.com";
      els["plan-input-target"].oninput();
      hud.resignKey();
      const draftAfterBlur = els["plan-input-target"].value;
      const sentBeforeGlobalEnter = sent.length;
      listeners.keydown.forEach((fn) => fn({{ key: "Enter", preventDefault() {{}}, target: els["plan-card"] }}));
      const sentAfterGlobalEnter = sent.length;
      els["plan-save-target"].onclick();
      els["btn-plan-approve"].onclick();
      hud.dispatchEvent({{ type: "plan_card", task_id: "task-9", epoch: 5, approval_id: "appr-expired", scope: "Chrome", target: "x", pending_change: "Delete", risk: "red", expires_at_ms: Date.now() - 1000 }});
      const sentBeforeExpiredApprove = sent.length;
      els["btn-plan-approve"].onclick();
      const sentAfterExpiredApprove = sent.length, expiredDisabled = els["btn-plan-approve"].disabled;

      console.log(JSON.stringify({{
        holdVisible, holdStateName, timersAddedByHold, holdReason, holdSteps, holdNext, holdHiddenAfterResume,
        planVisible, planDetailsCollapsedByDefault, planDetailsExpanded, planRows, scopeEditHidden, targetEditVisible, draftAfterBlur,
        sentBeforeGlobalEnter, sentAfterGlobalEnter, sentBeforeExpiredApprove, sentAfterExpiredApprove, expiredDisabled,
        voiceTriggers, focusEvents, resizeCalls, sent,
      }}));
    }})();
    """
    data = _run_node(script)
    assert data["holdVisible"] is True and data["holdStateName"] == "HELD"
    assert data["timersAddedByHold"] == 0
    assert data["holdReason"] == "Mouse moved by user" and "2" in data["holdSteps"] and "Click Submit" in data["holdNext"]
    assert data["holdHiddenAfterResume"] is True

    assert data["planVisible"] is True
    assert data["planDetailsCollapsedByDefault"] is True and data["planDetailsExpanded"] is True
    assert data["planRows"] == ["Chrome - Gmail", "alice@example.com", "Send quarterly report", "domRevision=3, attachment=report.pdf"]
    assert data["scopeEditHidden"] is True and data["targetEditVisible"] is True
    assert data["draftAfterBlur"] == "bob@example.com"
    assert data["voiceTriggers"] == [] and data["focusEvents"] == []
    assert data["sentBeforeGlobalEnter"] == data["sentAfterGlobalEnter"]
    assert data["sentBeforeExpiredApprove"] == data["sentAfterExpiredApprove"] and data["expiredDisabled"] is True
    assert any(r["height"] == 220 for r in data["resizeCalls"])
    assert any(r["height"] == 152 and r["width"] == 420 for r in data["resizeCalls"])
    assert any(r["height"] == 316 and r["width"] == 480 for r in data["resizeCalls"])

    # Validate every emitted WsEnvelope against frozen Pydantic schema!
    envelopes = [WsEnvelope.model_validate(frame) for frame in data["sent"]]
    assert isinstance(envelopes[0].event, ResumeHoldEvent) and envelopes[0].event.action == "resume" and envelopes[0].event.epoch == 3
    assert isinstance(envelopes[1].event, RevisePlanEvent) and envelopes[1].event.slot == "target" and envelopes[1].event.value == "bob@example.com"
    assert isinstance(envelopes[2].event, ConfirmDecisionEvent) and envelopes[2].event.action_id == "appr-42" and envelopes[2].event.decision == "approve"
