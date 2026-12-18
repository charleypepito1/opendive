"""Sprint 2B tests: WebMCP lifecycle cache, declarative DOM macros, VERIFIED_WEBMCP_RETURN & Astra #skill-toast."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import jsonschema

from opendive_daemon.verification import (
    OutcomeCode,
    OutcomeLedger,
    WhylineLog,
    WhylineReasonCode,
    verify_webmcp_result,
)
from opendive_daemon.ws_server import CLIENT_EVENT_TYPES
from opendive_protocol import SkillDecisionEvent, SkillProposalEvent, WsEnvelope

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = REPO_ROOT / "apps" / "browser-extension"
UI_ROOT = REPO_ROOT / "apps" / "overlay-tauri" / "ui"
SCHEMA_PATH = REPO_ROOT / "schemas" / "ws_events.schema.json"


def _run_node(script: str) -> dict[str, Any]:
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    return json.loads(res.stdout)


def test_webmcp_cache_lifecycle_spa_caching_and_declarative_macros_in_node() -> None:
    cache_src = (EXT_DIR / "webmcp_cache.js").read_text(encoding="utf-8")
    assert len(cache_src.splitlines()) <= 220
    assert len((EXT_DIR / "dom_map.js").read_text(encoding="utf-8").splitlines()) <= 340
    assert re.search(r"\beval\s*\(|new\s+Function\b", cache_src) is None

    cache_path = json.dumps(str(EXT_DIR / "webmcp_cache.js"))
    dom_map_path = json.dumps(str(EXT_DIR / "dom_map.js"))
    script = f"""
    const wm = require({cache_path});
    const domMap = require({dom_map_path});

    (async () => {{
      // 1. waitForWebMcpTools: awaits document.modelContext.waitForToolsUntil()
      let waited = false, mcTools = [];
      const docWait = {{
        modelContext: {{
          async waitForToolsUntil() {{
            await new Promise((r) => setTimeout(r, 15));
            waited = true;
            mcTools = [
              {{ name: "checkout_cart", description: "Submit order", annotations: {{ consequentialHint: true }} }},
              {{ name: "read_reviews", description: "Read user text", annotations: {{ untrustedContentHint: true }} }},
              {{ name: "filter_size", description: "Filter catalog", annotations: {{ readOnlyHint: true }} }},
            ];
          }},
          getTools() {{ return mcTools; }},
        }},
      }};
      const awaitedTools = await wm.waitForWebMcpTools(docWait, 400);

      // 2. waitForWebMcpTools: listens to toolchange when waitForToolsUntil is absent
      const listeners = new Map();
      let asyncTools = [];
      const mcEvent = {{
        getTools() {{ return asyncTools; }},
        addEventListener(ev, fn) {{ listeners.set(ev, (listeners.get(ev) || []).concat(fn)); }},
        removeEventListener(ev, fn) {{ listeners.set(ev, (listeners.get(ev) || []).filter((x) => x !== fn)); }},
      }};
      setTimeout(() => {{
        asyncTools = [{{ name: "add_to_bag", description: "Add item", annotations: {{ consequentialHint: true }} }}];
        for (const fn of listeners.get("toolchange") || []) fn({{ type: "toolchange" }});
      }}, 20);
      const changedTools = await wm.waitForWebMcpTools({{ modelContext: mcEvent }}, 400);

      // 3. WebMcpSchemaCache keyed by (etld_plus_1, pathname_pattern) across SPA navigations + dom_map reuse
      const cache = new wm.WebMcpSchemaCache();
      cache.set("https://shop.example.com/products/10421/details?ref=home", awaitedTools);
      const spaHit = cache.get("https://store.example.com/products/99812/details");
      const diffPathMiss = cache.get("https://shop.example.com/account/billing");
      const ukKey = cache.keyFor("https://app.brand.co.uk/orders/550e8400-e29b-41d4-a716-446655440000");

      globalThis.window = globalThis;
      globalThis.location = {{ origin: "https://shop.example.com", href: "https://shop.example.com/products/77777/details" }};
      globalThis.document = {{ body: {{ nodeType: 1, tagName: "BODY", children: [] }}, documentElement: {{ nodeType: 1, tagName: "HTML", children: [] }} }};
      const domSnap = domMap.captureDomMapInPage({{ webmcpCache: cache }});

      // 4. SkillWeaver declarative DOM macro runner (all 5 vetted primitives + rejection of disallowed ops)
      const events = [];
      const mkEl = (tag, opts = {{}}) => ({{
        nodeType: 1, tagName: tag.toUpperCase(), id: opts.id || "", value: "", textContent: opts.text || "",
        innerText: opts.text || "", type: opts.type || "", scrollTop: 0, clicked: 0, focused: 0,
        children: opts.children || [], shadowRoot: opts.shadowRoot || null,
        getAttribute(k) {{ return (opts.attrs || {{}})[k] ?? null; }},
        scrollIntoView() {{}}, click() {{ this.clicked += 1; }}, focus() {{ this.focused += 1; macroDoc.activeElement = this; }},
        dispatchEvent(ev) {{ events.push([this.id || tag, ev.type, ev.key || ""]); }},
      }});
      const shadowSubmit = mkEl("button", {{ id: "go-btn", text: "Apply Filter", attrs: {{ role: "button" }} }});
      const host = mkEl("div", {{ id: "host", shadowRoot: {{ children: [shadowSubmit] }} }});
      const searchInp = mkEl("input", {{ id: "q", type: "text" }});
      const pwdInp = mkEl("input", {{ id: "pw", type: "password" }});
      const feed = mkEl("div", {{ id: "feed" }});
      const macroDoc = {{
        body: mkEl("body", {{ children: [host, searchInp, pwdInp, feed] }}),
        activeElement: null,
        querySelector(sel) {{ return ({{ "#q": searchInp, "#pw": pwdInp, "#feed": feed }})[sel] || null; }},
      }};
      const macroOk = wm.executeDeclarativeDomMacro([
        {{ op: "focus_selector", selector: "#q" }}, {{ op: "fill_input", selector: "#q", value: "espresso" }},
        {{ op: "press_key", key: "Enter" }}, {{ op: "scroll_container", selector: "#feed", delta_y: 240 }},
        {{ op: "click_role_name", role: "button", name: "Apply Filter" }},
      ], macroDoc);
      const macroRejected = wm.executeDeclarativeDomMacro([{{ op: "eval_js", code: "alert(1)" }}], macroDoc);
      const macroPwdBlocked = wm.executeDeclarativeDomMacro([{{ op: "fill_input", selector: "#pw", value: "secret" }}], macroDoc);
      console.log(JSON.stringify({{ waited, awaitedTools, changedTools, spaHit, diffPathMiss, ukKey, domTools: domSnap.webmcp_tools, macroOk, macroRejected, macroPwdBlocked, searchVal: searchInp.value, searchFocused: searchInp.focused, feedScroll: feed.scrollTop, shadowClicked: shadowSubmit.clicked, events }}));
    }})();
    """
    data = _run_node(script)
    assert data["waited"] is True
    by_name = {t["name"]: t for t in data["awaitedTools"]}
    assert by_name["checkout_cart"]["requires_confirmation"] is True
    assert by_name["read_reviews"]["requires_confirmation"] is True
    assert by_name["filter_size"]["requires_confirmation"] is False
    assert [t["name"] for t in data["changedTools"]] == ["add_to_bag"]
    assert data["changedTools"][0]["requires_confirmation"] is True
    assert len(data["spaHit"]) == 3 and data["diffPathMiss"] is None
    assert data["ukKey"] == {"etld_plus_1": "brand.co.uk", "pathname_pattern": "/orders/:id", "key": "brand.co.uk|/orders/:id"}
    assert {t["name"] for t in data["domTools"]} == {"checkout_cart", "read_reviews", "filter_size"}
    assert data["macroOk"]["ok"] is True and data["macroOk"]["executed"] == 5
    assert data["searchVal"] == "espresso" and data["searchFocused"] >= 1
    assert data["feedScroll"] == 240 and data["shadowClicked"] == 1
    assert ["q", "keydown", "Enter"] in data["events"]
    assert data["macroRejected"]["ok"] is False and data["macroRejected"]["error"] == "disallowed_primitive"
    assert data["macroPwdBlocked"]["ok"] is False and data["macroPwdBlocked"]["error"] == "password_field_blocked"


def test_verification_webmcp_return_zero_pixel_diff_and_protocol_schema() -> None:
    res_ok = verify_webmcp_result({"ok": True, "cart_count": 3}, consequential_hint=False)
    assert res_ok.outcome is OutcomeCode.VERIFIED_WEBMCP_RETURN
    assert res_ok.verified is True and res_ok.requires_confirmation is False and res_ok.roi_mad == 0.0

    res_cons = verify_webmcp_result({"status": "submitted", "order_id": "ord-9"}, consequential_hint=True)
    assert res_cons.outcome is OutcomeCode.VERIFIED_WEBMCP_RETURN
    assert res_cons.verified is True and res_cons.requires_confirmation is True

    res_ann = verify_webmcp_result({"ok": True, "annotations": {"untrustedContentHint": True}})
    assert res_ann.outcome is OutcomeCode.VERIFIED_WEBMCP_RETURN and res_ann.requires_confirmation is True

    assert verify_webmcp_result(None).outcome is OutcomeCode.READBACK_MISSING
    assert verify_webmcp_result({"ok": False, "error": "timeout"}).outcome is OutcomeCode.TOOL_ERROR

    ledger = OutcomeLedger()
    ledger.record(OutcomeCode.VERIFIED_WEBMCP_RETURN, task_id="t-1", component="webmcp")
    assert ledger.summary()["verified_rate"] == 1.0
    why = WhylineLog()
    why.record(task_id="t-1", component="webmcp", outcome=OutcomeCode.VERIFIED_WEBMCP_RETURN, reason_code=WhylineReasonCode.UNKNOWN)
    assert why.query_why_not("t-1").outcome is OutcomeCode.VERIFIED_WEBMCP_RETURN

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    for idx, evt in enumerate([
        SkillProposalEvent(skill_id="sk_discord_01", app_label="Discord", summary="Use Ctrl+K to jump channels", shortcut="Ctrl+K", provenance="USER_OVERRIDE", variant="proposal"),
        SkillProposalEvent(skill_id="sk_alias_01", app_label="Brave", summary='Mapped "eggs.com" -> x.com', provenance="VOICE_REPAIR", variant="receipt", ttl_ms=2000),
        SkillDecisionEvent(skill_id="sk_discord_01", decision="save"),
        SkillDecisionEvent(skill_id="sk_alias_01", decision="undo"),
    ], start=1):
        env = WsEnvelope(seq=idx, timestamp_ms=1736000000000 + idx, event=evt)
        validator.validate(env.model_dump(mode="json"))
        assert WsEnvelope.model_validate_json(env.model_dump_json()) == env
    assert SkillDecisionEvent in CLIENT_EVENT_TYPES


def test_astra_skill_toast_proposal_receipt_priority_and_zero_blue_css() -> None:
    css = (UI_ROOT / "styles" / "v34-surfaces.css").read_text(encoding="utf-8")
    js_src = (UI_ROOT / "js" / "v34_surfaces.js").read_text(encoding="utf-8")
    assert len(css.splitlines()) <= 240 and len(js_src.splitlines()) <= 360
    for token in ("#skill-toast", "512px", "100px", "56px", "42px", "40px", "64px", "80px", "26px",
                  "#e8e6e3", "#111111", "#0c0c0c", "#e0a33b", "#f0705a", "border-radius: 0", "box-shadow: none"):
        assert token in css, f"Missing Astra spec token {token!r} in v34-surfaces.css"
    hex_re = re.compile(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b")
    blue_re = re.compile(r"\b(?:cyan|aqua|dodgerblue|deepskyblue|royalblue|skyblue|steelblue|teal)\b", re.IGNORECASE)
    for text in (css, js_src):
        assert blue_re.search(text) is None
        for m in hex_re.finditer(text):
            raw = m.group(1)
            r, g, b = (int(raw[0] * 2, 16), int(raw[1] * 2, 16), int(raw[2] * 2, 16)) if len(raw) == 3 else (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
            assert not (b > r + 15 and b >= g - 10), f"Forbidden blue hex #{raw}"

    v34_path = json.dumps(str(UI_ROOT / "js" / "v34_surfaces.js"))
    hud_path = json.dumps(str(UI_ROOT / "js" / "hud_pill.js"))
    script = f"""
    const fs = require("fs"), vm = require("vm");
    const skillDecisions = [], tauriInvokes = [], activeTimers = new Map();
    let now = 1000, nextId = 1;
    const makeEl = () => ({{
      hidden: false, disabled: false, textContent: "", title: "", value: "", className: "",
      dataset: {{}}, style: {{}}, attrs: {{}}, children: [], scrollTop: 0, scrollLeft: 0, scrollWidth: 0,
      classList: {{ toggle() {{}} }}, setAttribute(k, v) {{ this.attrs[k] = String(v); }},
      getAttribute(k) {{ return this.attrs[k] || ""; }}, focus() {{ this.focused = true; }},
      appendChild(c) {{ this.children.push(c); return c; }}, replaceChildren(...kids) {{ this.children = [...kids]; }},
      getContext() {{ return {{ setTransform(){{}}, clearRect(){{}}, beginPath(){{}}, lineTo(){{}}, stroke(){{}}, translate(){{}}, scale(){{}}, arc(){{}}, fill(){{}} }}; }},
    }});
    const els = new Map();
    const getEl = (s) => {{ const k = s.replace(/^#/, ""); if (!els.has(k)) els.set(k, makeEl()); return els.get(k); }};
    const stage = {{ innerHTML: "", dataset: {{}}, querySelector: getEl }};
    const timers = {{
      now: () => now,
      setTimeout(fn, ms) {{ const id = nextId++; activeTimers.set(id, {{ fn, ms }}); return id; }},
      clearTimeout(id) {{ activeTimers.delete(id); }},
    }};
    const sandbox = {{
      window: {{ __TAURI__: {{ core: {{ invoke(c, a) {{ tauriInvokes.push([c, a ?? null]); return Promise.resolve(); }} }} }}, addEventListener() {{}}, setTimeout: timers.setTimeout, clearTimeout: timers.clearTimeout }},
      document: {{ hidden: true, hasFocus: () => false, addEventListener() {{}}, createElement: makeEl, createTextNode: (v) => ({{ data: v }}) }},
      navigator: {{ platform: "MacIntel", userAgent: "Mac" }}, matchMedia: () => ({{ matches: true, addEventListener() {{}} }}),
      performance: {{ now: () => now }}, devicePixelRatio: 2, cancelAnimationFrame() {{}}, requestAnimationFrame: () => 0,
    }};
    sandbox.globalThis = sandbox;
    vm.runInNewContext(fs.readFileSync({v34_path}, "utf8"), sandbox);
    vm.runInNewContext(fs.readFileSync({hud_path}, "utf8"), sandbox);
    const client = {{
      sendSkillDecision(id, d) {{ skillDecisions.push([id, d]); return true; }},
      sendMacroDecision() {{ return true; }}, sendConfirmDecision() {{ return true; }},
      sendAbortRequest() {{ return true; }}, sendTypedCommand() {{ return true; }},
    }};
    const hud = sandbox.createHud(stage, client, timers);

    // 1. Proposal toast: Save dispatches skill_decision("save")
    hud.dispatchEvent({{ type: "skill_proposal", skill_id: "sk_1", app_label: "Discord", summary: "Use Ctrl+K to jump channels", shortcut: "Ctrl+K", provenance: "USER_OVERRIDE", variant: "proposal" }});
    const propState = {{
      hidden: getEl("skill-toast").hidden, variant: getEl("skill-toast").dataset.variant,
      prov: getEl("skill-toast").dataset.provenance, canKey: getEl("skill-toast").dataset.canBecomeKey,
      eyebrow: getEl("skill-toast-eyebrow").textContent, shortcut: getEl("skill-toast-shortcut").textContent,
    }};
    getEl("btn-skill-save").onclick();
    const afterSave = {{ hidden: getEl("skill-toast").hidden, decisions: [...skillDecisions] }};

    // 2. Dismiss never activates HUD focus
    hud.dispatchEvent({{ type: "skill_proposal", skill_id: "sk_2", app_label: "Slack", summary: "Jump with Cmd+K", shortcut: "Cmd+K", provenance: "SHADOW_VERIFIED", variant: "proposal" }});
    const shadowProv = getEl("skill-toast").dataset.provenance;
    getEl("btn-skill-dismiss").onclick();
    const focusInvokedOnSkill = tauriInvokes.some(([c]) => c === "set_hud_focus");

    // 3. One learning surface at a time: skill proposal suppresses macro suggestion; hotkey suppresses skill proposal
    hud.dispatchEvent({{ type: "macro_suggestion", suggestion_id: "m1", trigger_phrase: "open mail", step_count: 1, estimated_ms: 5 }});
    hud.dispatchEvent({{ type: "skill_proposal", skill_id: "sk_3", app_label: "Discord", summary: "Quick switch", shortcut: "Ctrl+K", variant: "proposal" }});
    const oneSurface = {{ skillVisible: !getEl("skill-toast").hidden, macroHidden: getEl("macro-toast").hidden }};
    hud.dispatchEvent({{ type: "hotkey_conflict", hotkey: "Ctrl+Space", fallback: "Win+Alt+Space", error: "busy" }});
    const hotkeyBeatsSkill = {{ hkVisible: !getEl("hotkey-banner").hidden, skillHidden: getEl("skill-toast").hidden }};
    getEl("btn-hotkey-dismiss").onclick();
    getEl("btn-skill-dismiss").onclick();
    getEl("btn-macro-dismiss").onclick();

    // 4. Receipt variant (2000 ms) + safety interruption hides/disables, reserves 0px, suspends timer + resumes!
    hud.dispatchEvent({{ type: "skill_proposal", skill_id: "sk_rcpt_1", app_label: "Brave", summary: "Mapped eggs.com -> x.com", variant: "receipt", ttl_ms: 2000 }});
    const rcptShown = {{ hidden: getEl("skill-toast").hidden, variant: getEl("skill-toast").dataset.variant, timerMs: [...activeTimers.values()].map((t) => t.ms) }};
    now += 600;
    hud.dispatchEvent({{ type: "confirm_request", action_id: "red-1", risk: "red", title: "Delete", summary: "Delete repo" }});
    const duringSafety = {{
      hidden: getEl("skill-toast").hidden, undoDisabled: getEl("btn-skill-undo").disabled,
      activeTimerCount: activeTimers.size, remainingMs: hud.getState().v34Surfaces.receiptRemainingMs,
      reservedHeight: sandbox.OpenDiveV34Surfaces.createV34SurfacesController({{}}, client, timers).preferredHeight(true),
    }};
    now += 5000;
    hud.handleEscape(); // cancel red confirm -> receipt resumes with 1400ms remaining
    const resumedMs = [...activeTimers.values()].map((t) => t.ms);
    for (const [id, t] of [...activeTimers.entries()]) {{ activeTimers.delete(id); t.fn(); }}
    const hiddenAfterAutoHide = getEl("skill-toast").hidden;

    // 5. Receipt Undo dispatches skill_decision("undo")
    hud.dispatchEvent({{ type: "skill_proposal", skill_id: "sk_rcpt_2", app_label: "Brave", summary: "Mapped git -> github.com", variant: "receipt", ttl_ms: 2000 }});
    getEl("btn-skill-undo").onclick();
    console.log(JSON.stringify({{ propState, afterSave, shadowProv, focusInvokedOnSkill, oneSurface, hotkeyBeatsSkill, rcptShown, duringSafety, resumedMs, hiddenAfterAutoHide, decisions: skillDecisions }}));
    """
    data = _run_node(script)
    assert data["propState"] == {"hidden": False, "variant": "proposal", "prov": "USER_OVERRIDE", "canKey": "false", "eyebrow": "LEARNED SKILL \u00b7 DISCORD", "shortcut": "Ctrl+K"}
    assert data["afterSave"] == {"hidden": True, "decisions": [["sk_1", "save"]]}
    assert data["shadowProv"] == "SHADOW_VERIFIED" and data["focusInvokedOnSkill"] is False
    assert data["oneSurface"] == {"skillVisible": True, "macroHidden": True}
    assert data["hotkeyBeatsSkill"] == {"hkVisible": True, "skillHidden": True}
    assert data["rcptShown"] == {"hidden": False, "variant": "receipt", "timerMs": [2000]}
    assert data["duringSafety"] == {"hidden": True, "undoDisabled": True, "activeTimerCount": 0, "remainingMs": 1400, "reservedHeight": 0}
    assert data["resumedMs"] == [1400] and data["hiddenAfterAutoHide"] is True
    assert ["sk_rcpt_2", "undo"] in data["decisions"]
