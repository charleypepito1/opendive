"""UTF-8 stdin Node unit tests for MV3 browser extension state_trigger.js & background.js."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = REPO_ROOT / "apps" / "browser-extension"
STATE_TRIGGER_JS = EXT_DIR / "state_trigger.js"
BACKGROUND_JS = EXT_DIR / "background.js"


def _run_node(script: str) -> dict[str, Any]:
    res = subprocess.run(["node", "-"], input=script.encode("utf-8"), capture_output=True, check=True)
    return json.loads(res.stdout.decode("utf-8"))


def test_state_trigger_and_background_sizes_and_syntax() -> None:
    assert STATE_TRIGGER_JS.is_file() and BACKGROUND_JS.is_file()
    assert len(STATE_TRIGGER_JS.read_text(encoding="utf-8").splitlines()) <= 120
    assert len(BACKGROUND_JS.read_text(encoding="utf-8").splitlines()) <= 375
    for path in (STATE_TRIGGER_JS, BACKGROUND_JS):
        subprocess.run(["node", "--check", str(path)], capture_output=True, check=True)


def test_extract_etld_plus_one_cases_in_node() -> None:
    script = f"""
    const st = require({json.dumps(str(STATE_TRIGGER_JS))});
    process.stdout.write(JSON.stringify({{
      youtube: st.extractEtldPlusOne("https://www.youtube.com/watch?v=abc"),
      uk: st.extractEtldPlusOne("https://news.bbc.co.uk/world"),
      qc: st.extractEtldPlusOne("https://portal.gouv.qc.ca/login"),
      localhost: st.extractEtldPlusOne("http://localhost:8080/test"),
      ipv4: st.extractEtldPlusOne("http://127.0.0.1:18766/health"),
      chromeUrl: st.extractEtldPlusOne("chrome://settings"),
      invalid: st.extractEtldPlusOne("not a url"),
    }}));
    """
    assert _run_node(script) == {
        "youtube": "youtube.com", "uk": "bbc.co.uk", "qc": "gouv.qc.ca",
        "localhost": "localhost", "ipv4": "127.0.0.1", "chromeUrl": "", "invalid": "",
    }


def test_build_trigger_payload_booleans_only_no_text_values() -> None:
    script = f"""
    const st = require({json.dumps(str(STATE_TRIGGER_JS))});
    process.stdout.write(JSON.stringify(st.buildTriggerPayload(
      "nav_completed",
      {{ id: 42, url: "https://sub.github.com/org/repo", title: "Repo - GitHub", incognito: false }},
      {{ active_element_editable: 1, has_password_field: 0, textValue: "TOP_SECRET_NEVER_LEAK" }}
    )));
    """
    out = _run_node(script)
    assert out == {
        "type": "browser_state_trigger", "reason": "nav_completed", "tab_id": 42,
        "etld_plus_1": "github.com", "is_incognito": False, "active_element_editable": True,
        "has_password_field": False, "url": "https://sub.github.com/org/repo", "title": "Repo - GitHub",
    }
    assert "TOP_SECRET_NEVER_LEAK" not in json.dumps(out)


def test_inspect_page_focus_detects_editable_password_and_events() -> None:
    script = f"""
    const st = require({json.dumps(str(STATE_TRIGGER_JS))});
    const listeners = {{}}, sent = [];
    let activeEl = {{ tagName: "INPUT", type: "text", getAttribute: (k) => (k === "type" ? "text" : null) }}, hasPw = false;
    globalThis.window = globalThis;
    globalThis.location = {{ href: "https://docs.example.com/edit" }};
    globalThis.chrome = {{ runtime: {{ sendMessage: (m) => sent.push(m) }} }};
    globalThis.document = {{
      title: "Doc Editor", get activeElement() {{ return activeEl; }},
      querySelector: (sel) => (sel.includes("password") && hasPw ? {{ tagName: "INPUT" }} : null),
      addEventListener: (ev, fn) => {{ (listeners[ev] ||= []).push(fn); }},
    }};
    const r1 = st.inspectPageFocusInPage();
    activeEl = {{ tagName: "DIV", isContentEditable: false, getAttribute: (k) => (k === "role" ? "textbox" : null) }};
    hasPw = true;
    const r2 = st.inspectPageFocusInPage();
    activeEl = {{ tagName: "BUTTON", getAttribute: () => null }};
    const r3 = st.inspectPageFocusInPage();
    listeners.fullscreenchange[0]();
    process.stdout.write(JSON.stringify({{ r1, r2, r3, counts: Object.fromEntries(Object.entries(listeners).map(([k, v]) => [k, v.length])), sent }}));
    """
    out = _run_node(script)
    assert out["r1"]["active_element_editable"] is True and out["r1"]["has_password_field"] is False
    assert out["r2"]["active_element_editable"] is True and out["r2"]["has_password_field"] is True
    assert out["r3"]["active_element_editable"] is False
    assert out["counts"] == {"focusin": 1, "focusout": 1, "fullscreenchange": 1}
    assert len(out["sent"]) == 1 and out["sent"][0]["reason"] == "fullscreen_change"


def test_attach_listeners_webnavigation_and_incognito_no_inject() -> None:
    script = f"""
    const st = require({json.dumps(str(STATE_TRIGGER_JS))});
    const emitted = [], hooks = {{}};
    let execCalls = 0;
    const tabs = {{
      1: {{ id: 1, url: "https://youtube.com/watch?v=9", title: "Video", incognito: false }},
      2: {{ id: 2, url: "https://bank.example.com", title: "Private", incognito: true }},
    }};
    const chromeApi = {{
      tabs: {{ get: async (id) => tabs[id], onActivated: {{ addListener: (fn) => {{ hooks.activated = fn; }} }} }},
      webNavigation: {{
        onCompleted: {{ addListener: (fn) => {{ hooks.completed = fn; }} }},
        onHistoryStateUpdated: {{ addListener: (fn) => {{ hooks.spa = fn; }} }},
      }},
      scripting: {{ executeScript: async () => {{ execCalls += 1; return [{{ result: {{ active_element_editable: false, has_password_field: false }} }}]; }} }},
      runtime: {{ onMessage: {{ addListener: (fn) => {{ hooks.msg = fn; }} }} }},
    }};
    st.attachStateTriggerListeners(chromeApi, (p) => emitted.push(p));
    (async () => {{
      hooks.activated({{ tabId: 1 }}); hooks.spa({{ tabId: 1, frameId: 0 }}); hooks.completed({{ tabId: 2, frameId: 0 }});
      hooks.msg({{ type: "page_state_trigger", reason: "focus_change", active_element_editable: true }}, {{ tab: tabs[1] }});
      await new Promise((r) => setTimeout(r, 20));
      process.stdout.write(JSON.stringify({{ emitted, execCalls }}));
    }})();
    """
    out = _run_node(script)
    assert out["execCalls"] == 2
    assert {e["reason"] for e in out["emitted"]} == {"tab_activated", "spa_nav", "nav_completed", "focus_change"}
    incog = next(e for e in out["emitted"] if e["tab_id"] == 2)
    assert incog["is_incognito"] is True and incog["etld_plus_1"] == "" and incog["url"] == "" and incog["title"] == ""


def test_attach_listeners_fallback_to_tabs_onupdated() -> None:
    script = f"""
    const st = require({json.dumps(str(STATE_TRIGGER_JS))});
    const emitted = [];
    let onUpdated = null;
    st.attachStateTriggerListeners({{ tabs: {{ onUpdated: {{ addListener: (fn) => {{ onUpdated = fn; }} }} }} }}, (p) => emitted.push(p));
    onUpdated(7, {{ url: "https://app.example.org/dashboard" }}, {{ id: 7, url: "https://app.example.org/dashboard", title: "Dash" }});
    onUpdated(7, {{ status: "complete" }}, {{ id: 7, url: "https://app.example.org/dashboard", title: "Dash" }});
    process.stdout.write(JSON.stringify({{ emitted }}));
    """
    out = _run_node(script)
    assert [e["reason"] for e in out["emitted"]] == ["spa_nav", "nav_completed"]
    assert out["emitted"][0]["etld_plus_1"] == "example.org"


def test_background_js_forwards_state_triggers_over_authenticated_ws() -> None:
    script = f"""
    const sentFrames = [], runtimeMsgListeners = [];
    let wsInstance = null;
    globalThis.WebSocket = class {{
      static OPEN = 1; static CONNECTING = 0;
      constructor() {{ this.readyState = 1; wsInstance = this; }}
      send(data) {{ sentFrames.push(JSON.parse(data)); }}
      close() {{ this.readyState = 3; }}
    }};
    globalThis.chrome = {{
      runtime: {{ id: "test-ext-id", onMessage: {{ addListener: (fn) => runtimeMsgListeners.push(fn) }}, onStartup: {{ addListener: () => {{}} }}, onInstalled: {{ addListener: () => {{}} }} }},
      storage: {{ local: {{ get: async () => ({{ opendive_pairing_token: "tok123", opendive_bridge_port: 18766 }}) }}, onChanged: {{ addListener: () => {{}} }} }},
    }};
    const bg = require({json.dumps(str(BACKGROUND_JS))});
    (async () => {{
      await new Promise((r) => setTimeout(r, 20));
      const beforeAuth = bg.emitBrowserStateTrigger({{ type: "browser_state_trigger", reason: "nav_completed" }});
      await wsInstance.onmessage({{ data: JSON.stringify({{ type: "auth_ack", ok: true }}) }});
      for (const fn of runtimeMsgListeners) fn({{ type: "page_state_trigger", reason: "fullscreen_change", active_element_editable: false, has_password_field: false }}, {{ tab: {{ id: 9, url: "https://www.youtube.com/watch?v=1", title: "YT" }} }});
      process.stdout.write(JSON.stringify({{ beforeAuth, triggers: sentFrames.filter((m) => m.type === "browser_state_trigger") }}));
      process.exit(0);
    }})();
    """
    out = _run_node(script)
    assert out["beforeAuth"] is False and len(out["triggers"]) == 1
    assert out["triggers"][0]["reason"] == "fullscreen_change" and out["triggers"][0]["etld_plus_1"] == "youtube.com"
