"""Phase 0 Workstream 3 tests: Hardened MV3 Bridge, HUD UX/Hotkeys, Honest Setup & Telemetry."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import websockets
from pydantic import ValidationError
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.typing import Origin

from opendive_daemon.browser_bridge import (
    DEFAULT_EXTENSION_ID,
    WS_CLOSE_UNAUTHORIZED,
    BlindfoldBlockedError,
    BrowserBridgeServer,
    compute_extension_id_from_key,
    load_or_create_pairing_token,
)
from opendive_daemon.telemetry import (
    LatencyLogger,
    LatencyRecord,
    load_jsonl_records,
    summarize_six_clocks,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import (
    AudioConfig,
    OpenDiveConfig,
    OverlayConfig,
    default_global_hotkey,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = REPO_ROOT / "apps" / "browser-extension"
TAURI_LIB_RS = REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri" / "src" / "lib.rs"
HUD_PILL_JS = REPO_ROOT / "apps" / "overlay-tauri" / "ui" / "js" / "hud_pill.js"
SETUP_JS = REPO_ROOT / "apps" / "overlay-tauri" / "ui" / "js" / "setup.js"
RUNNER_PY = REPO_ROOT / "packages" / "daemon" / "src" / "opendive_daemon" / "runner.py"


def _run_node(script: str) -> dict[str, Any]:
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    return json.loads(res.stdout)


def test_extension_manifest_pinned_rsa_key_and_js_syntax() -> None:
    manifest = json.loads((EXT_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert "storage" in manifest["permissions"]
    assert "alarms" in manifest["permissions"]
    assert isinstance(manifest.get("key"), str) and len(manifest["key"]) > 200
    assert compute_extension_id_from_key(manifest["key"]) == DEFAULT_EXTENSION_ID

    for name in ("background.js", "dom_pin.js"):
        path = EXT_DIR / name
        assert path.is_file()
        assert len(path.read_text(encoding="utf-8").splitlines()) <= 380
        chk = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, chk.stderr


def test_pairing_token_respects_cache_dir_and_0600_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path))
    tok1, path1 = load_or_create_pairing_token()
    assert path1 == tmp_path / "browser_bridge_token"
    assert len(tok1) >= 32
    if os.name == "posix":
        assert stat.S_IMODE(path1.stat().st_mode) == 0o600
    tok2, path2 = load_or_create_pairing_token()
    assert tok2 == tok1 and path2 == path1


@pytest.mark.asyncio
async def test_browser_bridge_cswsh_origin_host_and_4401_auth_enforcement(tmp_path: Path) -> None:
    bridge = BrowserBridgeServer(port=0, token_path=tmp_path / "tok", auth_timeout_s=0.2)
    port = await bridge.start()
    url = f"ws://127.0.0.1:{port}/browser"
    valid_origin = Origin(f"chrome-extension://{DEFAULT_EXTENSION_ID}")
    try:
        # 1. Missing Origin rejected with HTTP 403.
        with pytest.raises(InvalidStatus) as exc_no_origin:
            async with websockets.connect(url):
                pass
        assert exc_no_origin.value.response.status_code == 403

        # 2. Web origin (CSWSH attempt) rejected with HTTP 403.
        with pytest.raises(InvalidStatus) as exc_web:
            async with websockets.connect(url, origin=Origin("https://evil.example")):
                pass
        assert exc_web.value.response.status_code == 403

        # 3. Unlisted extension ID rejected with HTTP 403.
        with pytest.raises(InvalidStatus) as exc_ext:
            async with websockets.connect(url, origin=Origin("chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")):
                pass
        assert exc_ext.value.response.status_code == 403

        # 4. Spoofed Host header (DNS rebinding via raw upgrade & duplicate Host) rejected with HTTP 403.
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            req = (
                f"GET /browser HTTP/1.1\r\nHost: evil.example:{port}\r\n"
                f"Origin: {valid_origin}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
            )
            writer.write(req.encode("ascii"))
            await writer.drain()
            status_line = (await reader.readline()).decode("ascii", "replace")
            assert "403" in status_line
        finally:
            writer.close()
            await writer.wait_closed()
        with pytest.raises(InvalidStatus) as exc_dup_host:
            async with websockets.connect(
                url, origin=valid_origin, additional_headers={"Host": f"evil.example:{port}"}
            ):
                pass
        assert exc_dup_host.value.response.status_code == 403

        # 5. Wrong token in auth_hello -> WS close 4401.
        async with websockets.connect(url, origin=valid_origin) as ws:
            await ws.send(json.dumps({"type": "auth_hello", "token": "wrong-token"}))
            with pytest.raises(ConnectionClosed) as closed_bad:
                await ws.recv()
            assert closed_bad.value.rcvd is not None
            assert closed_bad.value.rcvd.code == WS_CLOSE_UNAUTHORIZED
        assert not bridge.is_connected

        # 6. Missing auth_hello (timeout) -> WS close 4401.
        async with websockets.connect(url, origin=valid_origin) as ws:
            with pytest.raises(ConnectionClosed) as closed_timeout:
                await ws.recv()
            assert closed_timeout.value.rcvd is not None
            assert closed_timeout.value.rcvd.code == WS_CLOSE_UNAUTHORIZED
        assert not bridge.is_connected

        # 7. Valid auth_hello -> auth_ack with authoritative Blindfold policy + ping/pong.
        async with websockets.connect(url, origin=valid_origin) as ws:
            await ws.send(json.dumps({"type": "auth_hello", "token": bridge.pairing_token}))
            ack = json.loads(await ws.recv())
            assert ack["type"] == "auth_ack" and ack["ok"] is True
            assert ack["blindfold"]["enabled"] is True
            assert ack["blindfold"]["block_incognito"] is True
            assert any("chase" in p for p in ack["blindfold"]["url_patterns"])
            await ws.send(json.dumps({"type": "ping", "ts": 123}))
            pong = json.loads(await ws.recv())
            assert pong == {"type": "pong", "ts": 123}
    finally:
        await bridge.stop()


@pytest.mark.asyncio
async def test_browser_bridge_daemon_blindfold_closes_windows_none_url_bypass(tmp_path: Path) -> None:
    cfg = OpenDiveConfig()
    bridge = BrowserBridgeServer(port=0, token_path=tmp_path / "tok", safety=cfg.safety)
    port = await bridge.start()
    active_tab_state: dict[str, Any] = {"url": "https://chase.com/checking", "title": "Chase", "incognito": False}
    executed_methods: list[str] = []

    async def _fake_ext() -> None:
        async with websockets.connect(
            f"ws://127.0.0.1:{port}/browser",
            origin=Origin(f"chrome-extension://{DEFAULT_EXTENSION_ID}"),
        ) as ws:
            await ws.send(json.dumps({"type": "auth_hello", "token": bridge.pairing_token}))
            _ = await ws.recv()
            async for raw in ws:
                req = json.loads(raw)
                method = req["method"]
                executed_methods.append(method)
                if method == "get_active_tab":
                    await ws.send(json.dumps({"id": req["id"], "ok": True, "result": dict(active_tab_state)}))
                elif method == "type_text":
                    payload = {"ok": True, "tier": "1A", "readback_verified": True, "tab": dict(active_tab_state)}
                    await ws.send(json.dumps({"id": req["id"], "ok": True, "result": payload}))

    task = asyncio.create_task(_fake_ext())
    try:
        for _ in range(30):
            if bridge.is_connected:
                break
            await asyncio.sleep(0.02)
        assert bridge.is_connected

        # Windows ContextProbe has active_url=None, yet extension reports banking URL -> MUST block!
        win_probe = ContextProbe(utterance="click pay", os="windows", active_app="Chrome", active_url=None)
        res_bank = await bridge.try_fast_browser_goal("click transfer", win_probe, safety=cfg.safety)
        assert res_bank is not None and res_bank[0] is False and "blindfold" in res_bank[1]
        assert "click_text" not in executed_methods

        # Incognito tab with active_url=None -> MUST block!
        active_tab_state.update({"url": "https://example.com", "title": "Example", "incognito": True})
        res_incog = await bridge.try_fast_browser_goal("click next video", win_probe, safety=cfg.safety)
        assert res_incog is not None and res_incog[0] is False and "incognito" in res_incog[1].lower()

        # open_url targeting a sensitive site is blocked before hitting the extension.
        with pytest.raises(BlindfoldBlockedError):
            await bridge.call("open_url", {"url": "https://wellsfargo.com/login"}, safety=cfg.safety)

        # Clean non-incognito tab allows type_text cleanly.
        active_tab_state.update({"url": "https://youtube.com/watch?v=1", "title": "YouTube", "incognito": False})
        typed = await bridge.type_text("chess endgame", selector="input#search", probe=win_probe, safety=cfg.safety)
        assert typed["ok"] is True and typed["tier"] == "1A"
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await bridge.stop()


def test_extension_dom_pin_blindfold_and_tier1a_tier1b_in_node() -> None:
    dom_pin_path = json.dumps(str(EXT_DIR / "dom_pin.js"))
    script = f"""
    const domPin = require({dom_pin_path});
    const out = {{}};

    out.bf_incog = domPin.checkTabBlindfold({{ url: "https://example.com", title: "Home", incognito: true }});
    out.bf_bank = domPin.checkTabBlindfold({{ url: "https://chase.com/account", title: "Chase", incognito: false }});
    out.bf_ok = domPin.checkTabBlindfold({{ url: "https://youtube.com/watch?v=1", title: "YouTube", incognito: false }});

    class FakeHTMLInputElement {{
      constructor(type = "text") {{ this.tagName = "INPUT"; this.type = type; this._backing = ""; this.events = []; }}
      get value() {{ return this._backing; }}
      set value(v) {{ this._backing = String(v); }}
      focus() {{ this.focused = true; }}
      getAttribute(k) {{ return k === "type" ? this.type : null; }}
      dispatchEvent(ev) {{ this.events.push(ev.type); }}
    }}
    globalThis.HTMLInputElement = FakeHTMLInputElement;
    globalThis.InputEvent = class {{ constructor(t, o) {{ this.type = t; Object.assign(this, o); }} }};
    globalThis.Event = class {{ constructor(t, o) {{ this.type = t; Object.assign(this, o); }} }};
    globalThis.KeyboardEvent = class {{ constructor(t, o) {{ this.type = t; Object.assign(this, o); }} }};
    globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
    const reactInput = new FakeHTMLInputElement("text");
    Object.defineProperty(reactInput, "value", {{ get() {{ return this._backing; }}, set() {{}}, configurable: true }});
    const pwdInput = new FakeHTMLInputElement("password");
    const ceDiv = {{
      tagName: "DIV", isContentEditable: true, textContent: "", events: [],
      focus() {{ globalThis.document.activeElement = this; }}, contains(n) {{ return n === this; }},
      getAttribute(k) {{ return k === "contenteditable" ? "true" : null; }}, dispatchEvent(ev) {{ this.events.push(ev.type); }},
    }};
    globalThis.document = {{
      activeElement: reactInput,
      querySelector(sel) {{ return sel === "#react" ? reactInput : sel === "#pwd" ? pwdInput : sel === "#ce" ? ceDiv : null; }},
      querySelectorAll() {{ return []; }},
      execCommand(cmd, _ui, val) {{
        if (cmd === "insertText") {{ ceDiv.textContent += String(val); return true; }}
        if (cmd === "insertLineBreak") {{ ceDiv.textContent += "\\n"; return true; }}
        return true;
      }},
    }};

    (async () => {{
      out.tier1a = await domPin.domTypeTextInPage({{ selector: "#react", text: "bonjour québec", replace: true }});
      out.tier1a_events = reactInput.events;
      out.pwd_blocked = await domPin.domTypeTextInPage({{ selector: "#pwd", text: "s3cr3t" }});
      out.pwd_redacted_ok = await domPin.domTypeTextInPage({{ selector: "#pwd", text: "s3cr3t", allow_password_field: true }});
      out.tier1b = await domPin.domTypeTextInPage({{ selector: "#ce", text: "line one\\nline two" }});
      out.ce_text = ceDiv.textContent;
      console.log(JSON.stringify(out));
    }})();
    """
    data = _run_node(script)
    assert data["bf_incog"]["blocked"] and data["bf_incog"]["code"] == "blindfold_blocked"
    assert data["bf_bank"]["blocked"] and not data["bf_ok"]["blocked"]
    assert data["tier1a"]["ok"] and data["tier1a"]["tier"] == "1A" and data["tier1a"]["readback_verified"]
    assert data["tier1a"]["value_preview"] == "bonjour québec" and {"input", "change"} <= set(data["tier1a_events"])
    assert not data["pwd_blocked"]["ok"] and data["pwd_blocked"]["code"] == "blindfold_blocked" and data["pwd_blocked"]["value_redacted"]
    assert data["pwd_redacted_ok"]["ok"] and data["pwd_redacted_ok"]["value_redacted"] and "value_preview" not in data["pwd_redacted_ok"]
    assert data["tier1b"]["ok"] and data["tier1b"]["tier"] == "1B" and data["ce_text"] == "line one\nline two"


def test_hud_pill_ux_no_mic_arm_preserves_draft_and_blocks_enter_red() -> None:
    hud_src = HUD_PILL_JS.read_text(encoding="utf-8")
    script = f"""
    const fs = require("fs");
    const listeners = {{}};
    const makeEl = (id, tag = "div") => ({{
      id, tagName: tag.toUpperCase(), hidden: false, value: "", textContent: "", title: "",
      dataset: {{}}, style: {{}}, scrollTop: 0, scrollLeft: 0, scrollWidth: 0, attrs: {{}},
      classList: {{ toggle() {{}} }}, focus() {{ this.focused = true; }}, replaceChildren() {{}},
      setAttribute(k, v) {{ this.attrs[k] = v; }}, getAttribute(k) {{ return this.attrs[k] || ""; }},
      closest(sel) {{ return sel === "button" && this.tagName === "BUTTON" ? this : null; }},
      getContext() {{ return {{ setTransform(){{}}, clearRect(){{}}, beginPath(){{}}, lineTo(){{}}, stroke(){{}}, translate(){{}}, scale(){{}}, arc(){{}}, fill(){{}} }}; }},
    }});
    const elements = Object.fromEntries([
      ["btn-command", "button"], ["hud-pill", "div"], ["voice-trace", "canvas"], ["work-trace", "canvas"],
      ["state-label", "b"], ["transcript-text", "span"], ["step-count", "code"], ["btn-abort", "button"],
      ["result", "div"], ["result-message", "b"], ["result-meta", "time"], ["context-strip", "div"],
      ["context-text", "span"], ["command-bar", "form"], ["btn-mode", "button"], ["command-input", "input"],
      ["command-close", "button"], ["confirm-card", "section"], ["confirm-risk", "strong"],
      ["confirm-title", "h2"], ["countdown-label", "time"], ["confirm-summary", "p"],
      ["confirm-details", "pre"], ["btn-veto", "button"], ["btn-cancel", "button"],
      ["btn-approve", "button"], ["countdown-track", "div"], ["countdown-fill", "div"],
      ["qa-card", "article"], ["qa-source", "b"], ["qa-tts", "span"], ["qa-close", "button"],
      ["qa-answer", "p"], ["qa-citations", "div"], ["blindfold", "section"],
      ["blindfold-app", "b"], ["blindfold-message", "p"],
    ].map(([id, tag]) => [id, makeEl(id, tag)]));
    const confirmCopy = makeEl("confirm-copy");
    const qaBody = makeEl("qa-body");
    const stage = {{
      dataset: {{}}, innerHTML: "",
      querySelector(sel) {{
        return sel.startsWith("#") ? (elements[sel.slice(1)] || null) : sel === ".confirm-copy" ? confirmCopy : sel === ".qa-body" ? qaBody : null;
      }},
    }};
    globalThis.navigator = {{ platform: "MacIntel" }};
    globalThis.devicePixelRatio = 2;
    globalThis.matchMedia = () => ({{ matches: true, addEventListener() {{}} }});
    globalThis.requestAnimationFrame = () => 0;
    globalThis.cancelAnimationFrame = () => {{}};
    globalThis.document = {{ hidden: true, hasFocus: () => false, addEventListener() {{}} }};
    globalThis.window = {{ addEventListener(type, fn) {{ (listeners[type] ||= []).push(fn); }}, setTimeout, clearTimeout }};
    const calls = {{ focusChanged: [], voiceTrigger: [], confirm: [], typed: [] }};
    const client = {{
      sendHudFocusChanged(v) {{ calls.focusChanged.push(v); return true; }},
      sendVoiceTrigger(a) {{ calls.voiceTrigger.push(a); return true; }},
      sendConfirmDecision(id, d) {{ calls.confirm.push([id, d]); return true; }},
      sendTypedCommand(t, s) {{ calls.typed.push([t, s]); return true; }},
      sendAbortRequest() {{ return true; }}, sendSetMode() {{ return true; }},
    }};

    const createHud = new Function("stage", "client", "timers", {json.dumps(hud_src)} + "\\nreturn createHud(stage, client, timers);");
    const hud = createHud(stage, client, globalThis.window);
    elements["btn-command"].onclick();
    const afterClickOpen = hud.getState().commandOpen;
    elements["command-input"].value = "open spotify and play jazz";
    hud.resignKey();
    const draftAfterBlur = elements["command-input"].value;
    hud.setCommand(true);
    const draftAfterReopen = elements["command-input"].value;
    listeners.keydown.forEach((fn) => fn({{ key: "Escape", preventDefault() {{}}, target: elements["command-input"] }}));
    const draftAfterEsc = elements["command-input"].value;
    hud.setCommand(true);
    elements["command-input"].value = "mute";
    elements["command-bar"].onsubmit({{ preventDefault() {{}} }});
    const draftAfterSubmit = elements["command-input"].value;
    hud.focus();
    hud.dispatchEvent({{ type: "confirm_request", action_id: "red-1", risk: "red", title: "Delete file", summary: "Delete test.txt" }});
    listeners.keydown.forEach((fn) => fn({{ key: "Enter", preventDefault() {{}}, target: elements["confirm-card"] }}));
    const approvalsAfterGlobalEnter = calls.confirm.length;
    elements["btn-approve"].onclick();
    console.log(JSON.stringify({{
      afterClickOpen, focusChanged: calls.focusChanged, voiceTrigger: calls.voiceTrigger,
      draftAfterBlur, draftAfterReopen, draftAfterEsc, draftAfterSubmit,
      approvalsAfterGlobalEnter, confirmCalls: calls.confirm,
    }}));
    """
    res = _run_node(script)
    assert res["afterClickOpen"] is True and res["voiceTrigger"] == [] and res["focusChanged"] == []
    assert res["draftAfterBlur"] == "open spotify and play jazz"
    assert res["draftAfterReopen"] == "open spotify and play jazz"
    assert res["draftAfterEsc"] == "" and res["draftAfterSubmit"] == ""
    assert res["approvalsAfterGlobalEnter"] == 0 and res["confirmCalls"] == [["red-1", "approve"]]


def test_runner_does_not_arm_mic_on_hud_focus_changed() -> None:
    src = RUNNER_PY.read_text(encoding="utf-8")
    # Ensure HudFocusChangedEvent no longer invokes handle_voice_trigger("arm").
    idx = src.index("elif isinstance(event, HudFocusChangedEvent)")
    block = src[idx : idx + 320]
    assert 'handle_voice_trigger("arm")' not in block


def test_config_os_aware_global_hotkey_and_mic_privacy_mode() -> None:
    assert default_global_hotkey("darwin") == "Option+Space"
    assert default_global_hotkey("win32") == "Win+Alt+Space"
    assert default_global_hotkey("linux") == "Ctrl+Space"

    cfg = OpenDiveConfig()
    assert cfg.audio.mic_privacy_mode == "mic_only_on_trigger"
    assert AudioConfig(mic_privacy_mode="standby_gated").mic_privacy_mode == "standby_gated"
    with pytest.raises(ValidationError):
        AudioConfig.model_validate({"mic_privacy_mode": "always_hot"})

    custom_ov = OverlayConfig(global_hotkey="Alt+Shift+Space")
    assert custom_ov.global_hotkey == "Alt+Shift+Space"


def test_tauri_lib_rs_configurable_hotkey_and_honest_setup_readiness() -> None:
    lib_rs = TAURI_LIB_RS.read_text(encoding="utf-8")
    assert len(lib_rs.splitlines()) <= 450

    # Bug 13d: OS-aware default hotkey + TOML reader + parser (no unconditional hardcoded Ctrl+Space).
    assert '#[cfg(target_os = "macos")]' in lib_rs
    assert "Modifiers::ALT" in lib_rs
    assert "extract_overlay_global_hotkey" in lib_rs
    assert "parse_global_hotkey" in lib_rs
    assert "resolve_global_hotkey" in lib_rs

    # Bug 15a: finish_setup_and_launch must return Err on sidecar restart failure BEFORE emitting/closing.
    fn_start = lib_rs.index("pub async fn finish_setup_and_launch")
    fn_end = lib_rs.index("pub(crate) fn position_hud_pill")
    fn_body = lib_rs[fn_start:fn_end]
    err_return_pos = fn_body.index("return Err(")
    emit_pos = fn_body.index('"sidecar-restarted"')
    close_pos = fn_body.index("win.close()")
    assert err_return_pos < emit_pos < close_pos

    setup_src = SETUP_JS.read_text(encoding="utf-8")
    assert len(setup_src.splitlines()) <= 450
    assert "Launch Failed" in setup_src
    assert "showError(String(err))" in setup_src


def test_honest_telemetry_none_defaults_and_measured_vs_missing_status(tmp_path: Path) -> None:
    rec_unobserved = LatencyRecord(timestamp_ms=1000, stage="armed", utterance="", tier="clap", rss_mb=120.5)
    assert rec_unobserved.total_ms is None
    assert rec_unobserved.app_response_ms is None
    assert rec_unobserved.feedback_ms is None
    assert rec_unobserved.stage_status("app_response_ms") == "missing"
    assert rec_unobserved.timing_status["feedback_ms"] == "missing"

    trace = tmp_path / "trace.jsonl"
    logger = LatencyLogger(trace)
    r1 = logger.log(stage="tier0", utterance="mute", tier="tier0", total_ms=0.0, dispatch_ms=1.2)
    assert r1.total_ms == 0.0
    assert r1.stage_status("total_ms") == "measured"
    assert r1.app_response_ms is None
    assert r1.stage_status("app_response_ms") == "missing"

    logger.log(stage="agent_step", utterance="click", tier="tier2", total_ms=42.5, observation_ms=12.0, dispatch_ms=8.4)
    raw_records = load_jsonl_records(trace)
    assert len(raw_records) == 2
    assert raw_records[0]["total_ms"] == 0.0
    assert raw_records[0]["timing_status"]["total_ms"] == "measured"
    assert raw_records[0]["app_response_ms"] is None
    assert raw_records[0]["timing_status"]["app_response_ms"] == "missing"

    summary = summarize_six_clocks(raw_records)
    assert summary["count"] == 2
    assert summary["clocks"]["total_ms"]["n"] == 2
    assert summary["clocks"]["total_ms"]["missing"] == 0
    assert summary["clocks"]["observation_ms"]["n"] == 1
    assert summary["clocks"]["observation_ms"]["missing"] == 1
    assert "app_response_ms" in summary["missing_clocks"]
    assert "feedback_ms" in summary["missing_clocks"]
    assert "app_response_ms" not in summary["clocks"]
