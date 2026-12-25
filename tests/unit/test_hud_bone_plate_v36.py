"""Unit tests for OpenDive v3.6 Zero-Blue Bone Plate #mem-indicator (GPT-6.3 Astra spec)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = REPO_ROOT / "apps" / "overlay-tauri" / "ui"
V34_JS = UI_ROOT / "js" / "v34_surfaces.js"
HUD_JS = UI_ROOT / "js" / "hud_pill.js"
V34_CSS = UI_ROOT / "styles" / "v34-surfaces.css"


def _run_node(js_source: str) -> dict[str, Any]:
    res = subprocess.run(["node", "-"], input=js_source.encode("utf-8"), capture_output=True, check=True)
    return json.loads(res.stdout.decode("utf-8"))


def _v34_prefix() -> str:
    return (
        f"const v34 = require({json.dumps(str(V34_JS))});\n"
        "const makeEl = (init = {}) => ({\n"
        "  hidden: false, disabled: false, textContent: init.text ?? '', title: '',\n"
        "  dataset: { ...(init.dataset || {}) }, attrs: { ...(init.attrs || {}) },\n"
        "  setAttribute(k, v) { this.attrs[k] = String(v); },\n"
        "  getAttribute(k) { return this.attrs[k] ?? null; },\n"
        "});\n"
    )


@pytest.mark.parametrize(
    ("status", "expected_text", "expected_label", "frames", "ram_bytes", "reason", "expected_desc"),
    [
        ("ready", "MEM READY", "Visual memory ready", 12, 2_621_440, "", "12 frames, 2.5 MiB."),
        ("paused_game", "MEM GAME", "Visual memory paused for gaming", 0, 0, "Fullscreen game", "0 frames, 0.0 MiB. Fullscreen game"),
        ("paused_battery", "MEM BATT", "Visual memory paused to save battery", 4, 1_048_576, "On battery", "4 frames, 1.0 MiB. On battery"),
        ("blindfold_purged", "MEM PURGED", "Visual memory purged by blindfold", 0, 0, "1Password active", "0 frames, 0.0 MiB. 1Password active"),
        ("disabled", "MEM OFF", "Visual memory disabled", 0, 0, "", "0 frames, 0.0 MiB."),
    ],
)
def test_mem_status_all_five_states_in_node(
    status: str,
    expected_text: str,
    expected_label: str,
    frames: int,
    ram_bytes: int,
    reason: str,
    expected_desc: str,
) -> None:
    payload = json.dumps({"type": "visual_memory_status", "status": status, "frame_count": frames, "ram_bytes": ram_bytes, "reason": reason})
    script = _v34_prefix() + f"""
const memEl = makeEl({{ text: "MEM -", dataset: {{ status: "unknown" }} }});
const ctrl = v34.createV34SurfacesController({{ querySelector: (s) => (s === "#mem-indicator" ? memEl : null) }}, {{}}, globalThis);
const ok = ctrl.onMemoryStatus({payload});
console.log(JSON.stringify({{
  ok, status: memEl.dataset.status, text: memEl.textContent,
  label: memEl.getAttribute("aria-label"), desc: memEl.getAttribute("aria-description"),
  state: ctrl.getState().memoryStatus, exported: v34.MEMORY_STATUS_LABELS[{json.dumps(status)}],
}}));
"""
    data = _run_node(script)
    assert data["ok"] is True
    assert data["status"] == status and data["text"] == expected_text
    assert data["label"] == expected_label and data["desc"] == expected_desc
    assert data["state"] == {"status": status, "frame_count": frames, "ram_bytes": ram_bytes, "reason": reason}
    assert data["exported"] == [expected_text, expected_label.removeprefix("Visual memory ")]


def test_mem_status_unknown_and_invalid_events_ignored_in_node() -> None:
    script = _v34_prefix() + """
const memEl = makeEl({ text: "MEM -", dataset: { status: "unknown" }, attrs: { "aria-label": "Visual memory unavailable" } });
const ctrl = v34.createV34SurfacesController({ querySelector: (s) => (s === "#mem-indicator" ? memEl : null) }, {}, globalThis);
const results = [
  ctrl.onMemoryStatus(null), ctrl.onMemoryStatus(undefined), ctrl.onMemoryStatus({}),
  ctrl.onMemoryStatus({ status: "bogus" }), ctrl.onMemoryStatus({ status: "toString" }), ctrl.onMemoryStatus({ status: 42 }),
];
console.log(JSON.stringify({ results, status: memEl.dataset.status, text: memEl.textContent, label: memEl.getAttribute("aria-label"), state: ctrl.getState().memoryStatus }));
"""
    data = _run_node(script)
    assert data["results"] == [False, False, False, False, False, False]
    assert data["status"] == "unknown" and data["text"] == "MEM -"
    assert data["label"] == "Visual memory unavailable" and data["state"] is None


def test_mem_status_negative_and_missing_counters_clamped_in_node() -> None:
    script = _v34_prefix() + """
const memEl = makeEl({ text: "MEM -", dataset: { status: "unknown" } });
const ctrl = v34.createV34SurfacesController({ querySelector: (s) => (s === "#mem-indicator" ? memEl : null) }, {}, globalThis);
const ok = ctrl.onMemoryStatus({ status: "ready", frame_count: -9, ram_bytes: -2048 });
console.log(JSON.stringify({ ok, desc: memEl.getAttribute("aria-description"), state: ctrl.getState().memoryStatus }));
"""
    data = _run_node(script)
    assert data["ok"] is True and data["desc"] == "0 frames, 0.0 MiB."
    assert data["state"] == {"status": "ready", "frame_count": 0, "ram_bytes": 0, "reason": ""}


def test_mem_status_missing_dom_element_updates_state_safely_in_node() -> None:
    script = _v34_prefix() + """
const ctrl = v34.createV34SurfacesController({ querySelector: () => null }, {}, globalThis);
const ok = ctrl.onMemoryStatus({ status: "ready", frame_count: 3, ram_bytes: 524288 });
console.log(JSON.stringify({ ok, state: ctrl.getState().memoryStatus }));
"""
    data = _run_node(script)
    assert data["ok"] is True
    assert data["state"] == {"status": "ready", "frame_count": 3, "ram_bytes": 524288, "reason": ""}


def test_mem_status_xss_safety_forbids_innerhtml_in_node() -> None:
    xss = "<img src=x onerror=alert(1)>"
    script = _v34_prefix() + f"""
let innerHtmlTouched = false;
const memEl = makeEl({{ text: "MEM -", dataset: {{ status: "unknown" }} }});
Object.defineProperty(memEl, "innerHTML", {{
  set() {{ innerHtmlTouched = true; throw new Error("innerHTML forbidden"); }},
  get() {{ return ""; }},
}});
const ctrl = v34.createV34SurfacesController({{ querySelector: (s) => (s === "#mem-indicator" ? memEl : null) }}, {{}}, globalThis);
const ok = ctrl.onMemoryStatus({{ status: "blindfold_purged", frame_count: 0, ram_bytes: 0, reason: {json.dumps(xss)} }});
console.log(JSON.stringify({{ ok, innerHtmlTouched, text: memEl.textContent, desc: memEl.getAttribute("aria-description") }}));
"""
    data = _run_node(script)
    assert data["ok"] is True and data["innerHtmlTouched"] is False
    assert data["text"] == "MEM PURGED" and data["desc"] == f"0 frames, 0.0 MiB. {xss}"


def test_hud_pill_dispatches_blindfold_purged_while_paused_and_preserves_across_reset_in_node() -> None:
    script = f"""
const fs = require("fs"), vm = require("vm");
const makeEl = () => ({{
  hidden: false, disabled: false, textContent: "", title: "", value: "", className: "",
  dataset: {{}}, style: {{}}, attrs: {{}}, children: [], scrollTop: 0, scrollLeft: 0, scrollWidth: 0,
  classList: {{ toggle() {{}} }}, setAttribute(k, v) {{ this.attrs[k] = String(v); }},
  getAttribute(k) {{ return this.attrs[k] ?? ""; }}, focus() {{}},
  appendChild(c) {{ this.children.push(c); return c; }}, replaceChildren(...kids) {{ this.children = [...kids]; }},
  getContext() {{ return {{ setTransform(){{}}, clearRect(){{}}, beginPath(){{}}, lineTo(){{}}, stroke(){{}}, translate(){{}}, scale(){{}}, arc(){{}}, fill(){{}} }}; }},
}});
const els = new Map();
const getEl = (s) => {{ const k = s.replace(/^#/, ""); if (!els.has(k)) els.set(k, makeEl()); return els.get(k); }};
const stage = {{ innerHTML: "", dataset: {{}}, querySelector: getEl }};
const timers = {{ setTimeout: () => 1, clearTimeout() {{}}, now: () => 0 }};
const sandbox = {{
  window: {{ addEventListener() {{}}, setTimeout: timers.setTimeout, clearTimeout: timers.clearTimeout }},
  document: {{ hidden: true, hasFocus: () => false, addEventListener() {{}}, createElement: makeEl, createTextNode: (v) => ({{ data: v }}) }},
  navigator: {{ platform: "MacIntel", userAgent: "Mac" }}, matchMedia: () => ({{ matches: true, addEventListener() {{}} }}),
  performance: {{ now: () => 0 }}, devicePixelRatio: 2, cancelAnimationFrame() {{}}, requestAnimationFrame: () => 0,
}};
sandbox.globalThis = sandbox;
vm.runInNewContext(fs.readFileSync({json.dumps(str(V34_JS))}, "utf8"), sandbox);
vm.runInNewContext(fs.readFileSync({json.dumps(str(HUD_JS))}, "utf8"), sandbox);
const hud = sandbox.createHud(stage, {{ sendAbortRequest() {{ return true; }}, sendTypedCommand() {{ return true; }}, sendConfirmDecision() {{ return true; }} }}, timers);

hud.dispatchEvent({{ type: "blindfold_status", active: true, app_name: "1Password", message: "Paused" }});
hud.dispatchEvent({{ type: "visual_memory_status", status: "blindfold_purged", frame_count: 0, ram_bytes: 0, reason: "1Password active" }});
const afterPausedPurge = {{
  status: getEl("mem-indicator").dataset.status, text: getEl("mem-indicator").textContent,
  label: getEl("mem-indicator").getAttribute("aria-label"), desc: getEl("mem-indicator").getAttribute("aria-description"),
  state: hud.getState().v34Surfaces.memoryStatus,
}};
hud.dispatchEvent({{ type: "blindfold_status", active: false }});
hud.dispatchEvent({{ type: "visual_memory_status", status: "blindfold_purged", frame_count: 0, ram_bytes: 0, reason: "Keychain" }});
hud.dispatchEvent({{ type: "blindfold_status", active: true, app_name: "Keychain", message: "Paused" }});
const afterResetRace = {{
  status: getEl("mem-indicator").dataset.status, text: getEl("mem-indicator").textContent,
  state: hud.getState().v34Surfaces.memoryStatus,
}};
console.log(JSON.stringify({{ html: stage.innerHTML, afterPausedPurge, afterResetRace }}));
"""
    data = _run_node(script)
    assert data["afterPausedPurge"] == {
        "status": "blindfold_purged",
        "text": "MEM PURGED",
        "label": "Visual memory purged by blindfold",
        "desc": "0 frames, 0.0 MiB. 1Password active",
        "state": {"status": "blindfold_purged", "frame_count": 0, "ram_bytes": 0, "reason": "1Password active"},
    }
    assert data["afterResetRace"]["status"] == "blindfold_purged"
    assert data["afterResetRace"]["text"] == "MEM PURGED"
    assert data["afterResetRace"]["state"]["reason"] == "Keychain"

    strip_match = re.search(r'<div id="runtime-strip"[^>]*>(.*?)</div>', data["html"], flags=re.DOTALL)
    assert strip_match is not None
    strip_html = strip_match.group(1)
    assert strip_html.index('id="mem-indicator"') < strip_html.index('id="bridge-dot"')
    for attr in ('role="status"', 'aria-live="polite"', 'aria-atomic="true"', 'aria-label="Visual memory unavailable"', 'data-status="unknown"', ">MEM -</span>"):
        assert attr in strip_html


def test_js_files_pass_node_syntax_check() -> None:
    for path in (V34_JS, HUD_JS):
        res = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"node --check failed for {path.name}: {res.stderr}"


def test_zero_blue_bone_plate_css_color_audit() -> None:
    css = V34_CSS.read_text(encoding="utf-8")
    assert re.search(r"\b(?:blue|cyan|aqua|dodgerblue|deepskyblue|royalblue|skyblue|steelblue|teal|navy|indigo|cornflower)\b", css, re.IGNORECASE) is None
    for match in re.finditer(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b", css):
        raw = match.group(1)
        r, g, b = (int(raw[0] * 2, 16), int(raw[1] * 2, 16), int(raw[2] * 2, 16)) if len(raw) == 3 else (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
        assert r >= b, f"Forbidden blue hex #{raw} (R={r}, G={g}, B={b})"
    for match in re.finditer(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", css, re.IGNORECASE):
        r, g, b = int(match.group(1)), int(match.group(2)), int(match.group(3))
        assert r >= b, f"Forbidden blue rgb({r}, {g}, {b})"

    mem_css = css[css.index("#mem-indicator {") :]
    for token in (
        "#111111", "#0c0c0c", "#858380", "#e8e6e3", "#e0a33b", "#f0705a",
        "border-radius: 0;", "box-shadow: none;", "text-shadow: none;",
        "filter: none;", "backdrop-filter: none;", "pointer-events: none;",
        "user-select: none;", "var(--mono)", "flex: 0 0 106px;", "height: 20px;",
        '#mem-indicator[data-status="ready"]',
        '#mem-indicator[data-status="paused_game"]',
        '#mem-indicator[data-status="paused_battery"]',
        '#mem-indicator[data-status="blindfold_purged"]',
    ):
        assert token in mem_css, f"Missing Bone Plate #mem-indicator token {token!r}"


def test_v36_ui_file_size_budgets() -> None:
    assert len(HUD_JS.read_text(encoding="utf-8").splitlines()) <= 450
    assert len(V34_JS.read_text(encoding="utf-8").splitlines()) <= 350
    assert len(V34_CSS.read_text(encoding="utf-8").splitlines()) <= 220
    assert len(Path(__file__).read_text(encoding="utf-8").splitlines()) <= 260


def test_setup_wizard_gemini_credits_helper_banner() -> None:
    setup_html = (UI_ROOT / "setup.html").read_text(encoding="utf-8")
    setup_js = (UI_ROOT / "js" / "setup.js").read_text(encoding="utf-8")
    assert 'id="gemini-credits-note"' in setup_html
    assert "Google AI Studio → Claim monthly credits" in setup_html
    assert "Pro $10" in setup_html and "Ultra $40\u2013$100" in setup_html
    assert "http://" not in setup_html and "https://" not in setup_html
    assert 'if ($("gemini-credits-note")) $("gemini-credits-note").hidden = selectedByomProvider !== "gemini";' in setup_js
    assert len(setup_js.splitlines()) <= 450
