"""Action feedback, motion preferences and Windows overlay visibility contracts."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import jsonschema
import pytest

from opendive_protocol.events import OverlayHighlightEvent, WsEnvelope
from opendive_protocol.export_schema import render_ws_schema_json

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "apps/overlay-tauri/ui"
SCHEMA = ROOT / "schemas/ws_events.schema.json"
ACTIONS = {
    "scroll_down": ("SCROLL ↓", "od-chevron-down", 3),
    "scroll_up": ("SCROLL ↑", "od-chevron-up", 3),
    "slow_scroll": ("SLOW ↑", "od-slow-breathe", 1),
    "click": ("CLICK", "od-ripple", 1),
    "double_click": ("2\N{MULTIPLICATION SIGN} CLICK", "od-ripple", 2),
    "right_click": ("RIGHT CLICK", "od-context-ring", 1),
    "direct_hit": ("DIRECT", "od-scan-beam", 1),
    "type": ("TYPE", "od-caret-sweep", 1),
    "focus": ("FOCUS", "od-window-sweep", 1),
    "window_manage": ("TILE LEFT", "od-window-sweep", 1),
    "seeing": ("SEEING", "od-seeing", 1),
}


def test_action_highlights_round_trip_on_the_wire() -> None:
    schema = SCHEMA.read_text(encoding="utf-8")
    assert schema == render_ws_schema_json()
    validator = jsonschema.Draft202012Validator(json.loads(schema))
    for style in [*ACTIONS, "ring", "box", "pulse", "preview"]:
        event = OverlayHighlightEvent.model_validate({
            "target_id": "feedback", "style": style, "label": "",
            "bounds": {"x": 17, "y": 25, "width": 88, "height": 24},
        })
        frame = WsEnvelope(seq=1, timestamp_ms=0, event=event)
        validator.validate(frame.model_dump(mode="json"))
        assert WsEnvelope.model_validate_json(frame.model_dump_json()).event == event
        if style in ("scroll_down", "scroll_up"):
            assert event.ttl_ms == 460
        elif style == "slow_scroll":
            assert event.ttl_ms == 7000
        elif style in ACTIONS:
            assert 260 <= event.ttl_ms <= 450
        else:
            assert event.ttl_ms == 3000


@pytest.mark.parametrize("name", ["overlay-canvas.css", "hud-pill.css"])
def test_plate_palette_and_motion(name: str) -> None:
    css = (UI / "styles" / name).read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(?:\w*blue|cyan|aqua|teal|navy|indigo|purple|violet)\b", css)
    palette = {"0c0c0c", "161616", "222222", "e8e6e3", "8c8984", "e0a33b", "34d399", "ef4444"}
    for value in re.findall(r"#([a-f0-9]{3,8})\b", css):
        if len(value) <= 4:
            value = "".join(c * 2 for c in value)
        assert value[:6] in palette
    for rgb in re.findall(r"rgba?\(\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)", css):
        assert "".join(f"{int(c):02x}" for c in rgb) in palette
    assert "prefers-reduced-motion: reduce" in css
    if name == "hud-pill.css":
        assert '[data-state="routing"]' in css and '[data-state="executing"]' in css
        assert "@keyframes od-hud-shimmer" in css
    else:
        for animation in ("chevron-down", "chevron-up", "ripple-out", "bracket-snap",
                          "scan-beam", "caret-sweep", "window-sweep", "slow-breathe"):
            assert f"@keyframes od-{animation}" in css


def test_action_canvas_lifetimes_in_node() -> None:
    html = (UI / "overlay.html").read_text(encoding="utf-8")
    assert html.index("js/overlay_animations.js") < html.index("js/overlay_canvas.js")
    script = r"""
const assert = require("node:assert/strict"), vm = require("node:vm"), fs = require("node:fs");
const actions = JSON.parse(process.argv[1]);
const el = name => ({
  name, attrs: {}, dataset: {}, style: {setProperty(k, v) {this[k] = v;}}, children: [],
  clientWidth: 1280, clientHeight: 800, offsetWidth: 64, offsetHeight: 18,
  setAttribute(k, v) {this.attrs[k] = String(v);},
  append(...kids) {for (const k of kids) {k.parent = this; this.children.push(k);}},
  replaceChildren(...kids) {this.children = []; this.append(...kids);},
  remove() {this.parent.children.splice(this.parent.children.indexOf(this), 1);},
});
const svg = el("svg"), root = el("div"), observed = new Set(), calls = [], tasks = new Map();
root.querySelector = () => svg;
let now = 0, serial = 0;
const timers = {
  setTimeout(fn, ms) {tasks.set(++serial, {fn, at: now + ms}); return serial;},
  clearTimeout(id) {tasks.delete(id);},
};
function advance(ms) {
  const end = now + ms;
  while (tasks.size) {
    const [id, task] = [...tasks].sort((a,b) => a[1].at - b[1].at)[0];
    if (task.at > end) break;
    tasks.delete(id); now = task.at; task.fn();
  }
  now = end;
}
const sandbox = vm.createContext({
  window: {__TAURI__: {core: {invoke(cmd, {visible}) {
    assert.equal(cmd, "set_overlay_visible"); calls.push(visible);
  }}}},
  document: {createElementNS: (_, name) => el(name), createElement: el},
  ResizeObserver: class {observe(n) {observed.add(n);} unobserve(n) {observed.delete(n);}},
});
const load = name => vm.runInContext(fs.readFileSync("js/" + name + ".js", "utf8"), sandbox);
const bounds = {x: 110, y: 200, width: 120, height: 40};
const start = (style, opts = {}) => overlay.dispatchEvent({
  type: "overlay_highlight", style, bounds, label: style === "slow_scroll" ? "Slow-scroll up" : "tile_left",
  target_id: "a", ...opts,
});
const clear = target_id => overlay.dispatchEvent({type: "overlay_clear", target_id});
function idle() {
  assert.equal(overlay.getActiveCount(), 0);
  assert.equal(svg.children.length + root.children.length + tasks.size, 0);
  assert.deepEqual([...observed], [root]);
  assert.deepEqual(calls.splice(0), [true, false]);
}
function descendants(n) {return [n, ...n.children.flatMap(descendants)];}
load("overlay_animations"); load("overlay_canvas");
assert.equal(sandbox.OpenDiveOverlayAnims, sandbox.window.OpenDiveOverlayAnims);
let overlay = sandbox.createOverlay(root, timers);
for (const [style, [text, feature, count]] of Object.entries(actions)) {
  start(style, {ttl_ms: 320});
  assert.deepEqual(calls, [true]);
  assert.equal(overlay.getActiveCount(), 1);
  assert.equal(svg.children.length, 1);
  const group = svg.children[0], tag = root.children[0];
  assert.equal(group.attrs.class, "style-" + style);
  assert.equal(group.attrs["data-target-id"], "a");
  assert.equal(tag.textContent, text);
  assert.equal(tag.dataset.targetId, "a");
  const has = cls => descendants(group).filter(n => n.attrs.class?.split(" ").includes(cls));
  assert.equal(has(feature).length, count, style);
  assert.ok(has("od-casing").length && has("od-amber").length);
  if (style.includes("click")) assert.equal(has("od-bracket-snap").length, 1);
  advance(319); assert.equal(overlay.getActiveCount(), 1);
  advance(1); assert.equal(overlay.getActiveCount(), 0);
  assert.equal(svg.children.length + root.children.length, 0);
  advance(60); idle();
}
// A new burst within the hide debounce and a same-ID replacement never toggle the HWND.
start("scroll_down", {bounds: {x: 0, y: 0, width: 1280, height: 800}});
assert.ok(parseInt(root.children[0].style.left) > 1100);
advance(459); assert.equal(overlay.getActiveCount(), 1);
advance(51); assert.equal(overlay.getActiveCount(), 0);
start("click"); advance(100); start("double_click"); advance(340);
assert.deepEqual(calls, [true]); assert.equal(overlay.getActiveCount(), 1);
start("seeing", {target_id: "b"}); clear("a");
assert.deepEqual(calls, [true]); clear("b"); idle();
// Multiple seeing cues with distinct target_ids never stack simultaneously.
start("seeing", {target_id: "vis-see-1"});
start("seeing", {target_id: "vis-see-2"});
assert.equal(overlay.getActiveCount(), 1);
clear(); idle();
// Renew a continuous cue in place and bound its lifetime even if a clear is lost.
start("slow_scroll", {ttl_ms: 0, label: "down"});
const rail = svg.children[0];
assert.equal(root.children[0].textContent, "SLOW ↓");
advance(6400); start("slow_scroll", {ttl_ms: 0, label: "down"});
assert.equal(svg.children[0], rail); advance(1500);
assert.equal(overlay.getActiveCount(), 1); advance(5560); idle();
start("slow_scroll", {ttl_ms: 18000}); advance(11000);
assert.equal(overlay.getActiveCount(), 1); overlay.dispatchEvent({type: "action_result"}); idle();
start("seeing", {ttl_ms: 2 ** 32}); advance(5100); idle();
start("type", {ttl_ms: 0}); advance(1060); idle();
for (const label of ["minimize", "maximize", "tile left", "tile right"]) {
  start("window_manage", {label});
  assert.equal(root.children[0].textContent, label.toUpperCase()); clear(); idle();
}
// A general seeing phase yields to an explicit cue or the next action without flashing the window.
const phase = phase => overlay.dispatchEvent({type: "status_update", phase});
phase("seeing"); assert.equal(root.children[0].textContent, "SEEING");
start("seeing"); phase("seeing"); assert.equal(overlay.getActiveCount(), 1);
overlay.dispatchEvent({type: "state_changed", state: "IDLE"}); idle();
phase("seeing"); phase("acting"); advance(40); start("click");
assert.deepEqual(calls, [true]); advance(480); idle();
phase("seeing"); start("click"); assert.equal(overlay.getActiveCount(), 1); clear(); idle();
start("type"); start("focus", {target_id: "b"});
overlay.dispatchEvent({type: "blindfold_status", active: true});
phase("seeing"); start("click"); idle();
overlay.dispatchEvent({type: "blindfold_status", active: false});
start("click", {ttl_ms: 40}); advance(40); clear(); idle();
start("right_click"); overlay.dispatchEvent({type: "state_changed", blindfold_active: true}); idle();
// An older standalone host has no helper, navigator or globalThis binding.
vm.runInContext("delete window.OpenDiveOverlayAnims; globalThis = undefined", sandbox);
load("overlay_canvas");
overlay = sandbox.createOverlay(root, timers);
start("click", {ttl_ms: 0}); advance(1060); idle();
for (const style of ["ring", "box", "pulse", "preview"]) {
  start(style, {ttl_ms: 0}); advance(6000);
  assert.equal(overlay.getActiveCount(), 1); clear(); idle();
}
"""
    subprocess.run(["node", "-e", script, json.dumps(ACTIONS)], cwd=UI, check=True)
