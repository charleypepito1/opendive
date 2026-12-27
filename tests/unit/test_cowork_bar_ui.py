"""Unit tests for the real click-through top-center Co-Work status pill."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

from opendive_daemon.session_triggers import WatchRuleRegistry, extract_and_register_cowork
from opendive_protocol import events as ev
from opendive_protocol.config import OpenDiveConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_cowork_daemon_emits_real_status_and_overlay_pill_lifecycle() -> None:
    emitted: list[ev.ServerEvent] = []
    fake_daemon = SimpleNamespace(
        config=OpenDiveConfig(),
        watch_rules=WatchRuleRegistry(),
        speech_branch=None,
        active_cowork=None,
        input_guard=None,
        _emit=emitted.append,
    )
    goal, plan = extract_and_register_cowork(
        fake_daemon,  # type: ignore[arg-type]
        "Open Wordle on the left so I can play, and draft a reply to Maya Chen on the right without sending it",
    )
    assert plan is not None and plan.draft_only is True
    assert "[DRAFT-ONLY MODE:" in goal or "[CO-WORK MODE:" in goal
    assert any(
        isinstance(e, ev.StatusUpdateEvent) and e.phase == "cowork_active" and e.detail == "Drafting a reply"
        for e in emitted
    )

    css = (REPO_ROOT / "apps" / "overlay-tauri" / "ui" / "styles" / "overlay-canvas.css").read_text(encoding="utf-8")
    js_path = REPO_ROOT / "apps" / "overlay-tauri" / "ui" / "js" / "overlay_cowork_bar.js"
    js = js_path.read_text(encoding="utf-8")
    assert ".od-cowork-pill" in css and "pointer-events: auto" not in css
    assert "pointer-events" not in js and ".innerHTML" not in js and "\u2014" not in js

    node_probe = r"""
const assert = require("node:assert/strict"), vm = require("node:vm"), fs = require("node:fs");
function makeEl(tag) {
  const classes = new Set(), attrs = {};
  return {
    tag, className: "", textContent: "", children: [], parent: null, attrs,
    classList: { toggle(c, f) { if (f) classes.add(c); else classes.delete(c); }, has: c => classes.has(c) },
    setAttribute(k, v) { attrs[k] = String(v); },
    appendChild(c) { c.parent = this; this.children.push(c); return c; },
    remove() { if (this.parent) this.parent.children = this.parent.children.filter(x => x !== this); },
  };
}
const root = makeEl("div");
const timers = [];
const win = {
  document: { createElement: makeEl },
  setTimeout(fn, ms) { timers.push({ fn, ms }); return timers.length; },
  clearTimeout() {},
};
const ctx = vm.createContext({ ...win, window: win, globalThis: win, document: win.document });
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
const bar = win.OpenDiveCoWorkBar.create(root, win);

// 1) Normal non-Co-Work status must NOT show the Co-Work pill.
bar.dispatchEvent({ type: "status_update", phase: "thinking", detail: "Checking Brave..." });
assert.equal(bar.isActive(), false);
assert.equal(root.children.length, 0);

// 2) Co-Work active -> shows icon + Co-Work + live status.
bar.dispatchEvent({ type: "status_update", phase: "cowork_active", detail: "Drafting a reply" });
assert.equal(bar.isActive(), true);
const pill = root.children[0];
assert.equal(pill.className, "od-cowork-pill");
assert.equal(pill.children[1].textContent, "Co-Work");
assert.equal(pill.children[3].textContent, "Drafting a reply");

// 3) Live daemon step updates text; RED confirm shows approval needed.
bar.dispatchEvent({ type: "status_update", phase: "acting", detail: "Typing reply" });
assert.equal(pill.children[3].textContent, "Typing reply");
bar.dispatchEvent({ type: "confirm_request", title: "Send email" });
assert.equal(pill.children[3].textContent, "Approval needed: Send email");

// 4) Verified completion shows "Draft saved" and auto-dismisses after TTL.
bar.dispatchEvent({ type: "status_update", phase: "cowork_verified", detail: "Draft saved" });
assert.equal(pill.children[3].textContent, "Draft saved");
assert.equal(pill.classList.has("is-verified"), true);
assert.ok(timers.length >= 1);
timers[timers.length - 1].fn();
assert.equal(bar.isActive(), false);
assert.equal(root.children.length, 0);

// 5) Blindfold and cancel dismiss immediately.
bar.dispatchEvent({ type: "status_update", phase: "cowork_active", detail: "Drafting a reply" });
assert.equal(bar.isActive(), true);
bar.dispatchEvent({ type: "blindfold_status", active: true });
assert.equal(bar.isActive(), false);
bar.dispatchEvent({ type: "status_update", phase: "cowork_active", detail: "Blocked" });
assert.equal(bar.isActive(), false, "must stay hidden while blindfold is active");
bar.dispatchEvent({ type: "blindfold_status", active: false });
bar.dispatchEvent({ type: "status_update", phase: "cowork_active", detail: "Drafting a reply" });
bar.dispatchEvent({ type: "action_result", status: "cancelled", message: "Cancelled" });
assert.equal(bar.isActive(), false);
"""
    res = subprocess.run(["node", "-e", node_probe, str(js_path)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"overlay_cowork_bar.js probe failed: {res.stderr}"
