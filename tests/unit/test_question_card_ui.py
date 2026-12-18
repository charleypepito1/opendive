"""Unit tests for the HUD pop-out clarifying Question Card UI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = REPO_ROOT / "apps" / "overlay-tauri" / "ui"
HUD_JS_PATH = UI_ROOT / "js" / "hud_pill.js"
INDEX_HTML_PATH = UI_ROOT / "index.html"


def _run_node(script: str) -> dict[str, Any]:
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    return json.loads(res.stdout)


def test_question_card_renders_clickable_options_and_dispatches_answer() -> None:
    script = f"""
    const fs = require("fs");
    const vm = require("vm");
    const resizeCalls = [];
    const typedCalls = [];
    const clipboardWrites = [];

    function makeEl(tag = "div") {{
      const el = {{
        tagName: tag.toUpperCase(),
        type: "",
        className: "",
        hidden: false,
        textContent: "",
        title: "",
        value: "",
        innerHTML: "",
        dataset: {{}},
        style: {{}},
        attrs: {{}},
        children: [],
        scrollTop: 0,
        scrollLeft: 0,
        scrollWidth: 0,
        width: 0,
        height: 0,
        classList: {{ toggle() {{}} }},
        setAttribute(k, v) {{ this.attrs[k] = String(v); }},
        getAttribute(k) {{ return this.attrs[k] || ""; }},
        focus() {{}},
        appendChild(child) {{ this.children.push(child); return child; }},
        insertBefore(node, ref) {{
          const idx = this.children.indexOf(ref);
          if (idx >= 0) this.children.splice(idx, 0, node);
          else this.children.push(node);
          return node;
        }},
        replaceChildren(...kids) {{ this.children = [...kids]; }},
        get firstChild() {{ return this.children[0] || null; }},
        get lastChild() {{ return this.children[this.children.length - 1] || null; }},
        getContext() {{
          return {{
            setTransform() {{}}, clearRect() {{}}, beginPath() {{}}, lineTo() {{}},
            stroke() {{}}, translate() {{}}, scale() {{}}, arc() {{}}, fill() {{}},
          }};
        }},
      }};
      Object.defineProperty(el, "innerHTML", {{
        get() {{ return el._innerHTML || ""; }},
        set(val) {{
          el._innerHTML = String(val);
          if (el._innerHTML.includes("<svg")) {{
            el.children = [makeEl("span"), makeEl("svg")];
          }}
        }},
      }});
      return el;
    }}

    const els = new Map();
    const getEl = (sel) => {{
      const key = sel.replace(/^#/, "");
      if (!els.has(key)) els.set(key, makeEl());
      return els.get(key);
    }};
    const stage = {{ innerHTML: "", dataset: {{}}, querySelector: getEl }};
    const sandbox = {{
      window: {{
        __TAURI__: {{
          core: {{
            invoke(cmd, arg) {{
              if (cmd === "resize_hud_pill") resizeCalls.push(arg);
              return Promise.resolve();
            }},
          }},
        }},
        addEventListener() {{}},
        setTimeout: () => 1,
        clearTimeout() {{}},
        getSelection: () => ({{ removeAllRanges() {{}}, addRange() {{}} }}),
      }},
      document: {{
        hidden: true,
        hasFocus: () => false,
        addEventListener() {{}},
        createElement: (tag) => makeEl(tag),
        createTextNode: (v) => ({{ nodeType: 3, data: String(v) }}),
        createRange: () => ({{ selectNodeContents() {{}} }}),
      }},
      navigator: {{
        platform: "MacIntel",
        userAgent: "Mac",
        clipboard: {{ async writeText(txt) {{ clipboardWrites.push(txt); }} }},
      }},
      matchMedia: () => ({{ matches: true, addEventListener() {{}} }}),
      performance: {{ now: () => 0 }},
      devicePixelRatio: 2,
      cancelAnimationFrame() {{}},
      requestAnimationFrame: () => 0,
      setTimeout: () => 1,
      clearTimeout() {{}},
      globalThis: {{}},
    }};

    vm.runInNewContext(fs.readFileSync({json.dumps(str(HUD_JS_PATH))}, "utf8"), sandbox);
    const client = {{
      sendTypedCommand(text, source) {{ typedCalls.push([text, source]); return true; }},
      sendAbortRequest() {{ return true; }},
      sendConfirmDecision() {{ return true; }},
    }};
    const hud = sandbox.createHud(stage, client, sandbox.window);

    // 1. Dispatch clarifying question qa_answer event
    hud.dispatchEvent({{
      type: "qa_answer",
      query: "Question · put it to the right",
      answer: "Which item should I move to the right?",
      citations: ["The page", "The pointer", "Something else"],
      source: "general",
      speaking_tts: false,
    }});

    const qaCard = getEl("qa-card");
    const qaSource = getEl("qa-source");
    const qaAnswer = getEl("qa-answer");
    const qaCitations = getEl("qa-citations");
    const optionBtns = qaCitations.children.filter((c) => c.className === "qa-option-btn");
    const hintRows = qaCitations.children.filter((c) => c.className === "qa-question-hint");

    const questionSnap = {{
      cardHidden: qaCard.hidden,
      kind: qaCard.dataset.kind,
      source: qaSource.textContent,
      answer: qaAnswer.textContent,
      resizeHeight: resizeCalls[resizeCalls.length - 1]?.height ?? null,
      options: optionBtns.map((b) => ({{
        className: b.className,
        innerHTML: b.innerHTML,
        badgeClass: b.children[0]?.className ?? "",
        badgeText: b.children[0]?.textContent ?? "",
        labelText: b.children[1]?.data ?? "",
      }})),
      hintCount: hintRows.length,
      hintText: hintRows[0]?.textContent ?? "",
    }};

    // 2. Click "The pointer" option button
    optionBtns[1].onclick();
    const afterClickSnap = {{
      typedCalls: [...typedCalls],
      cardHidden: qaCard.hidden,
      daemonState: hud.getState().daemonState,
      stateLabel: getEl("state-label").textContent,
      transcript: getEl("transcript-text").textContent,
      pillHidden: getEl("hud-pill").hidden,
    }};

    // 3. Dispatch normal Q&A answer and verify copy-citation behavior is preserved
    hud.dispatchEvent({{
      type: "qa_answer",
      query: "What is on screen?",
      answer: "You are viewing the release notes.",
      citations: ["Heading: Release v3.3", "Button: Download"],
      source: "ax",
      speaking_tts: false,
    }});

    const normalRows = qaCitations.children;
    const normalSnap = {{
      cardHidden: qaCard.hidden,
      kind: qaCard.dataset.kind,
      source: qaSource.textContent,
      rowCount: normalRows.length,
      optionBtnCount: normalRows.filter((c) => c.className === "qa-option-btn").length,
      hintCount: normalRows.filter((c) => c.className === "qa-question-hint").length,
      titles: normalRows.map((r) => r.title),
      nums: normalRows.map((r) => r.firstChild?.textContent ?? ""),
      labels: normalRows.map((r) => r.children[1]?.data ?? ""),
    }};

    Promise.resolve(normalRows[0].onclick()).then(() => {{
      console.log(JSON.stringify({{
        questionSnap,
        afterClickSnap,
        normalSnap,
        clipboardWrites,
      }}));
    }});
    """

    data = _run_node(script)
    q = data["questionSnap"]
    assert q["cardHidden"] is False
    assert q["kind"] == "question"
    assert q["source"] == "QUESTION"
    assert q["answer"] == "Which item should I move to the right?"
    assert q["resizeHeight"] == 320
    assert q["options"] == [
        {"className": "qa-option-btn", "innerHTML": "", "badgeClass": "qa-option-num", "badgeText": "[01]", "labelText": "The page"},
        {"className": "qa-option-btn", "innerHTML": "", "badgeClass": "qa-option-num", "badgeText": "[02]", "labelText": "The pointer"},
        {"className": "qa-option-btn", "innerHTML": "", "badgeClass": "qa-option-num", "badgeText": "[03]", "labelText": "Something else"},
    ]
    assert q["hintCount"] == 1
    assert q["hintText"] == "Speak (⌥Space) or click an option · Esc to dismiss"

    clicked = data["afterClickSnap"]
    assert clicked["typedCalls"] == [["The pointer", "hud_pill"]]
    assert clicked["cardHidden"] is True
    assert clicked["daemonState"] == "ROUTING"
    assert clicked["stateLabel"] == "Thinking"
    assert clicked["transcript"] == "The pointer"
    assert clicked["pillHidden"] is False

    normal = data["normalSnap"]
    assert normal["cardHidden"] is False
    assert normal["kind"] == "answer"
    assert normal["source"] == "Accessibility"
    assert normal["rowCount"] == 2
    assert normal["optionBtnCount"] == 0
    assert normal["hintCount"] == 0
    assert normal["titles"] == ["Copy citation", "Copy citation"]
    assert normal["nums"] == ["01", "02"]
    assert normal["labels"] == ["Heading: Release v3.3", "Button: Download"]
    assert data["clipboardWrites"] == ["Heading: Release v3.3"]


def test_index_html_defines_pop_out_question_card_styles() -> None:
    html = INDEX_HTML_PATH.read_text(encoding="utf-8")
    for selector in (
        '#qa-card[data-kind="question"]',
        '#qa-card[data-kind="question"] #qa-source',
        '#qa-card[data-kind="question"] #qa-answer',
        ".qa-option-btn",
        ".qa-option-btn:hover",
        ".qa-option-num",
        ".qa-question-hint",
    ):
        assert selector in html, f"Missing required question card CSS selector: {selector}"
    # Bone Plate design invariant: zero cyan/blue tokens in the HUD Question Card.
    for forbidden in ("#38bdf8", "#7dd3fc", "56, 189, 248", "#0f1722"):
        assert forbidden not in html.lower(), f"Forbidden blue token {forbidden!r} found in index.html"
    assert '"hud-escape"' in html and "hud.handleEscape()" in html


def test_global_escape_dismiss_registers_only_while_card_or_active_state_open() -> None:
    script = f"""
    const fs = require("fs");
    const vm = require("vm");
    const escCalls = [];
    const aborts = [];
    function makeEl() {{
      return {{
        hidden: false, textContent: "", title: "", value: "", className: "",
        dataset: {{}}, style: {{}}, attrs: {{}}, children: [], scrollTop: 0, scrollLeft: 0, scrollWidth: 0,
        classList: {{ toggle() {{}} }}, setAttribute(k, v) {{ this.attrs[k] = String(v); }},
        getAttribute(k) {{ return this.attrs[k] || ""; }}, focus() {{}},
        appendChild(c) {{ this.children.push(c); return c; }},
        replaceChildren(...kids) {{ this.children = [...kids]; }},
        getContext() {{ return {{ setTransform() {{}}, clearRect() {{}}, beginPath() {{}}, lineTo() {{}}, stroke() {{}}, translate() {{}}, scale() {{}}, arc() {{}}, fill() {{}} }}; }},
      }};
    }}
    const els = new Map();
    const getEl = (s) => {{ const k = s.replace(/^#/, ""); if (!els.has(k)) els.set(k, makeEl()); return els.get(k); }};
    const sandbox = {{
      window: {{
        __TAURI__: {{ core: {{ invoke(cmd, arg) {{ if (cmd === "set_escape_dismiss") escCalls.push(arg.active); return Promise.resolve(); }} }} }},
        addEventListener() {{}}, setTimeout: () => 1, clearTimeout() {{}},
      }},
      document: {{ hidden: true, hasFocus: () => false, addEventListener() {{}}, createElement: makeEl, createTextNode: (v) => ({{ data: v }}) }},
      navigator: {{ platform: "MacIntel", userAgent: "Mac" }},
      matchMedia: () => ({{ matches: true, addEventListener() {{}} }}),
      performance: {{ now: () => 0 }}, devicePixelRatio: 2, cancelAnimationFrame() {{}}, requestAnimationFrame: () => 0, globalThis: {{}},
    }};
    vm.runInNewContext(fs.readFileSync({json.dumps(str(HUD_JS_PATH))}, "utf8"), sandbox);
    const hud = sandbox.createHud({{ innerHTML: "", dataset: {{}}, querySelector: getEl }}, {{ sendAbortRequest(r) {{ aborts.push(r); }} }}, sandbox.window);
    hud.dispatchEvent({{ type: "qa_answer", query: "Question · move right", answer: "Move what?", citations: ["Page", "Pointer"], source: "general", speaking_tts: false }});
    const afterShow = {{ escCalls: [...escCalls], cardHidden: getEl("qa-card").hidden }};
    hud.handleEscape();
    const afterEsc = {{ escCalls: [...escCalls], cardHidden: getEl("qa-card").hidden, aborts }};
    console.log(JSON.stringify({{ afterShow, afterEsc }}));
    """
    data = _run_node(script)
    assert data["afterShow"] == {"escCalls": [True], "cardHidden": False}
    assert data["afterEsc"] == {"escCalls": [True, False], "cardHidden": True, "aborts": ["hotkey"]}
