"""OpenDive v3.4 Sprint 1 tests: Shadow-DOM/Occlusion/WebMCP Browser Map, Bilingual STT Biasing & Phonetic Slot Engine."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from opendive_audio.apple_speech_stt import (
    APPLE_CONTEXTUAL_STRINGS_MAX,
    DEFAULT_CONTEXTUAL_PHRASES,
    AppleSpeechTranscriber,
    build_contextual_strings,
)
from opendive_audio.warm_stt import WarmWhisperServerTranscriber
from opendive_audio.whisper_stt import WhisperCppTranscriber, build_whisper_initial_prompt
from opendive_protocol.actions import ContextProbe
from opendive_protocol.command_form import CommandAction, ExecutionMethod
from opendive_router.command_form_filler import fill_command_form_deterministic
from opendive_router.phonetic_slot import (
    double_metaphone_key,
    french_phonetic_key,
    resolve_phonetic_slot,
    strip_self_repairs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = REPO_ROOT / "apps" / "browser-extension"
SWIFT_HELPER = REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri" / "apple_speech_helper.swift"


def _run_node(script: str) -> dict[str, Any]:
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    return json.loads(res.stdout)


def _speech_wave(seconds: float = 0.25, sample_rate: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(seconds * sample_rate), dtype=np.float32)
    return (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def test_browser_extension_file_sizes_and_node_syntax() -> None:
    limits = {"background.js": 380, "dom_pin.js": 380, "dom_map.js": 340}
    for name, cap in limits.items():
        path = EXT_DIR / name
        assert path.is_file()
        assert len(path.read_text(encoding="utf-8").splitlines()) <= cap
        chk = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, chk.stderr


def test_shadow_dom_occlusion_delta_scroll_webmcp_and_ref_click_in_node() -> None:
    dom_map_path = json.dumps(str(EXT_DIR / "dom_map.js"))
    bg_path = json.dumps(str(EXT_DIR / "background.js"))
    script = f"""
    const domMap = require({dom_map_path});
    const mk = (tag, opts = {{}}) => {{
      const attrs = {{ ...(opts.attrs || {{}}) }};
      const r = opts.rect || {{ x: 100, y: 100, width: 120, height: 36 }};
      const node = {{
        nodeType: 1, tagName: tag.toUpperCase(), id: opts.id || "", className: opts.className || "",
        innerText: opts.text || "", textContent: opts.text || "", value: opts.value || "",
        checked: opts.checked, selected: opts.selected, isContentEditable: Boolean(opts.ce),
        scrollHeight: opts.scrollHeight || 0, clientHeight: opts.clientHeight || 0, scrollTop: opts.scrollTop || 0,
        children: [], shadowRoot: null, isConnected: true, clicked: 0,
        getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; }},
        hasAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k); }},
        getBoundingClientRect() {{ return {{ ...r, left: r.x, top: r.y, right: r.x + r.width, bottom: r.y + r.height }}; }},
        contains(target) {{
          if (target === this) return true;
          return this.children.some((c) => c.contains(target));
        }},
        querySelectorAll(sel) {{
          const out = [];
          const walk = (n) => {{
            for (const c of n.children) {{
              if (/input|textarea|select/i.test(c.tagName)) out.push(c);
              walk(c);
            }}
          }};
          walk(this);
          return out;
        }},
        scrollIntoView() {{}},
        click() {{ this.clicked += 1; }},
      }};
      if (opts.children) node.children.push(...opts.children);
      return node;
    }};

    const subIcon = mk("svg", {{ text: "icon", rect: {{ x: 730, y: 405, width: 16, height: 16 }} }});
    const subSpan = mk("span", {{ text: "Subscribe", attrs: {{ role: "button" }}, rect: {{ x: 750, y: 405, width: 80, height: 24 }} }});
    const subBtn = mk("button", {{ id: "sub-btn", text: "Subscribe", attrs: {{ "aria-selected": "false" }}, rect: {{ x: 720, y: 400, width: 120, height: 40 }}, children: [subIcon, subSpan] }});
    const ytdHost = mk("ytd-subscribe-button-renderer", {{ rect: {{ x: 720, y: 400, width: 120, height: 40 }} }});
    ytdHost.shadowRoot = {{ children: [subBtn] }};

    const occludedBtn = mk("button", {{ id: "bg-btn", text: "Hidden Behind Modal", rect: {{ x: 300, y: 300, width: 140, height: 40 }} }});
    const modalBackdrop = mk("div", {{ id: "backdrop", rect: {{ x: 0, y: 0, width: 1280, height: 900 }} }});
    const ownLens = mk("div", {{ id: "__opendive_lens_host", children: [mk("button", {{ text: "Lens Internal", rect: {{ x: 10, y: 10, width: 60, height: 20 }} }})] }});
    const ownHi = mk("button", {{ text: "Highlight Skip", attrs: {{ "data-opendive-highlight": "1" }}, rect: {{ x: 10, y: 40, width: 60, height: 20 }} }});

    const chk = mk("input", {{ id: "auto-play", attrs: {{ type: "checkbox", "aria-label": "Autoplay" }}, checked: true, rect: {{ x: 40, y: 80, width: 20, height: 20 }} }});
    const expBtn = mk("button", {{ id: "menu", text: "More", attrs: {{ "aria-expanded": "true" }}, rect: {{ x: 40, y: 120, width: 80, height: 32 }} }});
    const pwd = mk("input", {{ id: "pw", attrs: {{ type: "password", "aria-label": "Password" }}, value: "supersecret", rect: {{ x: 40, y: 170, width: 120, height: 30 }} }});
    const composer = mk("div", {{ id: "ce", ce: true, attrs: {{ contenteditable: "true", "aria-label": "Reply box" }}, rect: {{ x: 40, y: 220, width: 200, height: 50 }} }});

    const iframeBtn = mk("button", {{ id: "if-btn", text: "Frame Action", rect: {{ x: 20, y: 20, width: 90, height: 30 }} }});
    const sameOriginIframe = mk("iframe", {{ id: "same-frame", rect: {{ x: 500, y: 100, width: 300, height: 200 }} }});
    sameOriginIframe.contentDocument = {{ body: mk("body", {{ children: [iframeBtn] }}), elementsFromPoint: () => [iframeBtn] }};
    const xOriginIframe = mk("iframe", {{ id: "xorigin-frame", rect: {{ x: 500, y: 320, width: 200, height: 100 }} }});
    Object.defineProperty(xOriginIframe, "contentDocument", {{ get() {{ throw new Error("SecurityError"); }} }});

    const toolForm = mk("form", {{
      attrs: {{ toolname: "search_videos", tooldescription: "Search catalog" }},
      children: [mk("input", {{ attrs: {{ name: "query", type: "text", required: "" }} }})],
    }});
    const feedScroll = mk("div", {{
      id: "feed", scrollHeight: 2000, clientHeight: 500, scrollTop: 360,
      children: [ytdHost, occludedBtn, chk, expBtn, pwd, composer, sameOriginIframe, xOriginIframe, toolForm],
    }});
    const body = mk("body", {{ children: [ownLens, ownHi, feedScroll] }});

    globalThis.window = globalThis;
    globalThis.innerWidth = 1280; globalThis.innerHeight = 900;
    globalThis.location = {{ origin: "https://www.youtube.com", href: "https://www.youtube.com/watch?v=1" }};
    globalThis.__odDomRev = 3;
    Object.defineProperty(globalThis, "navigator", {{
      value: {{ modelContext: {{ getTools: () => [{{ name: "subscribe_channel", description: "Subscribe", inputSchema: {{ type: "object" }} }}] }} }},
      configurable: true,
    }});
    globalThis.document = {{
      body, documentElement: body,
      elementsFromPoint(cx, cy) {{
        if (cx >= 720 && cx <= 840 && cy >= 400 && cy <= 440) return [ytdHost];
        if (cx >= 300 && cx <= 440 && cy >= 300 && cy <= 340) return [modalBackdrop, occludedBtn];
        return [];
      }},
    }};

    const snap1 = domMap.captureDomMapInPage({{ resetDelta: true }});

    // Second snapshot mounts a new modal dialog with Confirm button -> must be marked *NEW*!
    const confirmBtn = mk("button", {{ id: "dlg-confirm", text: "Confirm Delete", rect: {{ x: 600, y: 450, width: 130, height: 36 }} }});
    const dlg = mk("dialog", {{ attrs: {{ open: "", role: "dialog" }}, children: [confirmBtn] }});
    body.children.push(dlg);
    const snap2 = domMap.captureDomMapInPage();

    // Test ref click + Shadow-DOM query click via background.js handleRpc
    globalThis.MutationObserver = class {{ observe() {{}} }};
    const mockTab = {{ id: 9, windowId: 1, url: "https://www.youtube.com/watch?v=1", title: "YouTube", incognito: false }};
    globalThis.chrome = {{
      tabs: {{ async query() {{ return [mockTab]; }}, async get() {{ return {{ ...mockTab }}; }} }},
      scripting: {{ async executeScript({{ func, args = [] }}) {{ return [{{ result: await func(...args), documentId: "D1", frameId: 0 }}]; }} }},
    }};
    const bg = require({bg_path});
    (async () => {{
      const rpcSnap = await bg.handleRpc("dom_snapshot", {{}});
      const subEntry = rpcSnap.elements.find((e) => e.text === "Subscribe");
      const clickByRef = await bg.handleRpc("click_text", {{ ref: subEntry.ref, query: "", pin: rpcSnap.pin }});
      const clickIframe = await bg.handleRpc("click_text", {{ query: "frame action", pin: rpcSnap.pin }});
      console.log(JSON.stringify({{
        snap1, snap2, rpcSnap, clickByRef, clickIframe,
        subClicks: subBtn.clicked, iframeClicks: iframeBtn.clicked,
      }}));
    }})();
    """
    data = _run_node(script)
    s1, s2 = data["snap1"], data["snap2"]
    texts1 = [e["text"] for e in s1["elements"]]

    assert "Subscribe" in texts1
    assert texts1.count("Subscribe") == 1  # isParentHighlighted deduped child span/svg!
    assert "Hidden Behind Modal" not in texts1  # elementsFromPoint dropped occluded button!
    assert "Lens Internal" not in texts1 and "Highlight Skip" not in texts1
    assert "Frame Action" in texts1  # same-origin iframe walked, cross-origin ignored safely!
    assert "Reply box" in texts1  # contenteditable captured!

    by_text = {e["text"]: e for e in s1["elements"]}
    assert by_text["Subscribe"]["states"].get("selected") is False
    assert by_text["Autoplay"]["states"].get("checked") is True
    assert by_text["More"]["states"].get("expanded") is True
    assert "value" not in by_text["Password"]["states"]  # password value NEVER leaked!
    assert all(not e["isNew"] for e in s1["elements"])

    assert any(sc["name"] == "feed" and sc["pct"] == 24 for sc in s1["scroll_containers"])
    assert "[@scroll:feed 24%]" in s1["compact_map"]
    tool_names = {t["name"] for t in s1["webmcp_tools"]}
    assert {"subscribe_channel", "search_videos"} <= tool_names
    assert "[webmcp:subscribe_channel]" in s1["compact_map"]
    assert "[webmcp:search_videos]" in s1["compact_map"]
    assert len(s1["compact_map"]) <= 2600  # <= 650 tokens!

    # Second snapshot marks newly mounted dialog button with isNew & *NEW*
    confirm_el = next(e for e in s2["elements"] if e["text"] == "Confirm Delete")
    assert confirm_el["isNew"] is True
    assert "*NEW*" in s2["compact_map"]

    # background.js RPC exposes compact_map / webmcp_tools / scroll_containers & clicks shadow/iframe targets
    assert data["rpcSnap"]["compact_map"] and data["rpcSnap"]["webmcp_tools"]
    assert data["clickByRef"]["clicked"] is True and data["subClicks"] == 1
    assert data["clickIframe"]["clicked"] is True and data["iframeClicks"] == 1


def test_apple_speech_contextual_strings_cap_payload_and_swift_parse(tmp_path: Path) -> None:
    phrases = build_contextual_strings(
        installed_apps=["Brave Browser.app", "Discord", "Slack"],
        open_tabs=[
            {"title": "Linear - Sprint 1", "url": "https://linear.app/opendive"},
            {"title": "Home / X", "url": "https://www.x.com/home"},
        ],
        bookmarks=["https://github.com/opendive/opendive"],
        extra=["OpenDive", "français québécois"],
    )
    assert "x.com" in phrases and "linear.app" in phrases and "github.com" in phrases
    assert "Brave Browser" in phrases and "Discord" in phrases
    assert all(p in phrases for p in DEFAULT_CONTEXTUAL_PHRASES[:5])

    capped = build_contextual_strings(extra=[f"term-{i}" for i in range(150)])
    assert len(capped) == APPLE_CONTEXTUAL_STRINGS_MAX == 100

    # Verify AppleSpeechTranscriber sends contextual_strings inside start command (up to 100)
    recorded = tmp_path / "cmds.jsonl"
    helper = tmp_path / "helper.py"
    helper.write_text(
        f"""import json, sys
print(json.dumps({{"type":"ready","authorized":True,"on_device":True,"locale":"en-US"}}), flush=True)
for raw in sys.stdin:
    if not (raw := raw.strip()): continue
    msg = json.loads(raw)
    with open({str(recorded)!r}, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(msg) + "\\n")
    if msg.get("cmd") == "finalize":
        print(json.dumps({{"type":"final","id":msg.get("id",""),"text":"open x.com","latency_ms":9.5}}), flush=True)
""",
        encoding="utf-8",
    )
    tr = AppleSpeechTranscriber(binary_path=helper, language="en")
    try:
        tr.update_context(installed_apps=["Discord"], open_tabs=[{"url": "https://x.com", "title": "X"}])
        txt, _ = tr.transcribe_samples(_speech_wave())
        assert txt == "open x.com"
        tr.set_keyterms([f"kw{i}" for i in range(130)])
        assert len(tr._keyterms) == 100
    finally:
        tr.close()

    starts = [json.loads(ln) for ln in recorded.read_text(encoding="utf-8").splitlines() if '"start"' in ln]
    assert starts and "x.com" in starts[0]["contextual_strings"] and "Discord" in starts[0]["contextual_strings"]
    assert len(starts[0]["contextual_strings"]) <= 100

    if sys.platform == "darwin" and Path("/usr/bin/swiftc").is_file():
        chk = subprocess.run(["/usr/bin/swiftc", "-parse", str(SWIFT_HELPER)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, chk.stderr


def test_whisper_bilingual_sentence_prompt_and_no_context_in_cli_and_warm_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = build_whisper_initial_prompt(
        ["x.com", "YouTube", "Discord", "GitHub"], focused_window="Brave Browser - Linear", max_tokens=180
    )
    assert "English and français québécois." in prompt
    assert "Active window: Brave Browser - Linear." in prompt
    assert "Exact spellings: x.com, YouTube, Discord, GitHub." in prompt

    huge = build_whisper_initial_prompt([f"ProjectAlphaTerm{i}" for i in range(200)], max_tokens=180)
    assert len(huge.split()) <= 180

    # CLI WhisperCppTranscriber passes --max-context 0 and --prompt when context is set.
    seen_cmds: list[list[str]] = []

    class _FakeProc:
        returncode = 0
        stdout = "open x.com"
        stderr = ""

    monkeypatch.setattr(subprocess, "run", lambda cmd, **_kw: (seen_cmds.append(list(cmd)) or _FakeProc()))
    cli_bin, mdl = tmp_path / "whisper-cli", tmp_path / "ggml-large-v3-turbo-q5_0.bin"
    cli_bin.write_bytes(b"bin")
    mdl.write_bytes(b"mdl")
    cli = WhisperCppTranscriber(binary_path=cli_bin, model_path=mdl, language="auto")
    cli.set_keyterms(["x.com", "Discord"])
    cli.set_focused_window("Brave Browser")
    cli.add_audio(_speech_wave())
    out, _ = cli.finalize_stream()
    assert out == "open x.com"
    assert "--max-context" in seen_cmds[0] and "--prompt" in seen_cmds[0]
    assert seen_cmds[0][seen_cmds[0].index("--max-context") + 1] == "0"
    assert "x.com" in seen_cmds[0][seen_cmds[0].index("--prompt") + 1]

    # WarmWhisperServerTranscriber posts no_context=true and sentence-framed prompt.
    captured: list[bytes] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.content)
        return httpx.Response(200, json={"text": "ouvre Discord"})

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    warm = WarmWhisperServerTranscriber(base_url="http://127.0.0.1:8178", language="auto", http_client=client)
    warm.set_keyterms(["x.com", "Discord"])
    warm.set_focused_window("VS Code")
    txt, _ = warm.transcribe_samples(_speech_wave())
    client.close()
    assert txt == "ouvre Discord"
    assert b'name="no_context"\r\n\r\ntrue' in captured[0]
    assert b'name="prompt"' in captured[0] and b"x.com, Discord" in captured[0]


def test_phonetic_slot_engine_guardrails_and_command_form_integration() -> None:
    # 1. Self-repair stripping (EN + fr-CA) & dictation protection.
    assert strip_self_repairs("open eggs, wait no, open GitHub") == "open GitHub"
    assert strip_self_repairs("ouvre Slack euh non ouvre Discord") == "ouvre Discord"
    assert strip_self_repairs("open eggs, wait no, GitHub") == "open GitHub"
    assert strip_self_repairs("ouvre Slack plutôt Discord") == "ouvre Discord"
    assert strip_self_repairs("dictate open eggs, wait no, open GitHub") == "dictate open eggs, wait no, open GitHub"
    assert strip_self_repairs("type wait no hello") == "type wait no hello"
    assert strip_self_repairs("écris euh non bonjour") == "écris euh non bonjour"

    # 2. Phonetic keys.
    assert double_metaphone_key("githab")[0] == double_metaphone_key("github")[0]
    assert double_metaphone_key("diskord")[0] == double_metaphone_key("discord")[0]
    assert french_phonetic_key("ixe point com") == "x.com"
    assert french_phonetic_key("eggs.com") == "x.com"
    assert french_phonetic_key("diskord") == french_phonetic_key("discord")

    # 3. Strict slot scope: freeform slots NEVER rewritten!
    assert resolve_phonetic_slot("query", "eggs", ["x.com", "GitHub"]).matched is False
    assert resolve_phonetic_slot("text", "eggs.com", ["x.com"]).matched is False
    assert resolve_phonetic_slot("dictate", "diskord", ["Discord"]).matched is False

    # 4. Target domain & app resolutions.
    domains = ["x.com", "github.com", "youtube.com", "reddit.com"]
    for spoken in ("eggs.com", "ex.com", "ixe point com", "ex point com"):
        r = resolve_phonetic_slot("target_domain", spoken, domains)
        assert r.matched and r.resolved == "x.com" and r.similarity >= 0.84 and r.margin >= 0.12

    r_gh = resolve_phonetic_slot("target_domain", "githab.com", domains)
    assert r_gh.matched and r_gh.resolved == "github.com"
    r_gh_app = resolve_phonetic_slot("target_app", "githab", ["GitHub", "Slack", "Terminal"])
    assert r_gh_app.matched and r_gh_app.resolved == "GitHub"
    r_disc = resolve_phonetic_slot("target_app", "diskord", ["Discord", "Slack", "Terminal"])
    assert r_disc.matched and r_disc.resolved == "Discord"

    # 5. Guardrail 1 (verbatim match untouched) & Guardrail 2/3 (threshold + ambiguity margin).
    verbatim = resolve_phonetic_slot("target_domain", "eggs.com", ["eggs.com", "x.com"])
    assert verbatim.matched and verbatim.resolved == "eggs.com"

    low_sim = resolve_phonetic_slot("target_app", "calculator", ["Discord", "Slack"])
    assert not low_sim.matched and not low_sim.ambiguous

    ambig = resolve_phonetic_slot("target_app", "koda", ["Coda", "Koda Pro"])
    ambig2 = resolve_phonetic_slot("target_app", "slak", ["Slack", "Slick"])
    assert (not ambig2.matched) and ambig2.ambiguous and "Slack" in ambig2.candidates and "Slick" in ambig2.candidates
    _ = ambig

    # 6. End-to-end CommandForm deterministic integration.
    probe = ContextProbe(utterance="open eggs.com", active_app="Brave Browser", installed_apps_sample=["Brave Browser", "Discord", "Slack"])
    f_eggs = fill_command_form_deterministic("open eggs.com", probe=probe, browser_bridge_connected=True)
    assert f_eggs is not None and f_eggs.action == CommandAction.OPEN_URL and f_eggs.target == "https://x.com"

    f_fr_x = fill_command_form_deterministic("ouvre ex point com", probe=probe, browser_bridge_connected=True)
    assert f_fr_x is not None and f_fr_x.action == CommandAction.OPEN_URL and f_fr_x.target == "https://x.com"

    f_rep = fill_command_form_deterministic("open eggs, wait no, open GitHub", probe=probe, browser_bridge_connected=True)
    assert f_rep is not None and f_rep.action == CommandAction.OPEN_URL and f_rep.target == "https://github.com"

    f_fr_rep = fill_command_form_deterministic("ouvre Slack euh non ouvre Discord", probe=probe)
    assert f_fr_rep is not None and f_fr_rep.action == CommandAction.OPEN_APP and f_fr_rep.target == "Discord"

    f_disc = fill_command_form_deterministic("open diskord", probe=probe)
    assert f_disc is not None and f_disc.action == CommandAction.OPEN_APP and f_disc.target == "Discord"

    f_tab = fill_command_form_deterministic(
        "switch to the diskord tab", probe=probe, browser_bridge_connected=True,
        open_tabs=[{"id": 77, "title": "Discord - General", "url": "https://discord.com/channels/1"}],
    )
    assert f_tab is not None and f_tab.action == CommandAction.FOCUS_TAB and f_tab.params["tab_id"] == 77
    assert f_tab.method == ExecutionMethod.BROWSER_BRIDGE

    # Freeform "search eggs" MUST NOT be hijacked into x.com!
    f_search = fill_command_form_deterministic("search google for eggs", probe=probe, browser_bridge_connected=True)
    assert f_search is not None and "eggs" in f_search.target and "x.com" not in f_search.target
    assert fill_command_form_deterministic("search eggs", probe=probe, browser_bridge_connected=True) is None
