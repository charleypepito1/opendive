"""Track 9 unit & DOM tests for OpenDive v3.8 Setup & Doctor UI Polish Pass."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_DIR = REPO_ROOT / "apps" / "overlay-tauri" / "ui"
SETUP_HTML = UI_DIR / "setup.html"
SETUP_CSS = UI_DIR / "styles" / "setup.css"
SETUP_JS = UI_DIR / "js" / "setup.js"
SETUP_POLISH_JS = UI_DIR / "js" / "setup_polish.js"


def _parse_hex_rgb(code: str) -> tuple[int, int, int]:
    h = code.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def test_setup_css_strict_zero_blue_bone_plate_palette() -> None:
    css = SETUP_CSS.read_text(encoding="utf-8")
    css_no_comments = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)

    for token in (
        "#0c0c0c", "#141414", "#1c1c1c", "rgba(232, 230, 227, 0.10)",
        "#e8e6e3", "#9a9690", "#e0a33b", "#34d399", "#ef4444",
    ):
        assert token in css, f"Missing Bone Plate token {token!r} in setup.css"

    for hex_match in re.findall(r"#[0-9a-fA-F]{3,6}\b", css_no_comments):
        if len(hex_match) in (4, 7):
            r, g, b = _parse_hex_rgb(hex_match)
            assert not (b > r and b > g), f"Blue-dominant hex forbidden: {hex_match}"

    for r_s, g_s, b_s in re.findall(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", css_no_comments):
        r, g, b = int(r_s), int(g_s), int(b_s)
        assert not (b > r and b > g), f"Blue-dominant rgb() forbidden: ({r},{g},{b})"

    lowered = css_no_comments.lower()
    for banned in (
        "blue", "cyan", "indigo", "azure", "navy", "skyblue", "royalblue",
        "linear-gradient", "radial-gradient", "conic-gradient", "http://", "https://",
    ):
        assert banned not in lowered, f"Forbidden CSS token {banned!r} in setup.css"

    assert "font-variant-numeric: tabular-nums;" in css
    assert "150ms ease" in css
    assert "outline: 2px solid var(--amber);" in css
    assert "border-left-color: var(--amber);" in css
    assert "text-decoration: line-through;" in css


def test_setup_html_browser_turbo_3step_guide_and_system1_speed_note() -> None:
    html = SETUP_HTML.read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "$0 extra" not in html.lower()

    brain_section = html[html.index('id="tab-brain"') : html.index('id="tab-browser"')]
    assert 'id="system1-speed-note"' in brain_section
    assert "0-VRAM OS OCR (~230 ms, $0)" in brain_section
    assert "Gemini Helium" in brain_section and "Astra" in brain_section
    assert "Google AI Pro/Ultra credits" in brain_section

    browser_section = html[html.index('id="tab-browser"') : html.index('id="tab-doctor"')]
    assert 'id="browser-install-steps"' in browser_section
    for step in ('data-guide-step="1"', 'data-guide-step="2"', 'data-guide-step="3"'):
        assert step in browser_section
    assert "brave://extensions" in browser_section and "chrome://extensions" in browser_section
    assert "Developer mode" in browser_section
    assert "Load unpacked" in browser_section and "apps/browser-extension" in browser_section
    assert 'id="btn-copy-bridge-token"' in browser_section and "Copy Pairing Token" in browser_section
    assert html.index("./js/setup.js") < html.index("./js/setup_polish.js")


def test_installed_badge_state_and_guide_feedback_in_node() -> None:
    setup_js = SETUP_JS.read_text(encoding="utf-8")
    polish_js = SETUP_POLISH_JS.read_text(encoding="utf-8")
    assert ".innerHTML" not in polish_js and "eval(" not in polish_js

    script = f"""
    const mk = (id) => ({{
      id, textContent: "", value: "", hidden: false, disabled: false, checked: false, className: "",
      title: "", style: {{}}, dataset: {{}}, attrs: {{}}, children: [], evs: {{}}, classList: {{ toggle() {{}} }},
      setAttribute(k, v) {{ this.attrs[k] = v; }}, removeAttribute(k) {{ delete this.attrs[k]; }},
      appendChild(c) {{ this.children.push(c); return c; }}, append(...kids) {{ this.children.push(...kids); }},
      replaceChildren(...kids) {{ this.children = [...kids]; }}, addEventListener(t, fn) {{ (this.evs[t] ||= []).push(fn); }},
      querySelector(sel) {{ return this.children.find((c) => sel.includes(c.dataset?.guideStep)) || null; }},
      querySelectorAll() {{ return []; }},
    }});
    const ids = [
      "error-message","error-panel","mic-select","bt-note","secrets-cloudflare","secrets-openrouter","secrets-byom",
      "byom-provider","byom-key-label","byom-key","gemini-credits-note","frontier-cap","frontier-key-wrap","groq-box",
      "frontier-badge","btn-install","footer-summary","router-grid","profile-grid","drive-chips","cache-dir-input",
      "btn-rescan","scan-status","btn-test-mic","btn-apply-dir","btn-launch","btn-copy-bridge-token","bridge-token-status",
      "bridge-pair-badge","btn-open-ext-folder","btn-copy-ext-path","browser-install-steps","ocu-row","chk-ocu","ocu-badge",
      "hw-os","hw-cpu","hw-ram","hw-ram-avail","hw-gpu","hw-vram","hw-disk","hw-cache","subtitle","rec-banner",
      "best-headline","rec-rationale","already-ready-wrap","already-ready-badges","needs-action-wrap","needs-action-text",
      "voice-status-badge","voice-engine-select","voice-status-text","moonshine-opt-row","chk-moonshine",
      "router-status-badge","router-readiness-title","router-readiness-detail","router-readiness-banner",
      "progress-panel","progress-pct","progress-fill","progress-title","progress-detail",
    ];
    const els = Object.fromEntries(ids.map((id) => [id, mk(id)]));
    const steps = ["1", "2", "3"].map((n) => {{ const s = mk("s" + n); s.dataset.guideStep = n; return s; }});
    els["browser-install-steps"].children = steps;
    globalThis.document = {{ getElementById: (id) => els[id] || null, querySelector: () => null, querySelectorAll: () => [], createElement: (t) => mk(t) }};
    let ocuInstalled = true;
    globalThis.window = {{ __TAURI__: {{ core: {{ async invoke(cmd) {{
      if (cmd !== "scan_pc_setup") return null;
      return {{
        needs_setup: false, audio_models_ready: true,
        voice: {{ recommended_engine: "whisper_server", binary_found: true, model_found: true, ready: true, download_mb: 0 }},
        best_for_pc: {{ headline: "Ready", rationale: "Fast", already_ready: [], needs_action: [] }},
        host: {{ os_label: "macOS", cpu_cores: 8, ram_total_gb: 16, ram_available_gb: 9, gpu: {{ name: "M3", vram_gb: 0 }}, disk_free_gb: 80, cache_root: "/tmp/od", models_dir: "/tmp/od/models", config_exists: true, configured_profile: "free_hybrid", configured_stt_engine: "whisper_server", configured_frontier_cap_usd: 0 }},
        recommendation: {{ profile: "free_hybrid", moonshine: "small", rationale: "Fast" }},
        profiles: [{{ id: "free_hybrid", title: "Local-First", tagline: "Fast", cost: "Free", recommended: true, total_human: "140 MiB", missing_bytes: 0, missing_human: "0 KiB", models_ready: true }}],
        microphones: [], recommended_mic: null, drives: [],
        backends: {{ ollama_running: false, ocu_installed: ocuInstalled, npm_available: true }},
      }};
    }} }} }} }};
    new Function({json.dumps(setup_js)})();
    new Function({json.dumps(polish_js)})();
    (async () => {{
      await new Promise((r) => setTimeout(r, 20));
      const installedState = {{
        rowClass: els["ocu-row"].className, rowInstalled: els["ocu-row"].dataset.installed, rowTitle: els["ocu-row"].title,
        badgeText: els["ocu-badge"].textContent, badgeClass: els["ocu-badge"].className,
        chkDisabled: els["chk-ocu"].disabled, chkChecked: els["chk-ocu"].checked,
        profileBadges: els["profile-grid"].children[0].children[0].children.map((c) => c.textContent),
        ctaReady: els["btn-install"].dataset.ready,
      }};
      els["btn-open-ext-folder"].evs.click.forEach((fn) => fn());
      els["btn-copy-bridge-token"].evs.click.forEach((fn) => fn());
      const stepsDone = steps.map((s) => s.dataset.stepDone);
      ocuInstalled = false;
      els["btn-rescan"].evs.click[0]();
      await new Promise((r) => setTimeout(r, 20));
      const optionalState = {{
        rowClass: els["ocu-row"].className, rowInstalled: els["ocu-row"].dataset.installed || null,
        badgeText: els["ocu-badge"].textContent, chkDisabled: els["chk-ocu"].disabled,
      }};
      console.log(JSON.stringify({{ installedState, stepsDone, optionalState }}));
    }})();
    """
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed: {res.stderr}"
    out = json.loads(res.stdout)

    inst = out["installedState"]
    assert "is-done" in inst["rowClass"] and inst["rowInstalled"] == "true"
    assert "Already installed" in inst["rowTitle"]
    assert inst["badgeText"] == "Installed ✓" and "is-installed" in inst["badgeClass"]
    assert inst["chkChecked"] is True and inst["chkDisabled"] is True
    assert "Installed ✓" in inst["profileBadges"] and inst["ctaReady"] == "true"
    assert out["stepsDone"] == ["true", "true", "true"]

    opt = out["optionalState"]
    assert "is-done" not in opt["rowClass"] and opt["rowInstalled"] is None
    assert opt["badgeText"] == "Optional" and opt["chkDisabled"] is False


def test_setup_polish_js_syntax_and_file_size_budgets() -> None:
    for js_path in (SETUP_JS, SETUP_POLISH_JS):
        chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"node --check failed for {js_path.name}: {chk.stderr}"

    assert len(SETUP_HTML.read_text(encoding="utf-8").splitlines()) <= 440
    assert len(SETUP_CSS.read_text(encoding="utf-8").splitlines()) <= 340
    assert len(SETUP_JS.read_text(encoding="utf-8").splitlines()) <= 450
    assert len(SETUP_POLISH_JS.read_text(encoding="utf-8").splitlines()) <= 160
    assert len(Path(__file__).read_text(encoding="utf-8").splitlines()) <= 180
