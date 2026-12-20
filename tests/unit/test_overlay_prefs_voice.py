"""Unit tests for voice self-customization (cursor scale, trail, labels, HUD anchor/here)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.overlay_prefs_voice import (
    parse_overlay_pref_command,
    persist_overlay_prefs,
    try_dispatch_overlay_pref,
)
from opendive_protocol import events as ev
from opendive_protocol.config import OpenDiveConfig, load_config
from opendive_protocol.events import TriggerSource
from opendive_protocol.overlay_prefs import OverlayPrefs


def test_parse_cursor_size_trail_and_visibility_commands() -> None:
    base = OverlayPrefs()

    res = parse_overlay_pref_command("Can you make your cursor bigger?", base)
    assert res is not None and res[0].cursor_scale == 1.35 and res[0].cursor_enabled is True

    res2 = parse_overlay_pref_command("make your cursor 2x", base)
    assert res2 is not None and res2[0].cursor_scale == 2.0

    res3 = parse_overlay_pref_command("make your cursor smaller", res2[0])
    assert res3 is not None and res3[0].cursor_scale == 1.75

    res4 = parse_overlay_pref_command("turn off cursor trail", base)
    assert res4 is not None and res4[0].cursor_trail is False

    res5 = parse_overlay_pref_command("hide your cursor", base)
    assert res5 is not None and res5[0].cursor_enabled is False

    res6 = parse_overlay_pref_command("show your cursor", res5[0])
    assert res6 is not None and res6[0].cursor_enabled is True

    res7 = parse_overlay_pref_command("reset your cursor size", res2[0])
    assert res7 is not None and res7[0].cursor_scale == 1.0


def test_parse_hud_here_named_anchors_labels_and_minimal_mode() -> None:
    base = OverlayPrefs()

    here = parse_overlay_pref_command("can you put your answers here", base, pointer_xy=(640.4, 312.8))
    assert here is not None
    assert here[0].hud_anchor == "custom"
    assert here[0].hud_x == 640.4 and here[0].hud_y == 312.8

    fr_here = parse_overlay_pref_command("mets tes réponses ici", base, pointer_xy=(400.0, 200.0))
    assert fr_here is not None and fr_here[0].hud_anchor == "custom" and fr_here[0].hud_x == 400.0

    tr = parse_overlay_pref_command("move your answers to top right", here[0])
    assert tr is not None and tr[0].hud_anchor == "top_right" and tr[0].hud_x is None

    lbl = parse_overlay_pref_command("hide action labels", base)
    assert lbl is not None and lbl[0].show_action_labels is False

    minimal = parse_overlay_pref_command("enable minimal overlay mode", base)
    assert minimal is not None and minimal[0].show_action_labels is False and minimal[0].cursor_trail is False

    faster = parse_overlay_pref_command("faster overlay animations", base)
    assert faster is not None and faster[0].animation_speed == 1.3

    bigger_hud = parse_overlay_pref_command("make your answers bigger", base)
    assert bigger_hud is not None and bigger_hud[0].hud_scale == 1.15 and "115%" in bigger_hud[1]

    reset_pos = parse_overlay_pref_command("reset your answers position", here[0])
    assert reset_pos is not None and reset_pos[0].hud_anchor == "auto" and reset_pos[0].hud_x is None


def test_parse_hud_forms_follow_cursor_and_cursor_shapes() -> None:
    base = OverlayPrefs()

    dot_follow = parse_overlay_pref_command("can you turn into a dot and follow my cursor", base)
    assert dot_follow is not None
    assert dot_follow[0].hud_form == "dot"
    assert dot_follow[0].hud_anchor == "follow_cursor"

    smaller_dot = parse_overlay_pref_command("make the dot smaller", dot_follow[0])
    assert smaller_dot is not None and smaller_dot[0].hud_scale == 0.85

    stop_follow = parse_overlay_pref_command("stop following my cursor", dot_follow[0])
    assert stop_follow is not None and stop_follow[0].hud_anchor == "auto"

    back_pill = parse_overlay_pref_command("switch back to pill", dot_follow[0])
    assert back_pill is not None and back_pill[0].hud_form == "pill"

    compact = parse_overlay_pref_command("switch to compact mode", base)
    assert compact is not None and compact[0].hud_form == "compact"

    cur_dot = parse_overlay_pref_command("make your cursor a dot", base)
    assert cur_dot is not None and cur_dot[0].cursor_shape == "dot"

    cur_ring = parse_overlay_pref_command("change your cursor to a ring", base)
    assert cur_ring is not None and cur_ring[0].cursor_shape == "ring"

    cur_cross = parse_overlay_pref_command("make your cursor a crosshair", base)
    assert cur_cross is not None and cur_cross[0].cursor_shape == "crosshair"

    cur_big_dot = parse_overlay_pref_command("make your cursor bigger and change it to a dot", base)
    assert cur_big_dot is not None and cur_big_dot[0].cursor_scale == 1.35 and cur_big_dot[0].cursor_shape == "dot"

    rail_theme = parse_overlay_pref_command("switch to precision rail", base)
    assert rail_theme is not None and rail_theme[0].hud_theme == "rail"

    orb_theme = parse_overlay_pref_command("switch to companion orb", rail_theme[0])
    assert orb_theme is not None and orb_theme[0].hud_theme == "orb"


def test_unrelated_desktop_commands_do_not_trigger_overlay_prefs() -> None:
    base = OverlayPrefs()
    for text in (
        "put this file here",
        "move this window to the top left",
        "can you open YouTube",
        "make the font bigger",
        "click play on GeForce NOW",
    ):
        assert parse_overlay_pref_command(text, base, pointer_xy=(500.0, 300.0)) is None


def test_persist_overlay_prefs_roundtrips_with_load_config(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[overlay]\nglobal_hotkey = "Option+Space"\n', encoding="utf-8")
    prefs = OverlayPrefs(
        hud_anchor="custom",
        hud_x=720.5,
        hud_y=280.0,
        hud_scale=1.12,
        cursor_scale=1.7,
        cursor_trail=False,
        show_action_labels=False,
        animation_speed=1.3,
    )
    assert persist_overlay_prefs(prefs, cfg_file) is True
    loaded = load_config(cfg_file)
    assert loaded.overlay.global_hotkey == "Option+Space"
    assert loaded.overlay.prefs == prefs

    # Second upsert replaces [overlay.prefs] cleanly without duplicate tables
    prefs2 = OverlayPrefs(hud_anchor="top_right", cursor_scale=1.0)
    assert persist_overlay_prefs(prefs2, cfg_file) is True
    loaded2 = load_config(cfg_file)
    assert loaded2.overlay.prefs == prefs2
    assert cfg_file.read_text(encoding="utf-8").count("[overlay.prefs]") == 1


def test_daemon_on_utterance_updates_persists_and_emits_runtime_settings(tmp_path: Path) -> None:
    events: list[Any] = []
    cfg_file = tmp_path / "config.toml"
    daemon = HeadlessDaemon(OpenDiveConfig(), on_event=events.append, config_path=cfg_file)

    out = daemon.on_utterance("can you make your cursor bigger", TriggerSource.HOTKEY)
    assert out.status == "executed" and out.tier == "tier0"
    assert daemon.config.overlay.prefs.cursor_scale == 1.35
    rt_events = [e for e in events if isinstance(e, ev.RuntimeSettingsEvent)]
    assert rt_events and rt_events[-1].overlay_prefs.cursor_scale == 1.35
    assert load_config(cfg_file).overlay.prefs.cursor_scale == 1.35

    # Spatial "here" via injected pointer coordinates
    events.clear()
    out_here = try_dispatch_overlay_pref(
        daemon, "put your answers here", stt_ms=0.0, t_route=0.0, started=0.0, pointer_xy=(810.0, 295.0),
    )
    assert out_here is not None and out_here.status == "executed"
    assert daemon.config.overlay.prefs.hud_anchor == "custom"
    assert daemon.config.overlay.prefs.hud_x == 810.0 and daemon.config.overlay.prefs.hud_y == 295.0
    assert load_config(cfg_file).overlay.prefs.hud_anchor == "custom"


def test_overlay_canvas_and_hud_prefs_live_in_node() -> None:
    import json
    import subprocess

    ui = Path(__file__).resolve().parents[2] / "apps" / "overlay-tauri" / "ui"
    script = f"""
    const fs = require("node:fs"), vm = require("node:vm");
    const mk = tag => ({{
      tag, attrs: {{}}, dataset: {{}}, children: [], clientWidth: 1280, clientHeight: 720,
      style: {{ props: {{}}, setProperty(k, v) {{ this.props[k] = String(v); }} }},
      setAttribute(k, v) {{ this.attrs[k] = String(v); }},
      append(...xs) {{ this.children.push(...xs); }},
      remove() {{}}, getBoundingClientRect() {{ return {{ width: 1280, height: 720 }}; }},
    }});
    const svg = mk("svg"), root = mk("div");
    root.querySelector = () => svg;
    const timers = {{ setTimeout: () => 1, clearTimeout: () => {{}} }};
    const sandbox = vm.createContext({{
      window: {{ innerWidth: 1280, innerHeight: 720, devicePixelRatio: 1, matchMedia: () => ({{ matches: false }}) }},
      document: {{ createElementNS: (_ns, t) => mk(t), createElement: t => mk(t) }},
      ResizeObserver: class {{ observe() {{}} unobserve() {{}} }},
      navigator: {{ platform: "MacIntel", userAgent: "Mac" }},
      performance: {{ now: () => 0 }},
    }});
    for (const f of ["js/overlay_animations.js", "js/overlay_agent_cursor.js", "js/overlay_canvas.js", "js/hud_prefs.js"]) {{
      vm.runInContext(fs.readFileSync({json.dumps(str(ui))} + "/" + f, "utf8"), sandbox);
    }}
    const ov = sandbox.createOverlay(root, timers);
    const base = {{ hud_anchor: "auto", hud_x: null, hud_y: null, hud_scale: 1.0, hud_form: "pill", cursor_scale: 1.0, cursor_shape: "arrow", cursor_enabled: true, cursor_trail: true, show_action_labels: true, animation_speed: 1.0 }};
    ov.dispatchEvent({{ type: "runtime_settings", overlay_prefs: base }});
    ov.dispatchEvent({{ type: "runtime_settings", overlay_prefs: {{ ...base, cursor_scale: 1.7, cursor_shape: "dot", show_action_labels: false, animation_speed: 1.3, hud_anchor: "custom", hud_x: 640, hud_y: 320 }} }});

    const stage = mk("div"), calls = [];
    const hp = sandbox.createHudPrefs(stage, timers, async (cmd, args) => {{ calls.push([cmd, args]); return {{ dock: "top" }}; }});
    hp.apply(base);
    hp.apply({{ ...base, hud_anchor: "follow_cursor", hud_form: "dot", hud_scale: 1.25 }});
    const sz = hp.size(540, 300);
    const dotSz = hp.size(36, 36);
    const cursorLayer = root.children.find(c => c.className === "od-cursor-layer");
    console.log(JSON.stringify({{
      labels: root.dataset.labels,
      speed: root.style.props["--od-anim-speed"],
      activeOverlay: ov.getActiveCount(),
      cursorShape: cursorLayer ? cursorLayer.dataset.shape : null,
      hudScale: stage.style.props["--hud-scale"],
      hudForm: stage.dataset.form,
      hudAnchor: stage.dataset.anchor,
      prefFlash: stage.dataset.prefFlash,
      calls,
      sz,
      dotSz,
    }}));
    """
    out = json.loads(subprocess.check_output(["node", "-e", script], text=True))
    assert out["labels"] == "off"
    assert out["speed"] == "1.3"
    assert out["activeOverlay"] >= 1
    assert out["cursorShape"] == "dot"
    assert out["hudScale"] == "1.25"
    assert out["hudForm"] == "dot"
    assert out["hudAnchor"] == "follow_cursor"
    assert out["prefFlash"] == "1"
    assert out["calls"][-1] == ["set_hud_anchor", {"anchor": "follow_cursor", "x": None, "y": None}]
    assert out["sz"] == {"width": 620, "height": 375}
    assert out["dotSz"] == {"width": 45, "height": 45}

