"""Unit tests for OpenDive v3.7 Live Desktop G-Buffer and 0 ms Direct-Hit Resolver."""

from __future__ import annotations

import numpy as np
import pytest

from opendive_daemon.desktop_gbuffer import (
    DesktopGBuffer,
    GBufferElement,
    GBufferSnapshot,
    TileChurnGovernor,
    score_element_against_target,
)
from opendive_daemon.direct_hit_resolver import DirectHitResolver, parse_direct_click_intent
from opendive_daemon.mog_grounder import MogBox
from opendive_os.win_native_rpc import UiaNode
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import SafetyConfig


def _sig_solid(val: int = 100) -> np.ndarray:
    return np.full((32, 32), val, dtype=np.int16)


def _sig_with_cell_block(r0: int, r1: int, c0: int, c1: int, val: int, base: int = 100) -> np.ndarray:
    arr = _sig_solid(base)
    arr[r0 * 4 : r1 * 4, c0 * 4 : c1 * 4] = val
    return arr


def _probe(app: str = "OBS Studio", title: str = "OBS 30.2 - Safe Mode", url: str | None = None) -> ContextProbe:
    return ContextProbe(utterance="", active_app=app, active_window_title=title, active_url=url)


def test_tile_churn_static_quiescence_and_popup_dirty_rect() -> None:
    gov = TileChurnGovernor()
    f0 = _sig_solid(80)
    r0 = gov.update(f0, screen_size=(1920, 1080), now=1.0)
    assert r0.quiescent is True and r0.dirty_cells == () and r0.dirty_rects == ()

    r1 = gov.update(f0.copy(), screen_size=(1920, 1080), now=1.1)
    assert r1.quiescent is True and r1.max_cell_mad == 0.0 and r1.suppressed_media_only is False

    popup = _sig_with_cell_block(2, 4, 3, 5, val=220, base=80)
    r2 = gov.update(popup, screen_size=(1920, 1080), now=1.2)
    assert r2.quiescent is False and r2.suppressed_media_only is False and r2.dynamic_media_cells == ()
    assert set(r2.dirty_cells) == {(2, 3), (2, 4), (3, 3), (3, 4)}
    assert r2.dirty_rects == ((720, 270, 480, 270),)


def test_tile_churn_60fps_video_promoted_and_throttled_to_half_hz() -> None:
    gov = TileChurnGovernor(churn_hz_threshold=8.0, churn_window_s=0.4, media_throttle_s=2.0)
    t = 10.0
    rep = gov.update(_sig_solid(50), screen_size=(1920, 1080), now=t)

    suppressed_seen = False
    for i in range(1, 10):
        t += 1.0 / 60.0
        val = 200 if (i % 2 == 1) else 20
        rep = gov.update(_sig_with_cell_block(0, 2, 0, 2, val=val, base=50), now=t)
        suppressed_seen = suppressed_seen or rep.suppressed_media_only

    assert suppressed_seen is True
    assert {(0, 0), (0, 1), (1, 0), (1, 1)}.issubset(set(rep.dynamic_media_cells))
    assert rep.dirty_cells == () and rep.dirty_rects == ()

    rep_mid = gov.update(_sig_with_cell_block(0, 2, 0, 2, val=180, base=50), now=t + 1.0)
    assert rep_mid.suppressed_media_only is True and rep_mid.dirty_cells == ()

    rep_refresh = gov.update(_sig_with_cell_block(0, 2, 0, 2, val=30, base=50), now=t + 2.1)
    assert rep_refresh.suppressed_media_only is False
    assert set(rep_refresh.dirty_cells) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert rep_refresh.dirty_rects == ((0, 0, 480, 270),)

    mixed = _sig_with_cell_block(0, 2, 0, 2, val=210, base=50)
    mixed[28:32, 28:32] = 240
    rep_mixed = gov.update(mixed, now=t + 2.2)
    assert rep_mixed.suppressed_media_only is False and rep_mixed.dirty_cells == ((7, 7),)

    gov.reset()
    r_after = gov.update(_sig_solid(10), now=t + 3.0)
    assert r_after.dynamic_media_cells == () and r_after.quiescent is True


def test_gbuffer_dedup_priority_and_password_redaction() -> None:
    gbuf = DesktopGBuffer()
    uia_btn = UiaNode(
        id="uia-cancel", name="Cancel", automation_id="btnCancel", control_type=50000,
        bounds=(500, 400, 100, 36), is_enabled=True, is_password=False,
        supports_value=False, supports_invoke=True, supports_legacy_value=False,
    )
    uia_pw = UiaNode(
        id="uia-pw", name="SuperSecretPass123!", automation_id="txtPassword", control_type=50004,
        bounds=(500, 300, 220, 32), is_enabled=True, is_password=True,
        supports_value=True, supports_invoke=False, supports_legacy_value=True,
    )
    ocr_items = [
        {"label": "Cancel", "bounds": (502, 401, 98, 34), "confidence": 0.96},
        {"label": "SuperSecretPass123!", "bounds": (501, 300, 218, 32), "confidence": 0.99},
        {"label": "Launch Anyway", "bounds": (620, 400, 140, 36), "confidence": 0.95},
    ]
    mog_items = [MogBox(mark_id=1, x1=622, y1=401, x2=758, y2=435, source="icon_onnx", label="Launch Anyway")]

    snap = gbuf.update_from_sources(
        app_id="OBS Studio", window_title="OBS Safe Mode", open_windows=["OBS Safe Mode", "Brave Browser"],
        uia_nodes=[uia_btn, uia_pw], ocr_elements=ocr_items, mog_marks=mog_items, now=100.0,
    )
    assert snap.epoch == 1 and snap.sources_used == ("uia", "ocr", "mog") and len(snap.elements) == 3
    by_id = {e.id: e for e in snap.elements}
    assert by_id["uia-cancel"].source == "uia" and by_id["uia-cancel"].center == (550.0, 418.0)
    assert by_id["uia-cancel"].area == 3600.0 and by_id["uia-pw"].label == "[REDACTED]"
    assert all("SuperSecretPass123!" not in e.label for e in snap.elements)
    assert all(el.id != "uia-pw" for el, _ in gbuf.query_candidates("SuperSecretPass123!"))
    assert all(el.id != "uia-pw" for el, _ in gbuf.query_candidates("[REDACTED]"))
    assert any(e.label == "Launch Anyway" and e.source == "ocr" for e in snap.elements)


def test_gbuffer_ax_coverage_deficit_vs_full_uia_and_diff() -> None:
    gbuf = DesktopGBuffer()
    snap1 = gbuf.update_from_sources(
        app_id="GeForce NOW", window_title="GeForce NOW",
        ocr_elements=[
            {"id": "ocr-play", "label": "Play", "bounds": (100, 200, 120, 40)},
            {"id": "ocr-cancel", "label": "Cancel", "bounds": (240, 200, 100, 40)},
            {"id": "ocr-settings", "label": "Settings", "bounds": (360, 200, 110, 40)},
            {"id": "ocr-quit", "label": "Quit", "bounds": (490, 200, 80, 40)},
        ],
        now=10.0,
    )
    assert snap1.ax_coverage_ratio == 0.0 and snap1.ax_coverage_ratio < 0.15

    snap2 = gbuf.update_from_sources(
        app_id="Settings", window_title="Windows Settings",
        uia_nodes=[
            {"id": "u-1", "label": "Apply", "role": "button", "bounds": (100, 200, 120, 40), "supports_invoke": True},
            {"id": "u-2", "label": "Close", "role": "button", "bounds": (240, 200, 100, 40), "supports_invoke": True},
        ],
        ocr_elements=[{"label": "Apply", "bounds": (102, 201, 118, 38)}, {"label": "Close", "bounds": (241, 200, 98, 39)}],
        now=11.0,
    )
    assert snap2.ax_coverage_ratio == 1.0

    snap3 = gbuf.update_from_sources(
        app_id="Settings", window_title="Windows Settings",
        uia_nodes=[
            {"id": "u-1", "label": "Applied", "role": "button", "bounds": (100, 200, 120, 40), "supports_invoke": True},
            {"id": "u-3", "label": "Help", "role": "link", "bounds": (360, 200, 80, 32)},
        ],
        now=12.0,
    )
    assert snap3.ax_coverage_ratio == 1.0
    diff = gbuf.diff_since(snap2.epoch)
    assert (diff.from_epoch, diff.to_epoch) == (2, 3)
    assert "Help" in diff.added and "Close" in diff.removed and "Applied" in diff.changed


def test_gbuffer_scene_summary_and_purge_blindfold() -> None:
    gbuf = DesktopGBuffer()
    gbuf.churn_governor.update(_sig_solid(40), now=1.0)
    gbuf.update_from_sources(
        app_id="OBS Studio", window_title="OBS Safe Mode", open_windows=["OBS Safe Mode", "Brave Browser"],
        ocr_elements=[
            {"label": "Launch Anyway", "bounds": (400, 500, 140, 34)},
            {"label": "Cancel", "bounds": (560, 500, 90, 34)},
        ],
        now=2.0,
    )
    summary = gbuf.format_scene_summary(max_elements=10, max_chars=800)
    assert "Active app: OBS Studio" in summary and "Open windows: OBS Safe Mode, Brave Browser" in summary
    assert "AX coverage: 0.00" in summary and '"Launch Anyway" [400,500,140,34]' in summary and len(summary) <= 800

    assert gbuf.purge_blindfold() == 2
    assert gbuf.snapshot().elements == () and gbuf.snapshot().app_id == "" and gbuf.purge_blindfold() == 0


def test_scoring_exact_containment_disabled_and_role_bonus() -> None:
    btn = GBufferElement("1", "Launch Anyway", "button", "uia", (0, 0, 120, 30), supports_invoke=True)
    dis = GBufferElement("2", "Launch Anyway", "button", "uia", (0, 40, 120, 30), enabled=False, supports_invoke=True)
    txt = GBufferElement("3", "Launch Anyway (Safe)", "text", "ocr", (0, 80, 160, 30))
    assert score_element_against_target(btn, "launch anyway") == 1.0
    assert score_element_against_target(dis, "launch anyway") == pytest.approx(0.7, abs=1e-4)
    assert 0.88 <= score_element_against_target(txt, "launch anyway") <= 0.96


@pytest.mark.parametrize(
    ("utterance", "action", "target", "app"),
    [
        ("click Cancel", "click", "Cancel", None),
        ('Can you click "Cancel"?', "click", "Cancel", None),
        ("can you click Launch Anyway?", "click", "Launch Anyway", None),
        ("click Play on GeForce NOW", "click", "Play", "GeForce NOW"),
        ("click Launch Anyway on OBS", "click", "Launch Anyway", "OBS"),
        ("press OK", "click", "OK", None),
        ("tap Allow", "click", "Allow", None),
        ("double click README", "double_click", "README", None),
        ("right click Downloads", "right_click", "Downloads", None),
        ("clique sur Annuler", "click", "Annuler", None),
        ("please click Cancel on the screen", "click", "Cancel", None),
    ],
)
def test_parse_direct_click_intent_valid(utterance: str, action: str, target: str, app: str | None) -> None:
    parsed = parse_direct_click_intent(utterance)
    assert parsed is not None
    assert (parsed.action, parsed.target_text, parsed.target_app) == (action, target, app)


@pytest.mark.parametrize(
    "utterance",
    [
        "Can you open the video named How to build a compiler",
        "click Settings and then click Audio",
        "click Search then type hello",
        "click here and type my name",
        "scroll down to the bottom",
        "search for OBS Studio",
        "click the one two three four five six seven button",
        "open Brave Browser",
        "",
    ],
)
def test_parse_direct_click_intent_rejects_complex_or_non_click(utterance: str) -> None:
    assert parse_direct_click_intent(utterance) is None


def test_direct_hit_instant_click_on_obs_ocr_button() -> None:
    snap = DesktopGBuffer().update_from_sources(
        app_id="OBS Studio", window_title="OBS Safe Mode",
        ocr_elements=[
            {"id": "ocr-safe", "label": "Run in Safe Mode", "bounds": (300, 420, 150, 36)},
            {"id": "ocr-launch", "label": "Launch Anyway", "bounds": (470, 420, 140, 36)},
            {"id": "ocr-cancel", "label": "Cancel", "bounds": (630, 420, 90, 36)},
        ],
        now=50.0,
    )
    dec = DirectHitResolver().resolve('Can you click "Cancel"?', snap, probe=_probe("OBS Studio", "OBS Safe Mode"), safety=SafetyConfig())
    assert dec.status == "hit" and dec.element is not None and dec.element.label == "Cancel"
    assert dec.element.bounds == (630.0, 420.0, 90.0, 36.0) and dec.score >= 0.95 and dec.reason == "direct_hit"


def test_direct_hit_cross_app_requires_focus() -> None:
    snap = DesktopGBuffer().update_from_sources(
        app_id="Brave Browser", window_title="YouTube - Brave",
        dom_elements=[{"id": "dom-1", "label": "Launch Anyway", "role": "button", "bounds": (10, 10, 100, 30)}],
    )
    dec = DirectHitResolver().resolve(
        "click Launch Anyway on OBS", snap,
        probe=_probe("Brave Browser", "YouTube - Brave", "https://youtube.com"), safety=SafetyConfig(),
    )
    assert dec.status == "miss" and dec.requires_app_focus == "OBS" and dec.reason == "target_app_not_focused"


def test_direct_hit_ambiguous_multiple_play_buttons() -> None:
    snap = DesktopGBuffer().update_from_sources(
        app_id="GeForce NOW", window_title="GeForce NOW",
        ocr_elements=[
            {"id": "play-1", "label": "Play", "bounds": (120, 300, 100, 40)},
            {"id": "play-2", "label": "Play", "bounds": (480, 300, 100, 40)},
        ],
    )
    dec = DirectHitResolver().resolve("click Play", snap, probe=_probe("GeForce NOW", "GeForce NOW"), safety=SafetyConfig())
    assert dec.status == "ambiguous" and dec.element is None and dec.reason == "ambiguous_multiple_matches"
    assert len(dec.candidates) == 2
    assert {c.bounds for c in dec.candidates} == {(120.0, 300.0, 100.0, 40.0), (480.0, 300.0, 100.0, 40.0)}


@pytest.mark.parametrize(
    ("utterance", "btn_label"),
    [
        ("click Delete Account", "Delete Account"), ("click Uninstall", "Uninstall"),
        ("click Pay Now", "Pay Now"), ("click Submit", "Submit"),
        ("click Format Disk", "Format Disk"), ("click Transfer", "Transfer"),
    ],
)
def test_direct_hit_never_auto_clicks_red_destructive_buttons(utterance: str, btn_label: str) -> None:
    snap = GBufferSnapshot(
        epoch=1, captured_at=1.0, app_id="Settings", window_title="Account Settings",
        open_windows=("Account Settings",),
        elements=(GBufferElement("btn-red", btn_label, "button", "uia", (300, 300, 160, 40), supports_invoke=True),),
        ax_coverage_ratio=1.0, sources_used=("uia",),
    )
    dec = DirectHitResolver().resolve(utterance, snap, probe=_probe("Settings", "Account Settings"), safety=SafetyConfig())
    assert dec.status == "needs_confirmation" and dec.element is not None and dec.element.label == btn_label
    assert dec.reason == "red_destructive_ui"


def test_direct_hit_video_request_misses_and_blindfold_blocks() -> None:
    snap = GBufferSnapshot(
        epoch=1, captured_at=1.0, app_id="Brave Browser", window_title="YouTube", open_windows=("YouTube",),
        elements=(GBufferElement("el-1", "Cancel", "button", "dom", (10, 10, 80, 30)),),
        ax_coverage_ratio=1.0, sources_used=("dom",),
    )
    resolver = DirectHitResolver()
    miss = resolver.resolve(
        "Can you open the video named Rust vs C++ Benchmark", snap,
        probe=_probe("Brave Browser", "YouTube", "https://www.youtube.com"), safety=SafetyConfig(),
    )
    assert miss.status == "miss" and miss.intent is None

    blocked = resolver.resolve("click Cancel", snap, probe=_probe("1Password", "1Password — Vault"), safety=SafetyConfig())
    assert blocked.status == "blindfold_blocked" and blocked.element is None
