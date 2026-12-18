"""Isolated unit tests for OpenDive v3.6 protocol events, config, and RAM keyframe ring."""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from opendive_daemon.keyframe_ring import (
    GRID_GLOBAL_MAD,
    GRID_MAX_CELL,
    GRID_MULTI_CELL_THRESH,
    JPEG_QUALITY,
    KEYFRAME_MAX_DIM,
    RING_CAPACITY_MAC,
    RING_CAPACITY_WIN,
    KeyframeEntry,
    KeyframeRingBuffer,
    encode_keyframe_jpeg,
    fast_sig_32x32,
    grid_cell_mad,
    should_accept_frame,
)
from opendive_protocol import (
    BrowserStateTriggerEvent,
    KeyframeMemoryConfig,
    OpenDiveConfig,
    VisionConfig,
    VisualMemoryStatusEvent,
    WsEnvelope,
    default_ring_size,
)
from opendive_protocol.export_schema import main as export_schema_main

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "ws_events.schema.json"


def _desktop_base_1080p(bg: tuple[int, int, int] = (24, 24, 28)) -> Image.Image:
    img = Image.new("RGB", (1920, 1080), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 1920, 32), fill=(42, 42, 48))
    draw.rectangle((0, 32, 260, 1080), fill=(32, 32, 38))
    draw.rectangle((300, 80, 1860, 1020), fill=(28, 28, 34), outline=(58, 58, 66), width=2)
    return img


def _solid_with_badge(idx: int, size: tuple[int, int] = (640, 360)) -> Image.Image:
    base = (idx * 37) % 220
    img = Image.new("RGB", size, (base, (base + 60) % 255, (255 - base) % 255))
    x0, y0 = (idx * 73) % (size[0] - 160), (idx * 51) % (size[1] - 120)
    ImageDraw.Draw(img).rectangle((x0, y0, x0 + 150, y0 + 110), fill=(245, 245, 245))
    return img


def test_keyframe_memory_config_defaults_and_platform_ring_size() -> None:
    assert (default_ring_size("darwin"), default_ring_size("win32"), default_ring_size("linux")) == (6, 8, 6)
    cfg = KeyframeMemoryConfig()
    assert cfg.enabled is True and cfg.ring_size in (RING_CAPACITY_MAC, RING_CAPACITY_WIN)
    assert (cfg.max_dim, cfg.jpeg_quality) == (KEYFRAME_MAX_DIM, JPEG_QUALITY)
    assert (cfg.settle_ms, cfg.second_beat_ms, cfg.min_capture_interval_ms) == (220, 850, 500)
    assert (cfg.typing_cadence_veto_ms, cfg.low_battery_pct, cfg.pause_in_games) == (350, 20, True)
    assert cfg.fresh_handoff_max_age_s == pytest.approx(1.5)
    assert cfg.idle_handoff_max_age_s == pytest.approx(15.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ring_size": 1},
        {"ring_size": 17},
        {"max_dim": 256},
        {"jpeg_quality": 39},
        {"low_battery_pct": 101},
        {"fresh_handoff_max_age_s": 0.0},
        {"unknown_key": 1},
    ],
)
def test_keyframe_memory_config_bounds_and_extra_forbid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        KeyframeMemoryConfig.model_validate(kwargs)


def test_opendive_and_vision_config_v36_defaults() -> None:
    root = OpenDiveConfig()
    assert isinstance(root.keyframe_memory, KeyframeMemoryConfig)
    assert root.vision.cloud_vlm_model == "gemini-3.5-flash-lite"
    assert root.vision.local_vlm_model == "qwen3-vl-2b"
    assert VisionConfig().cloud_vlm_model == "gemini-3.5-flash-lite"


def test_v36_ws_events_roundtrip_and_schema_sync() -> None:
    assert export_schema_main(["--check", str(SCHEMA_PATH)]) == 0
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    mapping = schema["properties"]["event"]["discriminator"]["mapping"]
    assert {"browser_state_trigger", "visual_memory_status"} <= set(mapping)

    events = (
        BrowserStateTriggerEvent(
            reason="fullscreen_change",
            tab_id=42,
            etld_plus_1="youtube.com",
            url="https://www.youtube.com/watch?v=demo",
            title="Demo Video",
        ),
        VisualMemoryStatusEvent(status="blindfold_purged", frame_count=0, ram_bytes=0, reason="incognito"),
    )
    for seq, event in enumerate(events, start=1):
        env = WsEnvelope(seq=seq, timestamp_ms=1_766_000_000_000 + seq, event=event)
        validator.validate(env.model_dump(mode="json"))
        assert WsEnvelope.model_validate_json(env.model_dump_json()) == env

    with pytest.raises(ValidationError):
        BrowserStateTriggerEvent.model_validate({"type": "browser_state_trigger", "bogus": 1})
    with pytest.raises(ValidationError):
        VisualMemoryStatusEvent.model_validate({"type": "visual_memory_status", "ram_bytes": -1})


def test_fast_sig_32x32_shape_dtype_and_speed() -> None:
    img = _desktop_base_1080p().convert("RGBA")
    t0 = time.perf_counter()
    sig = fast_sig_32x32(img)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert sig.shape == (32, 32) and sig.dtype == np.int16 and sig.flags.writeable
    assert elapsed_ms < 50.0


def test_grid_mad_drops_caret_blink_on_1080p() -> None:
    base = _desktop_base_1080p()
    blinking = base.copy()
    ImageDraw.Draw(blinking).rectangle((640, 400, 641, 417), fill=(255, 255, 255))
    accepted, g_mad, max_cell = should_accept_frame(fast_sig_32x32(blinking), fast_sig_32x32(base))
    assert not accepted and g_mad < GRID_GLOBAL_MAD and max_cell < GRID_MAX_CELL


def test_grid_mad_drops_menubar_clock_tick_on_1080p() -> None:
    base = _desktop_base_1080p()
    ticked = base.copy()
    draw = ImageDraw.Draw(ticked)
    for x in range(1852, 1892, 6):
        draw.rectangle((x, 8, x + 2, 22), fill=(235, 235, 235))
    accepted, g_mad, max_cell = should_accept_frame(fast_sig_32x32(ticked), fast_sig_32x32(base))
    assert not accepted and g_mad < GRID_GLOBAL_MAD and max_cell < GRID_MAX_CELL


def test_grid_mad_accepts_centered_400x300_modal_popup() -> None:
    base = _desktop_base_1080p()
    modal = base.copy()
    ImageDraw.Draw(modal).rectangle((760, 390, 1160, 690), fill=(236, 234, 230))
    accepted, _, max_cell = should_accept_frame(fast_sig_32x32(modal), fast_sig_32x32(base))
    assert accepted and max_cell >= GRID_MAX_CELL


def test_grid_mad_accepts_corner_330x70_error_toast() -> None:
    base = _desktop_base_1080p()
    toast = base.copy()
    ImageDraw.Draw(toast).rectangle((1560, 980, 1890, 1050), fill=(240, 112, 90))
    accepted, _, max_cell = should_accept_frame(fast_sig_32x32(toast), fast_sig_32x32(base))
    assert accepted and max_cell >= GRID_MAX_CELL


def test_grid_mad_accepts_dark_to_light_tab_switch() -> None:
    dark = _desktop_base_1080p((20, 20, 24))
    light = _desktop_base_1080p((242, 242, 245))
    accepted, g_mad, _ = should_accept_frame(fast_sig_32x32(light), fast_sig_32x32(dark))
    assert accepted and g_mad >= GRID_GLOBAL_MAD


def test_grid_mad_multi_cell_rule_boundaries() -> None:
    s0 = np.zeros((32, 32), dtype=np.int16)
    s_one = np.zeros((32, 32), dtype=np.int16)
    s_one[0:4, 0:4] = 9
    accepted_one, g1, m1 = should_accept_frame(s_one, s0)
    assert not accepted_one and m1 == pytest.approx(9.0) and g1 < GRID_GLOBAL_MAD

    s_two = s_one.copy()
    s_two[4:8, 4:8] = 9
    accepted_two, _, m2 = should_accept_frame(s_two, s0)
    _, _, hot = grid_cell_mad(s_two, s0)
    assert accepted_two and hot == 2 and m2 >= GRID_MULTI_CELL_THRESH


def test_identical_frame_dropped_and_push_live_forces_accept() -> None:
    ring = KeyframeRingBuffer(capacity=6)
    frame = _desktop_base_1080p()
    first = ring.push(frame, trigger_event="app_switch", timestamp=10.0)
    assert first is not None and first.global_mad == pytest.approx(255.0)
    assert ring.push(frame, trigger_event="mouse_up", timestamp=11.0) is None
    forced = ring.push_live(frame, trigger_event="speech_onset", timestamp=12.0)
    assert forced.global_mad == pytest.approx(0.0) and len(ring) == 2 and ring.latest() is forced


@pytest.mark.parametrize("capacity", [RING_CAPACITY_MAC, RING_CAPACITY_WIN])
def test_ring_eviction_zeroes_evicted_buffers_in_place(capacity: int) -> None:
    ring = KeyframeRingBuffer(capacity=capacity)
    evicted_refs: list[tuple[bytearray, np.ndarray]] = []
    for i in range(capacity + 2):
        entry = ring.push(_solid_with_badge(i), trigger_event=f"ev_{i}", timestamp=float(i))
        assert entry is not None
        if i < 2:
            evicted_refs.append((entry.jpeg_buf, entry.sig_32))

    assert len(ring) == capacity
    for buf_ref, sig_ref in evicted_refs:
        assert len(buf_ref) > 0 and all(b == 0 for b in buf_ref)
        assert int(np.count_nonzero(sig_ref)) == 0


def test_six_frame_1080p_ring_ram_budget_under_600_kib() -> None:
    ring = KeyframeRingBuffer(capacity=RING_CAPACITY_MAC)
    colors = [(22, 24, 30), (242, 240, 236), (34, 48, 38), (220, 210, 195), (18, 22, 26), (245, 245, 245)]
    for i, bg in enumerate(colors):
        img = _desktop_base_1080p(bg)
        ImageDraw.Draw(img).rectangle(
            (350 + i * 120, 160 + i * 70, 920 + i * 90, 520 + i * 60), fill=(210 - i * 25, 160, 70)
        )
        entry = ring.push(img, trigger_event="nav_completed", timestamp=float(i))
        assert entry is not None and entry.stored_size == (1280, 720)
    assert len(ring) == 6 and 0 < ring.ram_bytes() < 600 * 1024


def test_purge_blindfold_zeroes_all_jpeg_and_sig_bytes_in_place() -> None:
    ring = KeyframeRingBuffer(capacity=6)
    refs: list[tuple[bytearray, np.ndarray]] = []
    for i in range(4):
        entry = ring.push(_solid_with_badge(i), trigger_event="tab_activated", timestamp=100.0 + i)
        assert entry is not None and any(b != 0 for b in entry.jpeg_buf)
        assert int(np.count_nonzero(entry.sig_32)) > 0
        entry.mog_marks, entry.dom_summary = [{"id": 1}], "secret"
        refs.append((entry.jpeg_buf, entry.sig_32))

    assert ring.purge_blindfold() == 4
    assert len(ring) == 0 and ring.latest() is None and ring.ram_bytes() == 0
    for buf_ref, sig_ref in refs:
        assert len(buf_ref) > 0 and all(b == 0 for b in buf_ref)
        assert int(np.count_nonzero(sig_ref)) == 0


def test_select_temporal_window_chronological_and_lookback() -> None:
    ring = KeyframeRingBuffer(capacity=6)
    assert ring.select_temporal_window(max_frames=3, max_lookback_s=30.0, now_ts=100.0) == []
    for i, ts in enumerate((50.0, 72.0, 85.0, 92.0, 99.0)):
        assert ring.push(_solid_with_badge(i), trigger_event=f"t{i}", timestamp=ts) is not None

    window = ring.select_temporal_window(max_frames=3, max_lookback_s=30.0, now_ts=100.0)
    assert [e.timestamp for e in window] == [85.0, 92.0, 99.0] and len({id(e) for e in window}) == 3
    narrow = ring.select_temporal_window(max_frames=3, max_lookback_s=10.0, now_ts=100.0)
    assert [e.timestamp for e in narrow] == [92.0, 99.0]
    assert ring.select_temporal_window(max_frames=0, max_lookback_s=30.0, now_ts=100.0) == []


def test_dpi_scale_projection_retina_2880x1800_to_logical_1440x900() -> None:
    ring = KeyframeRingBuffer(capacity=4, max_dim=1280)
    retina = Image.new("RGB", (2880, 1800), (40, 40, 44))
    entry = ring.push(
        retina, trigger_event="app_switch", logical_bounds=(100.0, 50.0, 1440.0, 900.0), timestamp=1.0
    )
    assert entry is not None and entry.stored_size == (1280, 800)
    assert entry.scale_factors() == pytest.approx((1280.0 / 1440.0, 800.0 / 900.0))
    assert entry.to_logical(0.0, 0.0) == pytest.approx((100.0, 50.0))
    assert entry.to_logical(640.0, 400.0) == pytest.approx((820.0, 500.0))
    assert entry.to_logical(1280.0, 800.0) == pytest.approx((1540.0, 950.0))


def test_scale_factors_zero_bounds_fallback() -> None:
    entry = KeyframeEntry(
        timestamp=0.0, trigger_event="t", app_id="", window_id="", window_title="", etld_plus_1="",
        jpeg_buf=bytearray(b"\x01\x02"), sig_32=np.zeros((32, 32), dtype=np.int16),
        logical_bounds=(0.0, 0.0, 0.0, 0.0), stored_size=(640, 360),
    )
    assert entry.scale_factors() == (1.0, 1.0)
    assert entry.to_logical(123.0, 45.0) == pytest.approx((123.0, 45.0))


def test_encode_keyframe_jpeg_preserves_aspect_and_decodes() -> None:
    raw, out_size = encode_keyframe_jpeg(Image.new("RGBA", (800, 500), (80, 120, 160, 255)), max_dim=1280, quality=74)
    assert isinstance(raw, bytearray) and out_size == (800, 500)
    with Image.open(io.BytesIO(raw)) as decoded:
        assert decoded.format == "JPEG" and decoded.size == (800, 500)


def test_observers_registration_removal_and_fault_isolation() -> None:
    ring = KeyframeRingBuffer(capacity=4)
    seen: list[str] = []

    def bad_obs(_entry: KeyframeEntry) -> None:
        raise RuntimeError("observer boom")

    def good_obs(entry: KeyframeEntry) -> None:
        seen.append(entry.trigger_event)

    ring.add_observer(bad_obs)
    ring.add_observer(good_obs)
    ring.add_observer(good_obs)
    f1 = _solid_with_badge(1)
    assert ring.push(f1, trigger_event="first", timestamp=1.0) is not None
    assert ring.push(f1, trigger_event="dup", timestamp=2.0) is None
    assert seen == ["first"]
    ring.remove_observer(good_obs)
    ring.remove_observer(good_obs)
    assert ring.push(_solid_with_badge(2), trigger_event="second", timestamp=3.0) is not None
    assert seen == ["first"]


def test_ring_thread_safety_under_concurrent_pushes() -> None:
    ring = KeyframeRingBuffer(capacity=6)
    errors: list[Exception] = []
    frames = [_solid_with_badge(i, size=(320, 180)) for i in range(16)]

    def worker(offset: int) -> None:
        try:
            for j in range(12):
                ring.push(frames[(offset * 3 + j) % len(frames)], trigger_event=f"w{offset}_{j}")
                _ = ring.entries()
                _ = ring.ram_bytes()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and 1 <= len(ring) <= 6


def test_ring_invalid_constructor_args_rejected() -> None:
    with pytest.raises(ValueError):
        KeyframeRingBuffer(capacity=0)
    with pytest.raises(ValueError):
        KeyframeRingBuffer(max_dim=32)
    with pytest.raises(ValueError):
        KeyframeRingBuffer(jpeg_quality=101)
