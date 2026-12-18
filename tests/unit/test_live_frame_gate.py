"""Isolated unit tests for LiveFrameGate smart frame-gating front-end."""

from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image, ImageDraw

from opendive_daemon.keyframe_ring import KeyframeRingBuffer
from opendive_mcp.live_frame_gate import (
    LIVE_JPEG_QUALITY,
    LIVE_MAX_BYTES,
    LIVE_MAX_HEIGHT,
    LIVE_MAX_WIDTH,
    LIVE_MIN_INTERVAL_S,
    LiveFrameGate,
)


@dataclass
class _DummyEntry:
    jpeg_buf: bytearray
    app_id: str = "Chrome"
    is_sensitive: bool = False


def _make_entry(
    size: tuple[int, int] = (1920, 1080),
    color: tuple[int, int, int] = (40, 80, 120),
    *,
    is_sensitive: bool = False,
) -> _DummyEntry:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    return _DummyEntry(jpeg_buf=bytearray(buf.getvalue()), is_sensitive=is_sensitive)


def _decode_size(jpeg_bytes: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        return img.size


@pytest.mark.asyncio
async def test_disabled_gate_drops_frames_and_counts() -> None:
    sent: list[bytes] = []
    gate = LiveFrameGate(sent.append, enabled=False)
    assert (LIVE_MAX_WIDTH, LIVE_MAX_HEIGHT, LIVE_JPEG_QUALITY, LIVE_MAX_BYTES, LIVE_MIN_INTERVAL_S) == (
        1024, 576, 70, 192 * 1024, 1.0,
    )
    assert await gate.maybe_push_entry(_make_entry()) is False
    assert gate.dropped_disabled == 1 and gate.sent_count == 0 and sent == []


@pytest.mark.asyncio
async def test_enabled_gate_downscales_to_1024x576_under_192kib() -> None:
    sent: list[bytes] = []
    gate = LiveFrameGate(sent.append, enabled=True, clock_fn=lambda: 0.0)
    assert await gate.maybe_push_entry(_make_entry((2560, 1440))) is True
    assert gate.sent_count == 1 and len(sent) == 1
    assert _decode_size(sent[0]) == (1024, 576)
    assert len(sent[0]) <= LIVE_MAX_BYTES


@pytest.mark.asyncio
async def test_1fps_rate_cap_drops_bursts_and_recovers_after_interval() -> None:
    sent: list[bytes] = []
    clock = [10.0]
    gate = LiveFrameGate(sent.append, enabled=True, clock_fn=lambda: clock[0])

    assert await gate.maybe_push_entry(_make_entry((1280, 720))) is True
    clock[0] = 10.4
    assert await gate.maybe_push_entry(_make_entry((1280, 720))) is False
    clock[0] = 10.99
    assert await gate.maybe_push_entry(_make_entry((1280, 720))) is False
    clock[0] = 11.0
    assert await gate.maybe_push_entry(_make_entry((1280, 720))) is True
    assert gate.sent_count == 2 and gate.dropped_rate_cap == 2 and len(sent) == 2


@pytest.mark.asyncio
async def test_static_screen_produces_zero_extra_frames_via_ring_observer() -> None:
    sent: list[bytes] = []
    clock = [0.0]

    async def _send(frame: bytes) -> bool:
        sent.append(frame)
        return True

    gate = LiveFrameGate(_send, enabled=True, clock_fn=lambda: clock[0])
    ring = KeyframeRingBuffer(capacity=6, max_dim=1280)
    ring.add_observer(gate.make_ring_observer(asyncio.get_running_loop()))

    static_img = Image.new("RGB", (1280, 720), (30, 30, 30))
    for i in range(5):
        clock[0] = float(i * 2)
        ring.push(static_img, trigger_event="mouse_up", timestamp=clock[0])
        await asyncio.sleep(0)

    assert len(ring) == 1 and gate.sent_count == 1 and len(sent) == 1


@pytest.mark.asyncio
async def test_blindfold_blocks_when_no_redactor_configured() -> None:
    sent: list[bytes] = []
    gate = LiveFrameGate(sent.append, enabled=True, blindfold_fn=lambda e: bool(getattr(e, "is_sensitive", False)))
    assert await gate.maybe_push_entry(_make_entry(is_sensitive=True)) is False
    assert gate.dropped_blindfold == 1 and gate.sent_count == 0 and sent == []


@pytest.mark.asyncio
async def test_blindfold_allows_redacted_frame_when_redactor_succeeds() -> None:
    sent: list[bytes] = []
    redactor_called = [0]

    def _redact(img: Image.Image) -> Image.Image:
        redactor_called[0] += 1
        out = img.copy()
        ImageDraw.Draw(out).rectangle((0, 0, out.width - 1, out.height - 1), fill=(12, 12, 12))
        return out

    gate = LiveFrameGate(
        sent.append, enabled=True,
        blindfold_fn=lambda e: bool(getattr(e, "is_sensitive", False)),
        redactor_fn=_redact,
    )
    assert await gate.maybe_push_entry(_make_entry((1280, 720), (240, 240, 240), is_sensitive=True)) is True
    assert redactor_called[0] == 1 and gate.dropped_blindfold == 0 and gate.sent_count == 1
    with Image.open(io.BytesIO(sent[0])) as out_img:
        assert float(np.asarray(out_img.convert("L")).mean()) < 25.0


@pytest.mark.asyncio
async def test_blindfold_fails_closed_when_redactor_returns_none_or_raises() -> None:
    sent: list[bytes] = []
    gate_none = LiveFrameGate(sent.append, enabled=True, blindfold_fn=lambda _: True, redactor_fn=lambda _i: None)
    assert await gate_none.maybe_push_entry(_make_entry(is_sensitive=True)) is False
    assert gate_none.dropped_blindfold == 1

    def _boom(_img: Image.Image) -> Image.Image:
        raise RuntimeError("ort crash")

    gate_err = LiveFrameGate(sent.append, enabled=True, blindfold_fn=lambda _: True, redactor_fn=_boom)
    assert await gate_err.maybe_push_entry(_make_entry(is_sensitive=True)) is False
    assert gate_err.dropped_blindfold == 1 and sent == []


@pytest.mark.asyncio
async def test_blindfold_predicate_exception_fails_closed() -> None:
    sent: list[bytes] = []

    def _bad_check(_entry: object) -> bool:
        raise ValueError("context unavailable")

    gate = LiveFrameGate(sent.append, enabled=True, blindfold_fn=_bad_check)
    assert await gate.maybe_push_entry(_make_entry()) is False
    assert gate.dropped_blindfold == 1 and sent == []


@pytest.mark.asyncio
async def test_high_entropy_noise_frame_stays_under_192kib_budget() -> None:
    sent: list[bytes] = []
    rng = np.random.default_rng(42)
    noisy = Image.fromarray(rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    noisy.save(buf, format="JPEG", quality=95)
    gate = LiveFrameGate(sent.append, enabled=True)
    assert await gate.maybe_push_entry(_DummyEntry(jpeg_buf=bytearray(buf.getvalue()))) is True
    assert len(sent) == 1 and len(sent[0]) <= LIVE_MAX_BYTES
    w, h = _decode_size(sent[0])
    assert w <= LIVE_MAX_WIDTH and h <= LIVE_MAX_HEIGHT


@pytest.mark.asyncio
async def test_async_send_false_does_not_advance_sent_count_or_timestamp() -> None:
    calls = [0]

    async def _send_flaky(_raw: bytes) -> bool:
        calls[0] += 1
        return calls[0] > 1

    gate = LiveFrameGate(_send_flaky, enabled=True, clock_fn=lambda: 5.0)
    assert await gate.maybe_push_entry(_make_entry()) is False
    assert gate.sent_count == 0
    assert await gate.maybe_push_entry(_make_entry()) is True
    assert gate.sent_count == 1
