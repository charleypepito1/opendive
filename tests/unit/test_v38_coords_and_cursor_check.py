"""Unit tests for P2-02 vision_coords modularization and P0-08 Win32 SetCursorPos verification."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from opendive_mcp import vision_coords, vision_tier3
from opendive_os import native_actions as native
from opendive_protocol.events import ScreenPoint, ScreenRect

ROOT = Path(__file__).resolve().parents[2]


def test_vision_tier3_size_and_reexports_from_vision_coords() -> None:
    tier3_path = ROOT / "packages/mcp_agents/src/opendive_mcp/vision_tier3.py"
    coords_path = ROOT / "packages/mcp_agents/src/opendive_mcp/vision_coords.py"
    tier3_lines = sum(1 for _ in tier3_path.open("r", encoding="utf-8"))
    coords_lines = sum(1 for _ in coords_path.open("r", encoding="utf-8"))
    assert tier3_lines <= 450
    assert coords_lines <= 240

    required = {
        "DEFAULT_CONTENT_BOUNDS_EPSILON",
        "LetterboxTransform",
        "OutOfContentBoundsError",
        "letterbox_pad_image",
        "content_bounds_normalized",
        "is_within_content_bounds",
        "unmap_normalized_point",
        "map_logical_point_to_normalized",
        "crop_zoom_quadrant",
    }
    assert required <= set(vision_coords.__all__)
    for symbol in vision_coords.__all__:
        assert symbol in vision_tier3.__all__
        assert getattr(vision_tier3, symbol) is getattr(vision_coords, symbol)


@pytest.mark.parametrize(
    ("img_size", "bounds", "target"),
    [
        (
            (1920, 1080),
            ScreenRect(x=0.0, y=0.0, width=1920.0, height=1080.0, display_scale=1.0),
            ScreenPoint(x=640.0, y=360.0),
        ),
        (
            (2560, 1600),
            ScreenRect(x=100.0, y=50.0, width=1280.0, height=800.0, display_scale=2.0),
            ScreenPoint(x=740.0, y=450.0),
        ),
        (
            (1920, 1080),
            ScreenRect(x=-1920.0, y=-240.0, width=1920.0, height=1080.0, display_scale=1.0),
            ScreenPoint(x=-1280.0, y=120.0),
        ),
        (
            (2400, 1600),
            ScreenRect(x=-1600.0, y=-900.0, width=1600.0, height=1066.67, display_scale=1.5),
            ScreenPoint(x=-800.0, y=-350.0),
        ),
    ],
)
def test_vision_coords_round_trip_standard_and_negative_multimonitor(
    img_size: tuple[int, int], bounds: ScreenRect, target: ScreenPoint
) -> None:
    img = Image.new("RGB", img_size, (32, 48, 64))
    canvas, tx = vision_coords.letterbox_pad_image(img, canvas_size=1024, window_bounds=bounds)
    assert canvas.size == (1024, 1024)

    nx, ny = vision_coords.map_logical_point_to_normalized(target, tx)
    assert vision_coords.is_within_content_bounds(nx, ny, tx) is True
    unmapped = vision_coords.unmap_normalized_point(nx, ny, tx)
    assert unmapped.x == pytest.approx(target.x, abs=1e-2)
    assert unmapped.y == pytest.approx(target.y, abs=1e-2)

    zoom_canvas, zoom_tx = vision_coords.crop_zoom_quadrant(img, nx, ny, tx)
    assert zoom_canvas.size == (1024, 1024)
    assert zoom_tx.orig_width == img_size[0] // 2
    assert zoom_tx.orig_height == img_size[1] // 2

    z_nx, z_ny = vision_coords.map_logical_point_to_normalized(target, zoom_tx)
    assert vision_coords.is_within_content_bounds(z_nx, z_ny, zoom_tx) is True
    z_unmapped = vision_coords.unmap_normalized_point(z_nx, z_ny, zoom_tx)
    assert z_unmapped.x == pytest.approx(target.x, abs=1e-2)
    assert z_unmapped.y == pytest.approx(target.y, abs=1e-2)

    with pytest.raises(vision_coords.OutOfContentBoundsError):
        vision_coords.unmap_normalized_point(500.0, 10.0, tx)


def _setup_fake_win32(
    monkeypatch: pytest.MonkeyPatch,
    *,
    set_ok: int = 1,
    get_ok: int = 1,
    landed: tuple[int, int] = (300, 400),
) -> tuple[Mock, Mock]:
    set_cursor = Mock(return_value=set_ok)
    mouse_event = Mock()

    def fake_get_cursor_pos(pt_ref: object) -> int:
        if get_ok:
            pt = pt_ref._obj  # type: ignore[attr-defined]
            pt.x, pt.y = landed
        return get_ok

    user32 = SimpleNamespace(
        SetCursorPos=set_cursor,
        GetCursorPos=Mock(side_effect=fake_get_cursor_pos),
        mouse_event=mouse_event,
    )
    monkeypatch.setattr(native.sys, "platform", "win32")
    monkeypatch.setattr(native, "ensure_windows_dpi_aware", Mock())
    monkeypatch.setattr(native.time, "sleep", Mock())
    monkeypatch.setattr(native.ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
    return set_cursor, mouse_event


def test_win32_cursor_check_rejects_failed_set_and_clipped_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) SetCursorPos returns 0 -> fails cleanly without emitting any mouse events or clicks.
    _, mouse_ev = _setup_fake_win32(monkeypatch, set_ok=0, landed=(300, 400))
    mv_fail = native.move_pointer(300, 400)
    assert mv_fail.ok is False and mv_fail.code == "move_error"
    clk_fail = native.click_point(300, 400)
    assert clk_fail.ok is False and clk_fail.code == "click_error"
    mouse_ev.assert_not_called()

    # 2) Cursor clipped far from target (100, 400 vs 300, 400) -> fails cleanly without clicking.
    _, mouse_ev = _setup_fake_win32(monkeypatch, set_ok=1, get_ok=1, landed=(100, 400))
    mv_clip = native.move_pointer(300, 400)
    assert mv_clip.ok is False and mv_clip.code == "move_error" and "clipped" in mv_clip.message.lower()
    clk_clip = native.click_point(300, 400)
    assert clk_clip.ok is False and clk_clip.code == "click_error" and "clipped" in clk_clip.message.lower()
    mouse_ev.assert_not_called()

    # 3) GetCursorPos returns 0 -> cannot verify placement, refuses to click.
    _, mouse_ev = _setup_fake_win32(monkeypatch, set_ok=1, get_ok=0)
    clk_noverify = native.click_point(300, 400)
    assert clk_noverify.ok is False and clk_noverify.code == "click_error"
    mouse_ev.assert_not_called()

    # 4) Within <= 4 px tolerance (and negative multi-monitor coords) -> succeeds and clicks.
    set_cur, mouse_ev = _setup_fake_win32(monkeypatch, set_ok=1, get_ok=1, landed=(304, 396))
    assert native.move_pointer(300, 400).ok is True
    set_cur.assert_called_once_with(300, 400)
    assert mouse_ev.call_count == 1

    set_cur, mouse_ev = _setup_fake_win32(monkeypatch, set_ok=1, get_ok=1, landed=(-1280, -300))
    assert native.click_point(-1280, -300).ok is True
    set_cur.assert_called_once_with(-1280, -300)
    assert [c.args[0] for c in mouse_ev.call_args_list] == [0x0001, 0x0002, 0x0004]
