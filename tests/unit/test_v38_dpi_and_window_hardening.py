"""Regression tests for signed desktop coordinates, Win32 targeting and planner batches."""

from __future__ import annotations

import ctypes
import json
import math
import traceback
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image

from opendive_mcp.foveated_escalation import build_foveated_crop
from opendive_mcp.vision_tier3 import unmap_normalized_point
from opendive_mcp.visual_planner import _parse_visual_steps_json
from opendive_os import windows_apps
from opendive_os.windows import SW_MAXIMIZE, SW_RESTORE, _LazyWin32Backend
from opendive_protocol.events import ScreenRect


@pytest.mark.parametrize(
    ("query", "expected"),
    [("OBS", 3), ("OBS Studio", 3), ("obs64.exe", 3), ("OBS tutorial", 1), ("missing", None)],
)
def test_window_ranking(monkeypatch: pytest.MonkeyPatch, query: str, expected: int | None) -> None:
    monkeypatch.setattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE, raising=False)
    titles = {1: "OBS tutorial - YouTube", 2: "OBS Studio", 3: "Settings", 4: "Other OBS"}
    processes = {1: "brave.exe", 2: "obs64.exe", 3: "OBS64.EXE", 4: "obs64.exe"}

    def enumerate_windows(callback: Any, arg: int) -> None:
        for hwnd in titles:
            if not callback(hwnd, arg):
                break

    user32 = Mock()
    user32.EnumWindows.side_effect = enumerate_windows
    user32.IsWindowVisible.side_effect = lambda hwnd: hwnd != 2
    result = windows_apps.find_matching_window(user32, query, titles.__getitem__, processes.__getitem__)
    assert result == expected


def test_dpi_setup_retries_after_failure_and_checks_context(monkeypatch: pytest.MonkeyPatch) -> None:
    dll = Mock()
    monkeypatch.setattr(windows_apps, "sys", Mock(platform="win32"))
    monkeypatch.setattr(ctypes, "windll", dll, raising=False)
    monkeypatch.setattr(windows_apps, "_WIN_DPI_AWARE_DONE", False)
    dll.user32.GetAwarenessFromDpiAwarenessContext.return_value = 0
    dll.user32.SetProcessDpiAwarenessContext.return_value = 0
    dll.shcore.SetProcessDpiAwareness.return_value = -1
    dll.user32.SetProcessDPIAware.return_value = 0
    assert not windows_apps.ensure_windows_dpi_aware()
    assert not windows_apps.ensure_windows_dpi_aware()
    assert dll.user32.SetProcessDpiAwarenessContext.call_count == 2
    dll.user32.GetAwarenessFromDpiAwarenessContext.return_value = 2
    assert windows_apps.ensure_windows_dpi_aware()
    assert dll.user32.SetProcessDpiAwarenessContext.call_count == 2


def _set_rect(rect: Any, coords: tuple[int, int, int, int]) -> None:
    rect.left, rect.top, rect.right, rect.bottom = coords


@pytest.fixture
def win32(monkeypatch: pytest.MonkeyPatch) -> tuple[_LazyWin32Backend, Mock]:
    user32 = Mock()
    user32.MonitorFromWindow.return_value = 0x100000001
    user32.IsZoomed.return_value = user32.IsIconic.return_value = False
    user32.ShowWindow.return_value = 0  # Previous visibility, not command success.

    def monitor_info(handle: int, ptr: Any) -> int:
        assert handle == user32.MonitorFromWindow.return_value
        assert ptr._obj.cbSize == ctypes.sizeof(ptr._obj)
        _set_rect(ptr._obj.rcMonitor, (-1920, -1080, 0, 0))
        _set_rect(ptr._obj.rcWork, (-1879, -1050, 0, -40))
        return 1

    user32.GetMonitorInfoW.side_effect = monitor_info
    backend = _LazyWin32Backend()
    monkeypatch.setattr(backend, "_user32", lambda: user32)
    return backend, user32


def test_tiles_split_signed_work_area_without_losing_a_pixel(
    win32: tuple[_LazyWin32Backend, Mock],
) -> None:
    backend, user32 = win32
    user32.IsZoomed.return_value = True
    assert backend.move_window_tile(42, "left")
    user32.MonitorFromWindow.assert_called_once_with(42, 2)
    user32.ShowWindow.assert_called_once_with(42, SW_RESTORE)
    user32.MoveWindow.assert_called_once_with(42, -1879, -1050, 939, 1010, True)
    user32.IsZoomed.return_value = False
    assert backend.move_window_tile(42, "right")
    user32.MoveWindow.assert_called_with(42, -940, -1050, 940, 1010, True)
    user32.GetSystemMetrics.assert_not_called()


def test_tile_falls_back_to_primary_work_area(win32: tuple[_LazyWin32Backend, Mock]) -> None:
    backend, user32 = win32
    user32.GetMonitorInfoW.side_effect = OSError("monitor disappeared")

    def primary_area(action: int, unused: int, ptr: Any, flags: int) -> int:
        assert (action, unused, flags) == (0x30, 0, 0)
        _set_rect(ptr._obj, (40, 20, 1920, 1080))
        return 1

    user32.SystemParametersInfoW.side_effect = primary_area
    assert backend.move_window_tile(42, "right")
    user32.MoveWindow.assert_called_once_with(42, 980, 20, 940, 1060, True)


def test_tile_uses_screen_metrics_only_as_last_resort(win32: tuple[_LazyWin32Backend, Mock]) -> None:
    backend, user32 = win32
    user32.MonitorFromWindow.return_value = 0
    user32.SystemParametersInfoW.return_value = 0
    user32.GetSystemMetrics.side_effect = [1920, 1080]
    assert backend.move_window_tile(42, "left")
    user32.GetMonitorInfoW.assert_not_called()
    user32.MoveWindow.assert_called_once_with(42, 0, 0, 960, 1080, True)


def test_maximize_checks_target_monitor_and_preserves_restore_rect(
    win32: tuple[_LazyWin32Backend, Mock],
) -> None:
    backend, user32 = win32
    user32.IsZoomed.return_value = True
    rect = (-1887, -1058, 8, -32)

    def window_rect(hwnd: int, ptr: Any) -> int:
        assert hwnd == 42
        _set_rect(ptr._obj, rect)
        return 1

    user32.GetWindowRect.side_effect = window_rect
    assert backend.show_window(42, SW_MAXIMIZE)
    user32.MonitorFromWindow.assert_called_once_with(42, 2)
    user32.GetMonitorInfoW.assert_called_once()
    user32.ShowWindow.assert_called_once_with(42, SW_MAXIMIZE)
    user32.MoveWindow.assert_not_called()
    rect = (0, 0, 1920, 1080)
    assert not backend.show_window(42, SW_MAXIMIZE)


@pytest.mark.parametrize("scale", [0.75, 1.0, 1.5, 2.0])
def test_negative_origin_and_cropped_pixel_round_trip(scale: float) -> None:
    bounds = ScreenRect(x=-1920, y=-200, width=1280, height=960, display_scale=scale)
    image = Image.new("RGB", (round(bounds.width * scale), round(bounds.height * scale)))
    for boxes in ((), ((-1920, -200, 12, 12),)):
        _, tx = build_foveated_crop(image, boxes, window_bounds=bounds)
        assert (tx.window_origin_x, tx.window_origin_y) == (-1920, -200)
        corner = unmap_normalized_point(1000 * tx.pad_x / 448, 1000 * tx.pad_y / 448, tx)
        assert math.dist((corner.x, corner.y), (-1920, -200)) < 2

    bounds = bounds.model_copy(update={"x": -2560, "y": -680})
    image.putpixel((round(640 * scale), round(480 * scale)), (255, 0, 255))
    canvas, tx = build_foveated_crop(image, ((-1930, -210, 20, 20),), window_bounds=bounds)
    marker = canvas.getbbox()
    assert marker is not None
    nx, ny = (round(1000 * value / tx.canvas_size) for value in marker[:2])
    point = unmap_normalized_point(nx, ny, tx)
    assert math.dist((point.x, point.y), (-1920, -200)) < 2


def test_visual_parser_accepts_complete_object_and_batch() -> None:
    assert _parse_visual_steps_json('  {"action":"wait"}\n')[0].action == "wait"
    steps = _parse_visual_steps_json('[{"xy":[125,300]},{"action":"press","text":"enter"}]')
    assert [step.action for step in steps] == ["click", "press"]
    assert (steps[0].x, steps[0].y) == (125, 300)


@pytest.mark.parametrize("raw", [
    'prefix {"action":"done"}',
    '{"action":"done"} trailing garbage',
    '[{"action":"wait"}] {"action":"done"}',
    '[null,{"action":"press","text":"enter"}]',
    '[{"action":"wait"},42]',
    '[{"action":"wait"},{"action":"unknown"}]',
    '[{"action":"wait"},{"m":null}]',
    '[{"action":"wait"},',
    '{"action":"wait","action":"done"}',
    '{"action":"wait","submit":NaN}',
    json.dumps([{"action": "wait"}] * 5),
    "[]",
])
def test_visual_parser_rejects_entire_malformed_response(raw: str) -> None:
    with pytest.raises(ValueError):
        _parse_visual_steps_json(raw)


def test_visual_parser_hides_secrets_in_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "synthetic-" + "z" * 60
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    for raw in (
        " " + "x" * 120 + secret,
        '{"action":"done"} ' + secret,
        json.dumps([{"action": "wait"}, {"action": secret}]),
        json.dumps({"m": secret}),
    ):
        with pytest.raises(ValueError) as caught:
            _parse_visual_steps_json(raw)
        assert "synthetic-" not in "".join(traceback.format_exception(caught.value))
