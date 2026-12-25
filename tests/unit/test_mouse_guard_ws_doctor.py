"""Unit tests for Phase 4 Worker 3: mouse_guard, ws_server, and doctor."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import websockets.asyncio.client as ws_client
from websockets.exceptions import ConnectionClosedError

from opendive_daemon.doctor import recommend_profile, run_doctor
from opendive_daemon.ws_server import (
    WS_CLOSE_UNAUTHORIZED,
    LoopbackWsServer,
    start_stdin_eof_watcher,
)
from opendive_mcp.mouse_guard import (
    CG_EVENT_SOURCE_STATE_PRIVATE,
    CG_EVENT_TAP_OPTION_LISTEN_ONLY,
    LLMHF_INJECTED,
    OPENDIVE_SYNTHETIC_EVENT_TAG,
    KeyEventSample,
    MouseEventSample,
    PhysicalOverrideGuard,
    check_macos_accessibility,
    check_macos_input_monitoring,
    check_macos_screen_recording,
    configure_macos_synthetic_event_source,
    is_windows_injected_mouse_flags,
    macos_synthetic_event_source_config,
)
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    ClientEvent,
    DaemonState,
    StateChangedEvent,
    TriggerSource,
    TypedCommandEvent,
    WsEnvelope,
)


def test_mouse_guard_ignores_synthetic_tag_and_injected_flags() -> None:
    aborts: list[str] = []
    guard = PhysicalOverrideGuard(on_abort=aborts.append, mouse_override_px=40)
    guard.activate(anchor=(100.0, 100.0))

    assert OPENDIVE_SYNTHETIC_EVENT_TAG == 0x4F444956
    assert is_windows_injected_mouse_flags(LLMHF_INJECTED) is True
    assert is_windows_injected_mouse_flags(0) is False

    # macOS synthetic magic tag ("ODIV") - 500 px jump must NEVER self-abort
    assert (
        guard.handle_mouse_event(
            MouseEventSample(
                x=600.0, y=100.0, timestamp_ms=10.0,
                is_injected=False, event_source_user_data=OPENDIVE_SYNTHETIC_EVENT_TAG,
                source_state_id=0,
            )
        )
        is False
    )
    # Windows WH_MOUSE_LL LLMHF_INJECTED bit 0
    assert (
        guard.handle_mouse_event(
            MouseEventSample(
                x=700.0, y=500.0, timestamp_ms=20.0,
                is_injected=is_windows_injected_mouse_flags(LLMHF_INJECTED),
            )
        )
        is False
    )
    # macOS synthetic private event source state (-1)
    assert (
        guard.handle_mouse_event(
            MouseEventSample(
                x=900.0, y=900.0, timestamp_ms=30.0,
                is_injected=False, event_source_user_data=0,
                source_state_id=CG_EVENT_SOURCE_STATE_PRIVATE,
            )
        )
        is False
    )
    assert aborts == []
    assert guard.ignored_synthetic_count == 3
    assert guard.active is True


def test_mouse_guard_triggers_physical_override_under_150ms_only_when_active() -> None:
    aborts: list[str] = []
    guard = PhysicalOverrideGuard(on_abort=aborts.append, mouse_override_px=40)

    # Inactive -> large physical move must be ignored
    assert guard.handle_mouse_event(MouseEventSample(x=0.0, y=0.0, timestamp_ms=1.0)) is False
    assert guard.handle_mouse_event(MouseEventSample(x=500.0, y=0.0, timestamp_ms=2.0)) is False
    assert aborts == []

    # Active -> <= 40 px does not abort, > 40 px aborts in < 150 ms
    guard.activate()
    assert guard.handle_mouse_event(MouseEventSample(x=100.0, y=100.0, timestamp_ms=10.0)) is False
    assert guard.handle_mouse_event(MouseEventSample(x=140.0, y=100.0, timestamp_ms=15.0)) is False
    assert aborts == []

    t0 = time.perf_counter()
    fired = guard.handle_mouse_event(MouseEventSample(x=141.0, y=100.0, timestamp_ms=20.0))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert fired is True
    assert aborts == ["mouse_override"]
    assert elapsed_ms < 150.0
    assert guard.last_trigger_latency_ms is not None and guard.last_trigger_latency_ms < 150.0
    assert guard.active is False


def test_mouse_guard_passive_double_esc() -> None:
    aborts: list[str] = []
    guard = PhysicalOverrideGuard(on_abort=aborts.append, double_esc_window_ms=400)
    assert guard.tap_option == CG_EVENT_TAP_OPTION_LISTEN_ONLY

    # Inactive -> ignored
    assert guard.handle_key_event(KeyEventSample(keycode=53, timestamp_ms=100.0)) is False
    assert guard.handle_key_event(KeyEventSample(keycode=53, timestamp_ms=200.0)) is False
    assert aborts == []

    guard.activate()
    # Non-Esc & injected Esc are ignored
    assert guard.handle_key_event(KeyEventSample(keycode=12, timestamp_ms=300.0)) is False
    assert guard.handle_key_event(KeyEventSample(keycode=53, timestamp_ms=320.0, is_injected=True)) is False
    # Two Esc presses outside 400 ms window do not abort
    assert guard.handle_key_event(KeyEventSample(keycode=53, timestamp_ms=500.0)) is False
    assert guard.handle_key_event(KeyEventSample(keycode=53, timestamp_ms=950.0)) is False
    assert aborts == []
    # Second press within 400 ms triggers double_esc
    assert guard.handle_key_event(KeyEventSample(keycode=53, timestamp_ms=1200.0)) is True
    assert aborts == ["double_esc"]


def test_macos_tcc_and_suppression_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = macos_synthetic_event_source_config()
    assert cfg["local_events_suppression_interval_s"] == 0.0
    assert cfg["event_source_user_data"] == OPENDIVE_SYNTHETIC_EVENT_TAG
    assert cfg["event_source_user_data_ascii"] == "ODIV"
    assert cfg["tap_option"] == "kCGEventTapOptionListenOnly"
    assert configure_macos_synthetic_event_source(None)["applied"] is False

    if sys.platform == "darwin":
        assert isinstance(check_macos_input_monitoring(), bool)
        assert isinstance(check_macos_accessibility(), bool)
        assert isinstance(check_macos_screen_recording(), bool)

    monkeypatch.setattr(sys, "platform", "linux")
    assert check_macos_input_monitoring() is None
    assert check_macos_accessibility() is None
    assert check_macos_screen_recording() is None


@pytest.mark.parametrize("bad_host", ["0.0.0.0", "192.168.1.10", "::", "localhost"])
def test_ws_server_rejects_non_loopback_host(bad_host: str) -> None:
    with pytest.raises(ValueError, match=r"127\.0\.0\.1"):
        LoopbackWsServer(host=bad_host, port=0)


async def test_ws_server_auth_and_strict_envelope_roundtrip() -> None:
    received: list[ClientEvent] = []
    event_arrived = asyncio.Event()

    def _on_client(event: ClientEvent) -> None:
        received.append(event)
        event_arrived.set()

    async with LoopbackWsServer(host="127.0.0.1", port=0, on_client_event=_on_client) as server:
        assert server.host == "127.0.0.1"
        assert server.port > 0
        assert len(server.token) >= 32

        # Missing bearer token -> closed with 4401
        async with ws_client.connect(server.url) as unauth_ws:
            with pytest.raises(ConnectionClosedError) as exc_info:
                await unauth_ws.recv()
            assert exc_info.value.rcvd is not None
            assert exc_info.value.rcvd.code == WS_CLOSE_UNAUTHORIZED

        # Wrong bearer token -> closed with 4401
        async with ws_client.connect(f"{server.url}/?token=wrong-token") as bad_ws:
            with pytest.raises(ConnectionClosedError) as exc_info:
                await bad_ws.recv()
            assert exc_info.value.rcvd is not None
            assert exc_info.value.rcvd.code == WS_CLOSE_UNAUTHORIZED

        # Valid Authorization header -> round-trip StateChanged + TypedCommand + malformed rejection
        headers = {"Authorization": f"Bearer {server.token}"}
        async with ws_client.connect(server.url, additional_headers=headers) as client:
            for _ in range(20):
                if server.client_count == 1:
                    break
                await asyncio.sleep(0.01)
            assert server.client_count == 1

            state_evt = StateChangedEvent(
                state=DaemonState.EXECUTING,
                previous_state=DaemonState.ROUTING,
                reason="tier0_match",
                trigger_source=TriggerSource.TYPED,
            )
            sent_env = await server.broadcast(state_evt)
            parsed_in = WsEnvelope.model_validate_json(
                await asyncio.wait_for(client.recv(), timeout=1.0)
            )
            assert parsed_in.protocol_version == "1.0"
            assert parsed_in.seq == sent_env.seq
            assert isinstance(parsed_in.event, StateChangedEvent)
            assert parsed_in.event.state == DaemonState.EXECUTING

            # Malformed JSON and extra-field envelope rejected cleanly without crashing
            await client.send("{not valid json")
            await client.send(
                json.dumps(
                    {
                        "protocol_version": "1.0",
                        "seq": 1,
                        "timestamp_ms": 1,
                        "extra_bad_field": True,
                        "event": {"type": "typed_command", "text": "hi", "source": "hud_pill"},
                    }
                )
            )
            outbound = WsEnvelope(
                seq=2,
                timestamp_ms=int(time.time() * 1000),
                event=TypedCommandEvent(text="open safari", source="hud_pill"),
            )
            await client.send(outbound.model_dump_json())
            await asyncio.wait_for(event_arrived.wait(), timeout=1.0)
            assert len(received) == 1
            assert isinstance(received[0], TypedCommandEvent)
            assert received[0].text == "open safari"
            assert server.malformed_count == 2

        # Query param ?token=<token> also accepted for Tauri/WebView clients
        async with ws_client.connect(f"{server.url}/?token={server.token}") as q_client:
            for _ in range(20):
                if server.client_count == 1:
                    break
                await asyncio.sleep(0.01)
            env2 = await server.broadcast(
                StateChangedEvent(
                    state=DaemonState.IDLE, previous_state=DaemonState.EXECUTING, reason="done"
                )
            )
            parsed2 = WsEnvelope.model_validate_json(
                await asyncio.wait_for(q_client.recv(), timeout=1.0)
            )
            assert parsed2.seq > sent_env.seq
            assert parsed2.seq == env2.seq


async def test_ws_server_stdin_eof_watchdog_shuts_down_under_500ms() -> None:
    r_fd, w_fd = os.pipe()
    r_stream = os.fdopen(r_fd, "rb", buffering=0)
    eof_fired = asyncio.Event()
    server = LoopbackWsServer(host="127.0.0.1", port=0)
    await server.start(watch_stdin=True, stdin_stream=r_stream, on_stdin_eof=eof_fired.set)
    try:
        assert server.running is True
        t0 = time.perf_counter()
        os.close(w_fd)
        w_fd = -1
        await asyncio.wait_for(eof_fired.wait(), timeout=0.5)
        for _ in range(50):
            if not server.running:
                break
            await asyncio.sleep(0.005)
        assert (time.perf_counter() - t0) * 1000.0 < 500.0
        assert server.running is False
    finally:
        if w_fd != -1:
            os.close(w_fd)
        r_stream.close()
        await server.stop()


def test_start_stdin_eof_watcher_standalone_pipe() -> None:
    r_fd, w_fd = os.pipe()
    r_stream = os.fdopen(r_fd, "rb", buffering=0)
    triggered = False

    def _on_eof() -> None:
        nonlocal triggered
        triggered = True

    watcher = start_stdin_eof_watcher(_on_eof, stream=r_stream, loop=None, poll_interval_s=0.01)
    try:
        t0 = time.perf_counter()
        os.close(w_fd)
        w_fd = -1
        deadline = time.perf_counter() + 0.5
        while not triggered and time.perf_counter() < deadline:
            time.sleep(0.005)
        assert triggered is True
        assert watcher.eof_detected is True
        assert (time.perf_counter() - t0) * 1000.0 < 500.0
    finally:
        watcher.stop()
        if w_fd != -1:
            os.close(w_fd)
        r_stream.close()


def _base_overrides(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "yamnet_wave15600.onnx").write_bytes(b"stub")
    overrides: dict[str, Any] = {
        "platform": "darwin",
        "arch": "arm64",
        "python_version": "3.12.8",
        "total_ram_gb": 8.0,
        "installed_packages": [("pydantic", "2.10.0", "MIT")],
        "tcc": {"accessibility": True, "screen_recording": True, "input_monitoring": True},
        "audio_devices": [
            {"name": "MacBook Pro Microphone", "max_input_channels": 1, "transport": "bltn", "is_default_input": True}
        ],
        "models_dir": models_dir,
        "binaries": {"ocu": "/usr/local/bin/ocu", "npx": "/usr/local/bin/npx", "node": "/usr/local/bin/node", "llama-server": "/usr/local/bin/llama-server", "ollama": None},
        "local_llm_reachable": {"llama-server": False, "ollama": False},
    }
    overrides.update(extra)
    return overrides


def test_doctor_profile_recommendations_8gb_vs_24gb(tmp_path: Path) -> None:
    assert recommend_profile(8.0) == "free_hybrid"
    assert recommend_profile(8.0, offline=True) == "local_8gb"
    assert recommend_profile(24.0) == "local_16gb"

    report_8 = run_doctor(OpenDiveConfig(), probe_overrides=_base_overrides(tmp_path, total_ram_gb=8.0))
    assert report_8.recommended_profile == "free_hybrid"
    assert "local_8gb" in report_8.profile_rationale
    assert report_8.ok is True

    report_24 = run_doctor(OpenDiveConfig(), probe_overrides=_base_overrides(tmp_path, total_ram_gb=24.0))
    assert report_24.recommended_profile == "local_16gb"
    assert "paid_hybrid" in report_24.profile_rationale
    assert report_24.ok is True


def test_doctor_missing_tcc_input_monitoring_bluetooth_hfp_and_json_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "env_cache"))
    overrides = _base_overrides(
        tmp_path,
        tcc={"accessibility": True, "screen_recording": True, "input_monitoring": False},
        audio_devices=[
            {"name": "AirPods Pro Hands-Free", "max_input_channels": 1, "transport": "blue", "is_default_input": True}
        ],
    )
    overrides.pop("models_dir")  # Exercise OPENDIVE_CACHE_DIR without touching real HOME

    report = run_doctor(OpenDiveConfig(), probe_overrides=overrides)
    input_mon = report.get_check("tcc_input_monitoring")
    assert input_mon is not None and input_mon.status == "warn"
    assert "Input Monitoring" in (input_mon.remediation or "")

    audio_chk = report.get_check("audio_input")
    assert audio_chk is not None and audio_chk.status == "warn"
    assert "Bluetooth HFP" in audio_chk.summary

    models_chk = report.get_check("models_cache")
    assert models_chk is not None and str(tmp_path / "env_cache") in models_chk.details["models_dir"]

    roundtrip = json.loads(json.dumps(report.to_dict()))
    assert roundtrip["recommended_profile"] == "free_hybrid"
    assert roundtrip["has_warnings"] is True
    assert any(c["name"] == "tcc_input_monitoring" and c["status"] == "warn" for c in roundtrip["checks"])

    text = report.format_text()
    assert "OpenDive Doctor Preflight" in text
    assert "[WARN] tcc_input_monitoring:" in text
    assert "Recommended profile: free_hybrid" in text


def test_doctor_fails_on_forbidden_dependency_or_moonshine_onnx(tmp_path: Path) -> None:
    overrides = _base_overrides(tmp_path, installed_packages=[("torch", "2.6.0", "BSD-3-Clause")])
    moonshine_dir = Path(overrides["models_dir"]) / "moonshine" / "small"
    moonshine_dir.mkdir(parents=True, exist_ok=True)
    (moonshine_dir / "bad.onnx").write_bytes(b"bad")

    report = run_doctor(OpenDiveConfig(), probe_overrides=overrides)
    assert report.ok is False
    lic_chk = report.get_check("python_and_licenses")
    models_chk = report.get_check("models_cache")
    assert lic_chk is not None and lic_chk.status == "fail"
    assert models_chk is not None and models_chk.status == "fail"


def test_windows_ll_hook_samples_and_synthetic_reanchor_prevent_self_abort() -> None:
    from opendive_mcp.mouse_guard import LLKHF_INJECTED, LLMHF_LOWER_IL_INJECTED
    from opendive_mcp.mouse_hook import (
        VK_ESCAPE,
        WM_KEYDOWN,
        WM_MOUSEMOVE,
        key_sample_from_win32_ll,
        mouse_sample_from_win32_ll,
    )

    aborts: list[str] = []
    guard = PhysicalOverrideGuard(on_abort=aborts.append, mouse_override_px=40)
    guard.activate()

    # Initial physical mouse sample at (100, 100) establishes anchor.
    s0 = mouse_sample_from_win32_ll(wparam=WM_MOUSEMOVE, x=100, y=100, flags=0, extra_info=0, timestamp_ms=10.0)
    assert s0 is not None and s0.is_injected is False
    assert guard.handle_mouse_event(s0) is False

    # OpenDive moves/clicks far away at (1200, 700) via injected event (LLMHF_INJECTED + tag).
    # Must NOT self-abort AND must re-anchor so a tiny 3 px sensor jitter at (1203, 700) does NOT abort!
    syn_move = mouse_sample_from_win32_ll(
        wparam=WM_MOUSEMOVE, x=1200, y=700, flags=LLMHF_INJECTED,
        extra_info=OPENDIVE_SYNTHETIC_EVENT_TAG, timestamp_ms=20.0,
    )
    syn_click = mouse_sample_from_win32_ll(
        wparam=0x0201, x=1200, y=700, flags=LLMHF_LOWER_IL_INJECTED,
        extra_info=OPENDIVE_SYNTHETIC_EVENT_TAG, timestamp_ms=25.0,
    )
    assert syn_move is not None and syn_move.is_injected is True
    assert syn_click is not None and syn_click.is_injected is True
    assert guard.handle_mouse_event(syn_move) is False
    assert guard.handle_mouse_event(syn_click) is False
    assert guard.ignored_synthetic_count == 2

    # Tiny physical mouse jitter (3 px) after synthetic jump must NOT trigger mouse_override.
    jitter = mouse_sample_from_win32_ll(wparam=WM_MOUSEMOVE, x=1203, y=700, flags=0, extra_info=0, timestamp_ms=35.0)
    assert jitter is not None and guard.handle_mouse_event(jitter) is False
    assert aborts == []

    # After a >350 ms idle gap (e.g. silent SetCursorPos by external tool), a 1 px jitter re-anchors instead of aborting.
    post_gap = mouse_sample_from_win32_ll(wparam=WM_MOUSEMOVE, x=300, y=300, flags=0, extra_info=0, timestamp_ms=500.0)
    assert post_gap is not None and guard.handle_mouse_event(post_gap) is False
    assert aborts == []

    # Real physical drag > 40 px from the re-anchored point triggers mouse_override immediately.
    drag = mouse_sample_from_win32_ll(wparam=WM_MOUSEMOVE, x=360, y=300, flags=0, extra_info=0, timestamp_ms=512.0)
    assert drag is not None and guard.handle_mouse_event(drag) is True
    assert aborts == ["mouse_override"]

    # Assistive tolerance drops physical WM_MOUSEMOVE; key_sample filters non-Esc & flags injected Esc.
    assert mouse_sample_from_win32_ll(
        wparam=WM_MOUSEMOVE, x=10, y=10, flags=0, extra_info=0, timestamp_ms=600.0, assistive_pointer_tolerance=True
    ) is None
    assert key_sample_from_win32_ll(wparam=WM_KEYDOWN, vk_code=0x41, flags=0, timestamp_ms=600.0) is None
    k_inj = key_sample_from_win32_ll(wparam=WM_KEYDOWN, vk_code=VK_ESCAPE, flags=LLKHF_INJECTED, timestamp_ms=610.0)
    k_real = key_sample_from_win32_ll(wparam=WM_KEYDOWN, vk_code=VK_ESCAPE, flags=0, timestamp_ms=620.0)
    assert k_inj is not None and k_inj.is_injected is True
    assert k_real is not None and k_real.is_injected is False
