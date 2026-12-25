"""Unit tests for Wave 2B OS Adapters & Audio Engine P0/P1 fixes (F01, F02, F04, F05, F06, F08, F09)."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from opendive_audio.duplex_stream import AudioDeviceInfo, DuplexAudioStream
from opendive_audio.feedback import KOKORO_SAMPLE_RATE, TARGET_SAMPLE_RATE, LazyKokoroTts
from opendive_audio.finalizer_worker import build_detached_finalize_fn
from opendive_audio.micro_acks import MicroAckPlayer
from opendive_audio.speech_branch import SpeechBranch
from opendive_audio.warm_stt import HybridStreamingTranscriber, WarmWhisperServerTranscriber
from opendive_audio.whisper_stt import WhisperCppTranscriber
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.human_tone import create_runtime_micro_acks, handle_micro_ack_event
from opendive_mcp.mouse_guard import MouseEventSample, PhysicalOverrideGuard
from opendive_os import smooth_pointer as sp
from opendive_os import windows_apps
from opendive_os.macos_input import OPENDIVE_EVENT_TAG
from opendive_os.windows import WindowsAdapter
from opendive_protocol import events as ev
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import DaemonState

ROOT = Path(__file__).resolve().parents[2]


def test_f01_normalize_queries_rank_and_open_app_reuses_existing_lnk(tmp_path: Path) -> None:
    lnk = tmp_path / "OBS Studio (64bit).lnk"
    lnk.write_bytes(b"lnk")

    win_path = r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\OBS Studio\OBS Studio (64bit).lnk"
    queries = windows_apps.normalize_app_window_queries(win_path)
    assert queries[0] == "OBS Studio" and "OBS Studio (64bit)" in queries
    assert windows_apps._window_match_rank("OBS Studio (64bit)", "OBS 30.2 - Profile", "obs64.exe") == 4

    for focus_ok in (True, False):
        launched: list[str] = []
        focus_calls: list[int] = []
        win32 = SimpleNamespace(
            find_window=lambda q: 42 if q == "OBS Studio" else None,
            set_foreground_window=lambda hwnd, fc=focus_calls, ok=focus_ok: (fc.append(hwnd), ok)[1],
        )
        adapter = WindowsAdapter(startfile_fn=launched.append, win32_backend=win32, app_dirs=[])  # type: ignore[arg-type]
        res = adapter.open_app(str(lnk))
        assert res.ok is True and res.data["hwnd"] == 42 and res.data["reused"] is True
        assert focus_calls == [42] and launched == []


def test_f01_force_foreground_window_uses_restore_and_attach_thread_fallback() -> None:
    calls: list[tuple[Any, ...]] = []
    attempts = [0]

    def set_fg(hwnd: int) -> int:
        attempts[0] += 1
        calls.append(("SetForegroundWindow", hwnd))
        return 1 if attempts[0] >= 2 else 0

    user32 = SimpleNamespace(
        IsIconic=lambda _h: 1,
        ShowWindow=lambda h, cmd: (calls.append(("ShowWindow", h, cmd)), 1)[1],
        SetForegroundWindow=set_fg,
        GetForegroundWindow=lambda: 99,
        GetWindowThreadProcessId=lambda h, _p: 500 if h == 99 else 600,
        AttachThreadInput=lambda a, b, attach: (calls.append(("AttachThreadInput", a, b, attach)), 1)[1],
        BringWindowToTop=lambda h: (calls.append(("BringWindowToTop", h)), 1)[1],
    )
    kernel32 = SimpleNamespace(GetCurrentThreadId=lambda: 700)
    assert windows_apps.force_foreground_window(user32, 42, kernel32=kernel32) is True
    assert ("ShowWindow", 42, 9) in calls
    assert ("AttachThreadInput", 700, 500, True) in calls
    assert ("BringWindowToTop", 42) in calls
    assert ("AttachThreadInput", 700, 500, False) in calls


class _DummyStreamHandle:
    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def close(self) -> None:
        return None


class _CountingTranscriber:
    def __init__(self) -> None:
        self.samples: list[np.ndarray] = []
        self.last_finalized_samples = 0

    def set_keyterms(self, terms: Any) -> None:
        _ = terms

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        _ = sample_rate
        self.samples.append(np.asarray(chunk, dtype=np.float32).copy())

    def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
        self.last_finalized_samples = int(samples.size)
        return (f"samples:{samples.size}", 1.0)

    def finalize_stream(self) -> tuple[str, float]:
        total = int(sum(c.size for c in self.samples))
        self.last_finalized_samples = total
        self.samples.clear()
        return (f"samples:{total}", 1.0)

    def stop(self) -> None:
        self.samples.clear()


def test_f02_duplex_drain_clear_ptt_tail_drain_and_file_size() -> None:
    duplex_path = ROOT / "packages/audio_engine/src/opendive_audio/duplex_stream.py"
    assert sum(1 for _ in duplex_path.open("r", encoding="utf-8")) <= 360
    runner_src = (ROOT / "packages/daemon/src/opendive_daemon/runner.py").read_text(encoding="utf-8")
    assert "asyncio.to_thread(audio_runner_ref[0].handle_voice_trigger" in runner_src

    devs = [AudioDeviceInfo(0, "Built-in Mic", 1, 1, 16000.0, transport="bltn")]
    stream = DuplexAudioStream(
        stream_factory=lambda *_a: _DummyStreamHandle(),
        device_query=lambda: devs,
        auto_watchdog_thread=False,
    )
    stream.start()
    cfg = OpenDiveConfig()
    daemon = HeadlessDaemon(config=cfg, dry_run=True)
    tr = _CountingTranscriber()
    branch = SpeechBranch(cfg.audio, transcriber=tr, enable_noise_escape=False)
    runner = AudioPipelineRunner(daemon, stream=stream, speech_branch=branch, enable_earcons=False, async_finalize=False)

    runner.handle_voice_trigger("arm")
    tone = np.full(160, 4000, dtype=np.int16)
    zero = np.zeros(160, dtype=np.int16)
    for _ in range(15):
        runner.process_frame_pair(tone, zero)
    for _ in range(5):
        stream._frame_queue.put((tone.copy(), zero.copy()))

    runner.handle_voice_trigger("ptt_release")
    runner._dispatch_executor.shutdown(wait=True)
    assert tr.last_finalized_samples == 3072
    assert stream.drain_frames() == []

    stream.start()
    stream._frame_queue.put((tone.copy(), zero.copy()))
    stream.stop()
    assert stream.drain_frames() == []
    runner.stop()


def test_f02_speech_branch_concurrent_process_and_finalize_is_thread_safe() -> None:
    branch = SpeechBranch(transcriber=_CountingTranscriber(), enable_noise_escape=False, silence_chunks_for_turn_check=999)
    frame = np.full(160, 3000, dtype=np.int16)
    errors: list[Exception] = []
    done = threading.Event()

    def producer() -> None:
        try:
            for _ in range(120):
                branch.process_frame(frame, DaemonState.ARMED, raw_frame_160=frame)
        except Exception as exc:
            errors.append(exc)
        finally:
            done.set()

    def finalizer() -> None:
        try:
            while not done.is_set():
                branch.force_finalize()
                branch.reset()
        except Exception as exc:
            errors.append(exc)

    t1, t2 = threading.Thread(target=producer), threading.Thread(target=finalizer)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert errors == []


def test_f04_virtual_desktop_norm_and_atomic_send_input_without_false_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    monkeypatch.delenv("OPENDIVE_INSTANT_POINTER", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr("opendive_os.smooth_pointer.time.sleep", lambda _s: None)

    assert sp.normalize_virtual_desktop_coords(0, 0, 0, 0, 1920, 1080) == (0, 0)
    assert sp.normalize_virtual_desktop_coords(1919, 1079, 0, 0, 1920, 1080) == (65535, 65535)
    assert sp.normalize_virtual_desktop_coords(-1920, 0, -1920, 0, 3840, 1080) == (0, 0)
    assert sp.normalize_virtual_desktop_coords(0, 540, -1920, 0, 3840, 1080)[0] in range(32760, 32785)
    assert sp.normalize_virtual_desktop_coords(1919, 1079, -1920, 0, 3840, 1080) == (65535, 65535)

    vrect = (-1920, 0, 3840, 1080)
    cur_pos = [-1500, 200]
    sent_moves: list[tuple[int, int, int, int]] = []
    mouse_ev_flags: list[int] = []
    set_cursor_calls: list[tuple[int, int]] = []
    aborts: list[str] = []
    guard = PhysicalOverrideGuard(on_abort=aborts.append, mouse_override_px=40.0)
    guard.activate(anchor=(float(cur_pos[0]), float(cur_pos[1])))
    tick_ms = [1000.0]

    def fake_send_input(count: int, inp_ptr: Any, size: int) -> int:
        assert count == 1 and size > 0
        inp = inp_ptr._obj
        assert inp.type == sp.INPUT_MOUSE
        sent_moves.append((inp.mi.dx, inp.mi.dy, inp.mi.dwFlags, inp.mi.dwExtraInfo))
        px = round(vrect[0] + inp.mi.dx * (vrect[2] - 1) / 65535.0)
        py = round(vrect[1] + inp.mi.dy * (vrect[3] - 1) / 65535.0)
        cur_pos[0], cur_pos[1] = px, py
        tick_ms[0] += 12.0
        guard.handle_mouse_event(
            MouseEventSample(float(px), float(py), timestamp_ms=tick_ms[0], is_injected=True, event_source_user_data=inp.mi.dwExtraInfo)
        )
        guard.handle_mouse_event(
            MouseEventSample(float(px + 1), float(py), timestamp_ms=tick_ms[0] + 1.0, is_injected=False, event_source_user_data=0)
        )
        return 1

    def fake_get_pos(pt_ref: Any) -> int:
        pt_ref._obj.x, pt_ref._obj.y = cur_pos[0], cur_pos[1]
        return 1

    metrics = {76: vrect[0], 77: vrect[1], 78: vrect[2], 79: vrect[3], 0: 1920, 1: 1080}
    u32 = SimpleNamespace(
        SendInput=fake_send_input,
        GetSystemMetrics=lambda k: metrics[k],
        GetCursorPos=fake_get_pos,
        SetCursorPos=lambda x, y: (set_cursor_calls.append((x, y)), 1)[1],
        mouse_event=lambda flag, *_a: mouse_ev_flags.append(flag),
    )

    sp.glide_cursor_windows(-400, 600, dpi_fn=lambda: None, user32=u32)
    assert len(sent_moves) >= 12 and set_cursor_calls == [] and mouse_ev_flags == []
    assert all(flags == sp.MOUSEEVENTF_ABS_VIRTUAL_MOVE for _, _, flags, _ in sent_moves)
    assert all(tag == OPENDIVE_EVENT_TAG for _, _, _, tag in sent_moves)
    assert aborts == []

    sent_moves.clear()
    ok, _ = sp.drag_between_windows(-400, 600, 200, 620, dpi_fn=lambda: None, user32=u32)
    assert ok is True and set_cursor_calls == [] and mouse_ev_flags == [0x0002, 0x0004] and len(sent_moves) >= 12


def test_f05_warm_stt_close_kills_process_group_on_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    tr = WarmWhisperServerTranscriber(base_url="http://127.0.0.1:18080")
    proc = Mock(pid=4242)
    proc.poll.return_value = None
    proc.wait.side_effect = subprocess.TimeoutExpired(cmd="whisper-server", timeout=1.0)
    tr._proc = proc

    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(os, "getpgid", lambda pid: pid + 100, raising=False)
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: killed.append((pgid, sig)), raising=False)

    tr.close()
    assert killed == [(4342, signal.SIGTERM), (4342, signal.SIGKILL)]
    proc.terminate.assert_not_called()


def test_f06_detached_finalize_immune_to_stop_and_new_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin, fake_model = tmp_path / "whisper-cli", tmp_path / "ggml-base.bin"
    fake_bin.write_bytes(b"bin")
    fake_model.write_bytes(b"mdl")
    w_tr = WhisperCppTranscriber(binary_path=fake_bin, model_path=fake_model)

    seen_wav_sizes: list[int] = []

    def fake_run(cmd: list[str], **_kw: Any) -> SimpleNamespace:
        seen_wav_sizes.append(Path(cmd[cmd.index("-f") + 1]).stat().st_size)
        return SimpleNamespace(returncode=0, stdout="open settings", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    speech = [np.full(2400, 0.25, dtype=np.float32), np.full(2400, 0.25, dtype=np.float32)]
    detached_w = build_detached_finalize_fn(w_tr, speech)
    w_tr.stop()
    w_tr.add_audio(np.full(512, 0.01, dtype=np.float32))
    text, _ = detached_w()
    assert text == "open settings" and seen_wav_sizes and seen_wav_sizes[0] > 9000

    fin_received: list[int] = []
    finalizer = SimpleNamespace(
        transcribe_samples=lambda arr: (fin_received.append(int(arr.size)), ("refined text", 4.0))[1],
        stop=lambda: None,
        close=lambda: None,
    )
    streamer = _CountingTranscriber()
    hybrid = HybridStreamingTranscriber(streamer, finalizer=finalizer)  # type: ignore[arg-type]
    detached_h = build_detached_finalize_fn(hybrid, speech)
    hybrid.stop()
    hybrid.add_audio(np.zeros(512, dtype=np.float32))
    assert detached_h()[0] == "refined text" and fin_received == [4800]

    hybrid_fb = HybridStreamingTranscriber(streamer, finalizer=None)  # type: ignore[arg-type]
    assert hybrid_fb.transcribe_samples(np.concatenate(speech))[0] == "samples:4800"


def test_f08_monitor_rect_and_multimonitor_dpi_scroll_resolution() -> None:
    def fake_mon_info(hmon: int, ptr: Any) -> int:
        assert hmon == 777
        rc = ptr._obj.rcMonitor
        rc.left, rc.top, rc.right, rc.bottom = (1920, 0, 5760, 2160)
        return 1

    def fake_dpi(_hmon: int, _kind: int, dx_ptr: Any, dy_ptr: Any) -> int:
        dx_ptr._obj.value, dy_ptr._obj.value = 192, 192
        return 0

    u32 = SimpleNamespace(MonitorFromPoint=lambda _pt, _f: 777, GetMonitorInfoW=fake_mon_info)
    shcore = SimpleNamespace(GetDpiForMonitor=fake_dpi)
    assert windows_apps.monitor_rect_for_point(2500, 500, user32=u32, shcore=shcore) == (1920.0, 0.0, 3840.0, 2160.0, 2.0)

    assert sp.resolve_scroll_target_point(
        None, None, cursor_pos_fn=lambda: (2500.0, 500.0), screen_size_fn=lambda: (1920.0, 1080.0),
        monitor_rect=(1920.0, 0.0, 1920.0, 1080.0, 1.0),
    ) is None
    assert sp.resolve_scroll_target_point(
        None, None, cursor_pos_fn=lambda: (2500.0, 180.0), screen_size_fn=lambda: (1920.0, 1080.0),
        monitor_rect=(0.0, 0.0, 3840.0, 2160.0, 2.0),
    ) == (1920.0, 1080.0)
    assert sp.resolve_scroll_target_point(
        None, None, cursor_pos_fn=lambda: (-800.0, 50.0), screen_size_fn=lambda: (1920.0, 1080.0),
        monitor_rect=(-1920.0, 0.0, 1920.0, 1080.0, 1.0),
    ) == (-960.0, 540.0)


def test_f09_kokoro_thread_safe_and_micro_ack_warm_blindfold_and_aec3() -> None:
    class _StubSess:
        def run(self, output_names: list[str] | None, input_feed: dict[str, Any]) -> list[np.ndarray]:
            _ = (output_names, input_feed)
            return [np.full(2400, 0.3, dtype=np.float32)]

    tts = LazyKokoroTts(
        session_factory=lambda _p, _c: _StubSess(),
        voices_loader=lambda _p: {"af_heart": np.zeros((16, 4), dtype=np.float32)},
    )
    errs: list[Exception] = []

    def worker(do_synth: bool) -> None:
        try:
            for _ in range(40):
                if do_synth:
                    assert tts.synthesize("On it.", sample_rate=KOKORO_SAMPLE_RATE).size > 0
                else:
                    tts.unload()
        except Exception as exc:
            errs.append(exc)

    t1, t2 = threading.Thread(target=worker, args=(True,)), threading.Thread(target=worker, args=(False,))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert errs == []

    sd_played: list[tuple[int, int]] = []
    duplex_played: list[int] = []
    duplex_active = [True]
    now = [100.0]
    player = MicroAckPlayer(
        tts=tts, mode="off", cooldown_s=1.0,
        play_fn=lambda pcm, sr: sd_played.append((int(pcm.size), sr)),
        stop_fn=lambda: None,
        duplex_playback_fn=lambda p: (duplex_played.append(int(p.size)), True)[1] if duplex_active[0] else False,
        clock=lambda: now[0],
    )
    assert player.play("working") is None
    player.set_mode("brief")
    deadline = time.monotonic() + 3.0
    while player.cached_count == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert player.cached_count >= 6

    assert player.play("working") == "On it." and len(duplex_played) == 1 and sd_played == []
    duplex_active[0] = False
    now[0] += 5.0
    assert player.play("working") == "Got it." and len(sd_played) == 1 and sd_played[0][1] == KOKORO_SAMPLE_RATE
    assert duplex_played[0] < sd_played[0][0]

    now[0] += 5.0
    handle_micro_ack_event(
        player,
        ev.BlindfoldStatusEvent(active=True, app_name="1Password", window_title="Vault", matched_rule="1password", message="Muted"),
    )
    assert player.blindfold_active is True
    handle_micro_ack_event(player, ev.StatusUpdateEvent(phase="thinking", detail="On it"))
    handle_micro_ack_event(
        player, ev.ConfirmRequestEvent(action_id="a1", risk="red", title="Delete file", summary="Delete")
    )
    assert len(sd_played) == 1
    handle_micro_ack_event(
        player,
        ev.BlindfoldStatusEvent(active=False, app_name="Brave", window_title="Docs", matched_rule="", message="Resumed"),
    )
    now[0] += 5.0
    handle_micro_ack_event(player, ev.StatusUpdateEvent(phase="thinking", detail="On it"))
    assert len(sd_played) == 2

    cfg = OpenDiveConfig()
    cfg = cfg.model_copy(update={"overlay": cfg.overlay.model_copy(update={"prefs": cfg.overlay.prefs.model_copy(update={"voice_acks": "off"})})})
    rt_player = create_runtime_micro_acks(cfg, dry_run=False, no_audio=False, audio_runner_ref=[None])
    assert rt_player._duplex_playback_fn is not None and TARGET_SAMPLE_RATE == 16000
