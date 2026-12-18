"""External call detection (macOS 26 2-step CoreAudio / Windows WASAPI) & BT A2DP mic pinning."""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from opendive_audio.duplex_stream import (
    AudioDeviceInfo,
    is_bluetooth_hfp,
    is_builtin_device,
    is_wired_usb_device,
)

DEBOUNCE_MS: int = 50
K_AUDIO_OBJECT_SYSTEM_OBJECT: int = 1
K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL: int = 0x676C6F62  # 'glob'
K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST: int = 0x70727323  # 'prs#'
K_AUDIO_PROCESS_PROPERTY_PID: int = 0x70706964  # 'ppid'
K_AUDIO_PROCESS_PROPERTY_IS_RUNNING: int = 0x70697275  # 'piru' (macOS 26 observed event)
K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT: int = 0x70697269  # 'piri' (re-read after 50 ms)
WASAPI_E_CAPTURE: int = 1
WASAPI_AUDIO_SESSION_STATE_ACTIVE: int = 1

BLUETOOTH_A2DP_OUTPUT_TOKENS: tuple[str, ...] = (
    "bluetooth", "airpods", "beats", "bose", "sony wh-", "sony wf-", "jabra", "buds", "headset", "a2dp",
)
BUILTIN_MIC_TOKENS: tuple[str, ...] = (
    "macbook", "built-in", "internal", "microphone array", "imac", "mac mini", "mac studio",
)
_BLUETOOTH_TRANSPORTS: frozenset[str] = frozenset({"blue", "blea", "a2dp"})


@dataclass(frozen=True, slots=True)
class AudioProcessActivity:
    """Snapshot of a macOS CoreAudio audio process object."""

    pid: int
    is_running: bool
    is_running_input: bool
    name: str = ""


@dataclass(frozen=True, slots=True)
class WasapiCaptureSession:
    """Snapshot of a Windows WASAPI ``eCapture`` audio session."""

    pid: int
    state: int
    display_name: str = ""
    data_flow: int = WASAPI_E_CAPTURE


class _AudioObjectPropertyAddress(ctypes.Structure):
    _fields_ = [("mSelector", ctypes.c_uint32), ("mScope", ctypes.c_uint32), ("mElement", ctypes.c_uint32)]


def _ca_get_scalar(ca: Any, obj_id: int, selector: int, ctype_obj: Any) -> bool:
    addr = _AudioObjectPropertyAddress(selector, K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL, 0)
    size = ctypes.c_uint32(ctypes.sizeof(ctype_obj))
    return int(ca.AudioObjectGetPropertyData(ctypes.c_uint32(obj_id), ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(ctype_obj))) == 0


def probe_coreaudio_processes() -> tuple[AudioProcessActivity, ...]:
    """Read CoreAudio process list and query ``IsRunning`` + ``IsRunningInput`` per process."""
    if sys.platform != "darwin":
        return ()
    with contextlib.suppress(Exception):
        ca = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        ap, u32, u32p, vp = ctypes.POINTER(_AudioObjectPropertyAddress), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p
        ca.AudioObjectGetPropertyDataSize.argtypes, ca.AudioObjectGetPropertyDataSize.restype = [u32, ap, u32, vp, u32p], ctypes.c_int32
        ca.AudioObjectGetPropertyData.argtypes, ca.AudioObjectGetPropertyData.restype = [u32, ap, u32, vp, u32p, vp], ctypes.c_int32
        addr = _AudioObjectPropertyAddress(K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST, K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL, 0)
        size = ctypes.c_uint32(0)
        if int(ca.AudioObjectGetPropertyDataSize(K_AUDIO_OBJECT_SYSTEM_OBJECT, ctypes.byref(addr), 0, None, ctypes.byref(size))) != 0:
            return ()
        count = size.value // ctypes.sizeof(ctypes.c_uint32)
        if count <= 0:
            return ()
        buf = (ctypes.c_uint32 * count)()
        if int(ca.AudioObjectGetPropertyData(K_AUDIO_OBJECT_SYSTEM_OBJECT, ctypes.byref(addr), 0, None, ctypes.byref(size), buf)) != 0:
            return ()
        out: list[AudioProcessActivity] = []
        for proc_obj_id in buf:
            pid_v, run_v, in_v = ctypes.c_int32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
            if not _ca_get_scalar(ca, int(proc_obj_id), K_AUDIO_PROCESS_PROPERTY_PID, pid_v):
                continue
            has_run = _ca_get_scalar(ca, int(proc_obj_id), K_AUDIO_PROCESS_PROPERTY_IS_RUNNING, run_v)
            has_in = _ca_get_scalar(ca, int(proc_obj_id), K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT, in_v)
            out.append(AudioProcessActivity(int(pid_v.value), bool(has_run and run_v.value), bool(has_in and in_v.value)))
        return tuple(out)
    return ()


def has_active_external_wasapi_capture(sessions: Sequence[WasapiCaptureSession], *, own_pid: int) -> bool:
    """Return True if any non-self Windows WASAPI ``eCapture`` session is ``AudioSessionStateActive``."""
    return any(s.data_flow == WASAPI_E_CAPTURE and s.state == WASAPI_AUDIO_SESSION_STATE_ACTIVE and s.pid > 0 and s.pid != own_pid for s in sessions)


class ExternalCallDetector:
    """Detect active external mic calls via macOS 26 2-step 50 ms debounce or Windows WASAPI."""

    observed_selector: int = K_AUDIO_PROCESS_PROPERTY_IS_RUNNING
    read_selector: int = K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT

    def __init__(
        self, *, platform: str | None = None, own_pid: int | None = None, debounce_ms: float = DEBOUNCE_MS,
        probe_fn: Callable[[], Sequence[AudioProcessActivity] | bool] | None = None,
        session_probe_fn: Callable[[], Sequence[WasapiCaptureSession] | bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.platform, self.own_pid = sys.platform if platform is None else platform, os.getpid() if own_pid is None else int(own_pid)
        self.debounce_ms = max(0.0, float(debounce_ms))
        self._probe_fn, self._session_probe_fn, self._clock = probe_fn, session_probe_fn, clock
        self._active = self._dirty = False
        self._last_notify_s = self._last_probe_s = None
        self.probe_count = self.running_events_seen = 0

    def reset(self) -> None:
        self._active = self._dirty = False
        self._last_notify_s = self._last_probe_s = None

    def notify_is_running_changed(self, now_s: float | None = None) -> None:
        """Record a ``kAudioProcessPropertyIsRunning`` change burst for 50 ms coalescing."""
        self.running_events_seen += 1
        self._dirty = True
        self._last_notify_s = self._clock() if now_s is None else float(now_s)

    def _run_probe(self, now_s: float) -> bool:
        self.probe_count += 1
        self._last_probe_s, self._dirty = now_s, False
        if self.platform.startswith("win"):
            res = False if self._session_probe_fn is None else self._session_probe_fn()
            self._active = bool(res) if isinstance(res, bool) else has_active_external_wasapi_capture(res, own_pid=self.own_pid)
            return self._active
        if self.platform == "darwin" or self._probe_fn is not None:
            raw = self._probe_fn() if self._probe_fn is not None else probe_coreaudio_processes()
            self._active = raw if isinstance(raw, bool) else any(p.pid > 0 and p.pid != self.own_pid and p.is_running_input for p in raw)
            return self._active
        self._active = False
        return False

    def flush_debounced_probe(self, now_s: float | None = None, *, force: bool = False) -> bool:
        """Re-read ``IsRunningInput`` once the 50 ms debounce window after ``IsRunning`` elapses."""
        now = self._clock() if now_s is None else float(now_s)
        if force:
            return self._run_probe(now)
        if self._dirty and self._last_notify_s is not None and (now - self._last_notify_s) * 1000.0 >= self.debounce_ms:
            return self._run_probe(now)
        return self._active

    def is_external_call_active(self, *, force_refresh: bool = False) -> bool:
        """Return True if another process holds an active microphone call."""
        now = self._clock()
        if force_refresh:
            return self._run_probe(now)
        if self._dirty:
            return self.flush_debounced_probe(now)
        if self._last_probe_s is None or (now - self._last_probe_s) * 1000.0 >= self.debounce_ms:
            return self._run_probe(now)
        return self._active


def is_bluetooth_a2dp_output(output_device: AudioDeviceInfo | str | None) -> bool:
    """Return True if the active playback output is a Bluetooth A2DP headset/earbuds."""
    if output_device is None:
        return False
    if isinstance(output_device, AudioDeviceInfo) and output_device.transport.strip().lower() in _BLUETOOTH_TRANSPORTS:
        return True
    low = (output_device.name if isinstance(output_device, AudioDeviceInfo) else str(output_device)).strip().lower()
    return any(tok in low for tok in BLUETOOTH_A2DP_OUTPUT_TOKENS)


def is_bluetooth_input_device(device: AudioDeviceInfo, active_output: AudioDeviceInfo | str | None = None) -> bool:
    """Return True if an input device is a Bluetooth HFP/headset mic (or matches BT output name)."""
    low = device.name.strip().lower()
    if is_bluetooth_hfp(device) or device.transport.strip().lower() in _BLUETOOTH_TRANSPORTS or any(tok in low for tok in BLUETOOTH_A2DP_OUTPUT_TOKENS):
        return True
    if active_output is not None and is_bluetooth_a2dp_output(active_output):
        stem = (active_output.name if isinstance(active_output, AudioDeviceInfo) else str(active_output)).strip().lower()
        return bool(stem and (stem in low or low in stem))
    return False


def select_non_hfp_input_device(
    devices: Sequence[AudioDeviceInfo], *, active_output: AudioDeviceInfo | str | None = None, preferred_input: str | None = None,
) -> AudioDeviceInfo | None:
    """Pin capture to a built-in or wired USB mic whenever Bluetooth A2DP playback is active."""
    inputs = [d for d in devices if d.max_input_channels > 0]
    bt_out = is_bluetooth_a2dp_output(active_output)
    eligible = [d for d in inputs if not (is_bluetooth_input_device(d, active_output) if bt_out else is_bluetooth_hfp(d))]
    if not eligible:
        return None
    if (needle := (preferred_input or "").strip().lower()) and (pref := next((d for d in eligible if d.name.strip().lower() == needle), None) or next((d for d in eligible if needle in d.name.lower()), None)):
        return pref
    return next((d for d in eligible if is_builtin_device(d) or any(tok in d.name.lower() for tok in BUILTIN_MIC_TOKENS)), None) or next((d for d in eligible if is_wired_usb_device(d)), None) or eligible[0]


__all__ = [
    "BLUETOOTH_A2DP_OUTPUT_TOKENS", "BUILTIN_MIC_TOKENS", "DEBOUNCE_MS",
    "K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST", "K_AUDIO_PROCESS_PROPERTY_IS_RUNNING",
    "K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT", "K_AUDIO_PROCESS_PROPERTY_PID",
    "WASAPI_AUDIO_SESSION_STATE_ACTIVE", "WASAPI_E_CAPTURE", "AudioProcessActivity",
    "ExternalCallDetector", "WasapiCaptureSession", "has_active_external_wasapi_capture",
    "is_bluetooth_a2dp_output", "is_bluetooth_input_device", "probe_coreaudio_processes",
    "select_non_hfp_input_device",
]
