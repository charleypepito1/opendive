"""Full-duplex 16 kHz mono sounddevice stream with Bluetooth HFP guard and macOS watchdog."""

from __future__ import annotations

import contextlib
import ctypes
import queue
import struct
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from opendive_protocol.config import AudioConfig

BLUETOOTH_HFP_TRANSPORTS: frozenset[str] = frozenset({"blue", "blea"})
WIRED_TRANSPORTS: frozenset[str] = frozenset({"usb", "thun", "fire", "pci"})
BLUETOOTH_NAME_TOKENS: tuple[str, ...] = ("airpods", "bluetooth", "hfp", "hands-free", "hands free", "ag audio")
BUILTIN_NAME_TOKENS: tuple[str, ...] = ("macbook", "built-in", "internal", "imac", "mac mini", "mac studio")


def _fourcc(tag: bytes) -> int:
    return int(struct.unpack(">I", tag)[0])


_CA_SYSTEM_OBJECT, _CA_SCOPE_GLOBAL = 1, _fourcc(b"glob")
_CA_DEFAULT_INPUT, _CA_NOMINAL_RATE = _fourcc(b"dIn "), _fourcc(b"nsrt")
_CA_TRANSPORT, _CA_DEVICES, _CA_DEVICE_NAME = _fourcc(b"tran"), _fourcc(b"dev#"), _fourcc(b"lnam")


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    """Normalized PortAudio / CoreAudio device metadata."""

    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    transport: str = "unknown"
    hostapi: int = 0


class StreamHandle(Protocol):
    """Minimal stream handle protocol matching `sounddevice.Stream`."""

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


AudioCallback = Callable[[np.ndarray, np.ndarray, int, Any, Any], None]
FrameConsumer = Callable[[np.ndarray, np.ndarray], None]
DeviceQuery = Callable[[], Sequence[AudioDeviceInfo]]
StreamFactory = Callable[[int, int, int, tuple[int, int], AudioCallback], StreamHandle]


def is_bluetooth_hfp(device: AudioDeviceInfo) -> bool:
    """Return True if a device uses a Bluetooth HFP transport or headset name token."""
    return device.transport.strip().lower() in BLUETOOTH_HFP_TRANSPORTS or any(
        token in device.name.lower() for token in BLUETOOTH_NAME_TOKENS
    )


def is_builtin_device(device: AudioDeviceInfo) -> bool:
    """Return True if a device is a built-in microphone or speaker."""
    return device.transport.strip().lower() == "bltn" or any(
        token in device.name.lower() for token in BUILTIN_NAME_TOKENS
    )


def is_wired_usb_device(device: AudioDeviceInfo) -> bool:
    """Return True if a device uses a wired USB / Thunderbolt / PCI transport."""
    return device.transport.strip().lower() in WIRED_TRANSPORTS or "usb" in device.name.lower()


def _match_preferred(candidates: Sequence[AudioDeviceInfo], preferred: str | None) -> AudioDeviceInfo | None:
    needle = (preferred or "").strip().lower()
    if not needle:
        return None
    return next((d for d in candidates if d.name.strip().lower() == needle), None) or next(
        (d for d in candidates if needle in d.name.lower()), None
    )


def select_pinned_devices(
    devices: Sequence[AudioDeviceInfo], *, preferred_input: str | None = None,
    preferred_output: str | None = None, reject_bluetooth_hfp: bool = True,
) -> tuple[AudioDeviceInfo, AudioDeviceInfo]:
    """Pin an input/output device pair while blocking Bluetooth HFP input capture."""
    inputs = [d for d in devices if d.max_input_channels > 0]
    outputs = [d for d in devices if d.max_output_channels > 0]
    if not inputs or not outputs:
        raise RuntimeError("Missing audio input or output devices")
    eligible = [d for d in inputs if not (reject_bluetooth_hfp and is_bluetooth_hfp(d))]
    if not eligible:
        raise RuntimeError("No eligible non-Bluetooth-HFP audio input device available")
    selected_in = (
        _match_preferred(eligible, preferred_input)
        or next((d for d in eligible if d.transport.strip().lower() == "bltn"), None)
        or next((d for d in eligible if is_builtin_device(d)), None)
        or next((d for d in eligible if is_wired_usb_device(d)), None)
        or eligible[0]
    )
    same_api_outputs = [d for d in outputs if d.hostapi == selected_in.hostapi] or outputs
    selected_out = (
        _match_preferred(same_api_outputs, preferred_output)
        or _match_preferred(outputs, preferred_output)
        or next((d for d in same_api_outputs if is_builtin_device(d)), same_api_outputs[0])
    )
    return selected_in, selected_out


class _AudioObjectPropertyAddress(ctypes.Structure):
    _fields_ = [("mSelector", ctypes.c_uint32), ("mScope", ctypes.c_uint32), ("mElement", ctypes.c_uint32)]


_LISTENER_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(_AudioObjectPropertyAddress), ctypes.c_void_p
)


def _ca_addr(selector: int) -> _AudioObjectPropertyAddress:
    return _AudioObjectPropertyAddress(selector, _CA_SCOPE_GLOBAL, 0)


def _ca_get(ca: Any, obj_id: int, selector: int, out_obj: Any) -> bool:
    addr, size = _ca_addr(selector), ctypes.c_uint32(ctypes.sizeof(out_obj))
    return ca.AudioObjectGetPropertyData(obj_id, ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(out_obj)) == 0


def _load_coreaudio() -> Any | None:
    if sys.platform != "darwin":
        return None
    with contextlib.suppress(OSError):
        ca = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        ap, u32, u32p, vp = ctypes.POINTER(_AudioObjectPropertyAddress), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p
        for fn, args in (
            ("AudioObjectGetPropertyDataSize", [u32, ap, u32, vp, u32p]),
            ("AudioObjectGetPropertyData", [u32, ap, u32, vp, u32p, vp]),
            ("AudioObjectAddPropertyListener", [u32, ap, _LISTENER_CB_TYPE, vp]),
            ("AudioObjectRemovePropertyListener", [u32, ap, _LISTENER_CB_TYPE, vp]),
        ):
            sym = getattr(ca, fn)
            sym.argtypes, sym.restype = args, ctypes.c_int32
        return ca
    return None


def _coreaudio_transport_by_name() -> dict[str, str]:
    """Best-effort macOS CoreAudio lookup mapping device names to 4-char transport tags."""
    if (ca := _load_coreaudio()) is None:
        return {}
    try:
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        cf.CFStringGetCString.restype, cf.CFRelease.argtypes = ctypes.c_bool, [ctypes.c_void_p]
        addr, byte_size = _ca_addr(_CA_DEVICES), ctypes.c_uint32(0)
        if ca.AudioObjectGetPropertyDataSize(_CA_SYSTEM_OBJECT, ctypes.byref(addr), 0, None, ctypes.byref(byte_size)) != 0:
            return {}
        count = byte_size.value // ctypes.sizeof(ctypes.c_uint32)
        dev_ids = (ctypes.c_uint32 * count)()
        if count == 0 or not _ca_get(ca, _CA_SYSTEM_OBJECT, _CA_DEVICES, dev_ids):
            return {}
        result: dict[str, str] = {}
        for dev_id in dev_ids:
            cf_name, tr_val = ctypes.c_void_p(0), ctypes.c_uint32(0)
            if not _ca_get(ca, dev_id, _CA_DEVICE_NAME, cf_name) or not cf_name.value:
                continue
            buf = ctypes.create_string_buffer(256)
            ok = cf.CFStringGetCString(cf_name, buf, len(buf), 0x08000100)
            cf.CFRelease(cf_name)
            if ok and _ca_get(ca, dev_id, _CA_TRANSPORT, tr_val):
                tag = struct.pack(">I", tr_val.value).decode("ascii", errors="ignore").strip().lower()
                if tag:
                    result[buf.value.decode("utf-8", errors="ignore")] = tag
        return result
    except Exception:
        return {}


def query_audio_devices() -> list[AudioDeviceInfo]:
    """Query available PortAudio devices enriched with macOS CoreAudio transport tags."""
    import sounddevice as sd

    transports = _coreaudio_transport_by_name()
    raw_devices: Any = sd.query_devices()
    return [
        AudioDeviceInfo(
            index=idx,
            name=str(entry.get("name", f"device-{idx}")),
            max_input_channels=int(entry.get("max_input_channels", 0)),
            max_output_channels=int(entry.get("max_output_channels", 0)),
            default_samplerate=float(entry.get("default_samplerate", 16000.0)),
            transport=transports.get(str(entry.get("name", "")), "unknown"),
            hostapi=int(entry.get("hostapi", 0)),
        )
        for idx, entry in enumerate(raw_devices)
    ]


class CoreAudioRateWatcher:
    """macOS CoreAudio listener for nominal sample-rate & default-input changes.

    Thread-safety invariant: C callback ONLY calls `changed_event.set()`.
    NEVER closes/reopens PortAudio on the CoreAudio thread. No-op on non-darwin.
    """

    def __init__(self, *, event: threading.Event | None = None, device_id: int | None = None) -> None:
        self.changed_event: threading.Event = event if event is not None else threading.Event()
        self._explicit_device_id, self._coreaudio, self._callback_ref = device_id, None, None
        self._registrations: list[tuple[int, _AudioObjectPropertyAddress]] = []
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> bool:
        """Register CoreAudio property listeners on macOS; no-op elsewhere."""
        if self._running or (ca := _load_coreaudio()) is None:
            return False
        ev = self.changed_event
        cb = _LISTENER_CB_TYPE(lambda _o, _n, _a, _c: (ev.set(), 0)[1])
        regs: list[tuple[int, _AudioObjectPropertyAddress]] = []
        default_in = _ca_addr(_CA_DEFAULT_INPUT)
        if ca.AudioObjectAddPropertyListener(_CA_SYSTEM_OBJECT, ctypes.byref(default_in), cb, None) == 0:
            regs.append((_CA_SYSTEM_OBJECT, default_in))
        target_dev_id = self._explicit_device_id
        if target_dev_id is None:
            dev_id = ctypes.c_uint32(0)
            if _ca_get(ca, _CA_SYSTEM_OBJECT, _CA_DEFAULT_INPUT, dev_id) and dev_id.value != 0:
                target_dev_id = int(dev_id.value)
        if target_dev_id is not None:
            rate_addr = _ca_addr(_CA_NOMINAL_RATE)
            if ca.AudioObjectAddPropertyListener(target_dev_id, ctypes.byref(rate_addr), cb, None) == 0:
                regs.append((target_dev_id, rate_addr))
        if not regs:
            return False
        self._coreaudio, self._callback_ref, self._registrations, self._running = ca, cb, regs, True
        return True

    def stop(self) -> None:
        """Unregister CoreAudio listeners cleanly."""
        if not self._running:
            return
        if self._coreaudio is not None and self._callback_ref is not None:
            for obj_id, addr in self._registrations:
                with contextlib.suppress(Exception):
                    self._coreaudio.AudioObjectRemovePropertyListener(obj_id, ctypes.byref(addr), self._callback_ref, None)
        self._registrations, self._callback_ref, self._coreaudio, self._running = [], None, None, False


def _default_stream_factory(
    samplerate: int, channels: int, blocksize: int, device: tuple[int, int], callback: AudioCallback
) -> StreamHandle:
    import sounddevice as sd

    return sd.Stream(
        samplerate=samplerate, channels=channels, dtype="int16", blocksize=blocksize, device=device, callback=callback
    )


class DuplexAudioStream:
    """Full-duplex 16 kHz mono int16 audio stream with sample-locked near/far delivery."""

    def __init__(
        self,
        cfg: AudioConfig | None = None,
        *,
        on_frame: FrameConsumer | None = None,
        preferred_input: str | None = None,
        preferred_output: str | None = None,
        watchdog_timeout_s: float | None = None,
        stream_factory: StreamFactory | None = None,
        device_query: DeviceQuery | None = None,
        clock: Callable[[], float] | None = None,
        rate_watcher: CoreAudioRateWatcher | None = None,
        auto_watchdog_thread: bool = True,
        watchdog_poll_s: float = 0.25,
    ) -> None:
        self._cfg = cfg or AudioConfig()
        self.sample_rate, self.blocksize, self.channels = self._cfg.sample_rate, self._cfg.blocksize, self._cfg.channels
        self.watchdog_timeout_s = watchdog_timeout_s if watchdog_timeout_s is not None else self._cfg.zero_buffer_watchdog_s
        self._preferred_input = preferred_input if preferred_input is not None else self._cfg.input_device
        self._preferred_output, self._on_frame = preferred_output, on_frame
        self._stream_factory: StreamFactory = stream_factory or _default_stream_factory
        self._device_query: DeviceQuery = device_query or query_audio_devices
        self._clock: Callable[[], float] = clock or time.monotonic
        self._rate_watcher = rate_watcher or CoreAudioRateWatcher()
        self._start_native_watcher = rate_watcher is not None or stream_factory is None
        self._auto_watchdog_thread, self._watchdog_poll_s = auto_watchdog_thread, max(0.01, watchdog_poll_s)
        self._zero_frame: np.ndarray = np.zeros(self.blocksize, dtype=np.int16)
        self._zero_frame.setflags(write=False)
        self._playback_queue: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
        self._frame_queue: queue.SimpleQueue[tuple[np.ndarray, np.ndarray]] = queue.SimpleQueue()
        self._lock, self._stop_event = threading.Lock(), threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._stream: StreamHandle | None = None
        self._running = False
        now = self._clock()
        self.selected_devices: tuple[AudioDeviceInfo, AudioDeviceInfo] | None = None
        self.xrun_count = self.callback_count = self.reopen_count = 0
        self.last_nonzero_monotonic = self.last_callback_monotonic = now

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def rate_watcher(self) -> CoreAudioRateWatcher:
        return self._rate_watcher

    def enqueue_playback(self, pcm_int16: np.ndarray) -> int:
        """Queue 1-D int16 PCM samples for sample-locked far-end playback in 10 ms frames."""
        samples = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
        bs = self.blocksize
        n_frames = 0
        for offset in range(0, samples.size, bs):
            chunk = samples[offset : offset + bs]
            frame = np.zeros(bs, dtype=np.int16) if chunk.size < bs else np.ascontiguousarray(chunk, dtype=np.int16)
            if chunk.size < bs:
                frame[: chunk.size] = chunk
            self._playback_queue.put(frame)
            n_frames += 1
        return n_frames

    def clear_playback(self) -> int:
        """Drop all queued far-end playback frames and return the number removed."""
        dropped = 0
        with contextlib.suppress(queue.Empty):
            while True:
                self._playback_queue.get_nowait()
                dropped += 1
        return dropped

    def read_frame(self, timeout: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Pop the next `(near_1d, far_1d)` frame when no `on_frame` callback is set."""
        return self._frame_queue.get(timeout=timeout)

    def _audio_callback(
        self, indata: np.ndarray, outdata: np.ndarray, frames: int, _time_info: Any, status: Any
    ) -> None:
        now = self._clock()
        self.callback_count += 1
        self.last_callback_monotonic = now
        if status:
            self.xrun_count += 1
        try:
            far_1d = self._playback_queue.get_nowait()
        except queue.Empty:
            far_1d = self._zero_frame
        if outdata.ndim == 2:
            outdata[:frames, 0] = far_1d[:frames]
        else:
            outdata[:frames] = far_1d[:frames]
        near_view = indata[:frames, 0] if indata.ndim == 2 else indata[:frames]
        near_1d = np.array(near_view, dtype=np.int16, copy=True, order="C")
        if np.any(near_1d):
            self.last_nonzero_monotonic = now
        if self._on_frame is not None:
            self._on_frame(near_1d, far_1d)
        else:
            self._frame_queue.put((near_1d, far_1d))

    def _open_stream_locked(self) -> tuple[AudioDeviceInfo, AudioDeviceInfo]:
        in_dev, out_dev = select_pinned_devices(
            self._device_query(),
            preferred_input=self._preferred_input,
            preferred_output=self._preferred_output,
            reject_bluetooth_hfp=self._cfg.reject_bluetooth_hfp,
        )
        stream = self._stream_factory(
            self.sample_rate, self.channels, self.blocksize, (in_dev.index, out_dev.index), self._audio_callback
        )
        stream.start()
        now = self._clock()
        self._stream, self.selected_devices = stream, (in_dev, out_dev)
        self.last_nonzero_monotonic = self.last_callback_monotonic = now
        return in_dev, out_dev

    def _close_stream_locked(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            with contextlib.suppress(Exception):
                stream.stop()
            with contextlib.suppress(Exception):
                stream.close()

    def start(self) -> tuple[AudioDeviceInfo, AudioDeviceInfo]:
        """Select pinned devices, start the duplex stream, and arm the watchdog."""
        with self._lock:
            if self._running and self.selected_devices is not None:
                return self.selected_devices
            self._stop_event.clear()
            self._rate_watcher.changed_event.clear()
            pair = self._open_stream_locked()
            self._running = True
            if self._start_native_watcher:
                self._rate_watcher.start()
            if self._auto_watchdog_thread:
                self._watchdog_thread = threading.Thread(
                    target=self._watchdog_loop, name="opendive-audio-watchdog", daemon=True
                )
                self._watchdog_thread.start()
            return pair

    def stop(self) -> None:
        """Stop the watchdog thread, CoreAudio listener, and duplex stream cleanly."""
        self._stop_event.set()
        if (thread := self._watchdog_thread) is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        with self._lock:
            self._watchdog_thread, self._running = None, False
            self._rate_watcher.stop()
            self._close_stream_locked()

    def reopen(self) -> tuple[AudioDeviceInfo, AudioDeviceInfo]:
        """Cleanly close and reopen the audio stream (invoked by the watchdog)."""
        with self._lock:
            self._close_stream_locked()
            pair = self._open_stream_locked()
            self.reopen_count += 1
            return pair

    def check_watchdog(self, now: float | None = None) -> bool:
        """Inspect zero-buffer freeze, stalled callbacks, or CoreAudio rate events."""
        if not self._running:
            return False
        current = self._clock() if now is None else now
        if not (
            self._rate_watcher.changed_event.is_set()
            or (current - self.last_nonzero_monotonic) >= self.watchdog_timeout_s
            or (current - self.last_callback_monotonic) >= self.watchdog_timeout_s
        ):
            return False
        self._rate_watcher.changed_event.clear()
        self.reopen()
        return True

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._watchdog_poll_s) and self._running:
            with contextlib.suppress(Exception):
                self.check_watchdog()

    def __enter__(self) -> DuplexAudioStream:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
