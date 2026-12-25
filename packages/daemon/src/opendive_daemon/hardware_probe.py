"""Cross-platform hardware, GPU, storage drive, microphone, and 3s mic-playback probes."""

from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import psutil

BLUETOOTH_TOKENS: tuple[str, ...] = ("airpods", "bluetooth", "hfp", "hands-free", "hands free", "ag audio")
BUILTIN_TOKENS: tuple[str, ...] = (
    "macbook", "built-in", "internal", "realtek", "microphone array", "intel", "conexant",
)


def run_quiet_cmd(cmd: list[str], timeout_s: float = 1.5) -> str:
    """Run a quick subprocess without flashing a console window on Windows."""
    kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": timeout_s, "check": False}
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        res = subprocess.run(cmd, **kwargs)
        if res.returncode == 0:
            return res.stdout.strip()
    return ""


def probe_gpu_info(*, host_platform: str | None = None) -> dict[str, Any]:
    """Detect GPU name and VRAM in GB without heavy dependencies."""
    plat = host_platform or sys.platform
    if shutil.which("nvidia-smi"):
        out = run_quiet_cmd(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
        )
        if out:
            first = out.splitlines()[0].split(",")
            name = first[0].strip()
            vram_gb = (
                round(float(first[1].strip()) / 1024.0, 1)
                if len(first) > 1 and first[1].strip().isdigit()
                else None
            )
            return {"name": name, "vram_gb": vram_gb, "vendor": "nvidia"}
    if plat == "win32":
        out = run_quiet_cmd(
            [
                "powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -First 1 Name,AdapterRAM) | ConvertTo-Json -Compress",
            ],
            timeout_s=2.5,
        )
        if out:
            with contextlib.suppress(json.JSONDecodeError, ValueError):
                data = json.loads(out)
                if isinstance(data, dict) and data.get("Name"):
                    raw_ram = int(data.get("AdapterRAM") or 0)
                    return {
                        "name": str(data["Name"]),
                        "vram_gb": round(raw_ram / (1024**3), 1) if raw_ram > 0 else None,
                        "vendor": "windows",
                    }
    if plat == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        total_gb = round(psutil.virtual_memory().total / (1024**3), 1)
        return {"name": "Apple Silicon Unified GPU", "vram_gb": total_gb, "vendor": "apple"}
    return {"name": "CPU / Integrated", "vram_gb": None, "vendor": "cpu"}


def probe_microphones() -> list[dict[str, Any]]:
    """Enumerate available input microphones and classify Bluetooth HFP vs recommended wired/built-in."""
    try:
        import sounddevice as sd  # type: ignore[import-not-found]

        raw = sd.query_devices()
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else None
    except Exception:
        return []

    mics: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for idx, dev in enumerate(raw):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        name = str(dev.get("name", f"Microphone {idx}")).strip()
        if not name or name.lower() in seen_names:
            continue
        seen_names.add(name.lower())
        lower = name.lower()
        is_bt = any(tok in lower for tok in BLUETOOTH_TOKENS)
        is_pref = (not is_bt) and ("usb" in lower or any(tok in lower for tok in BUILTIN_TOKENS))
        mics.append(
            {
                "index": idx,
                "name": name,
                "is_bluetooth_hfp": is_bt,
                "is_recommended": is_pref,
                "is_default": idx == default_in,
            }
        )
    return mics


def probe_storage_drives() -> list[dict[str, Any]]:
    """List writable local drives/mountpoints with free space so users can pick a download drive."""
    drives: list[dict[str, Any]] = []
    seen: set[str] = set()
    with contextlib.suppress(OSError):
        for part in psutil.disk_partitions(all=False):
            mount = part.mountpoint
            if not mount or mount in seen:
                continue
            if sys.platform != "win32" and not (
                mount == "/" or mount.startswith(("/Volumes/", "/mnt/", "/media/"))
            ):
                continue
            seen.add(mount)
            with contextlib.suppress(OSError):
                usage = shutil.disk_usage(mount)
                free_gb = round(usage.free / (1024**3), 1)
                total_gb = round(usage.total / (1024**3), 1)
                suggested = (
                    str(Path(mount) / "OpenDive")
                    if sys.platform == "win32"
                    else str(Path.home() / ".cache" / "opendive" if mount == "/" else Path(mount) / "OpenDive")
                )
                drives.append(
                    {
                        "label": mount.rstrip("\\") if sys.platform == "win32" else mount,
                        "mount": mount,
                        "free_gb": free_gb,
                        "total_gb": total_gb,
                        "suggested_path": suggested,
                    }
                )
    return drives


def run_mic_test(*, input_device: str | None = None, duration_s: float = 3.0) -> dict[str, Any]:
    """Record a short clip from the chosen mic, measure signal quality, and play it back."""
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
    except Exception as exc:
        return {"ok": False, "error": f"sounddevice unavailable: {exc}"}

    sample_rate = 16000
    secs = max(1.0, min(5.0, float(duration_s)))
    dev_idx: int | None = None
    dev_name = "System Default Microphone"
    try:
        raw_devices = sd.query_devices()
        if input_device and input_device.strip():
            needle = input_device.strip().lower()
            for idx, dev in enumerate(raw_devices):
                if int(dev.get("max_input_channels", 0)) <= 0:
                    continue
                name = str(dev.get("name", ""))
                if name.strip().lower() == needle or needle in name.lower():
                    dev_idx = idx
                    dev_name = name
                    break
        elif isinstance(sd.default.device, (list, tuple)) and sd.default.device[0] is not None:
            idx = int(sd.default.device[0])
            if 0 <= idx < len(raw_devices):
                dev_idx = idx
                dev_name = str(raw_devices[idx].get("name", dev_name))

        frames = int(sample_rate * secs)
        recording = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32", device=dev_idx)
        sd.wait()
        mono = np.asarray(recording, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(mono))) if mono.size else 0.0
        rms = float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0
        peak_db = round(20.0 * math.log10(max(peak, 1e-6)), 1)
        rms_db = round(20.0 * math.log10(max(rms, 1e-6)), 1)
        level_pct = int(max(0, min(100, round((peak_db + 60.0) * (100.0 / 60.0)))))

        played_back = False
        if peak > 1e-4:
            with contextlib.suppress(Exception):
                sd.play(mono, samplerate=sample_rate)
                sd.wait()
                played_back = True

        perm_hint = (
            "System Settings -> Privacy & Security -> Microphone"
            if sys.platform == "darwin"
            else ("Windows privacy permissions" if sys.platform == "win32" else "your system audio input permissions")
        )
        vol_hint = (
            "System Settings -> Sound -> Input"
            if sys.platform == "darwin"
            else ("Windows Sound settings" if sys.platform == "win32" else "your system audio input settings")
        )
        if peak_db < -48.0:
            verdict = f"No sound detected - check your mic mute switch or {perm_hint}."
            quality = "silent"
        elif peak_db < -28.0:
            verdict = f"Signal is quiet - works better if you boost mic volume in {vol_hint}."
            quality = "quiet"
        elif peak_db > -1.0:
            verdict = "Audio is clipping - lower your mic gain slightly so speech stays crisp."
            quality = "loud"
        else:
            verdict = "Clear signal! You should have just heard yourself play back."
            quality = "good"

        return {
            "ok": True,
            "device": dev_name,
            "duration_s": secs,
            "peak_db": peak_db,
            "rms_db": rms_db,
            "level_pct": level_pct,
            "quality": quality,
            "verdict": verdict,
            "played_back": played_back,
        }
    except Exception as exc:
        return {"ok": False, "device": dev_name, "error": f"Mic test failed: {exc}"}
