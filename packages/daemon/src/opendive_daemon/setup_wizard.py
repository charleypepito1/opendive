"""Hardware PC scanner, profile recommender, and streaming one-click setup installer."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
import psutil

from opendive_daemon.doctor import recommend_profile_with_rationale, run_doctor
from opendive_daemon.model_catalog import (
    PROFILES,
    OnnxInspector,
    download_artifact,
    ensure_no_moonshine_onnx,
    format_size,
    resolve_cache_dir,
    select_artifacts,
)
from opendive_daemon.user_config import (
    ALLOWED_SECRET_KEYS,
    build_live_systemone_client,
    is_tcp_open,
    load_user_env_file,
    resolve_default_config_path,
    resolve_default_macros_path,
    user_config_dir,
    write_user_config,
)
from opendive_protocol.config import OpenDiveConfig, load_config

BLUETOOTH_TOKENS: tuple[str, ...] = ("airpods", "bluetooth", "hfp", "hands-free", "headset")
BUILTIN_TOKENS: tuple[str, ...] = (
    "macbook", "built-in", "internal", "realtek", "microphone array", "intel", "conexant",
)

_PROFILE_META: dict[str, dict[str, str]] = {
    "free_hybrid": {
        "title": "Fast Hybrid (Recommended Start)",
        "tagline": "Local mic, clap, STT & TTS (~260 MiB) + free cloud System-1 router",
        "cost": "$0 / mo",
        "privacy": "Audio stays 100% on-device; only short text intents route if cloud key set",
    },
    "local_8gb": {
        "title": "100% Local Offline (8 GB+)",
        "tagline": "Local audio + Kev-4B Q4_K_M GGUF (~3.3 GiB) for fully offline routing",
        "cost": "$0 / mo",
        "privacy": "100% air-gapped on your PC",
    },
    "local_16gb": {
        "title": "100% Local Pro (16 GB+)",
        "tagline": "Local audio + local System-1 GGUF (~3.3 GiB) with 16 GB+ headroom",
        "cost": "$0 / mo",
        "privacy": "100% air-gapped on your PC",
    },
    "paid_hybrid": {
        "title": "Low-Latency Cloud Hybrid",
        "tagline": "Local audio (~260 MiB) + OpenRouter / TypeSafe / Cloudflare System-1",
        "cost": "~$4-6 / mo",
        "privacy": "Zero-training paid endpoints; raw audio never leaves your PC",
    },
}


def _run_quiet_cmd(cmd: list[str], timeout_s: float = 1.5) -> str:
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
        out = _run_quiet_cmd(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
        )
        if out:
            first = out.splitlines()[0].split(",")
            name = first[0].strip()
            vram_gb = round(float(first[1].strip()) / 1024.0, 1) if len(first) > 1 and first[1].strip().isdigit() else None
            return {"name": name, "vram_gb": vram_gb, "vendor": "nvidia"}
    if plat == "win32":
        out = _run_quiet_cmd(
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


def _summarize_profile(profile: str, moonshine: str, cache_dir: Path, recommended: str) -> dict[str, Any]:
    artifacts = select_artifacts(profile=profile, moonshine=moonshine)
    total_bytes = sum(a.size_bytes for a in artifacts)
    installed = 0
    missing_bytes = 0
    for art in artifacts:
        target = cache_dir / art.relpath
        if target.is_file() and target.stat().st_size == art.size_bytes:
            installed += 1
        else:
            missing_bytes += art.size_bytes
    meta = _PROFILE_META[profile]
    return {
        "id": profile,
        "title": meta["title"],
        "tagline": meta["tagline"],
        "cost": meta["cost"],
        "privacy": meta["privacy"],
        "recommended": profile == recommended,
        "total_bytes": total_bytes,
        "total_human": format_size(total_bytes),
        "missing_bytes": missing_bytes,
        "missing_human": format_size(missing_bytes),
        "installed_count": installed,
        "total_count": len(artifacts),
        "models_ready": installed == len(artifacts),
    }


def scan_pc(
    *,
    config_path: Path | None = None,
    cache_dir: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Scan host hardware, mics, local model cache, and optional tools for the Setup UI."""
    load_user_env_file()
    ov = dict(overrides or {})
    models_dir = resolve_cache_dir(cache_dir)
    cfg_path = config_path or (user_config_dir() / "config.toml")
    cfg_exists = cfg_path.is_file()
    cfg = load_config(cfg_path) if cfg_exists else OpenDiveConfig()

    vm = psutil.virtual_memory()
    ram_total_gb = float(ov.get("total_ram_gb", vm.total / (1024**3)))
    ram_avail_gb = round(vm.available / (1024**3), 1)
    models_dir.mkdir(parents=True, exist_ok=True)
    disk_free_gb = round(shutil.disk_usage(models_dir).free / (1024**3), 1)

    rec_profile, rationale = recommend_profile_with_rationale(ram_total_gb)
    rec_moonshine = "tiny" if ram_total_gb < 8.5 else "small"
    gpu = ov["gpu"] if "gpu" in ov else probe_gpu_info()
    mics = list(ov["microphones"]) if "microphones" in ov else probe_microphones()
    rec_mic = next((m["name"] for m in mics if m.get("is_recommended")), None) or next(
        (m["name"] for m in mics if not m.get("is_bluetooth_hfp")),
        mics[0]["name"] if mics else None,
    )

    profiles = [_summarize_profile(p, rec_moonshine, models_dir, rec_profile) for p in PROFILES]
    audio_ready = next(p["models_ready"] for p in profiles if p["id"] == "free_hybrid")
    doctor_report = run_doctor(cfg, probe_overrides={"models_dir": models_dir, "total_ram_gb": ram_total_gb})

    os_label = f"{platform.system()} {platform.release()} ({platform.machine()})"
    return {
        "needs_setup": (not audio_ready) or (not cfg_exists),
        "audio_models_ready": audio_ready,
        "host": {
            "platform": sys.platform,
            "os_label": os_label,
            "arch": platform.machine(),
            "cpu": platform.processor() or platform.machine(),
            "cpu_cores": psutil.cpu_count(logical=True) or 1,
            "ram_total_gb": round(ram_total_gb, 1),
            "ram_available_gb": ram_avail_gb,
            "gpu": gpu,
            "disk_free_gb": disk_free_gb,
            "models_dir": str(models_dir),
            "config_path": str(cfg_path),
            "config_exists": cfg_exists,
            "configured_profile": cfg.profile,
            "configured_mic": cfg.audio.input_device,
        },
        "recommendation": {
            "profile": rec_profile,
            "moonshine": rec_moonshine,
            "rationale": rationale,
        },
        "profiles": profiles,
        "microphones": mics,
        "recommended_mic": rec_mic,
        "backends": {
            "cloudflare_configured": bool(
                os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
                and os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
            ),
            "openrouter_configured": bool(os.environ.get("OPENROUTER_API_KEY", "").strip()),
            "typesafe_configured": bool(os.environ.get("TYPESAFE_API_KEY", "").strip()),
            "local_llama_bin": shutil.which("llama-server") is not None,
            "local_llama_running": is_tcp_open(cfg.router.local_llama_url),
            "ocu_installed": shutil.which("ocu") is not None,
            "npm_available": shutil.which("npm") is not None,
            "npx_available": shutil.which("npx") is not None,
        },
        "doctor_checks": [c.to_dict() for c in doctor_report.checks],
    }


def run_setup_install(
    *,
    profile: str = "free_hybrid",
    moonshine: str = "small",
    input_device: str | None = None,
    provider_mode: str | None = None,
    install_ocu: bool = False,
    config_path: Path | None = None,
    cache_dir: Path | None = None,
    secrets: Mapping[str, str] | None = None,
    emit_fn: Callable[[dict[str, Any]], None] | None = None,
    client: httpx.Client | None = None,
    inspector: OnnxInspector | None = None,
) -> dict[str, Any]:
    """Download SHA256-pinned models with live progress, optionally install ocu, and write config."""
    emit = emit_fn or (lambda evt: print(json.dumps(evt, separators=(",", ":")), flush=True))
    models_dir = resolve_cache_dir(cache_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    ensure_no_moonshine_onnx(models_dir)

    artifacts = select_artifacts(profile=profile, moonshine=moonshine)
    total_bytes = sum(a.size_bytes for a in artifacts)
    emit(
        {
            "type": "stage",
            "stage": "models",
            "message": f"Installing {len(artifacts)} verified model files ({format_size(total_bytes)})",
            "total_artifacts": len(artifacts),
            "total_bytes": total_bytes,
        }
    )

    has_ort = inspector is not None or importlib.util.find_spec("onnxruntime") is not None
    completed_before = 0
    owns_client = client is None
    active_client = client or httpx.Client(timeout=httpx.Timeout(30.0, read=120.0))
    try:
        for idx, artifact in enumerate(artifacts, start=1):
            base_done = completed_before

            def _on_progress(
                art: Any, done: int, total: int, status: str, *, _idx: int = idx, _base: int = base_done
            ) -> None:
                emit(
                    {
                        "type": "progress",
                        "artifact_id": art.id,
                        "relpath": art.relpath,
                        "index": _idx,
                        "total": len(artifacts),
                        "bytes_done": done,
                        "bytes_total": total,
                        "overall_done": min(total_bytes, _base + done),
                        "overall_total": total_bytes,
                        "status": status,
                    }
                )

            download_artifact(
                artifact,
                models_dir,
                client=active_client,
                verify_onnx=has_ort,
                inspector=inspector,
                on_progress=_on_progress,
            )
            completed_before += artifact.size_bytes
    finally:
        if owns_client:
            active_client.close()

    ocu_note = ""
    if install_ocu and shutil.which("npm"):
        emit({"type": "stage", "stage": "mcp", "message": "Installing open-computer-use (ocu) via npm…"})
        out = _run_quiet_cmd(["npm", "install", "-g", "open-computer-use"], timeout_s=180.0)
        ocu_note = "installed" if shutil.which("ocu") or out else "skipped"

    emit({"type": "stage", "stage": "config", "message": "Saving OpenDive configuration…"})
    written_cfg = write_user_config(
        profile=profile,
        moonshine=moonshine,
        input_device=input_device,
        provider_mode=provider_mode,
        config_path=config_path,
        secrets=secrets,
    )
    summary = {
        "type": "done",
        "ok": True,
        "profile": profile,
        "moonshine": moonshine,
        "config_path": str(written_cfg),
        "models_dir": str(models_dir),
        "ocu": ocu_note,
    }
    emit(summary)
    return summary


__all__ = [
    "ALLOWED_SECRET_KEYS",
    "build_live_systemone_client",
    "load_user_env_file",
    "probe_gpu_info",
    "probe_microphones",
    "resolve_default_config_path",
    "resolve_default_macros_path",
    "run_setup_install",
    "scan_pc",
    "user_config_dir",
    "write_user_config",
]

