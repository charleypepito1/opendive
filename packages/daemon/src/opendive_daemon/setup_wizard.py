"""Hardware PC scanner, profile recommender, and streaming one-click setup installer."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
import psutil

from opendive_daemon.doctor import recommend_profile_with_rationale, run_doctor
from opendive_daemon.hardware_probe import (
    probe_gpu_info,
    probe_microphones,
    probe_storage_drives,
    run_mic_test,
    run_quiet_cmd,
)
from opendive_daemon.local_llm_manager import diagnose_router_readiness, find_llama_server_binary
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
    normalize_cache_root,
    resolve_default_config_path,
    resolve_default_macros_path,
    user_config_dir,
    write_user_config,
)
from opendive_mcp.byom import probe_local_runtimes
from opendive_protocol.config import OpenDiveConfig, load_config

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
    """Scan host hardware, mics, drives, local model cache, and optional tools for the Setup UI."""
    load_user_env_file()
    ov = dict(overrides or {})
    if cache_dir is not None:
        cache_root = normalize_cache_root(cache_dir)
        models_dir = cache_root / "models"
    else:
        models_dir = resolve_cache_dir(None)
        cache_root = models_dir.parent
    cfg_path = config_path or (user_config_dir() / "config.toml")
    cfg_exists = cfg_path.is_file()
    cfg = load_config(cfg_path) if cfg_exists else OpenDiveConfig()

    vm = psutil.virtual_memory()
    ram_total_gb = float(ov.get("total_ram_gb", vm.total / (1024**3)))
    ram_avail_gb = round(vm.available / (1024**3), 1)
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        disk_free_gb = round(shutil.disk_usage(models_dir).free / (1024**3), 1)
    except OSError:
        disk_free_gb = 0.0

    rec_profile, rationale = recommend_profile_with_rationale(ram_total_gb)
    rec_moonshine = "tiny" if ram_total_gb < 8.5 else "small"
    gpu = ov["gpu"] if "gpu" in ov else probe_gpu_info()
    mics = list(ov["microphones"]) if "microphones" in ov else probe_microphones()
    drives = list(ov["drives"]) if "drives" in ov else probe_storage_drives()
    rec_mic = next((m["name"] for m in mics if m.get("is_recommended")), None) or next(
        (m["name"] for m in mics if not m.get("is_bluetooth_hfp")),
        mics[0]["name"] if mics else None,
    )

    profiles = [_summarize_profile(p, rec_moonshine, models_dir, rec_profile) for p in PROFILES]
    audio_ready = next(p["models_ready"] for p in profiles if p["id"] == "free_hybrid")
    doctor_report = run_doctor(cfg, probe_overrides={"models_dir": models_dir, "total_ram_gb": ram_total_gb})

    local_runtimes = (
        list(ov["local_runtimes"])
        if "local_runtimes" in ov
        else [
            {
                "runtime": rt.runtime,
                "base_url": rt.base_url,
                "reachable": rt.reachable,
                "models": list(rt.models),
            }
            for rt in probe_local_runtimes()
        ]
    )
    ollama_rt = next((r for r in local_runtimes if r["runtime"] == "ollama"), None)
    lm_rt = next((r for r in local_runtimes if r["runtime"] == "lm_studio"), None)
    readiness = diagnose_router_readiness(cfg, models_dir=models_dir)

    os_label = f"{platform.system()} {platform.release()} ({platform.machine()})"
    return {
        "needs_setup": (not audio_ready) or (not cfg_exists),
        "audio_models_ready": audio_ready,
        "router_readiness": {
            "ready": readiness.ready,
            "code": readiness.code,
            "title": readiness.title,
            "detail": readiness.detail,
            "action_hint": readiness.action_hint,
            "gguf_path": readiness.gguf_path,
            "llama_server_bin": readiness.llama_server_bin,
        },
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
            "cache_root": str(cache_root),
            "models_dir": str(models_dir),
            "config_path": str(cfg_path),
            "config_exists": cfg_exists,
            "configured_profile": cfg.profile,
            "configured_mic": cfg.audio.input_device,
            "configured_frontier_cap_usd": cfg.vision.frontier_burst_monthly_cap_usd,
            "configured_execution_mode": cfg.safety.execution_mode.value,
        },
        "recommendation": {
            "profile": rec_profile,
            "moonshine": rec_moonshine,
            "rationale": rationale,
        },
        "profiles": profiles,
        "microphones": mics,
        "recommended_mic": rec_mic,
        "drives": drives,
        "local_runtimes": local_runtimes,
        "what_leaves_your_pc": [
            {"layer": "Audio / Mic / Clap / VAD / STT / TTS", "location": "100% Local On-Device CPU", "leaves_pc": False},
            {"layer": "Tier-0 / 1.5 Fast-Path (Apps, Volume, Macros)", "location": "100% Local Offline", "leaves_pc": False},
            {"layer": "Tier-1 Router & Tier-2 Planner", "location": "Local (Ollama/LM Studio/llama) or Chosen BYOM Cloud Key", "leaves_pc": True},
            {"layer": "Tier-3 Vision Fallback", "location": "RAM-only on demand; Blindfold + Private App Scope enforced", "leaves_pc": True},
        ],
        "backends": {
            "cloudflare_configured": bool(
                os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
                and os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
            ),
            "openai_configured": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
            "anthropic_configured": bool(os.environ.get("ANTHROPIC_API_KEY", "").strip()),
            "gemini_configured": bool(
                os.environ.get("GEMINI_API_KEY", "").strip()
                or os.environ.get("GEMINI_PAID_API_KEY", "").strip()
            ),
            "openrouter_configured": bool(os.environ.get("OPENROUTER_API_KEY", "").strip()),
            "typesafe_configured": bool(os.environ.get("TYPESAFE_API_KEY", "").strip()),
            "groq_configured": bool(os.environ.get("GROQ_API_KEY", "").strip()),
            "deepseek_configured": bool(os.environ.get("DEEPSEEK_API_KEY", "").strip()),
            "ollama_running": bool(ollama_rt and ollama_rt["reachable"]),
            "ollama_models": list(ollama_rt["models"]) if ollama_rt else [],
            "lm_studio_running": bool(lm_rt and lm_rt["reachable"]),
            "lm_studio_models": list(lm_rt["models"]) if lm_rt else [],
            "local_llama_bin": find_llama_server_binary() is not None,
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
    allow_bluetooth_hfp: bool = False,
    provider_mode: str | None = None,
    frontier_cap_usd: float = 0.0,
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
    if cache_dir is not None:
        cache_root = normalize_cache_root(cache_dir)
        models_dir = cache_root / "models"
    else:
        models_dir = resolve_cache_dir(None)
        cache_root = models_dir.parent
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
        out = run_quiet_cmd(["npm", "install", "-g", "open-computer-use"], timeout_s=180.0)
        ocu_note = "installed" if shutil.which("ocu") or out else "skipped"

    emit({"type": "stage", "stage": "config", "message": "Saving OpenDive configuration…"})
    written_cfg = write_user_config(
        profile=profile,
        moonshine=moonshine,
        input_device=input_device,
        allow_bluetooth_hfp=allow_bluetooth_hfp,
        provider_mode=provider_mode,
        frontier_cap_usd=frontier_cap_usd,
        cache_root=cache_root if cache_dir is not None else None,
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
    "probe_storage_drives",
    "resolve_default_config_path",
    "resolve_default_macros_path",
    "run_mic_test",
    "run_setup_install",
    "scan_pc",
    "user_config_dir",
    "write_user_config",
]
