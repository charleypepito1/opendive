"""Hardware PC scanner, friendly best-for-your-PC recommender, and 1-click Whisper setup installer."""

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
from opendive_daemon.whisper_installer import (
    DEFAULT_WHISPER_MODEL,
    install_whisper_cpp,
    probe_whisper_installation,
)
from opendive_mcp.byom import probe_local_runtimes
from opendive_mcp.visual_planner import find_codex_binary
from opendive_protocol.config import OpenDiveConfig, load_config

_PROFILE_META: dict[str, dict[str, str]] = {
    "free_hybrid": {"title": "Fast Hybrid (Recommended Start)", "tagline": "Local Whisper + clap/VAD/TTS + fast cloud or ChatGPT Codex brain", "cost": "$0 / mo", "privacy": "Audio stays 100% on-device; only short text/screen turns route to chosen brain"},
    "local_8gb": {"title": "100% Local Offline (8 GB+)", "tagline": "Local Whisper + audio + Kev-4B Q4_K_M GGUF (~3.0 GiB) for offline routing", "cost": "$0 / mo", "privacy": "100% air-gapped on your PC"},
    "local_16gb": {"title": "100% Local Pro (16 GB+)", "tagline": "Local Whisper + audio + local System-1 GGUF (~3.0 GiB) with 16 GB+ headroom", "cost": "$0 / mo", "privacy": "100% air-gapped on your PC"},
    "paid_hybrid": {"title": "Low-Latency Cloud Hybrid", "tagline": "Local Whisper + audio + OpenRouter / TypeSafe / Cloudflare System-1", "cost": "~$4-6 / mo", "privacy": "Zero-training paid endpoints; raw audio never leaves your PC"},
}


def _select_setup_artifacts(profile: str, moonshine: str, *, include_moonshine: bool) -> tuple[Any, ...]:
    artifacts = select_artifacts(profile=profile, moonshine=moonshine)
    return tuple(artifacts) if include_moonshine else tuple(a for a in artifacts if not a.group.startswith("moonshine"))


def _summarize_profile(
    profile: str, moonshine: str, cache_dir: Path, recommended: str, *, include_moonshine: bool = False
) -> dict[str, Any]:
    artifacts = _select_setup_artifacts(profile, moonshine, include_moonshine=include_moonshine)
    total_bytes = sum(a.size_bytes for a in artifacts)
    installed = sum(1 for a in artifacts if (t := cache_dir / a.relpath).is_file() and t.stat().st_size == a.size_bytes)
    missing_bytes = sum(a.size_bytes for a in artifacts if not ((t := cache_dir / a.relpath).is_file() and t.stat().st_size == a.size_bytes))
    meta = _PROFILE_META[profile]
    return {
        "id": profile, "title": meta["title"], "tagline": meta["tagline"], "cost": meta["cost"], "privacy": meta["privacy"],
        "recommended": profile == recommended, "total_bytes": total_bytes, "total_human": format_size(total_bytes),
        "missing_bytes": missing_bytes, "missing_human": format_size(missing_bytes),
        "installed_count": installed, "total_count": len(artifacts), "models_ready": installed == len(artifacts),
    }


def _detect_codex_auth(overrides: Mapping[str, Any]) -> tuple[bool, bool]:
    if "codex_logged_in" in overrides:
        logged = bool(overrides["codex_logged_in"])
        return bool(overrides.get("codex_installed", logged)), logged
    installed = bool(overrides["codex_installed"]) if "codex_installed" in overrides else (find_codex_binary() is not None)
    if not installed:
        return False, False
    env_home = os.environ.get("CODEX_HOME", "").strip()
    auth_file = (Path(env_home).expanduser() if env_home else (Path.home() / ".codex")) / "auth.json"
    try:
        return True, auth_file.is_file() and auth_file.stat().st_size > 2
    except OSError:
        return True, False


def _detect_best_brain(backends: Mapping[str, Any]) -> tuple[str, bool]:
    checks: tuple[tuple[str, str, bool], ...] = (
        ("codex_logged_in", "ChatGPT gpt-6.1-terra via Codex ($0 extra)", True),
        ("openai_configured", "OpenAI gpt-6.1-terra (API key ready)", True),
        ("gemini_configured", "Google Gemini (API key ready)", True),
        ("anthropic_configured", "Anthropic Claude (API key ready)", True),
        ("openrouter_configured", "OpenRouter AI (API key ready)", True),
    )
    for key, label, ready in checks:
        if backends.get(key):
            return label, ready
    if backends.get("ollama_running"):
        models = list(backends.get("ollama_models") or [])
        return f"Local Ollama{f' ({models[0]})' if models else ''} ($0, 100% local)", True
    if backends.get("lm_studio_running"):
        return "Local LM Studio ($0, 100% local)", True
    if backends.get("cloudflare_configured"):
        return "Cloudflare Workers AI ($0 free tier)", True
    if backends.get("codex_installed"):
        return "ChatGPT gpt-6.1-terra via Codex (run `codex login` for $0 extra)", False
    return "ChatGPT Codex ($0 extra), Gemini, Claude, or Local Ollama", False


def _build_best_for_pc(
    *, ram_total_gb: float, voice: Mapping[str, Any], backends: Mapping[str, Any],
    rec_mic: str | None, core_audio_ready: bool, core_missing_human: str,
) -> dict[str, Any]:
    brain_label, brain_ready = _detect_best_brain(backends)
    already_ready: list[str] = []
    if voice.get("binary_found") and voice.get("binary_path"):
        already_ready.append(Path(str(voice["binary_path"])).name)
    if voice.get("model_found") and voice.get("model_name"):
        already_ready.append(f"Whisper {voice['model_name']}")
    if brain_ready:
        already_ready.append(brain_label)
    if rec_mic:
        already_ready.append(rec_mic)
    if backends.get("ocu_installed"):
        already_ready.append("Desktop control (ocu)")
    if core_audio_ready:
        already_ready.append("Clap, VAD & voice reply models")

    needs_action: list[str] = []
    if not voice.get("binary_found"):
        needs_action.append("1-click install whisper-server + Whisper large-v3-turbo (~610 MB)")
    elif not voice.get("model_found"):
        needs_action.append("1-click download Whisper large-v3-turbo model (574 MB)")
    if not core_audio_ready:
        needs_action.append(f"1-click download mic/clap/turn models ({core_missing_human})")
    if not brain_ready:
        needs_action.append(
            "Sign in with `codex login` or pick an AI brain below"
            if backends.get("codex_installed")
            else "Pick an AI brain below (ChatGPT Codex, Gemini, Claude, or Local)"
        )

    prefix = "All Ready" if not needs_action else "Best for your PC"
    return {
        "headline": f"{prefix}: Whisper large-v3-turbo + {brain_label}",
        "rationale": (
            f"Best setup for natural Skydive & Freefall-style commands like "
            f'"open YouTube, click that video, scroll down, reply to this" on your {round(ram_total_gb)} GB PC: '
            f"Whisper large-v3-turbo nails bilingual EN/FR speech locally, and {brain_label} handles screen understanding and multi-step actions."
        ),
        "already_ready": already_ready,
        "needs_action": needs_action,
    }


def _persist_audio_stt_settings(cfg_path: Path, *, stt_engine: str, stt_language: str = "auto") -> None:
    """Persist ``stt_engine`` and ``stt_language`` inside ``[audio]`` of ``config.toml`` atomically."""
    out: list[str] = []
    in_audio, inserted = False, False
    for line in cfg_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            if in_audio and not inserted:
                out.extend((f"stt_engine = {json.dumps(stt_engine)}", f"stt_language = {json.dumps(stt_language)}"))
                inserted = True
            in_audio = s == "[audio]"
            out.append(line)
            continue
        if in_audio and (s.startswith("stt_engine") or s.startswith("stt_language")):
            continue
        out.append(line)
    if in_audio and not inserted:
        out.extend((f"stt_engine = {json.dumps(stt_engine)}", f"stt_language = {json.dumps(stt_language)}"))
    tmp_cfg = cfg_path.with_suffix(".toml.tmp")
    tmp_cfg.write_text("\n".join(out) + "\n", encoding="utf-8")
    load_config(tmp_cfg)
    os.replace(tmp_cfg, cfg_path)


def scan_pc(
    *, config_path: Path | None = None, cache_dir: Path | None = None, overrides: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Scan host hardware, Whisper install, mics, drives, AI brains, and local models for Setup UI."""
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
        (m["name"] for m in mics if not m.get("is_bluetooth_hfp")), mics[0]["name"] if mics else None
    )

    if "voice" in ov and isinstance(ov["voice"], Mapping):
        voice = dict(ov["voice"])
    else:
        probe_kw: dict[str, Any] = {"cache_dir": models_dir, "check_system": bool(ov.get("check_system_whisper", True))}
        if "whisper_binary" in ov:
            probe_kw["binary_override"] = ov["whisper_binary"]
        if "whisper_model" in ov:
            probe_kw["model_override"] = ov["whisper_model"]
        voice = probe_whisper_installation(**probe_kw)

    profiles = [_summarize_profile(p, rec_moonshine, models_dir, rec_profile) for p in PROFILES]
    free_summary = next(p for p in profiles if p["id"] == "free_hybrid")
    core_audio_ready = bool(free_summary["models_ready"])
    audio_ready = core_audio_ready and bool(voice.get("ready"))
    doctor_report = run_doctor(cfg, probe_overrides={"models_dir": models_dir, "total_ram_gb": ram_total_gb})

    local_runtimes = (
        list(ov["local_runtimes"])
        if "local_runtimes" in ov
        else [{"runtime": rt.runtime, "base_url": rt.base_url, "reachable": rt.reachable, "models": list(rt.models)} for rt in probe_local_runtimes()]
    )
    ollama_rt = next((r for r in local_runtimes if r["runtime"] == "ollama"), None)
    lm_rt = next((r for r in local_runtimes if r["runtime"] == "lm_studio"), None)
    readiness = diagnose_router_readiness(cfg, models_dir=models_dir)
    codex_installed, codex_logged_in = _detect_codex_auth(ov)

    env = os.environ
    backends: dict[str, Any] = {
        "codex_installed": codex_installed, "codex_logged_in": codex_logged_in,
        "cloudflare_configured": bool(env.get("CLOUDFLARE_ACCOUNT_ID", "").strip() and env.get("CLOUDFLARE_API_TOKEN", "").strip()),
        "openai_configured": bool(env.get("OPENAI_API_KEY", "").strip()),
        "anthropic_configured": bool(env.get("ANTHROPIC_API_KEY", "").strip()),
        "gemini_configured": bool(env.get("GEMINI_API_KEY", "").strip() or env.get("GEMINI_PAID_API_KEY", "").strip()),
        "openrouter_configured": bool(env.get("OPENROUTER_API_KEY", "").strip()),
        "typesafe_configured": bool(env.get("TYPESAFE_API_KEY", "").strip()),
        "groq_configured": bool(env.get("GROQ_API_KEY", "").strip()),
        "deepseek_configured": bool(env.get("DEEPSEEK_API_KEY", "").strip()),
        "ollama_running": bool(ollama_rt and ollama_rt["reachable"]),
        "ollama_models": list(ollama_rt["models"]) if ollama_rt else [],
        "lm_studio_running": bool(lm_rt and lm_rt["reachable"]),
        "lm_studio_models": list(lm_rt["models"]) if lm_rt else [],
        "local_llama_bin": find_llama_server_binary() is not None,
        "local_llama_running": is_tcp_open(cfg.router.local_llama_url),
        "ocu_installed": shutil.which("ocu") is not None,
        "npm_available": shutil.which("npm") is not None,
        "npx_available": shutil.which("npx") is not None,
    }
    best_for_pc = _build_best_for_pc(
        ram_total_gb=ram_total_gb, voice=voice, backends=backends, rec_mic=rec_mic,
        core_audio_ready=core_audio_ready, core_missing_human=str(free_summary["missing_human"]),
    )

    os_label = f"{platform.system()} {platform.release()} ({platform.machine()})"
    return {
        "needs_setup": (not audio_ready) or (not cfg_exists),
        "audio_models_ready": audio_ready,
        "voice": voice,
        "best_for_pc": best_for_pc,
        "router_readiness": {
            "ready": readiness.ready, "code": readiness.code, "title": readiness.title,
            "detail": readiness.detail, "action_hint": readiness.action_hint,
            "gguf_path": readiness.gguf_path, "llama_server_bin": readiness.llama_server_bin,
        },
        "host": {
            "platform": sys.platform, "os_label": os_label, "arch": platform.machine(),
            "cpu": platform.processor() or platform.machine(), "cpu_cores": psutil.cpu_count(logical=True) or 1,
            "ram_total_gb": round(ram_total_gb, 1), "ram_available_gb": ram_avail_gb, "gpu": gpu,
            "disk_free_gb": disk_free_gb, "cache_root": str(cache_root), "models_dir": str(models_dir),
            "config_path": str(cfg_path), "config_exists": cfg_exists, "configured_profile": cfg.profile,
            "configured_stt_engine": cfg.audio.stt_engine, "configured_mic": cfg.audio.input_device,
            "configured_frontier_cap_usd": cfg.vision.frontier_burst_monthly_cap_usd,
            "configured_execution_mode": cfg.safety.execution_mode.value,
        },
        "recommendation": {
            "profile": rec_profile, "moonshine": rec_moonshine, "voice_engine": "whisper_server", "rationale": rationale,
        },
        "profiles": profiles, "microphones": mics, "recommended_mic": rec_mic,
        "drives": drives, "local_runtimes": local_runtimes,
        "what_leaves_your_pc": [
            {"layer": "Audio / Mic / Clap / VAD / Whisper STT / TTS", "location": "100% Local On-Device", "leaves_pc": False},
            {"layer": "Tier-0 / 1.5 Fast-Path (Apps, Volume, Macros)", "location": "100% Local Offline", "leaves_pc": False},
            {"layer": "Tier-1 Router & Tier-2 Planner", "location": "Local (Ollama/LM Studio/llama) or Chosen BYOM/Codex Brain", "leaves_pc": True},
            {"layer": "Tier-3 Vision Fallback", "location": "RAM-only on demand; Blindfold + Private App Scope enforced", "leaves_pc": True},
        ],
        "backends": backends,
        "doctor_checks": [c.to_dict() for c in doctor_report.checks],
    }


def run_setup_install(
    *,
    profile: str = "free_hybrid",
    moonshine: str = "small",
    voice_engine: str = "whisper_server",
    include_moonshine: bool = False,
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
    """Install Whisper large-v3-turbo (reusing existing binaries) + core VAD/clap models and save config."""
    emit = emit_fn or (lambda evt: print(json.dumps(evt, separators=(",", ":")), flush=True))
    if cache_dir is not None:
        cache_root = normalize_cache_root(cache_dir)
        models_dir = cache_root / "models"
    else:
        models_dir = resolve_cache_dir(None)
        cache_root = models_dir.parent
    models_dir.mkdir(parents=True, exist_ok=True)
    ensure_no_moonshine_onnx(models_dir)

    engine = (voice_engine or "whisper_server").strip().lower()
    moonshine_variant = moonshine if moonshine in {"small", "tiny"} else "small"
    wants_whisper = engine in {"whisper_server", "whisper_cpp", "hybrid", "auto"}
    wants_moonshine = bool(include_moonshine) or engine in {"moonshine", "hybrid"}
    persisted_stt = (
        "moonshine" if (engine == "moonshine" and not wants_whisper)
        else ("hybrid" if wants_moonshine else ("whisper_cpp" if engine == "whisper_cpp" else "whisper_server"))
    )

    artifacts = _select_setup_artifacts(profile, moonshine_variant, include_moonshine=wants_moonshine)
    total_bytes = sum(a.size_bytes for a in artifacts)
    emit({
        "type": "stage", "stage": "models",
        "message": f"Installing {len(artifacts)} verified core model files ({format_size(total_bytes)})",
        "total_artifacts": len(artifacts), "total_bytes": total_bytes,
    })

    has_ort = inspector is not None or importlib.util.find_spec("onnxruntime") is not None
    completed_before = 0
    owns_client = client is None
    active_client = client or httpx.Client(timeout=httpx.Timeout(30.0, read=120.0))
    whisper_res: dict[str, Any] | None = None
    try:
        for idx, artifact in enumerate(artifacts, start=1):
            base_done = completed_before

            def _on_progress(art: Any, done: int, total: int, status: str, *, _idx: int = idx, _base: int = base_done) -> None:
                emit({
                    "type": "progress", "artifact_id": art.id, "relpath": art.relpath, "index": _idx, "total": len(artifacts),
                    "bytes_done": done, "bytes_total": total, "overall_done": min(total_bytes, _base + done),
                    "overall_total": total_bytes, "status": status,
                })

            download_artifact(artifact, models_dir, client=active_client, verify_onnx=has_ort, inspector=inspector, on_progress=_on_progress)
            completed_before += artifact.size_bytes

        if wants_whisper:
            emit({"type": "stage", "stage": "whisper", "message": "Setting up Whisper large-v3-turbo (reusing existing binary if found)…"})

            def _on_whisper_progress(done: int, total: int, status: str) -> None:
                emit({
                    "type": "progress", "artifact_id": "whisper_large_v3_turbo", "relpath": f"whisper/{DEFAULT_WHISPER_MODEL}",
                    "index": 1, "total": 1, "bytes_done": done, "bytes_total": total,
                    "overall_done": done, "overall_total": total, "status": status,
                })

            whisper_res = install_whisper_cpp(
                cache_dir=models_dir,
                log=lambda msg: emit({"type": "stage", "stage": "whisper", "message": msg}),
                client=active_client,
                on_progress=_on_whisper_progress,
            )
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
        profile=profile, moonshine=moonshine_variant, input_device=input_device,
        allow_bluetooth_hfp=allow_bluetooth_hfp, provider_mode=provider_mode,
        frontier_cap_usd=frontier_cap_usd, cache_root=cache_root if cache_dir is not None else None,
        config_path=config_path, secrets=secrets,
    )
    _persist_audio_stt_settings(written_cfg, stt_engine=persisted_stt, stt_language="auto")
    summary = {
        "type": "done", "ok": True, "profile": profile, "moonshine": moonshine_variant,
        "voice_engine": persisted_stt, "stt_language": "auto", "include_moonshine": wants_moonshine,
        "whisper": whisper_res, "config_path": str(written_cfg), "models_dir": str(models_dir), "ocu": ocu_note,
    }
    emit(summary)
    return summary


__all__ = [
    "ALLOWED_SECRET_KEYS", "build_live_systemone_client", "load_user_env_file", "probe_gpu_info",
    "probe_microphones", "probe_storage_drives", "resolve_default_config_path", "resolve_default_macros_path",
    "run_mic_test", "run_setup_install", "scan_pc", "user_config_dir", "write_user_config",
]
