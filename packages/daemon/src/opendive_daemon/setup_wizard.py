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
from opendive_daemon.stt_hardware import recommend_whisper_model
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
    install_whisper_cpp,
    probe_whisper_installation,
)
from opendive_mcp.byom import probe_local_runtimes
from opendive_mcp.visual_planner import find_codex_binary
from opendive_mcp.visual_redactor import OnnxVisualRedactor
from opendive_protocol.config import OpenDiveConfig, load_config

_PROFILE_META: dict[str, dict[str, str]] = {
    "free_hybrid": {"title": "Local-First + Optional Cloud Fallback (Recommended)", "tagline": "Free local Whisper voice + instant local commands (zero quota). Uses local AI first and only escalates to a cloud model for hard visual tasks.", "cost": "Free locally · Optional cloud", "privacy": "Voice & everyday commands stay 100% on-device; optional cloud fallback is used only for hard visual tasks"},
    "local_8gb": {"title": "100% Offline Local (8 GB+ RAM)", "tagline": "Downloads a local AI model (~3.3 GB) so everything runs on your PC with zero cloud calls and zero quota limits.", "cost": "100% Free · Zero Quota", "privacy": "100% offline on your PC - zero cloud calls, zero quota"},
    "local_16gb": {"title": "100% Offline Local Pro (16 GB+ RAM)", "tagline": "Full local AI stack on your PC with extra RAM headroom - zero cloud calls, zero quota limits.", "cost": "100% Free · Zero Quota", "privacy": "100% offline on your PC - zero cloud calls, zero quota"},
    "paid_hybrid": {"title": "Cloud API Fast Lane (BYO Key)", "tagline": "Local Whisper voice + your own pay-as-you-go API key (Gemini, Claude, OpenAI, or OpenRouter) for fast complex screen tasks.", "cost": "Pay-as-you-go API", "privacy": "Voice stays 100% on-device; complex screen turns use your chosen API key"},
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


_CLOUD_FALLBACKS: tuple[tuple[str, str], ...] = (
    ("cloudflare_configured", "Cloudflare Workers AI (free cloud tier)"),
    ("gemini_configured", "Google Gemini (pay-as-you-go API key)"),
    ("anthropic_configured", "Anthropic Claude (pay-as-you-go API key)"),
    ("openai_configured", "OpenAI (pay-as-you-go API key)"),
    ("openrouter_configured", "OpenRouter (pay-as-you-go API key)"),
    ("codex_logged_in", "ChatGPT via Codex CLI (uses paid ChatGPT subscription quota)"),
)


def _detect_cloud_fallback(backends: Mapping[str, Any]) -> tuple[str | None, bool]:
    for key, label in _CLOUD_FALLBACKS:
        if backends.get(key):
            return label, True
    return None, False


def _detect_best_brain(backends: Mapping[str, Any]) -> tuple[str, bool]:
    if backends.get("ollama_running"):
        models = list(backends.get("ollama_models") or [])
        return f"Local Ollama{f' ({models[0]})' if models else ''} (100% Free · Zero Quota)", True
    if backends.get("lm_studio_running"):
        return "Local LM Studio (100% Free · Zero Quota)", True
    if backends.get("local_llama_running"):
        return "Local llama-server (100% Free · Zero Quota)", True
    if backends.get("ollama_installed"):
        return "Local Ollama (100% Free · Zero Quota)", False
    if backends.get("local_llama_bin"):
        return "Local llama-server (100% Free · Zero Quota)", False
    cloud_label, cloud_ready = _detect_cloud_fallback(backends)
    if cloud_ready and cloud_label:
        return f"Free Local Commands + Optional {cloud_label}", True
    return "Local AI (Ollama / llama-server - 100% Free, Zero Quota) + Optional Cloud Fallback", False


def _build_best_for_pc(
    *, ram_total_gb: float, voice: Mapping[str, Any], backends: Mapping[str, Any],
    rec_mic: str | None, core_audio_ready: bool, core_missing_human: str,
) -> dict[str, Any]:
    brain_label, brain_ready = _detect_best_brain(backends)
    cloud_label, cloud_ready = _detect_cloud_fallback(backends)
    already_ready: list[str] = []
    if voice.get("binary_found") and voice.get("binary_path"):
        already_ready.append(Path(str(voice["binary_path"])).name)
    if voice.get("model_found") and voice.get("model_name"):
        already_ready.append(f"Whisper {voice['model_name']}")
    if brain_ready:
        already_ready.append(brain_label)
    if cloud_ready and cloud_label and cloud_label not in brain_label:
        already_ready.append(f"Optional fallback: {cloud_label}")
    if rec_mic:
        already_ready.append(rec_mic)
    if backends.get("ocu_installed"):
        already_ready.append("Desktop control (ocu)")
    if core_audio_ready:
        already_ready.append("Clap, VAD & voice reply models")

    stt_label = str(voice.get("engine_label") or "Whisper")
    stt_model = str(voice.get("recommended_model_name") or "ggml-base-q5_1.bin")
    stt_mb = int(voice.get("download_mb") or voice.get("recommended_model_mb") or 60)
    needs_action: list[str] = []
    if not voice.get("binary_found"):
        needs_action.append(f"1-click install whisper-server + {stt_label} (~{stt_mb} MB)")
    elif not voice.get("model_found") or voice.get("needs_model_optimize"):
        needs_action.append(f"1-click download {stt_model} ({stt_mb} MB)")
    if not core_audio_ready:
        needs_action.append(f"1-click download mic/clap/turn models ({core_missing_human})")
    if not brain_ready:
        needs_action.append(
            "Start Ollama (100% Free · Zero Quota) or pick an optional cloud fallback below" if backends.get("ollama_installed")
            else "Select 100% Offline Local (Zero Quota) or pick an optional cloud fallback below" if backends.get("local_llama_bin")
            else "Optional: install Ollama / llama-server (100% Free · Zero Quota) or pick a cloud fallback below"
        )

    prefix = "All Ready" if not needs_action else "Best for your PC"
    fallback_note = (
        "ChatGPT Codex counts against your paid ChatGPT Plus/Pro 5-hour usage window - heavy screen tasks can burn quota quickly, so it is best kept as an optional fallback after local commands and Local AI."
        if backends.get("codex_logged_in")
        else "Use Local AI (Ollama / llama-server - 100% Free, Zero Quota) first, and add an optional cloud fallback (Gemini, Claude, OpenRouter, or paid ChatGPT Codex) only for hard multi-step visual screen tasks."
    )
    return {
        "headline": f"{prefix}: Local First - {stt_label} + {brain_label}",
        "rationale": f"Local-first setup for your {round(ram_total_gb)} GB PC: {stt_label} and everyday commands (open apps, scroll, tabs, volume) run 100% locally for free with zero quota. {fallback_note}",
        "already_ready": already_ready, "needs_action": needs_action,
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
        probe_kw: dict[str, Any] = {"cache_dir": models_dir, "check_system": bool(ov.get("check_system_whisper", True)), "recommended_model": recommend_whisper_model(total_ram_gb=ram_total_gb)}
        for src_k, dst_k in (("whisper_binary", "binary_override"), ("whisper_model", "model_override")):
            if src_k in ov:
                probe_kw[dst_k] = ov[src_k]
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
    from opendive_mcp.subscription_cli import detect_claude_auth, detect_desktop_apps

    claude_installed, claude_logged_in = detect_claude_auth(ov)
    desktop_apps = detect_desktop_apps()

    local_overridden = "local_runtimes" in ov
    ollama_installed = bool(ov["ollama_installed"]) if "ollama_installed" in ov else (bool(ollama_rt and ollama_rt["reachable"]) or (not local_overridden and shutil.which("ollama") is not None))
    local_llama_bin = bool(ov["local_llama_bin"]) if "local_llama_bin" in ov else (not local_overridden and find_llama_server_binary() is not None)
    local_llama_running = bool(ov["local_llama_running"]) if "local_llama_running" in ov else (not local_overridden and is_tcp_open(cfg.router.local_llama_url))
    env = os.environ
    backends: dict[str, Any] = {
        "codex_installed": codex_installed, "codex_logged_in": codex_logged_in,
        "claude_installed": claude_installed, "claude_logged_in": claude_logged_in,
        "chatgpt_desktop_found": bool(ov.get("chatgpt_desktop_found", desktop_apps["chatgpt_desktop_found"])),
        "claude_desktop_found": bool(ov.get("claude_desktop_found", desktop_apps["claude_desktop_found"])),
        "cloudflare_configured": bool(env.get("CLOUDFLARE_ACCOUNT_ID", "").strip() and env.get("CLOUDFLARE_API_TOKEN", "").strip()),
        "openai_configured": bool(env.get("OPENAI_API_KEY", "").strip()), "anthropic_configured": bool(env.get("ANTHROPIC_API_KEY", "").strip()),
        "gemini_configured": bool(env.get("GEMINI_API_KEY", "").strip() or env.get("GEMINI_PAID_API_KEY", "").strip()),
        "openrouter_configured": bool(env.get("OPENROUTER_API_KEY", "").strip()), "typesafe_configured": bool(env.get("TYPESAFE_API_KEY", "").strip()),
        "groq_configured": bool(env.get("GROQ_API_KEY", "").strip()), "deepseek_configured": bool(env.get("DEEPSEEK_API_KEY", "").strip()),
        "ollama_installed": ollama_installed, "ollama_running": bool(ollama_rt and ollama_rt["reachable"]),
        "ollama_models": list(ollama_rt["models"]) if ollama_rt else [],
        "lm_studio_running": bool(lm_rt and lm_rt["reachable"]), "lm_studio_models": list(lm_rt["models"]) if lm_rt else [],
        "local_llama_bin": local_llama_bin, "local_llama_running": local_llama_running,
        "ocu_installed": shutil.which("ocu") is not None, "npm_available": shutil.which("npm") is not None, "npx_available": shutil.which("npx") is not None,
    }
    best_for_pc = _build_best_for_pc(
        ram_total_gb=ram_total_gb, voice=voice, backends=backends, rec_mic=rec_mic,
        core_audio_ready=core_audio_ready, core_missing_human=str(free_summary["missing_human"]),
    )

    red_status = OnnxVisualRedactor(model_dir=cfg.vision.visual_redactor_model_dir or str(models_dir / "visual_redactor")).status()
    ext_dir = Path(__file__).resolve().parents[4] / "apps" / "browser-extension"
    os_label = f"{platform.system()} {platform.release()} ({platform.machine()})"
    return {
        "needs_setup": (not audio_ready) or (not cfg_exists), "audio_models_ready": audio_ready, "voice": voice, "best_for_pc": best_for_pc,
        "visual_redactor": {
            "enabled": cfg.vision.visual_redactor_enabled, "relax_blindfold": cfg.safety.relax_blindfold_with_visual_redactor,
            "ready": red_status.ready, "model_dir": red_status.model_dir, "model_files": list(red_status.model_files), "reason": red_status.reason, "disclaimer": red_status.disclaimer,
        },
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
            "browser_extension_dir": str(ext_dir) if ext_dir.is_dir() else "apps/browser-extension",
            "config_path": str(cfg_path), "config_exists": cfg_exists, "configured_profile": cfg.profile,
            "configured_stt_engine": cfg.audio.stt_engine, "configured_mic": cfg.audio.input_device,
            "configured_vision_model": env.get("OPENDIVE_VISION_MODEL", "").strip() or cfg.vision.cloud_vlm_model,
            "configured_thinker_model": env.get("OPENDIVE_THINKER_MODEL", "").strip() or env.get("OPENDIVE_BRAIN_MODEL", "").strip(),
            "configured_byom_model": env.get("OPENDIVE_BYOM_MODEL", "").strip() or cfg.router.byom_model,
            "configured_frontier_cap_usd": cfg.vision.frontier_burst_monthly_cap_usd,
            "configured_execution_mode": cfg.safety.execution_mode.value,
        },
        "recommendation": {
            "profile": rec_profile, "moonshine": rec_moonshine, "voice_engine": "whisper_server", "rationale": rationale,
        },
        "profiles": profiles, "microphones": mics, "recommended_mic": rec_mic,
        "drives": drives, "local_runtimes": local_runtimes,
        "what_leaves_your_pc": [
            {"layer": "Audio / Mic / Clap / VAD / Whisper STT / TTS", "location": "100% Local On-Device (Zero Quota)", "leaves_pc": False},
            {"layer": "Tier-0 / 1.5 Fast-Path (Apps, Scroll, Tabs, Volume, Macros)", "location": "100% Local Offline (Zero Quota)", "leaves_pc": False},
            {"layer": "Tier-1 Router & Tier-2 Planner", "location": "Local AI First (Ollama / LM Studio / llama-server) or Optional Cloud Fallback", "leaves_pc": True},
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
    provider_mode: str | None = None, frontier_cap_usd: float = 0.0, install_ocu: bool = False,
    visual_redactor_enabled: bool = False, relax_blindfold_with_visual_redactor: bool = False, visual_redactor_model_dir: str | None = None,
    config_path: Path | None = None, cache_dir: Path | None = None, secrets: Mapping[str, str] | None = None,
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
            rec_stt = recommend_whisper_model()
            emit({"type": "stage", "stage": "whisper", "message": f"Setting up {rec_stt.short_label} ({rec_stt.expected_ms_label}, reusing existing binary if found)…"})

            def _on_whisper_progress(done: int, total: int, status: str) -> None:
                emit({
                    "type": "progress", "artifact_id": "whisper_stt", "relpath": f"whisper/{rec_stt.filename}",
                    "index": 1, "total": 1, "bytes_done": done, "bytes_total": total,
                    "overall_done": done, "overall_total": total, "status": status,
                })

            whisper_res = install_whisper_cpp(
                cache_dir=models_dir, log=lambda msg: emit({"type": "stage", "stage": "whisper", "message": msg}),
                client=active_client, on_progress=_on_whisper_progress, recommended_model=rec_stt,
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
        frontier_cap_usd=frontier_cap_usd, visual_redactor_enabled=visual_redactor_enabled,
        relax_blindfold_with_visual_redactor=relax_blindfold_with_visual_redactor, visual_redactor_model_dir=visual_redactor_model_dir,
        cache_root=cache_root if cache_dir is not None else None, config_path=config_path, secrets=secrets,
    )
    eff_stt = persisted_stt
    if wants_whisper and isinstance(whisper_res, dict) and not whisper_res.get("ok"):
        emit({"type": "stage", "stage": "whisper", "message": f"Whisper setup note: {whisper_res.get('error') or 'unavailable'} - falling back to auto STT"})
        eff_stt = "moonshine" if wants_moonshine else "auto"
    _persist_audio_stt_settings(written_cfg, stt_engine=eff_stt, stt_language="auto")
    summary = {
        "type": "done", "ok": True, "profile": profile, "moonshine": moonshine_variant,
        "voice_engine": eff_stt, "stt_language": "auto", "include_moonshine": wants_moonshine,
        "whisper": whisper_res, "config_path": str(written_cfg), "models_dir": str(models_dir), "ocu": ocu_note,
    }
    emit(summary)
    return summary


__all__ = [
    "ALLOWED_SECRET_KEYS", "build_live_systemone_client", "load_user_env_file", "probe_gpu_info",
    "probe_microphones", "probe_storage_drives", "resolve_default_config_path", "resolve_default_macros_path",
    "run_mic_test", "run_setup_install", "scan_pc", "user_config_dir", "write_user_config",
]
