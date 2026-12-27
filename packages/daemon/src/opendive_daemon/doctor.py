"""Hardware, macOS TCC, audio, license hygiene, models cache, MCP, and local-LLM preflight."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import os
import platform
import re
import shutil
import socket
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import psutil

from opendive_mcp.mouse_guard import (
    check_macos_accessibility,
    check_macos_input_monitoring,
    check_macos_screen_recording,
)
from opendive_protocol.config import OpenDiveConfig, ProfileName

CheckStatus = Literal["ok", "warn", "fail", "skip"]
MIN_PYTHON = (3, 12)
FORBIDDEN_PACKAGES: frozenset[str] = frozenset({"torch", "torchvision", "torchaudio", "transformers", "scipy", "kokoro-onnx", "phonemizer", "espeakng-loader"})
FORBIDDEN_LICENSE_RE = re.compile(r"\b(agpl|gplv?\d|gnu general public license|gnu lesser|lgpl|cpml|cc-by-nc|non-commercial|noncommercial)\b", re.IGNORECASE)
PERMISSIVE_LICENSE_RE = re.compile(r"\b(mit|apache|bsd|isc|psf|python software foundation|mpl|unlicense|0bsd)\b", re.IGNORECASE)
DUAL_PERMISSIVE_ALLOW: frozenset[str] = frozenset({"packaging", "filelock", "chardet"})
BLUETOOTH_HFP_TRANSPORTS: frozenset[str] = frozenset({"blue", "blea"})
BLUETOOTH_NAME_TOKENS: tuple[str, ...] = ("airpods", "bluetooth", "hfp", "hands-free", "hands free", "ag audio")
MODEL_FILE_EXTS: frozenset[str] = frozenset({".ort", ".onnx", ".gguf", ".bin"})


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    """Single preflight check outcome produced by ``run_doctor``."""

    name: str
    status: CheckStatus
    summary: str
    remediation: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "summary": self.summary, "remediation": self.remediation, "details": dict(self.details)}


@dataclass(frozen=True, slots=True)
class DoctorReport:
    """Aggregated OpenDive preflight report supporting human text and ``--json`` output."""

    platform: str
    arch: str
    python_version: str
    total_ram_gb: float
    recommended_profile: ProfileName
    profile_rationale: str
    configured_profile: ProfileName
    checks: tuple[DoctorCheck, ...]

    @property
    def ok(self) -> bool:
        return all(check.status != "fail" for check in self.checks)

    @property
    def has_warnings(self) -> bool:
        return any(check.status == "warn" for check in self.checks)

    def get_check(self, name: str) -> DoctorCheck | None:
        return next((c for c in self.checks if c.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "healthy": self.ok, "has_warnings": self.has_warnings, "platform": self.platform, "arch": self.arch,
            "python_version": self.python_version, "total_ram_gb": round(self.total_ram_gb, 2),
            "configured_profile": self.configured_profile, "recommended_profile": self.recommended_profile,
            "profile_rationale": self.profile_rationale, "checks": [check.to_dict() for check in self.checks],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def format_text(self) -> str:
        badges = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL", "skip": "SKIP"}
        lines = [
            "OpenDive Doctor Preflight",
            f"Host: {self.platform} ({self.arch}) | Python {self.python_version} | RAM {self.total_ram_gb:.1f} GB",
            f"Recommended profile: {self.recommended_profile} (configured: {self.configured_profile})",
            f"Rationale: {self.profile_rationale}", "",
        ]
        for check in self.checks:
            lines.append(f"[{badges[check.status]}] {check.name}: {check.summary}")
            if check.remediation:
                lines.append(f"       fix: {check.remediation}")
        warn_count = sum(1 for c in self.checks if c.status == "warn")
        fail_count = sum(1 for c in self.checks if c.status == "fail")
        lines.extend(["", f"Result: {'PASS' if self.ok else 'FAIL'} ({fail_count} failed, {warn_count} warnings)"])
        return "\n".join(lines)


def recommend_profile_with_rationale(total_ram_gb: float, *, offline: bool = False) -> tuple[ProfileName, str]:
    """Recommend a hardware profile and rationale from host RAM in GiB."""
    ram = max(0.0, float(total_ram_gb))
    if offline:
        if ram >= 16.0:
            return "local_16gb", f"{ram:.1f} GB RAM supports fully local routing plus 4B VLM ('local_16gb')."
        return "local_8gb", f"{ram:.1f} GB RAM fits offline 4B Q4_K_M routing + 2B VLM ('local_8gb')."
    if ram >= 16.0:
        return "local_16gb", f"{ram:.1f} GB RAM (>= 16 GB) has headroom for 100% offline local AI ('local_16gb' - free, zero quota; or 'paid_hybrid' for optional BYO-key cloud fast lane)."
    if ram < 12.0:
        return "free_hybrid", f"{ram:.1f} GB RAM (< 12 GB) fits local-first voice + commands with optional cloud fallback ('free_hybrid'; or 'local_8gb' for 100% offline local AI)."
    return "free_hybrid", f"{ram:.1f} GB RAM (12-16 GB) fits local-first + optional cloud fallback ('free_hybrid'; or 'local_8gb' for 100% offline local AI)."


def recommend_profile(total_ram_gb: float, *, offline: bool = False) -> ProfileName:
    """Recommend an OpenDive profile name for a host's total RAM in GiB."""
    return recommend_profile_with_rationale(total_ram_gb, offline=offline)[0]


def _norm_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def _is_bluetooth_hfp_device(name: str, transport: str = "") -> bool:
    return transport.strip().lower() in BLUETOOTH_HFP_TRANSPORTS or any(
        token in name.lower() for token in BLUETOOTH_NAME_TOKENS
    )


def _resolve_models_dir(overrides: Mapping[str, Any]) -> Path:
    if overrides.get("models_dir") is not None:
        return Path(overrides["models_dir"])
    if overrides.get("cache_dir") is not None:
        return Path(overrides["cache_dir"]) / "models"
    env_cache = os.environ.get("OPENDIVE_CACHE_DIR")
    return (Path(env_cache) if env_cache else Path.home() / ".cache" / "opendive") / "models"


def _parse_python_tuple(version_str: str) -> tuple[int, int]:
    parts = re.findall(r"\d+", version_str)
    return (int(parts[0]) if len(parts) > 0 else 0, int(parts[1]) if len(parts) > 1 else 0)


def _check_python_and_licenses(python_version: str, overrides: Mapping[str, Any]) -> DoctorCheck:
    issues: list[str] = [f"Python {python_version} < 3.12"] if _parse_python_tuple(python_version) < MIN_PYTHON else []
    raw_pkgs = overrides.get("installed_packages")
    if raw_pkgs is not None:
        packages = [(str(k), "override", str(v)) for k, v in raw_pkgs.items()] if isinstance(raw_pkgs, Mapping) else [(str(n), str(v), str(lic)) for n, v, lic in raw_pkgs]
    else:
        packages = []
        for dist in importlib_metadata.distributions():
            if not (name := dist.metadata.get("Name", "")):
                continue
            fields = [
                dist.metadata.get("License-Expression", "") or "", dist.metadata.get("License", "") or "",
                *(c for c in (dist.metadata.get_all("Classifier") or []) if c.startswith("License ::")),
            ]
            packages.append((name, dist.version, " | ".join(fields)))
    for raw_name, version, lic in packages:
        name = _norm_pkg(raw_name)
        if name in FORBIDDEN_PACKAGES:
            issues.append(f"Forbidden package installed: {name}=={version}")
        elif name not in DUAL_PERMISSIVE_ALLOW and FORBIDDEN_LICENSE_RE.search(lic) and not (PERMISSIVE_LICENSE_RE.search(lic) and " OR " in lic):
            issues.append(f"Non-permissive license on {name}=={version}: {lic[:100]}")
    if issues:
        return DoctorCheck(
            name="python_and_licenses", status="fail", summary=f"{len(issues)} Python/license hygiene issue(s): {issues[0]}",
            remediation="Use Python >= 3.12 and remove forbidden or copyleft dependencies.", details={"issues": issues, "checked_packages": len(packages)},
        )
    return DoctorCheck(
        name="python_and_licenses", status="ok",
        summary=f"Python {python_version}; {len(packages)} packages checked, license hygiene clean", details={"checked_packages": len(packages)},
    )


def _check_macos_tcc(host_platform: str, overrides: Mapping[str, Any]) -> list[DoctorCheck]:
    if host_platform != "darwin":
        return [DoctorCheck(name="macos_tcc", status="skip", summary=f"Not applicable on {host_platform}")]

    tcc_override = overrides.get("tcc")
    tcc_map: Mapping[str, bool | None] = tcc_override if isinstance(tcc_override, Mapping) else {}
    specs = (
        ("tcc_accessibility", "Accessibility", tcc_map["accessibility"] if "accessibility" in tcc_map else check_macos_accessibility(), "Enable in System Settings > Privacy & Security > Accessibility."),
        ("tcc_screen_recording", "Screen Recording", tcc_map["screen_recording"] if "screen_recording" in tcc_map else check_macos_screen_recording(), "Enable in System Settings > Privacy & Security > Screen & System Audio Recording."),
        ("tcc_input_monitoring", "Input Monitoring (CGPreflightListenEventAccess)", tcc_map["input_monitoring"] if "input_monitoring" in tcc_map else check_macos_input_monitoring(), "Enable in System Settings > Privacy & Security > Input Monitoring (required for passive 2xEsc and physical mouse override)."),
    )
    checks: list[DoctorCheck] = []
    for name, label, granted, fix in specs:
        if granted is True:
            checks.append(DoctorCheck(name=name, status="ok", summary=f"{label}: granted"))
        elif granted is False:
            checks.append(DoctorCheck(name=name, status="warn", summary=f"{label}: missing", remediation=fix, details={"granted": False}))
        else:
            checks.append(DoctorCheck(name=name, status="skip", summary=f"{label}: probe unavailable", details={"granted": None}))
    return checks


def _probe_live_audio_devices() -> list[dict[str, Any]] | None:
    try:
        import sounddevice as sd  # type: ignore[import-not-found]

        raw_devices = sd.query_devices()
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else None
        return [
            {
                "index": idx, "name": str(dev.get("name", f"input-{idx}")),
                "max_input_channels": int(dev.get("max_input_channels", 0)),
                "transport": str(dev.get("transport", "unknown")), "is_default_input": idx == default_in,
            }
            for idx, dev in enumerate(raw_devices)
            if int(dev.get("max_input_channels", 0)) > 0
        ]
    except Exception:
        return None


def _check_audio_input(overrides: Mapping[str, Any]) -> DoctorCheck:
    devices: Sequence[Mapping[str, Any]] | None = overrides["audio_devices"] if "audio_devices" in overrides else _probe_live_audio_devices()
    if devices is None:
        return DoctorCheck(name="audio_input", status="skip", summary="Audio device probe unavailable")
    inputs = [d for d in devices if int(d.get("max_input_channels", 1)) > 0]
    if not inputs:
        return DoctorCheck(
            name="audio_input", status="warn", summary="No audio input devices detected",
            remediation="Connect a built-in or wired USB microphone before starting voice mode.",
        )
    default_dev = next((d for d in inputs if bool(d.get("is_default_input") or d.get("default_input"))), inputs[0])
    dev_name, transport = str(default_dev.get("name", "unknown")), str(default_dev.get("transport", ""))
    details = {"default_input": dev_name, "transport": transport, "input_count": len(inputs)}
    if _is_bluetooth_hfp_device(dev_name, transport):
        return DoctorCheck(
            name="audio_input", status="warn",
            summary=f"Default input '{dev_name}' is Bluetooth HFP (degrades duplex audio & AEC)",
            remediation="Pin a built-in or wired USB microphone in config.toml [audio].input_device.", details=details,
        )
    return DoctorCheck(name="audio_input", status="ok", summary=f"Default input '{dev_name}' ({len(inputs)} input device(s) available)", details=details)


def _check_models_cache(models_dir: Path, recommended_profile: ProfileName) -> DoctorCheck:
    if not models_dir.exists():
        return DoctorCheck(
            name="models_cache", status="warn", summary=f"Models cache missing at {models_dir}",
            remediation=f"Run: uv run python scripts/download_models.py --profile {recommended_profile}",
            details={"models_dir": str(models_dir), "exists": False, "file_count": 0},
        )
    model_files = [p for p in models_dir.rglob("*") if p.is_file() and p.suffix.lower() in MODEL_FILE_EXTS]
    moonshine_dir = models_dir / "moonshine"
    stray_onnx = [str(p.relative_to(models_dir)) for p in moonshine_dir.rglob("*.onnx") if p.is_file()] if moonshine_dir.exists() else []
    if stray_onnx:
        return DoctorCheck(
            name="models_cache", status="fail", summary=f"Forbidden .onnx files under moonshine cache: {', '.join(stray_onnx)}",
            remediation="Remove stray .onnx files under moonshine/ and re-run download_models.py.",
            details={"models_dir": str(models_dir), "stray_moonshine_onnx": stray_onnx},
        )
    if not model_files:
        return DoctorCheck(
            name="models_cache", status="warn", summary=f"Models cache at {models_dir} is empty",
            remediation=f"Run: uv run python scripts/download_models.py --profile {recommended_profile}",
            details={"models_dir": str(models_dir), "exists": True, "file_count": 0},
        )
    return DoctorCheck(
        name="models_cache", status="ok", summary=f"{len(model_files)} model artifact(s) cached in {models_dir}",
        details={"models_dir": str(models_dir), "exists": True, "file_count": len(model_files)},
    )


def _which_binary(name: str, overrides: Mapping[str, Any]) -> str | None:
    bin_overrides = overrides.get("binaries")
    if isinstance(bin_overrides, Mapping) and name in bin_overrides:
        val = bin_overrides[name]
        return str(val) if val else None
    return shutil.which(name)


def _check_mcp_binaries(overrides: Mapping[str, Any]) -> DoctorCheck:
    found = {name: _which_binary(name, overrides) for name in ("ocu", "npx", "node")}
    missing = [name for name, path in found.items() if not path]
    if missing:
        return DoctorCheck(
            name="mcp_binaries", status="warn", summary=f"Missing MCP helper binary(ies): {', '.join(missing)}",
            remediation="Install Node.js (for npx @playwright/mcp) and `ocu` for Tier-2 MCP agents.", details={"binaries": found},
        )
    return DoctorCheck(name="mcp_binaries", status="ok", summary="All MCP binaries found (ocu, npx, node)", details={"binaries": found})


def _probe_loopback_port(host: str, port: int, timeout_s: float = 0.05) -> bool:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _check_ai_accounts(overrides: Mapping[str, Any]) -> DoctorCheck:
    from opendive_mcp.subscription_cli import detect_claude_auth
    from opendive_mcp.visual_planner import find_codex_binary

    raw_env = overrides.get("env")
    env: Mapping[str, Any] = raw_env if isinstance(raw_env, Mapping) else os.environ
    ready: list[str] = []
    if (env.get("GEMINI_PAID_API_KEY") or env.get("GEMINI_API_KEY") or "").strip():
        ready.append("Gemini API")
    if (env.get("OPENROUTER_API_KEY") or "").strip():
        ready.append("OpenRouter")
    if (env.get("ANTHROPIC_API_KEY") or "").strip():
        ready.append("Anthropic API")
    if (env.get("OPENAI_API_KEY") or "").strip():
        ready.append("OpenAI API")
    if (env.get("GROQ_API_KEY") or "").strip():
        ready.append("Groq")
    if (env.get("DEEPSEEK_API_KEY") or "").strip():
        ready.append("DeepSeek")
    claude_inst, claude_auth = detect_claude_auth(overrides)
    if claude_auth:
        ready.append("Claude Plan (CLI)")
    codex_ok = bool(overrides.get("codex_logged_in")) if "codex_logged_in" in overrides else (find_codex_binary() is not None and (Path.home() / ".codex" / "auth.json").is_file())
    if codex_ok:
        ready.append("ChatGPT Plan (Codex)")
    if ready:
        return DoctorCheck(name="ai_accounts", status="ok", summary=f"Connected: {', '.join(ready)}", details={"connected": ready, "claude_installed": claude_inst})
    return DoctorCheck(
        name="ai_accounts", status="warn",
        summary="No cloud subscription or API key connected (local shortcuts still work)",
        remediation="Pick a 1-click preset in Setup (Gemini, Claude Plan, ChatGPT Plan, OpenRouter, or Local Ollama).",
        details={"connected": [], "claude_installed": claude_inst},
    )


def _check_local_llm_servers(config: OpenDiveConfig, overrides: Mapping[str, Any]) -> DoctorCheck:
    llama_bin, ollama_bin = _which_binary("llama-server", overrides), _which_binary("ollama", overrides)
    reach_override, parsed = overrides.get("local_llm_reachable"), urlparse(config.router.local_llama_url)
    if isinstance(reach_override, Mapping):
        llama_up, ollama_up = bool(reach_override.get("llama-server", False)), bool(reach_override.get("ollama", False))
    else:
        llama_up = _probe_loopback_port(parsed.hostname or "127.0.0.1", parsed.port or 8080)
        ollama_up = _probe_loopback_port("127.0.0.1", 11434)

    details = {"llama_server_bin": llama_bin, "ollama_bin": ollama_bin, "llama_server_reachable": llama_up, "ollama_reachable": ollama_up}
    present = [
        label for label, ok in (
            ("llama-server (running)", llama_up), ("ollama (running)", ollama_up),
            ("llama-server (binary)", bool(llama_bin) and not llama_up), ("ollama (binary)", bool(ollama_bin) and not ollama_up),
        ) if ok
    ]
    if present:
        return DoctorCheck(name="local_llm_servers", status="ok", summary=f"Local LLM runtime available: {', '.join(present)}", details=details)
    is_local = config.profile in {"local_8gb", "local_16gb"}
    return DoctorCheck(
        name="local_llm_servers", status="warn", summary="Neither llama-server nor ollama found on PATH or loopback",
        remediation=("Install llama.cpp (`llama-server`) or Ollama for offline System-1 routing." if is_local else "Optional for hybrid profiles; install `llama-server` or `ollama` for offline fallback."),
        details=details,
    )


def describe_whisper_voice_status(
    whisper_info: Mapping[str, Any] | None = None, *, recommended_model: Any | None = None
) -> dict[str, Any]:
    """Build a hardware-aware plain-English Voice (STT) status row from Whisper discovery."""
    from opendive_daemon import stt_hardware as _stt_hw
    from opendive_daemon.whisper_installer import find_existing_whisper_model

    rec = _stt_hw.recommend_whisper_model() if recommended_model is None else recommended_model
    if whisper_info is None:
        if (apple_row := _stt_hw.probe_apple_speech_doctor_status()) is not None:
            return apple_row
        from opendive_audio.whisper_stt import detect_whisper_installation
        base_info = dict(detect_whisper_installation())
        if (best_model := find_existing_whisper_model(preferred_models=_stt_hw.preferred_whisper_model_order(rec))) is not None:
            base_info["model_path"], base_info["model_name"] = best_model, best_model.name
        info: Mapping[str, Any] = base_info
    else:
        info = whisper_info
    model_path = info.get("model_path")
    model_name = info.get("model_name") or (Path(str(model_path)).name if model_path else None)
    return _stt_hw.format_doctor_whisper_status(rec=rec, srv_bin=info.get("server_binary"), cli_bin=info.get("cli_binary"), model_path=model_path, model_name=model_name)


def build_recommended_setup_summary(snap: Mapping[str, Any], report: DoctorReport) -> dict[str, Any]:
    """Explain the local-first hardware-matched Whisper + Local AI (+ optional cloud fallback) stack."""
    from opendive_daemon.stt_hardware import recommend_whisper_model

    rec_stt = recommend_whisper_model(total_ram_gb=report.total_ram_gb, platform=report.platform, machine=report.arch)
    local_chk = report.get_check("local_llm_servers")
    ld = local_chk.details if local_chk is not None else {}
    local_ai = (
        "Local Ollama (100% Free · Zero Quota)" if (ld.get("ollama_reachable") or ld.get("ollama_bin"))
        else "Local llama-server (100% Free · Zero Quota)" if (ld.get("llama_server_reachable") or ld.get("llama_server_bin"))
        else "Local AI (Ollama / llama-server - 100% Free, Zero Quota)"
    )
    vision = snap.get("vision_brain", {})
    fallback = f"Optional fallback: {vision.get('summary')}" if bool(vision.get("ok")) else "Optional cloud fallback (Gemini / Claude / OpenRouter / paid ChatGPT Codex) for hard visual tasks"
    labels = (("voice_stt", "Voice (STT)"), ("microphone", "Microphone"), ("fast_router", "Fast Router"), ("vision_brain", "Vision Brain"), ("desktop_control", "Desktop Control"))
    already_ready = (["Local AI"] if local_chk is not None and local_chk.status == "ok" else []) + [t for k, t in labels if bool(snap.get(k, {}).get("ok"))]
    one_click = [f"{t} -> {snap[k]['fix']}" for k, t in labels if not bool(snap.get(k, {}).get("ok")) and snap.get(k, {}).get("fix")]
    return {
        "title": "Recommended for Your PC (Local-First · Zero Quota)",
        "best_stack": f"Local First: {rec_stt.short_label} ({rec_stt.expected_ms_label}) + {local_ai} + {fallback}",
        "why": f"{rec_stt.short_label} ({rec_stt.size_mb} MB) and everyday commands (open apps, scroll, tabs, volume) run 100% locally for free with zero quota. {rec_stt.reason}.",
        "hardware_note": f"{report.total_ram_gb:.1f} GB RAM -> recommended profile '{report.recommended_profile}' · STT '{rec_stt.filename}' ({rec_stt.expected_ms_label})",
        "already_ready": already_ready, "one_click_setup": one_click,
    }


def build_doctor_dashboard(
    config: OpenDiveConfig, report: DoctorReport, *,
    env: Mapping[str, str] | None = None, probe_local: bool = True, whisper_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the 5-item status snapshot upgraded with Whisper-first detection and local-first PC recommendation."""
    from opendive_daemon.doctor_ping import build_status_snapshot
    from opendive_daemon.stt_hardware import recommend_whisper_model

    snap = build_status_snapshot(config, report, env=env, probe_local=probe_local)
    rec_stt = recommend_whisper_model(total_ram_gb=report.total_ram_gb, platform=report.platform, machine=report.arch)
    snap["voice_stt"] = describe_whisper_voice_status(whisper_info, recommended_model=rec_stt)
    vb = dict(snap.get("vision_brain") or {})
    if vb.get("ok") and "codex" in str(vb.get("summary", "")).lower():
        vb["summary"] = f"{vb['summary']} (uses paid ChatGPT subscription quota - 5-hr limit)"
        vb["fix"] = "Counts against your paid ChatGPT Plus/Pro 5-hour window; best used as an optional fallback after local commands & Local AI."
    elif not vb.get("ok"):
        vb["summary"] = "Optional (everyday commands & Whisper voice already run 100% locally for free)"
        vb["fix"] = "Local-first: install Ollama or llama-server (100% Free, Zero Quota), or add an optional cloud API key / paid ChatGPT Codex"
    snap["vision_brain"], snap["recommended"] = vb, build_recommended_setup_summary(snap, report)
    return snap


def format_doctor_dashboard(
    config: OpenDiveConfig, report: DoctorReport, *,
    env: Mapping[str, str] | None = None, probe_local: bool = True, whisper_info: Mapping[str, Any] | None = None,
) -> str:
    """Render the plain-English status dashboard + 'Recommended for Your PC' guide."""
    snap = build_doctor_dashboard(config, report, env=env, probe_local=probe_local, whisper_info=whisper_info)
    rows = (("1. Voice (STT)    ", snap["voice_stt"]), ("2. Microphone     ", snap["microphone"]), ("3. Fast Router    ", snap["fast_router"]), ("4. Vision Brain   ", snap["vision_brain"]), ("5. Desktop Control", snap["desktop_control"]))
    bar, sep = "=" * 64, "-" * 64
    lines = [bar, "  OpenDive Status Dashboard", bar]
    for label, item in rows:
        lines.append(f"  {label}: [{'OK  ' if item['ok'] else 'WARN'}] {item['summary']}")
        if item.get("fix"):
            lines.append(f"                      {'Tip' if item['ok'] else 'Fix'}: {item['fix']}")
    rec = snap["recommended"]
    ready_str = ", ".join(rec["already_ready"]) if rec["already_ready"] else "None yet"
    lines.extend([sep, f"  {rec['title']}", sep, f"  Best stack    : {rec['best_stack']}", f"  Why           : {rec['why']}", f"  Already ready : {ready_str}"])
    lines.extend(
        [f"{'  1-click setup : ' if i == 0 else '                  '}{s}" for i, s in enumerate(rec["one_click_setup"])]
        or ["  1-click setup : None - everything is already ready on your PC!"]
    )
    lines.append(bar)
    return "\n".join(lines)


def run_doctor(config: OpenDiveConfig | None = None, *, probe_overrides: dict[str, Any] | None = None) -> DoctorReport:
    """Run all OpenDive environment, TCC, audio, cache, MCP, and local-LLM preflight checks."""
    cfg, overrides = (config if config is not None else OpenDiveConfig()), (probe_overrides or {})
    host_platform = str(overrides.get("platform") or sys.platform)
    host_arch = str(overrides.get("arch") or platform.machine())
    python_version = str(overrides.get("python_version") or platform.python_version())
    total_ram_gb = float(overrides["total_ram_gb"]) if overrides.get("total_ram_gb") is not None else float(psutil.virtual_memory().total) / float(1024**3)
    rec_profile, rationale = recommend_profile_with_rationale(total_ram_gb)
    models_dir = _resolve_models_dir(overrides)
    ram_status: CheckStatus = "ok" if total_ram_gb >= 6.0 else "warn"
    checks: list[DoctorCheck] = [
        DoctorCheck(
            name="host_hardware", status=ram_status,
            summary=f"{host_platform} ({host_arch}), {total_ram_gb:.1f} GB RAM -> recommended profile '{rec_profile}'",
            remediation="Host has < 6 GB RAM; use 'free_hybrid' with moonshine_arch='tiny_streaming'." if ram_status == "warn" else None,
            details={"platform": host_platform, "arch": host_arch, "total_ram_gb": round(total_ram_gb, 2), "recommended_profile": rec_profile},
        ),
        _check_python_and_licenses(python_version, overrides),
        *_check_macos_tcc(host_platform, overrides),
        _check_audio_input(overrides),
        _check_models_cache(models_dir, rec_profile),
        _check_mcp_binaries(overrides),
        _check_ai_accounts(overrides),
        _check_local_llm_servers(cfg, overrides),
    ]
    return DoctorReport(
        platform=host_platform, arch=host_arch, python_version=python_version, total_ram_gb=total_ram_gb,
        recommended_profile=rec_profile, profile_rationale=rationale, configured_profile=cfg.profile, checks=tuple(checks),
    )
