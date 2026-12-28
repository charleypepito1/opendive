"""Plain-English Doctor status dashboard and local-first PC recommendation helpers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from opendive_protocol.config import OpenDiveConfig

if TYPE_CHECKING:
    from opendive_daemon.doctor import DoctorReport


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
    return _stt_hw.format_doctor_whisper_status(
        rec=rec, srv_bin=info.get("server_binary"), cli_bin=info.get("cli_binary"),
        model_path=model_path, model_name=model_name,
    )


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
    fallback = (
        f"Optional fallback: {vision.get('summary')}"
        if bool(vision.get("ok"))
        else "Optional cloud fallback (Gemini / Claude / OpenRouter / paid ChatGPT Codex) for hard visual tasks"
    )
    labels = (
        ("voice_stt", "Voice (STT)"), ("microphone", "Microphone"), ("fast_router", "Fast Router"),
        ("vision_brain", "Vision Brain"), ("desktop_control", "Desktop Control"),
    )
    already_ready = (["Local AI"] if local_chk is not None and local_chk.status == "ok" else []) + [
        t for k, t in labels if bool(snap.get(k, {}).get("ok"))
    ]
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
    rows = (
        ("1. Voice (STT)    ", snap["voice_stt"]), ("2. Microphone     ", snap["microphone"]),
        ("3. Fast Router    ", snap["fast_router"]), ("4. Vision Brain   ", snap["vision_brain"]),
        ("5. Desktop Control", snap["desktop_control"]),
    )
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
