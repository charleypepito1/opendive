"""Hardware-aware local Whisper STT model recommender (fast + accurate per host)."""

from __future__ import annotations

import json
import os
import platform as _platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psutil

from opendive_daemon.gpu_runtime import GpuRuntimePlan, probe_gpu_runtime

SttHardwareTier = Literal["fast_gpu", "balanced_mid", "fast_compact"]

_HF_BASE = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"


@dataclass(frozen=True, slots=True)
class RecommendedWhisperModel:
    """Hardware-matched MIT-licensed ``whisper.cpp`` GGML model recommendation."""

    filename: str
    short_label: str
    size_mb: int
    sha256: str
    url: str
    expected_ms_label: str
    tier: SttHardwareTier
    reason: str


MODEL_LARGE_V3_TURBO = RecommendedWhisperModel(
    filename="ggml-large-v3-turbo-q5_0.bin",
    short_label="Whisper large-v3-turbo (Bilingual EN/FR)",
    size_mb=574,
    sha256="394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
    url=f"{_HF_BASE}/ggml-large-v3-turbo-q5_0.bin",
    expected_ms_label="~250-500 ms",
    tier="fast_gpu",
    reason="Discrete CUDA GPU or high-RAM Apple Silicon can run large-v3-turbo at full speed",
)

MODEL_SMALL_Q5 = RecommendedWhisperModel(
    filename="ggml-small-q5_1.bin",
    short_label="Whisper small-q5_1 (Bilingual EN/FR)",
    size_mb=190,
    sha256="ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
    url=f"{_HF_BASE}/ggml-small-q5_1.bin",
    expected_ms_label="~450-850 ms",
    tier="balanced_mid",
    reason="Balanced speed and accuracy for 12-16 GB Apple Silicon or mid-range Vulkan GPUs",
)

MODEL_BASE_Q5 = RecommendedWhisperModel(
    filename="ggml-base-q5_1.bin",
    short_label="Whisper base-q5_1 (Fast Bilingual EN/FR)",
    size_mb=60,
    sha256="422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898",
    url=f"{_HF_BASE}/ggml-base-q5_1.bin",
    expected_ms_label="~180-320 ms",
    tier="fast_compact",
    reason="Sub-300 ms latency and 60 MB footprint for 8 GB Macs and CPU-only machines (avoids 3.7s large-v3-turbo stalls)",
)

WHISPER_MODEL_SHA256: dict[str, str] = {
    MODEL_LARGE_V3_TURBO.filename: MODEL_LARGE_V3_TURBO.sha256,
    MODEL_SMALL_Q5.filename: MODEL_SMALL_Q5.sha256,
    MODEL_BASE_Q5.filename: MODEL_BASE_Q5.sha256,
}


def _host_ram_gb() -> float:
    try:
        return float(psutil.virtual_memory().total) / float(1024**3)
    except Exception:
        return 8.0


def recommend_whisper_model(
    *,
    total_ram_gb: float | None = None,
    gpu_plan: GpuRuntimePlan | None = None,
    platform: str | None = None,
    machine: str | None = None,
) -> RecommendedWhisperModel:
    """Pick the fastest accurate local Whisper model for the host's GPU and RAM."""
    plat = sys.platform if platform is None else platform
    arch = (_platform.machine() if machine is None else machine).lower()
    ram_gb = _host_ram_gb() if total_ram_gb is None else float(total_ram_gb)

    if plat == "darwin":
        is_apple_silicon = arch in {"arm64", "aarch64"}
        if is_apple_silicon and ram_gb >= 20.0:
            return MODEL_LARGE_V3_TURBO
        if is_apple_silicon and ram_gb >= 12.0:
            return MODEL_SMALL_Q5
        return MODEL_BASE_Q5

    if gpu_plan is None:
        try:
            plan = probe_gpu_runtime(platform=plat)
        except Exception:
            return MODEL_BASE_Q5
    else:
        plan = gpu_plan
    if plan.whisper_gpu_backend == "cuda" and (plan.vram_mb == 0 or plan.vram_mb >= 4000):
        return MODEL_LARGE_V3_TURBO
    if plan.whisper_gpu_backend == "vulkan" and ram_gb >= 12.0:
        return MODEL_SMALL_Q5
    return MODEL_BASE_Q5


def preferred_whisper_model_order(rec: RecommendedWhisperModel | None = None) -> tuple[str, ...]:
    """Return ordered GGML filenames prioritizing the hardware-matched model first."""
    chosen = recommend_whisper_model() if rec is None else rec
    if chosen.tier == "fast_compact":
        return (
            "ggml-base-q5_1.bin",
            "ggml-base.en-q5_1.bin",
            "ggml-base.bin",
            "ggml-base.en.bin",
            "ggml-small-q5_1.bin",
            "ggml-small.en-q5_1.bin",
            "ggml-small.bin",
            "ggml-small.en.bin",
            "ggml-large-v3-turbo-q5_0.bin",
            "ggml-large-v3-turbo-q8_0.bin",
            "ggml-large-v3-turbo.bin",
            "ggml-medium.bin",
        )
    if chosen.tier == "balanced_mid":
        return (
            "ggml-small-q5_1.bin",
            "ggml-small.en-q5_1.bin",
            "ggml-small.bin",
            "ggml-small.en.bin",
            "ggml-base-q5_1.bin",
            "ggml-base.en-q5_1.bin",
            "ggml-large-v3-turbo-q5_0.bin",
            "ggml-large-v3-turbo-q8_0.bin",
            "ggml-large-v3-turbo.bin",
            "ggml-base.bin",
            "ggml-base.en.bin",
            "ggml-medium.bin",
        )
    return (
        "ggml-large-v3-turbo-q5_0.bin",
        "ggml-large-v3-turbo-q8_0.bin",
        "ggml-large-v3-turbo.bin",
        "ggml-medium.bin",
        "ggml-small-q5_1.bin",
        "ggml-small.bin",
        "ggml-small.en.bin",
        "ggml-base-q5_1.bin",
        "ggml-base.bin",
        "ggml-base.en.bin",
    )


def is_model_oversized_for_hardware(
    model_name: str | None,
    rec: RecommendedWhisperModel | None = None,
) -> bool:
    """Return True when an installed Whisper model is too slow/heavy for this host."""
    if not model_name:
        return False
    chosen = recommend_whisper_model() if rec is None else rec
    low = model_name.strip().lower()
    if chosen.tier == "fast_compact":
        return "large" in low or "medium" in low
    if chosen.tier == "balanced_mid":
        return low == "large-v3-turbo.bin" or ("large" in low and "q5" not in low)
    return False


def build_whisper_probe_payload(
    *,
    rec: RecommendedWhisperModel,
    bin_path: Path | None,
    model_path: Path | None,
    cuda_ready: bool,
    needs_cuda_upgrade: bool,
    needs_model_optimize: bool,
) -> dict[str, Any]:
    """Assemble the normalized ``probe_whisper_installation`` payload & human status line."""
    binary_found, model_found = bin_path is not None, model_path is not None
    model_label = model_path.name if model_path is not None else None
    ready = binary_found and model_found and not needs_cuda_upgrade and not needs_model_optimize
    full_dl_mb = rec.size_mb + 36
    download_mb = 0 if ready else (
        38 if (needs_cuda_upgrade and model_found and not needs_model_optimize)
        else (rec.size_mb if (binary_found and not needs_cuda_upgrade) else full_dl_mb)
    )
    bin_label = bin_path.name if bin_path is not None else "whisper-server"
    if ready:
        status_text = f"Already installed ({bin_label} + {model_label}) - zero download"
    elif needs_model_optimize:
        status_text = f"{model_label} is too heavy for this hardware - 1-click switch to {rec.filename} ({rec.size_mb} MB, {rec.expected_ms_label})"
    elif needs_cuda_upgrade and model_found:
        status_text = f"Found CPU {bin_label} - 1-click upgrade to CUDA 12.4 GPU (~38 MB, ~6x faster)"
    elif binary_found:
        status_text = f"Found {bin_label} on your PC - just downloads {rec.filename} ({rec.size_mb} MB, {rec.expected_ms_label})"
    elif model_found:
        status_text = f"Found {model_label} - 1-click installs whisper-server"
    else:
        status_text = f"1-click download (~{full_dl_mb} MB) for {rec.short_label} ({rec.expected_ms_label})"

    return {
        "recommended_engine": "whisper_server",
        "engine_label": rec.short_label,
        "recommended_model_name": rec.filename,
        "recommended_model_mb": rec.size_mb,
        "recommended_model_ms": rec.expected_ms_label,
        "recommended_model_reason": rec.reason,
        "binary_found": binary_found,
        "binary_path": str(bin_path) if bin_path is not None else None,
        "model_found": model_found,
        "model_name": model_label,
        "cuda_ready": cuda_ready,
        "needs_cuda_upgrade": needs_cuda_upgrade,
        "needs_model_optimize": needs_model_optimize,
        "ready": ready,
        "download_mb": download_mb,
        "status_text": status_text,
    }


def format_doctor_whisper_status(
    *,
    rec: RecommendedWhisperModel,
    srv_bin: Any,
    cli_bin: Any,
    model_path: Any,
    model_name: str | None,
) -> dict[str, Any]:
    """Build the hardware-aware Voice (STT) dashboard row for ``doctor.py``."""
    fix_cmd = "Run: uv run opendive doctor --fix"
    if (srv_bin or cli_bin) and model_path and is_model_oversized_for_hardware(model_name, rec):
        return {
            "ok": False,
            "summary": f"Whisper {model_name} is too slow for this hardware; switch to {rec.filename} ({rec.size_mb} MB, {rec.expected_ms_label})",
            "fix": fix_cmd,
            "ready": False,
            "model_name": model_name,
            "recommended_model_name": rec.filename,
            "binary_path": str(srv_bin or cli_bin),
        }
    if srv_bin and model_path:
        return {"ok": True, "summary": f"Whisper {model_name} (resident whisper-server - already ready on your PC!)", "fix": "", "ready": True, "model_name": model_name, "recommended_model_name": rec.filename, "binary_path": str(srv_bin)}
    if cli_bin and model_path:
        return {"ok": True, "summary": f"Whisper {model_name} (whisper-cli - already ready on your PC!)", "fix": "", "ready": True, "model_name": model_name, "recommended_model_name": rec.filename, "binary_path": str(cli_bin)}
    if srv_bin or cli_bin:
        bin_label, bin_path = ("whisper-server", srv_bin) if srv_bin else ("whisper-cli", cli_bin)
        return {"ok": False, "summary": f"Found {bin_label} on your PC ({bin_path}), just needs {rec.filename} (~{rec.size_mb} MB, {rec.expected_ms_label})", "fix": fix_cmd, "ready": False, "model_name": None, "recommended_model_name": rec.filename, "binary_path": str(bin_path)}
    if model_path:
        return {"ok": False, "summary": f"Found Whisper model ({model_name}) on your PC, just needs whisper-server/whisper-cli", "fix": fix_cmd, "ready": False, "model_name": model_name, "recommended_model_name": rec.filename, "binary_path": None}
    return {"ok": False, "summary": f"{rec.short_label} not installed yet ({rec.size_mb} MB, {rec.expected_ms_label} for this hardware)", "fix": fix_cmd, "ready": False, "model_name": None, "recommended_model_name": rec.filename, "binary_path": None}


def probe_apple_speech_doctor_status(
    *, platform: str | None = None, timeout_s: float = 1.5
) -> dict[str, Any] | None:
    """Return a ready Voice (STT) row on macOS when Apple Neural Engine SpeechAnalyzer is ready."""
    if (sys.platform if platform is None else platform) != "darwin":
        return None
    from opendive_audio.apple_speech_stt import find_apple_speech_binary

    if (apple_bin := find_apple_speech_binary()) is None:
        return None
    try:
        proc = subprocess.run(
            [str(apple_bin)],
            input="",
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={**os.environ, "OPENDIVE_APPLE_SPEECH_NO_PROMPT": "1"},
            check=False,
        )
        first_line = (proc.stdout or "").splitlines()[0].strip() if proc.stdout else ""
        msg = json.loads(first_line) if first_line else {}
    except Exception:
        return None
    if not (isinstance(msg, dict) and msg.get("type") == "ready" and bool(msg.get("authorized"))):
        return None
    engine = str(msg.get("engine") or "sf_speech_recognizer")
    locale = str(msg.get("locale") or "en-US")
    if engine == "speech_analyzer":
        return {
            "ok": True,
            "summary": f"Apple SpeechAnalyzer ({locale}, on-device Neural Engine, ~80-220 ms, live streaming)",
            "fix": "",
            "ready": True,
            "engine": engine,
            "model_name": f"apple-speech-analyzer-{locale}",
            "recommended_model_name": f"apple-speech-analyzer-{locale}",
            "binary_path": str(apple_bin),
        }
    return None


__all__ = [
    "MODEL_BASE_Q5",
    "MODEL_LARGE_V3_TURBO",
    "MODEL_SMALL_Q5",
    "WHISPER_MODEL_SHA256",
    "RecommendedWhisperModel",
    "SttHardwareTier",
    "build_whisper_probe_payload",
    "format_doctor_whisper_status",
    "is_model_oversized_for_hardware",
    "preferred_whisper_model_order",
    "probe_apple_speech_doctor_status",
    "recommend_whisper_model",
]
