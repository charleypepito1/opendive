"""GPU runtime probing (CUDA 13 -> CUDA 12.6 sm_75 -> Vulkan -> CPU) and Turing FP16/q8_0 policy."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

GpuBackend = Literal["cuda13", "cuda12.6", "vulkan", "cpu"]
WhisperGpuBackend = Literal["cuda", "vulkan", "cpu"]

_TURING_NAME_TOKENS: tuple[str, ...] = ("rtx 20", "gtx 16", "quadro rtx", "tesla t4", "quadro t")
_FLAG_ALIASES: dict[str, frozenset[str]] = {
    "-ngl": frozenset({"-ngl", "--n-gpu-layers", "--gpu-layers"}),
    "-fa": frozenset({"-fa", "--flash-attn"}),
    "-ctk": frozenset({"-ctk", "--cache-type-k"}),
    "-ctv": frozenset({"-ctv", "--cache-type-v"}),
}
_VER_RE = re.compile(r"(\d+)(?:\.(\d+))?")
_NUM_RE = re.compile(r"(\d+)")


@dataclass(frozen=True, slots=True)
class GpuRuntimePlan:
    """Resolved GPU runtime cascade and safe llama.cpp / whisper.cpp execution policy."""

    backend: GpuBackend
    whisper_gpu_backend: WhisperGpuBackend
    driver_version: tuple[int, int] | None
    compute_capability: tuple[int, int] | None
    gpu_name: str
    vram_mb: int
    is_turing_sm75: bool
    allow_bf16: bool
    llama_flags: tuple[str, ...]
    whisper_asset_patterns: tuple[str, ...]
    reason: str


def _parse_ver_pair(raw: str) -> tuple[int, int] | None:
    m = _VER_RE.search(raw.strip())
    return (int(m.group(1)), int(m.group(2) or "0")) if m else None


def _parse_vram_mb(raw: str) -> int:
    m = _NUM_RE.search(raw.strip())
    return int(m.group(1)) if m else 0


def _parse_nvidia_smi_csv(
    output: str,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None, str, int] | None:
    for line in output.splitlines():
        cleaned = line.strip()
        if not cleaned or "," not in cleaned:
            continue
        parts = [p.strip() for p in cleaned.split(",")]
        if len(parts) < 3:
            continue
        drv, cc, name = _parse_ver_pair(parts[0]), _parse_ver_pair(parts[1]), parts[2]
        vram = _parse_vram_mb(parts[3]) if len(parts) >= 4 else 0
        if drv is not None or cc is not None:
            return (drv, cc, name, vram)
    return None


def _detect_turing_sm75(compute_cap: tuple[int, int] | None, gpu_name: str) -> bool:
    if compute_cap == (7, 5):
        return True
    low = gpu_name.lower()
    return any(tok in low for tok in _TURING_NAME_TOKENS)


def _find_nvidia_smi() -> str | None:
    if found := shutil.which("nvidia-smi"):
        return found
    for cand in (
        Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
        Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
    ):
        if cand.is_file():
            return str(cand)
    return None


def _probe_nvidia_smi_text() -> str:
    exe = _find_nvidia_smi()
    if exe is None:
        return ""
    try:
        res = subprocess.run(
            [exe, "--query-gpu=driver_version,compute_cap,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2.0, check=False,
        )
        return res.stdout if res.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _probe_vulkan_available(plat: str) -> bool:
    if plat.startswith("win"):
        sys_root = Path(os.environ.get("SYSTEMROOT", r"C:\Windows"))
        if (sys_root / "System32" / "vulkan-1.dll").is_file():
            return True
    return shutil.which("vulkaninfo") is not None


def probe_gpu_runtime(
    *,
    nvidia_smi_output: str | None = None,
    vulkan_available: bool | None = None,
    platform: str | None = None,
) -> GpuRuntimePlan:
    """Resolve GPU backend cascade: CUDA 13 -> CUDA 12.6 (sm_75) -> Vulkan -> CPU."""
    plat = sys.platform if platform is None else platform
    raw_nv = _probe_nvidia_smi_text() if nvidia_smi_output is None else nvidia_smi_output
    parsed = _parse_nvidia_smi_csv(raw_nv) if raw_nv else None
    drv, cc, gpu_name, vram_mb = parsed if parsed is not None else (None, None, "", 0)

    is_turing = _detect_turing_sm75(cc, gpu_name)
    allow_bf16 = (not is_turing) and (cc is not None and cc >= (8, 0))
    turing_note = " (Turing sm_75: FP16 + q8_0 KV, BF16 disabled)" if is_turing else ""
    gpu_flags = ("-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0")

    if cc is not None and cc >= (7, 5) and drv is not None and drv >= (580, 0):
        return GpuRuntimePlan(
            backend="cuda13", whisper_gpu_backend="cuda", driver_version=drv,
            compute_capability=cc, gpu_name=gpu_name, vram_mb=vram_mb,
            is_turing_sm75=is_turing, allow_bf16=allow_bf16, llama_flags=gpu_flags,
            whisper_asset_patterns=("cuda-13", "cublas-13", "cuda-12", "cublas-12", "whisper-bin-x64.zip"),
            reason=f"NVIDIA driver {drv[0]}.{drv[1]} >= 580 with sm_{cc[0]}{cc[1]} -> CUDA 13{turing_note}",
        )

    if cc is not None and cc >= (7, 5) and drv is not None and drv >= (525, 0):
        return GpuRuntimePlan(
            backend="cuda12.6", whisper_gpu_backend="cuda", driver_version=drv,
            compute_capability=cc, gpu_name=gpu_name, vram_mb=vram_mb,
            is_turing_sm75=is_turing, allow_bf16=allow_bf16, llama_flags=gpu_flags,
            whisper_asset_patterns=("cuda-12.6", "cublas-12", "cuda-12", "whisper-bin-x64.zip"),
            reason=f"NVIDIA driver {drv[0]}.{drv[1]} >= 525 with sm_{cc[0]}{cc[1]} -> CUDA 12.6{turing_note}",
        )

    vk_ok = _probe_vulkan_available(plat) if vulkan_available is None else bool(vulkan_available)
    if vk_ok:
        return GpuRuntimePlan(
            backend="vulkan", whisper_gpu_backend="vulkan", driver_version=drv,
            compute_capability=cc, gpu_name=gpu_name, vram_mb=vram_mb,
            is_turing_sm75=is_turing, allow_bf16=False, llama_flags=gpu_flags,
            whisper_asset_patterns=("vulkan", "whisper-bin-x64.zip"),
            reason=f"CUDA unavailable or driver < 525; Vulkan runtime detected{turing_note}",
        )

    return GpuRuntimePlan(
        backend="cpu", whisper_gpu_backend="cpu", driver_version=drv,
        compute_capability=cc, gpu_name=gpu_name, vram_mb=vram_mb,
        is_turing_sm75=is_turing, allow_bf16=False,
        llama_flags=("-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"),
        whisper_asset_patterns=("whisper-bin-x64.zip",),
        reason="No eligible CUDA (>=525, sm_75+) or Vulkan runtime detected; falling back to CPU",
    )


def _has_flag(args: Sequence[str], flag: str) -> bool:
    aliases = _FLAG_ALIASES.get(flag, frozenset({flag}))
    return any(tok.split("=", 1)[0] in aliases for tok in args)


def build_llama_gpu_args(base_args: Sequence[str], plan: GpuRuntimePlan) -> list[str]:
    """Sanitize BF16 flags on non-BF16 GPUs (e.g. Turing sm_75) and enforce safe KV/FA/GPU flags."""
    cleaned: list[str] = []
    raw = list(base_args)
    i = 0
    while i < len(raw):
        tok = raw[i]
        low = tok.lower()
        if not plan.allow_bf16:
            if "bf16" in low:
                i += 1
                continue
            if i + 1 < len(raw) and raw[i + 1].lower() == "bf16" and low.startswith("-"):
                i += 2
                continue
        cleaned.append(tok)
        i += 1

    flags = plan.llama_flags
    idx = 0
    while idx < len(flags):
        flag = flags[idx]
        if idx + 1 < len(flags) and not flags[idx + 1].startswith("-"):
            if not _has_flag(cleaned, flag):
                cleaned.extend((flag, flags[idx + 1]))
            idx += 2
        else:
            if not _has_flag(cleaned, flag):
                cleaned.append(flag)
            idx += 1
    return cleaned


__all__ = ["GpuBackend", "GpuRuntimePlan", "WhisperGpuBackend", "build_llama_gpu_args", "probe_gpu_runtime"]
