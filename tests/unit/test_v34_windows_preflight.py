"""Sprint 2 tests: Windows 11 RTX 2060 (sm_75) Pre-Flight Hardening."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from opendive_daemon.gpu_runtime import build_llama_gpu_args, probe_gpu_runtime
from opendive_daemon.local_llm_manager import LocalLlamaManager, build_llama_server_cmd
from opendive_daemon.whisper_installer import _find_windows_asset_url
from opendive_protocol.config import OpenDiveConfig, default_global_hotkey

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_TAURI = REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri"
BUILD_RS = SRC_TAURI / "build.rs"
CAPTURE_WIN_RS = SRC_TAURI / "src" / "capture_win.rs"
UIA_WIN_RS = SRC_TAURI / "src" / "uia_win.rs"
LIB_RS = SRC_TAURI / "src" / "lib.rs"
HOTKEY_UTIL_RS = SRC_TAURI / "src" / "hotkey_util.rs"
WHISPER_PS1 = REPO_ROOT / "scripts" / "install_whisper_windows.ps1"


def _line_count(path: Path) -> int:
    return sum(1 for _ in path.open("r", encoding="utf-8"))


def test_probe_gpu_runtime_cascade_cuda13_cuda126_vulkan_cpu() -> None:
    # 1. Driver >= 580 + Ampere sm_86 -> CUDA 13, BF16 allowed
    ampere = probe_gpu_runtime(
        nvidia_smi_output="581.42, 8.6, NVIDIA GeForce RTX 3060, 12288 MiB",
        vulkan_available=True,
        platform="win32",
    )
    assert ampere.backend == "cuda13"
    assert ampere.whisper_gpu_backend == "cuda"
    assert ampere.driver_version == (581, 42)
    assert ampere.compute_capability == (8, 6)
    assert ampere.vram_mb == 12288
    assert ampere.is_turing_sm75 is False
    assert ampere.allow_bf16 is True
    assert ampere.whisper_asset_patterns[:2] == ("cuda-13", "cublas-13")

    # 2. RTX 2060 Turing sm_75 on driver 580+ -> CUDA 13, but BF16 STRICTLY disabled
    turing_580 = probe_gpu_runtime(
        nvidia_smi_output="580.10, 7.5, NVIDIA GeForce RTX 2060, 6144",
        vulkan_available=True,
        platform="win32",
    )
    assert turing_580.backend == "cuda13"
    assert turing_580.is_turing_sm75 is True
    assert turing_580.allow_bf16 is False

    # 3. RTX 2060 Turing sm_75 on driver 525..579 -> CUDA 12.6, BF16 disabled
    turing_560 = probe_gpu_runtime(
        nvidia_smi_output="560.94, 7.5, NVIDIA GeForce RTX 2060, 6144 MiB",
        vulkan_available=True,
        platform="win32",
    )
    assert turing_560.backend == "cuda12.6"
    assert turing_560.whisper_gpu_backend == "cuda"
    assert turing_560.driver_version == (560, 94)
    assert turing_560.compute_capability == (7, 5)
    assert turing_560.is_turing_sm75 is True
    assert turing_560.allow_bf16 is False
    assert turing_560.whisper_asset_patterns == ("cuda-12.6", "cublas-12", "cuda-12", "whisper-bin-x64.zip")

    # 4. Old NVIDIA driver (< 525) or non-NVIDIA GPU with Vulkan -> Vulkan
    vk = probe_gpu_runtime(
        nvidia_smi_output="515.65, 7.5, NVIDIA GeForce RTX 2060, 6144",
        vulkan_available=True,
        platform="win32",
    )
    assert vk.backend == "vulkan"
    assert vk.whisper_gpu_backend == "vulkan"
    assert vk.allow_bf16 is False
    assert vk.whisper_asset_patterns == ("vulkan", "whisper-bin-x64.zip")

    # 5. No NVIDIA GPU and no Vulkan -> CPU fallback
    cpu = probe_gpu_runtime(nvidia_smi_output="", vulkan_available=False, platform="win32")
    assert cpu.backend == "cpu"
    assert cpu.whisper_gpu_backend == "cpu"
    assert cpu.allow_bf16 is False
    assert cpu.whisper_asset_patterns == ("whisper-bin-x64.zip",)
    assert "-ngl" not in cpu.llama_flags


def test_build_llama_gpu_args_strips_bf16_on_turing_and_enforces_fp16_q8_0() -> None:
    turing = probe_gpu_runtime(
        nvidia_smi_output="560.94, 7.5, NVIDIA GeForce RTX 2060, 6144",
        vulkan_available=True,
        platform="win32",
    )
    base = ["-np", "5", "-c", "2048", "-cram", "0", "--bf16", "-ctk", "bf16", "-ctv", "bf16"]
    args = build_llama_gpu_args(base, turing)

    # BF16 completely stripped on Turing sm_75
    assert all("bf16" not in tok.lower() for tok in args)
    # Gate S flags preserved
    assert args[:6] == ["-np", "5", "-c", "2048", "-cram", "0"]
    # Flash-attn + q8_0 KV + GPU layers enforced
    assert "-ngl" in args and args[args.index("-ngl") + 1] == "99"
    assert "-fa" in args and args[args.index("-fa") + 1] == "on"
    assert "-ctk" in args and args[args.index("-ctk") + 1] == "q8_0"
    assert "-ctv" in args and args[args.index("-ctv") + 1] == "q8_0"

    # Calling again does not duplicate flags
    args_again = build_llama_gpu_args(args, turing)
    assert args_again.count("-fa") == 1
    assert args_again.count("-ctk") == 1
    assert args_again.count("-ctv") == 1
    assert args_again.count("-ngl") == 1


def test_local_llama_manager_wires_gpu_plan_into_launch_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_bin = tmp_path / "llama-server"
    fake_gguf = tmp_path / "Kev-4B-Q4_K_M.gguf"
    fake_bin.write_text("", encoding="utf-8")
    fake_gguf.write_text("", encoding="utf-8")

    turing = probe_gpu_runtime(
        nvidia_smi_output="560.94, 7.5, NVIDIA GeForce RTX 2060, 6144",
        vulkan_available=True,
        platform="win32",
    )
    cmd = build_llama_server_cmd(
        fake_bin,
        fake_gguf,
        host="127.0.0.1",
        port=8080,
        base_args=["-np", "5", "-c", "2048", "-cram", "0", "--bf16"],
        gpu_plan=turing,
    )
    assert cmd[:7] == [str(fake_bin), "-m", str(fake_gguf), "--host", "127.0.0.1", "--port", "8080"]
    assert "--bf16" not in cmd
    assert "-fa" in cmd and "-ctk" in cmd and "-ctv" in cmd and "q8_0" in cmd

    # Verify LocalLlamaManager.ensure_running invokes build_llama_server_cmd
    spawned: list[list[str]] = []

    class _FakeProc:
        pid = 99999
        def poll(self) -> None:
            return None

    from opendive_daemon import local_llm_manager as llm_mod

    monkeypatch.setattr(llm_mod, "is_tcp_open", lambda _url, **_kw: len(spawned) > 0)
    monkeypatch.setattr(llm_mod, "find_cached_kev_gguf", lambda: fake_gguf)
    monkeypatch.setattr(llm_mod, "find_llama_server_binary", lambda: fake_bin)
    monkeypatch.setattr(llm_mod, "probe_gpu_runtime", lambda: turing)

    def _fake_popen(argv: list[str], **_kw: Any) -> _FakeProc:
        spawned.append(argv)
        return _FakeProc()

    monkeypatch.setattr(llm_mod.subprocess, "Popen", _fake_popen)
    mgr = LocalLlamaManager(OpenDiveConfig())
    assert mgr.ensure_running(wait_s=0.5) is True
    assert len(spawned) == 1
    assert "-fa" in spawned[0] and "-ctk" in spawned[0] and "q8_0" in spawned[0]


def test_whisper_installer_windows_asset_ranking_and_cpu_fallback() -> None:
    releases: list[dict[str, Any]] = [
        {
            "tag_name": "v1.8.0",
            "assets": [
                {"name": "whisper-bin-Win32.zip", "browser_download_url": "https://ex/win32.zip"},
                {"name": "whisper-cublas-12.4.0-bin-x64.zip", "browser_download_url": "https://ex/cublas12.zip"},
                {"name": "whisper-cuda-13.0-bin-x64.zip", "browser_download_url": "https://ex/cuda13.zip"},
                {"name": "whisper-bin-vulkan-x64.zip", "browser_download_url": "https://ex/vulkan.zip"},
                {"name": "whisper-bin-x64.zip", "browser_download_url": "https://ex/cpu-x64.zip"},
            ],
        }
    ]
    plan_c13 = probe_gpu_runtime(nvidia_smi_output="582.00, 8.6, RTX 3060, 12288", vulkan_available=True)
    plan_c126 = probe_gpu_runtime(nvidia_smi_output="560.94, 7.5, RTX 2060, 6144", vulkan_available=True)
    plan_vk = probe_gpu_runtime(nvidia_smi_output="", vulkan_available=True)
    plan_cpu = probe_gpu_runtime(nvidia_smi_output="", vulkan_available=False)

    assert _find_windows_asset_url(releases, gpu_plan=plan_c13) == ("v1.8.0", "https://ex/cuda13.zip")
    assert _find_windows_asset_url(releases, gpu_plan=plan_c126) == ("v1.8.0", "https://ex/cublas12.zip")
    assert _find_windows_asset_url(releases, gpu_plan=plan_vk) == ("v1.8.0", "https://ex/vulkan.zip")
    assert _find_windows_asset_url(releases, gpu_plan=plan_cpu) == ("v1.8.0", "https://ex/cpu-x64.zip")

    # Fallback cleanly to whisper-bin-x64.zip when release has no GPU-specific zip
    cpu_only_releases: list[dict[str, Any]] = [
        {
            "tag_name": "v1.8.1",
            "assets": [
                {"name": "whisper-bin-x64.zip", "browser_download_url": "https://ex/fallback-x64.zip"},
            ],
        }
    ]
    assert _find_windows_asset_url(cpu_only_releases, gpu_plan=plan_c126) == (
        "v1.8.1",
        "https://ex/fallback-x64.zip",
    )


def test_powershell_whisper_installer_probes_cuda_vulkan_and_copies_both_exes() -> None:
    ps1 = WHISPER_PS1.read_text(encoding="utf-8")
    for token in (
        "nvidia-smi",
        "driver_version,compute_cap,name",
        "cuda13",
        "cuda12.6",
        "vulkan-1.dll",
        "whisper-bin-x64.zip",
        "whisper-server.exe",
        "whisper-cli.exe",
        "*.dll",
        "sm_75",
        "q8_0",
    ):
        assert token in ps1, f"install_whisper_windows.ps1 missing token: {token}"


def test_windows_default_hotkey_is_win_alt_space() -> None:
    assert default_global_hotkey("darwin") == "Option+Space"
    assert default_global_hotkey("win32") == "Win+Alt+Space"
    assert default_global_hotkey("windows") == "Win+Alt+Space"
    assert default_global_hotkey("linux") == "Ctrl+Space"


def test_v34_rust_preflight_contracts_and_450_line_budgets() -> None:
    for rust_file in (BUILD_RS, CAPTURE_WIN_RS, UIA_WIN_RS, LIB_RS, HOTKEY_UTIL_RS):
        assert rust_file.is_file()
        assert _line_count(rust_file) <= 450, f"{rust_file.name} exceeds 450 lines"

    build_src = BUILD_RS.read_text(encoding="utf-8")
    assert "PerMonitorV2" in build_src
    assert "app_manifest" in build_src

    cap_src = CAPTURE_WIN_RS.read_text(encoding="utf-8")
    for token in (
        "DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2",
        "SetProcessDpiAwarenessContext",
        "pub const WGC_FRAME_TIMEOUT_MS: u64 = 150;",
        "pub const DEFAULT_MAX_DIM: u32 = 1024;",
        "pub const DEFAULT_JPEG_QUALITY: f32 = 0.74;",
        "pub fn f16_to_f32",
        "pub fn tone_map_hdr_bt2390_reinhard",
        "pub fn is_uipi_blocked",
        "pub reason_code: Option<String>",
        '"PERM_DENIED"',
        "TokenIntegrityLevel",
    ):
        assert token in cap_src, f"capture_win.rs missing v3.4 token: {token}"

    uia_src = UIA_WIN_RS.read_text(encoding="utf-8")
    for token in (
        "pub const UIA_CONNECTION_TIMEOUT_MS: u32 = 500;",
        "pub const UIA_TRANSACTION_TIMEOUT_MS: u32 = 1200;",
        "pub const UIA_SNAPSHOT_WATCHDOG_MS: u64 = 400;",
        "pub const UIA_MAX_TREE_DEPTH: usize = 14;",
        "pub const UIA_MAX_NODES: usize = 250;",
        "pub const ELECTRON_SKELETON_THRESHOLD: usize = 120;",
        "pub skeleton_pruned: bool",
        "pub fn prune_skeleton_first",
        "ControlViewWalker",
        "AutomationElementMode_None",
        "TreeScope_Element",
    ):
        assert token in uia_src, f"uia_win.rs missing v3.4 token: {token}"
    assert "TreeScope_Descendants" not in uia_src

    lib_src = LIB_RS.read_text(encoding="utf-8")
    for token in (
        '#[cfg(target_os = "windows")]',
        '"Win+Alt+Space"',
        "Modifiers::SUPER | Modifiers::ALT",
        'pub const GLOBAL_HOTKEY_CONFLICT_EVENT: &str = "hotkey-conflict";',
        "pub struct HotkeyConflictState",
        "pub fn get_hotkey_conflict",
        "commands::get_hotkey_conflict",
    ):
        assert token in lib_src, f"lib.rs missing v3.4 token: {token}"
