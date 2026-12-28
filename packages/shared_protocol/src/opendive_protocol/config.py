"""Frozen configuration models, hardware profile presets, and TOML loaders."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from opendive_protocol.actions import MacrosFile
from opendive_protocol.events import ExecutionMode, StrictProtocolModel
from opendive_protocol.overlay_prefs import OverlayPrefs

ProfileName = Literal["free_hybrid", "paid_hybrid", "local_8gb", "local_16gb"]
MicPrivacyMode = Literal["mic_only_on_trigger", "standby_gated"]
RouterProviderName = Literal[
    "cloudflare",
    "typesafe",
    "openrouter",
    "local_llama",
    "openai",
    "anthropic",
    "gemini",
    "ollama",
    "lm_studio",
    "vllm",
    "structured",
]


class ModelThresholds(StrictProtocolModel):
    """Per-model calibrated confidence and margin thresholds for System-1 gating."""

    directed_min: float = Field(ge=0.0, le=1.0)
    choice_min: float = Field(ge=0.0, le=1.0)
    margin_min: float = Field(ge=0.0, le=1.0)


def default_model_thresholds() -> dict[str, ModelThresholds]:
    """Return Gate S calibrated thresholds for cloud and local System-1 models."""
    return {
        "clef-flash": ModelThresholds(directed_min=0.75, choice_min=0.80, margin_min=0.25),
        "jev-1.14": ModelThresholds(directed_min=0.75, choice_min=0.80, margin_min=0.25),
        "kev-4b-q4_k_m": ModelThresholds(directed_min=0.56, choice_min=0.45, margin_min=0.15),
    }


def default_sensitive_patterns() -> list[str]:
    """Return default sensitive-app / window / URL regex patterns for blindfold."""
    return [
        r"(?i)\b1password\b",
        r"(?i)\bbitwarden\b",
        r"(?i)\bkeepass(xc)?\b",
        r"(?i)\bkeychain access\b",
        r"(?i)\bprivate browsing\b",
        r"(?i)\bincognito\b",
        r"(?i)\binprivate\b",
        r"(?i)\bpinentry\b",
        r"(?i)\b(chase|wellsfargo|bankofamerica|citibank|schwab|fidelity|vanguard)\.com\b",
    ]


class AudioConfig(StrictProtocolModel):
    """Full-duplex local audio engine and ORT memory settings."""

    sample_rate: int = 16000
    blocksize: int = 160
    channels: int = 1
    input_device: str | None = None
    reject_bluetooth_hfp: bool = True
    zero_buffer_watchdog_s: float = Field(default=2.0, gt=0.0)
    stream_delay_ms: int = Field(default=75, ge=0, le=500)
    aec_mode: Literal["webrtc", "chime_mute", "off"] = "webrtc"
    enable_cpu_mem_arena: bool = False
    ort_intra_op_threads: int = Field(default=1, ge=1)
    ort_inter_op_threads: int = Field(default=1, ge=1)
    moonshine_arch: Literal["small_streaming", "tiny_streaming"] = "small_streaming"
    stt_engine: Literal["auto", "hybrid", "whisper_server", "whisper_cpp", "moonshine"] = "auto"
    bypass_ns_for_stt: bool = True
    keyterm_boost: float = Field(default=2.0, ge=0.0, le=4.5)
    kokoro_quant: Literal["int8"] = "int8"
    kokoro_unload_idle_s: int = Field(default=60, ge=0)
    wakeword_model_path: str | None = None
    armed_silence_timeout_s: float = Field(default=8.0, gt=0.0)
    stt_language: str | None = None
    mic_privacy_mode: MicPrivacyMode = "mic_only_on_trigger"
    exec_interrupt_enabled: bool = True
    speaker_lock_enabled: bool = False
    speaker_lock_min_similarity: float = Field(default=0.72, ge=0.3, le=0.98)
    speaker_lock_auto_enroll: bool = True
    talkback_enabled: bool = False
    speculative_speech_enabled: bool = True


class ClapConfig(StrictProtocolModel):
    """Two-stage DSP + 1D YAMNet double-clap detector parameters (Gate S S2 verified)."""

    enabled: bool = True
    dsp_db_threshold: float = Field(default=12.0, gt=0.0)
    rising_edge_db: float = Field(default=5.0, ge=0.0)
    max_decay_ms: int = Field(default=150, ge=50, le=500)
    min_pair_gap_ms: int = Field(default=150, ge=50)
    max_pair_gap_ms: int = Field(default=450, ge=150)
    quiet_window_ms: int = Field(default=220, ge=50, le=500)
    cooldown_ms: int = Field(default=600, ge=100)
    min_clap_prob: float = Field(default=0.35, ge=0.0, le=1.0)
    contrastive_margin: float = Field(default=0.15, ge=0.0, le=1.0)
    max_vad_prob_clap1: float = Field(default=0.50, ge=0.0, le=1.0)
    excluded_veto_classes: list[int] = Field(default_factory=lambda: [461])
    cloud_verifier_enabled: bool = False


class RouterConfig(StrictProtocolModel):
    """Tier 0 fast-path and multi-provider System-1 router configuration."""

    provider_order: list[RouterProviderName] = Field(
        default_factory=lambda: ["cloudflare", "local_llama"]
    )
    primary_model: str = "clef-flash"
    local_model: str = "kev-4b-q4_k_m"
    local_llama_url: str = "http://127.0.0.1:8080/v1/systemone"
    local_llama_args: list[str] = Field(
        default_factory=lambda: ["-np", "5", "-c", "2048", "-cram", "0"]
    )
    cloud_timeout_s: float = Field(default=2.0, gt=0.0)
    local_timeout_s: float = Field(default=3.5, gt=0.0)
    tier0_rapidfuzz_min: int = Field(default=88, ge=0, le=100)
    byom_provider: str | None = None
    byom_model: str | None = None
    byom_base_url: str | None = None
    ollama_disable_thinking: bool = True
    skip_systemone_on_explicit_trigger: bool = True
    model_thresholds: dict[str, ModelThresholds] = Field(
        default_factory=default_model_thresholds
    )

    def thresholds_for(self, model: str) -> ModelThresholds:
        """Resolve calibrated thresholds for a model name with conservative fallback."""
        raw = model.strip().lower()
        tail = raw.rsplit("/", 1)[-1]
        canonical = tail.replace("-gguf:", "-").replace(":", "-")
        candidates = (raw, tail, canonical)
        for key, thresholds in self.model_thresholds.items():
            key_lower = key.lower()
            if any(cand == key_lower or cand.startswith(key_lower) for cand in candidates):
                return thresholds
        return ModelThresholds(directed_min=0.75, choice_min=0.80, margin_min=0.25)


class SafetyConfig(StrictProtocolModel):
    """Code-owned privacy, zero-retention, and confirmation safety invariants."""

    allow_unpaid_training_providers: bool = False
    yellow_veto_ms: int = Field(default=2000, ge=500, le=10000)
    mouse_override_px: int = Field(default=40, ge=10)
    corner_abort_enabled: bool = True
    corner_abort_px: int = Field(default=12, ge=2, le=64)
    corner_only_abort_in_cowork: bool = True
    save_debug_artifacts: bool = False
    execution_mode: ExecutionMode = ExecutionMode.BACKGROUND
    allow_drive_mode: bool = False
    assistive_pointer_tolerance: bool = False
    scoped_app: str | None = None
    confirm_clipboard_paste: bool = True
    relax_blindfold_with_visual_redactor: bool = False
    sensitive_patterns: list[str] = Field(default_factory=default_sensitive_patterns)


class McpConfig(StrictProtocolModel):
    """Supervised MCP subprocess settings (`ocu mcp` and `@playwright/mcp`)."""

    browser_mode: Literal["managed", "extension", "cdp"] = "managed"
    browser_bridge_enabled: bool = True
    browser_bridge_port: int = Field(default=18766, ge=0, le=65535)
    browser_bridge_allowed_extension_ids: list[str] = Field(default_factory=list)
    cdp_endpoint: str | None = None
    ocu_disable_app_agent_proxy: bool = True
    ocu_visual_cursor: bool = False
    ocu_allow_global_pointer_fallbacks: bool = False
    playwright_no_webmcp: bool = True
    denied_tools: list[str] = Field(default_factory=lambda: ["browser_run_code_unsafe"])
    max_ax_tokens: int = Field(default=1500, ge=256, le=4000)
    max_tree_nodes: int = Field(default=250, ge=50, le=1000)
    stdin_eof_teardown_ms: int = Field(default=500, ge=100, le=2000)


class VisionConfig(StrictProtocolModel):
    """Tier-3A local/cloud visual grounding and Tier-3B budget-capped frontier burst."""

    enabled: bool = True
    letterbox_size: int = Field(default=1024, ge=512, le=2048)
    jpeg_max_edge: int = Field(default=1024, ge=512, le=2048)
    jpeg_quality: int = Field(default=74, ge=40, le=95)
    prefer_jpeg: bool = True
    zoom_crop_enabled: bool = True
    local_vlm_model: str = "qwen3-vl-2b"
    cloud_vlm_model: str = "gemini-3.5-flash-lite"
    frontier_burst_monthly_cap_usd: float = Field(default=0.0, ge=0.0)
    frontier_burst_strikes: int = Field(default=2, ge=1, le=5)
    visual_redactor_enabled: bool = False
    visual_redactor_model_dir: str | None = None
    visual_redactor_confidence: float = Field(default=0.35, ge=0.05, le=0.99)
    visual_redactor_padding_px: int = Field(default=4, ge=0, le=32)


def default_ring_size(platform: str | None = None) -> int:
    """Return OS-aware default keyframe ring capacity (6 on macOS/other, 8 on Windows)."""
    plat = sys.platform if platform is None else platform
    if plat == "darwin":
        return 6
    if plat.startswith("win"):
        return 8
    return 6


class KeyframeMemoryConfig(StrictProtocolModel):
    """Event-driven RAM-only keyframe ring buffer and settle-capture parameters."""

    enabled: bool = True
    ring_size: int = Field(default_factory=default_ring_size, ge=2, le=16)
    max_dim: int = Field(default=1280, ge=512, le=2048)
    jpeg_quality: int = Field(default=74, ge=40, le=95)
    settle_ms: int = Field(default=220, ge=50, le=1000)
    second_beat_ms: int = Field(default=850, ge=200, le=3000)
    min_capture_interval_ms: int = Field(default=500, ge=100, le=5000)
    typing_cadence_veto_ms: int = Field(default=350, ge=50, le=2000)
    low_battery_pct: int = Field(default=20, ge=0, le=100)
    pause_in_games: bool = True
    fresh_handoff_max_age_s: float = Field(default=1.5, gt=0.0)
    idle_handoff_max_age_s: float = Field(default=15.0, gt=0.0)


def default_global_hotkey(platform: str | None = None) -> str:
    """Return OS-aware default global hotkey avoiding macOS IME and Windows PowerToys/VS Code collisions."""
    plat = sys.platform if platform is None else platform
    if plat == "darwin":
        return "Option+Space"
    if plat.startswith("win"):
        return "Win+Alt+Space"
    return "Ctrl+Space"


class OverlayConfig(StrictProtocolModel):
    """Tauri v2 loopback IPC and panel behavior configuration."""

    ws_host: Literal["127.0.0.1"] = "127.0.0.1"
    ws_port: int = Field(default=0, ge=0, le=65535)
    global_hotkey: str = Field(default_factory=default_global_hotkey)
    type_toggle_hotkey: str = "Cmd+D"
    enable_nspanel: bool = True
    highlight_ttl_ms: int = Field(default=3000, ge=200)
    prefs: OverlayPrefs = Field(default_factory=OverlayPrefs)


class OpenDiveConfig(StrictProtocolModel):
    """Root configuration model parsed from `config.toml`."""

    profile: ProfileName = "free_hybrid"
    macros_path: str = "macros.toml"
    audio: AudioConfig = Field(default_factory=AudioConfig)
    clap: ClapConfig = Field(default_factory=ClapConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    mcp: McpConfig = Field(default_factory=McpConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    keyframe_memory: KeyframeMemoryConfig = Field(default_factory=KeyframeMemoryConfig)
    overlay: OverlayConfig = Field(default_factory=OverlayConfig)


PROFILE_OVERRIDES: dict[ProfileName, dict[str, Any]] = {
    "free_hybrid": {
        "router": {
            "provider_order": ["cloudflare", "local_llama"],
            "primary_model": "clef-flash",
        },
        "vision": {
            "local_vlm_model": "qwen3-vl-2b",
            "frontier_burst_monthly_cap_usd": 0.0,
        },
    },
    "paid_hybrid": {
        "router": {
            "provider_order": ["cloudflare", "typesafe", "openrouter"],
            "primary_model": "jev-1.14",
        },
        "vision": {
            "local_vlm_model": "qwen3-vl-4b",
            "frontier_burst_monthly_cap_usd": 0.0,
        },
    },
    "local_8gb": {
        "router": {
            "provider_order": ["local_llama"],
            "primary_model": "kev-4b-q4_k_m",
        },
        "vision": {
            "local_vlm_model": "qwen3-vl-2b",
            "frontier_burst_monthly_cap_usd": 0.0,
        },
    },
    "local_16gb": {
        "router": {
            "provider_order": ["local_llama"],
            "primary_model": "clef-flash",
        },
        "vision": {
            "local_vlm_model": "qwen3-vl-4b",
            "frontier_burst_monthly_cap_usd": 0.0,
        },
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def profile_defaults(profile: ProfileName) -> OpenDiveConfig:
    """Construct an `OpenDiveConfig` populated with hardware-profile defaults."""
    raw: dict[str, Any] = {"profile": profile, **PROFILE_OVERRIDES[profile]}
    return OpenDiveConfig.model_validate(raw)


def load_config(path: Path | str) -> OpenDiveConfig:
    """Load and validate an OpenDive TOML configuration file with profile defaults."""
    config_path = Path(path)
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    profile = raw.get("profile", "free_hybrid")
    merged = _deep_merge(PROFILE_OVERRIDES[profile], raw) if profile in PROFILE_OVERRIDES else raw
    return OpenDiveConfig.model_validate(merged)


def load_macros(path: Path | str) -> MacrosFile:
    """Load and validate an OpenDive `macros.toml` shortcut manifest."""
    macros_path = Path(path)
    raw = tomllib.loads(macros_path.read_text(encoding="utf-8"))
    return MacrosFile.model_validate(raw)
