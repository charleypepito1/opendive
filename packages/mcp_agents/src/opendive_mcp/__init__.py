"""Supervised MCP clients, AX pruner, Tier-2 planner, Tier-3 vision, Q&A, and mouse_guard."""

from __future__ import annotations

from opendive_mcp.ax_pruner import (
    IndexedElement,
    PrunedSnapshot,
    estimate_tokens,
    prune_ax_snapshot,
    wrap_untrusted_ui_state,
)
from opendive_mcp.byom import (
    TINY_PROBE_PNG,
    LocalRuntimeInfo,
    VisionGroundResult,
    call_text_or_vision_qa,
    call_vision_grounder,
    probe_local_runtimes,
    probe_vision_capability,
)
from opendive_mcp.line_parser import (
    LineActionParser,
    build_byom_planner_endpoints,
    parse_dsl_line,
)
from opendive_mcp.mouse_guard import (
    OPENDIVE_SYNTHETIC_EVENT_TAG,
    KeyEventSample,
    MouseEventSample,
    PhysicalOverrideGuard,
    check_macos_accessibility,
    check_macos_input_monitoring,
    check_macos_screen_recording,
    is_synthetic_mouse_event,
    macos_synthetic_event_source_config,
)
from opendive_mcp.mouse_hook import HookStatus, LiveInputGuard, release_all_modifiers
from opendive_mcp.ocu_client import (
    OcuClient,
    build_ocu_env,
    extract_screen_rects,
    parse_screen_rect,
)
from opendive_mcp.planner_llm import PlannerLlmClient, PlannerStep, SlidingWindowTpmGuard
from opendive_mcp.playwright_client import (
    PlaywrightClient,
    build_playwright_args,
    read_devtools_active_port,
)
from opendive_mcp.qa_steer import MidTaskSteerer, ScreenQaEngine
from opendive_mcp.supervisor import (
    McpStdioSupervisor,
    StdinEofWatchdog,
    ToolDeniedError,
    terminate_process_group,
)
from opendive_mcp.vision_helpers import ChangeGate, ChangeGateDecision, mask_outside_window
from opendive_mcp.vision_tier3 import (
    FrontierBurstBudget,
    LetterboxTransform,
    capture_active_window_ram,
    crop_zoom_quadrant,
    letterbox_pad_image,
    map_logical_point_to_normalized,
    should_zoom_crop,
    unmap_normalized_point,
)

__all__ = [
    "OPENDIVE_SYNTHETIC_EVENT_TAG",
    "TINY_PROBE_PNG",
    "ChangeGate",
    "ChangeGateDecision",
    "FrontierBurstBudget",
    "HookStatus",
    "IndexedElement",
    "KeyEventSample",
    "LetterboxTransform",
    "LineActionParser",
    "LiveInputGuard",
    "LocalRuntimeInfo",
    "McpStdioSupervisor",
    "MidTaskSteerer",
    "MouseEventSample",
    "OcuClient",
    "PhysicalOverrideGuard",
    "PlannerLlmClient",
    "PlannerStep",
    "PlaywrightClient",
    "PrunedSnapshot",
    "ScreenQaEngine",
    "SlidingWindowTpmGuard",
    "StdinEofWatchdog",
    "ToolDeniedError",
    "VisionGroundResult",
    "build_byom_planner_endpoints",
    "build_ocu_env",
    "build_playwright_args",
    "call_text_or_vision_qa",
    "call_vision_grounder",
    "capture_active_window_ram",
    "check_macos_accessibility",
    "check_macos_input_monitoring",
    "check_macos_screen_recording",
    "crop_zoom_quadrant",
    "estimate_tokens",
    "extract_screen_rects",
    "is_synthetic_mouse_event",
    "letterbox_pad_image",
    "macos_synthetic_event_source_config",
    "map_logical_point_to_normalized",
    "mask_outside_window",
    "parse_dsl_line",
    "parse_screen_rect",
    "probe_local_runtimes",
    "probe_vision_capability",
    "prune_ax_snapshot",
    "read_devtools_active_port",
    "release_all_modifiers",
    "should_zoom_crop",
    "terminate_process_group",
    "unmap_normalized_point",
    "wrap_untrusted_ui_state",
]
