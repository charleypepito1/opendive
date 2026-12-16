"""Supervised MCP clients, AX pruner, Tier-2 planner, Tier-3 vision, Q&A, and mouse_guard."""

from __future__ import annotations

from opendive_mcp.ax_pruner import (
    PrunedSnapshot,
    estimate_tokens,
    prune_ax_snapshot,
    wrap_untrusted_ui_state,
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
    "FrontierBurstBudget",
    "KeyEventSample",
    "LetterboxTransform",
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
    "build_ocu_env",
    "build_playwright_args",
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
    "parse_screen_rect",
    "prune_ax_snapshot",
    "read_devtools_active_port",
    "should_zoom_crop",
    "terminate_process_group",
    "unmap_normalized_point",
    "wrap_untrusted_ui_state",
]
