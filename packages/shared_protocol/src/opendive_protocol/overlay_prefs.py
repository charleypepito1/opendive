"""Frozen visual & HUD self-customization preferences (voice-adjustable at runtime)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

HudAnchor = Literal[
    "auto",
    "top_left",
    "top_center",
    "top_right",
    "bottom_left",
    "bottom_center",
    "bottom_right",
    "custom",
    "follow_cursor",
]
HudForm = Literal["pill", "dot", "compact"]
HudTheme = Literal["orb", "rail"]
CursorShape = Literal["arrow", "dot", "ring", "crosshair"]
VoiceAckMode = Literal["brief", "text_only", "off"]


class OverlayPrefs(BaseModel):
    """User-customizable overlay cursor, animation, and HUD/answer placement settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hud_anchor: HudAnchor = "auto"
    hud_x: float | None = None
    hud_y: float | None = None
    hud_scale: float = Field(default=1.0, ge=0.65, le=1.6)
    hud_form: HudForm = "pill"
    hud_theme: HudTheme = "orb"
    cursor_scale: float = Field(default=1.0, ge=0.5, le=2.5)
    cursor_shape: CursorShape = "arrow"
    cursor_enabled: bool = True
    cursor_trail: bool = True
    show_action_labels: bool = True
    animation_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    voice_acks: VoiceAckMode = "brief"


__all__ = ["CursorShape", "HudAnchor", "HudForm", "HudTheme", "OverlayPrefs", "VoiceAckMode"]
