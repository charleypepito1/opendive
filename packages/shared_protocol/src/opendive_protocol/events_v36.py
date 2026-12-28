"""OpenDive v3.6 WebSocket protocol models (browser state triggers & visual memory status).

Split from ``events.py`` to keep every protocol module strictly within the 450-line budget
while sharing ``StrictProtocolModel`` with zero circular imports.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictProtocolModel(BaseModel):
    """Base model forbidding undeclared fields across the wire protocol."""

    model_config = ConfigDict(extra="forbid")


class ExecutionMode(StrEnum):
    """Four-mode trust ladder for desktop execution."""

    DRY_RUN = "dry_run"
    BACKGROUND = "background"
    DRIVE = "drive"
    GUIDE = "guide"


class ScreenPoint(StrictProtocolModel):
    """Logical screen coordinate in OS points."""

    x: float
    y: float


class ScreenRect(StrictProtocolModel):
    """Logical bounding rectangle in OS points with display scale factor."""

    x: float
    y: float
    width: float = Field(ge=0.0)
    height: float = Field(ge=0.0)
    display_scale: float = Field(default=1.0, gt=0.0)


class BrowserStateTriggerEvent(StrictProtocolModel):
    """Client -> Server event emitted by the MV3 extension on settled browser UI transitions."""

    type: Literal["browser_state_trigger"] = "browser_state_trigger"
    reason: Literal[
        "tab_activated",
        "nav_completed",
        "history_updated",
        "fullscreen_change",
        "dialog_change",
        "focus_change",
    ] = "nav_completed"
    tab_id: int | None = None
    etld_plus_1: str = ""
    is_incognito: bool = False
    active_element_editable: bool = False
    has_password_field: bool = False
    url: str = ""
    title: str = ""


class VisualMemoryStatusEvent(StrictProtocolModel):
    """Server -> Client event reporting live RAM keyframe ring readiness or pause/purge state."""

    type: Literal["visual_memory_status"] = "visual_memory_status"
    status: Literal[
        "ready",
        "paused_game",
        "paused_battery",
        "blindfold_purged",
        "disabled",
    ] = "ready"
    frame_count: int = Field(default=0, ge=0)
    ram_bytes: int = Field(default=0, ge=0)
    reason: str = ""


__all__ = [
    "BrowserStateTriggerEvent",
    "ExecutionMode",
    "ScreenPoint",
    "ScreenRect",
    "StrictProtocolModel",
    "VisualMemoryStatusEvent",
]
