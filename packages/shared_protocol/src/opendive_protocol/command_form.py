"""Frozen CommandForm slot-filling contracts for deterministic and Tier-1 routing."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import ConfigDict, Field

from opendive_protocol.events import RiskTier, StrictProtocolModel


class CommandAction(StrEnum):
    """Canonical structured command actions filled by Tier-0, Tier-1, or discourse triggers."""

    OPEN_URL = "open_url"
    OPEN_APP = "open_app"
    FOCUS_APP = "focus_app"
    FOCUS_TAB = "focus_tab"
    CLOSE_OTHER_TABS = "close_other_tabs"
    CLOSE_TAB = "close_tab"
    NEW_TAB = "new_tab"
    CLICK_DOM = "click_dom"
    TYPE_DOM = "type_dom"
    SCROLL = "scroll"
    YOUTUBE_ACTION = "youtube_action"
    MEDIA = "media"
    VOLUME = "volume"
    DICTATE = "dictate"
    QA_SCREEN = "qa_screen"
    VISION_TASK = "vision_task"
    ASK_USER = "ask_user"
    CANCEL = "cancel"
    NOOP = "noop"


class ExecutionMethod(StrEnum):
    """Target execution surface selected for a filled CommandForm."""

    BROWSER_BRIDGE = "browser_bridge"
    OS_ADAPTER = "os_adapter"
    VISION = "vision"
    QA = "qa"
    CONTROL = "control"


class CommandForm(StrictProtocolModel):
    """Immutable structured command form emitted before execution dispatch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    utterance: str
    window: str = ""
    must_be_visible: bool = True
    action: CommandAction
    target: str = ""
    method: ExecutionMethod
    params: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    filled_by: Literal[
        "tier0_deterministic",
        "tier1_local_llm",
        "tier1_cloud_llm",
        "discourse_trigger",
    ] = "tier0_deterministic"
    missing_info: str | None = None
    question_options: list[str] = Field(default_factory=list)
    risk: RiskTier = RiskTier.GREEN
    summary: str = ""


__all__ = [
    "CommandAction",
    "CommandForm",
    "ExecutionMethod",
]
