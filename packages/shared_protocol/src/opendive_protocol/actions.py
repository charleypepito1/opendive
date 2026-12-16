"""Frozen action planning, macro, context probe, and blindfold models."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, model_validator

from opendive_protocol.events import (
    ExecutionTier,
    RiskTier,
    ScreenRect,
    StrictProtocolModel,
    TriggerSource,
)


class ActionKind(StrEnum):
    """Canonical desktop action categories across Tiers 0 through 3."""

    OPEN_APP = "open_app"
    OPEN_URL = "open_url"
    FOCUS_WINDOW = "focus_window"
    WEB_SEARCH = "web_search"
    MEDIA_CONTROL = "media_control"
    VOLUME_CONTROL = "volume_control"
    WINDOW_MANAGE = "window_manage"
    CLIPBOARD = "clipboard"
    DICTATE_TEXT = "dictate_text"
    MCP_BROWSER = "mcp_browser"
    MCP_DESKTOP = "mcp_desktop"
    VISION_GROUND = "vision_ground"
    QA_ANSWER = "qa_answer"
    MACRO = "macro"
    CANCEL = "cancel"
    NOOP = "noop"


class ContextProbe(StrictProtocolModel):
    """Deterministic local context snapshot passed to System-1 and safety gates."""

    utterance: str
    trigger_source: TriggerSource = TriggerSource.VOICE
    os: Literal["darwin", "windows", "linux"] = "darwin"
    session_type: str = "aqua"
    active_app: str = ""
    active_window_title: str = ""
    active_url: str | None = None
    recent_actions: list[str] = Field(default_factory=list)
    installed_apps_sample: list[str] = Field(default_factory=list)


class PlannedStep(StrictProtocolModel):
    """Single executable step inside an ActionPlan."""

    step_id: str
    kind: ActionKind
    target: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    summary: str
    risk: RiskTier = RiskTier.GREEN
    requires_blindfold_clear: bool = False
    target_bounds: ScreenRect | None = None


class ActionPlan(StrictProtocolModel):
    """Resolved execution plan produced by Tier 0, System-1, or a Tier-2 planner."""

    action_id: str
    utterance: str
    tier: ExecutionTier
    risk: RiskTier
    summary: str
    steps: list[PlannedStep] = Field(default_factory=list)
    trigger_source: TriggerSource = TriggerSource.VOICE
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    margin: float | None = Field(default=None, ge=0.0, le=1.0)
    requires_confirmation: bool = False
    veto_countdown_ms: int | None = Field(default=None, ge=0)


class MacroDefinition(StrictProtocolModel):
    """User-defined Tier 0 / Tier 1.5 offline shortcut."""

    name: str = Field(min_length=1)
    triggers: list[str] = Field(min_length=1)
    kind: Literal[
        "open_app",
        "open_url",
        "open_url_template",
        "media_control",
        "volume_control",
        "window_manage",
        "clipboard",
    ]
    target: str = Field(min_length=1)
    description: str = ""
    risk: RiskTier = RiskTier.GREEN
    args_hint: str | None = None

    @model_validator(mode="after")
    def _validate_template_placeholder(self) -> MacroDefinition:
        if self.kind == "open_url_template" and "{query}" not in self.target:
            msg = f"Macro '{self.name}' with kind='open_url_template' must include '{{query}}' in target"
            raise ValueError(msg)
        return self


class MacrosFile(StrictProtocolModel):
    """Top-level schema for macros.toml."""

    version: Literal[1] = 1
    macros: list[MacroDefinition] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_names(self) -> MacrosFile:
        seen: set[str] = set()
        for macro in self.macros:
            key = macro.name.strip().lower()
            if key in seen:
                msg = f"Duplicate macro name in macros.toml: '{macro.name}'"
                raise ValueError(msg)
            seen.add(key)
        return self


def default_sensitive_app_patterns() -> list[str]:
    """Default regex patterns for sensitive applications."""
    return [
        r"(?i)\b1password\b",
        r"(?i)\bbitwarden\b",
        r"(?i)\bkeepass(xc)?\b",
        r"(?i)\bkeychain access\b",
        r"(?i)\bpinentry\b",
    ]


def default_sensitive_window_patterns() -> list[str]:
    """Default regex patterns for sensitive window titles."""
    return [
        r"(?i)\bprivate browsing\b",
        r"(?i)\bincognito\b",
        r"(?i)\binprivate\b",
        r"(?i)\b(ssh|gpg)\s+(passphrase|pinentry)\b",
    ]


def default_sensitive_url_patterns() -> list[str]:
    """Default regex patterns for banking, brokerage, and auth domains."""
    return [
        r"(?i)\b(chase|wellsfargo|bankofamerica|citibank|schwab|fidelity|vanguard)\.com\b",
        r"(?i)\b(banking|brokerage|vault|signin|oauth)\b",
    ]


class SensitiveBlindfoldConfig(StrictProtocolModel):
    """Hard code-owned blocklist preventing AX/DOM reads and screen captures."""

    enabled: bool = True
    app_patterns: list[str] = Field(default_factory=default_sensitive_app_patterns)
    window_title_patterns: list[str] = Field(default_factory=default_sensitive_window_patterns)
    url_patterns: list[str] = Field(default_factory=default_sensitive_url_patterns)
    custom_patterns: list[str] = Field(default_factory=list)


__all__ = [
    "ActionKind",
    "ActionPlan",
    "ContextProbe",
    "ExecutionTier",
    "MacroDefinition",
    "MacrosFile",
    "PlannedStep",
    "SensitiveBlindfoldConfig",
    "default_sensitive_app_patterns",
    "default_sensitive_url_patterns",
    "default_sensitive_window_patterns",
]
