"""Client -> Server WebSocket event models (Tauri v2 Overlay / CLI -> Daemon)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from opendive_protocol.events_v36 import (
    ExecutionMode,
    ScreenRect,
    StrictProtocolModel,
)
from opendive_protocol.overlay_prefs import OverlayPrefs


class TypedCommandEvent(StrictProtocolModel):
    """Text command submitted from focused hud-pill or CLI."""

    type: Literal["typed_command"] = "typed_command"
    text: str
    source: Literal["hud_pill", "cli"] = "hud_pill"


class ConfirmDecisionEvent(StrictProtocolModel):
    """User approval, veto, or cancellation of a pending confirmation."""

    type: Literal["confirm_decision"] = "confirm_decision"
    action_id: str
    decision: Literal["approve", "veto", "cancel"]


class AbortRequestEvent(StrictProtocolModel):
    """Immediate task cancellation triggered by a kill switch."""

    type: Literal["abort_request"] = "abort_request"
    reason: Literal["user_click", "hotkey", "double_esc", "mouse_override", "corner_abort", "double_clap"]


class HudFocusChangedEvent(StrictProtocolModel):
    """Reports hud-pill key focus transitions (from native NSPanel delegate on macOS)."""

    type: Literal["hud_focus_changed"] = "hud_focus_changed"
    focused: bool


class SetModeEvent(StrictProtocolModel):
    """Requests switching the active execution mode or Single-App Private scope while idle."""

    type: Literal["set_mode"] = "set_mode"
    mode: ExecutionMode
    scoped_app: str | None = None


class VoiceTriggerEvent(StrictProtocolModel):
    """Explicit voice trigger lifecycle from hotkey (supports tap-toggle and push-to-talk)."""

    type: Literal["voice_trigger"] = "voice_trigger"
    action: Literal["arm", "ptt_hold", "ptt_release", "toggle", "cancel"]


class ResumeHoldEvent(StrictProtocolModel):
    """Explicit user command to resume or cancel a latched HOLD task."""

    type: Literal["resume_hold"] = "resume_hold"
    task_id: str
    epoch: int = Field(ge=0)
    action: Literal["resume", "cancel"] = "resume"


class RevisePlanEvent(StrictProtocolModel):
    """In-place Edit-the-Plan slot revision (bumps epoch & invalidates dependent approvals)."""

    type: Literal["revise_plan"] = "revise_plan"
    task_id: str
    epoch: int = Field(ge=0)
    slot: Literal["scope", "target", "pending_change"]
    value: str


class UpdateRuntimeSettingsEvent(StrictProtocolModel):
    """HUD toggle updating mic privacy mode, realtime Gemini Live, or Talk-Back voice mode."""

    type: Literal["update_runtime_settings"] = "update_runtime_settings"
    mic_privacy_mode: Literal["mic_only_on_trigger", "standby_gated"] | None = None
    live_mode_enabled: bool | None = None
    talkback_enabled: bool | None = None
    overlay_prefs: OverlayPrefs | None = None


class MacroDecisionEvent(StrictProtocolModel):
    """User decision to save or dismiss an auto-suggested personal macro."""

    type: Literal["macro_decision"] = "macro_decision"
    suggestion_id: str
    decision: Literal["save", "dismiss"]


class SkillDecisionEvent(StrictProtocolModel):
    """User decision to save, dismiss, or undo a learned skill proposal/receipt."""

    type: Literal["skill_decision"] = "skill_decision"
    skill_id: str
    decision: Literal["save", "dismiss", "undo"]


class CircleAskEvent(StrictProtocolModel):
    """Circle-to-Ask region query or voice-listen lifecycle from the overlay canvas."""

    type: Literal["circle_ask"] = "circle_ask"
    bounds: ScreenRect
    question: str = "What does this do?"
    mode: Literal["submit", "listen", "cancel"] = "submit"
