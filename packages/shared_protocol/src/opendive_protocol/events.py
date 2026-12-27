"""Frozen Daemon <-> Tauri v2 Loopback WebSocket Protocol (v1.0).

All models enforce ``extra="forbid"`` so schema drift between the Python daemon
and the Tauri v2 overlay fails fast at validation time.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field

from opendive_protocol.events_v36 import (
    BrowserStateTriggerEvent,
    StrictProtocolModel,
    VisualMemoryStatusEvent,
)
from opendive_protocol.overlay_prefs import OverlayPrefs


class DaemonState(StrEnum):
    """Top-level finite state machine states of the OpenDive daemon."""

    IDLE = "IDLE"
    ARMED = "ARMED"
    ROUTING = "ROUTING"
    AWAITING_CONFIRM = "AWAITING_CONFIRM"
    EXECUTING = "EXECUTING"
    HELD = "HELD"
    DICTATING = "DICTATING"


class RiskTier(StrEnum):
    """Three-tier code-owned execution risk classification."""

    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


class TriggerSource(StrEnum):
    """Origin of a state transition or user utterance."""

    VOICE = "voice"
    TYPED = "typed"
    CLAP = "clap"
    HOTKEY = "hotkey"
    WAKEWORD = "wakeword"
    CLI = "cli"


class ExecutionTier(StrEnum):
    """Execution tier that fulfilled or attempted an action."""

    TIER0 = "tier0"
    TIER1 = "tier1"
    TIER1_5 = "tier1.5"
    TIER2 = "tier2"
    TIER3A = "tier3a"
    TIER3B = "tier3b"
    QA = "qa"
    DICTATION = "dictation"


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


# Server -> Client Events (Daemon -> Tauri v2 Overlay)


class StateChangedEvent(StrictProtocolModel):
    """Emitted whenever the daemon transitions between FSM states."""

    type: Literal["state_changed"] = "state_changed"
    state: DaemonState
    previous_state: DaemonState
    reason: str
    trigger_source: TriggerSource | None = None
    blindfold_active: bool = False
    blindfold_reason: str | None = None


class AudioLevelEvent(StrictProtocolModel):
    """Real-time audio telemetry for rendering the HUD waveform."""

    type: Literal["audio_level"] = "audio_level"
    rms_db: float
    peak: float = Field(ge=0.0, le=1.0)
    bands: list[float]
    vad_prob: float = Field(ge=0.0, le=1.0)
    is_speech: bool


class TranscriptUpdateEvent(StrictProtocolModel):
    """Streaming partial or final transcript update from Moonshine or typed input."""

    type: Literal["transcript_update"] = "transcript_update"
    text: str
    is_final: bool
    source: TriggerSource
    latency_ms: float = Field(ge=0.0)


class Tier0FlashEvent(StrictProtocolModel):
    """Instant offline fast-path feedback badge for Tier 0 commands."""

    type: Literal["tier0_flash"] = "tier0_flash"
    command: str
    action_summary: str
    latency_ms: float = Field(ge=0.0)
    risk: RiskTier = RiskTier.GREEN


def _highlight_ttl(data: dict[str, Any]) -> int:
    if data["style"] in ("ring", "box", "pulse", "preview"):
        return 3000
    return {"scroll_down": 460, "scroll_up": 460, "slow_scroll": 7000}.get(data["style"], 420)


class OverlayHighlightEvent(StrictProtocolModel):
    """Draw a guide or a short action cue at logical screen coordinates."""

    type: Literal["overlay_highlight"] = "overlay_highlight"
    target_id: str
    bounds: ScreenRect
    label: str
    arrow_from: ScreenPoint | None = None
    step_index: int = Field(default=1, ge=1)
    total_steps: int = Field(default=1, ge=1)
    style: Literal[
        "ring", "box", "pulse", "preview",
        "click", "double_click", "right_click", "direct_hit",
        "scroll_down", "scroll_up", "slow_scroll",
        "type", "focus", "window_manage", "seeing",
    ] = "ring"
    ttl_ms: int = Field(default_factory=_highlight_ttl, ge=0)


class OverlayClearEvent(StrictProtocolModel):
    """Clears one highlight by target_id, or all highlights when target_id is None."""

    type: Literal["overlay_clear"] = "overlay_clear"
    target_id: str | None = None


class ConfirmRequestEvent(StrictProtocolModel):
    """Requests Yellow veto countdown or Red explicit user confirmation on hud-pill."""

    type: Literal["confirm_request"] = "confirm_request"
    action_id: str
    risk: Literal["yellow", "red"]
    title: str
    summary: str
    details: str = ""
    countdown_ms: int | None = Field(default=None, ge=0)
    target_bounds: ScreenRect | None = None


class QaAnswerEvent(StrictProtocolModel):
    """Screen-aware or general Q&A answer card rendered in hud-pill."""

    type: Literal["qa_answer"] = "qa_answer"
    query: str
    answer: str
    source: Literal["ax", "dom", "vision", "general"]
    speaking_tts: bool = False
    citations: list[str] = Field(default_factory=list)


class BlindfoldStatusEvent(StrictProtocolModel):
    """Notifies UI when the sensitive-app blindfold activates or clears."""

    type: Literal["blindfold_status"] = "blindfold_status"
    active: bool
    app_name: str
    window_title: str
    matched_rule: str
    message: str


class ActionResultEvent(StrictProtocolModel):
    """Terminal execution result for an action across any tier."""

    type: Literal["action_result"] = "action_result"
    action_id: str
    status: Literal["ok", "cancelled", "rejected", "error"]
    message: str
    tier: ExecutionTier
    latency_ms: float = Field(ge=0.0)
    model_calls: int | None = Field(default=None, ge=0)


class ModeChangedEvent(StrictProtocolModel):
    """Broadcasts active trust-ladder execution mode and optional Single-App Private scope."""

    type: Literal["mode_changed"] = "mode_changed"
    mode: ExecutionMode
    scoped_app: str | None = None
    allow_drive_mode: bool = False
    reason: str = ""


class StatusUpdateEvent(StrictProtocolModel):
    """Optimistic live progress update shown on hud-pill before/during blocking steps."""

    type: Literal["status_update"] = "status_update"
    phase: str
    detail: str
    step_index: int | None = Field(default=None, ge=1)
    total_steps: int | None = Field(default=None, ge=1)


class HoldStateEvent(StrictProtocolModel):
    """Broadcasts latched HOLD state (soft takeover) requiring explicit user resume/cancel."""

    type: Literal["hold_state"] = "hold_state"
    held: bool
    reason: str
    task_id: str
    epoch: int = Field(ge=0)
    completed_steps: int = Field(default=0, ge=0)
    next_step: str = ""


class PlanCardEvent(StrictProtocolModel):
    """Inspectable OBS/Blender-style Edit-the-Plan card for gated or revisable actions."""

    type: Literal["plan_card"] = "plan_card"
    task_id: str
    epoch: int = Field(ge=0)
    approval_id: str
    scope: str
    target: str
    pending_change: str
    verified_evidence: str = ""
    risk: RiskTier = RiskTier.RED
    expires_at_ms: int | None = Field(default=None, ge=0)
    editable_slots: list[str] = Field(default_factory=lambda: ["target", "pending_change"])


class SurfaceCardEvent(StrictProtocolModel):
    """Client-owned 6-primitive A2UI card rendered locally in hud-pill (zero model HTML/JS)."""

    type: Literal["surface_card"] = "surface_card"
    card_id: str
    task_id: str = ""
    epoch: int = Field(default=0, ge=0)
    title: str
    subtitle: str = ""
    primitives: list[dict[str, Any]] = Field(default_factory=list)
    dismissible: bool = True


class RuntimeSettingsEvent(StrictProtocolModel):
    """Live runtime status & toggles shown in hud-pill (mic privacy, live mode, bridge)."""

    type: Literal["runtime_settings"] = "runtime_settings"
    mic_privacy_mode: Literal["mic_only_on_trigger", "standby_gated"] = "mic_only_on_trigger"
    mic_hardware_open: bool = False
    live_mode_enabled: bool = False
    active_brain: str = ""
    browser_bridge_connected: bool = False
    global_hotkey: str = ""
    overlay_prefs: OverlayPrefs = Field(default_factory=OverlayPrefs)


class MacroSuggestionEvent(StrictProtocolModel):
    """Proposes saving a repeated workflow as an instant offline voice macro."""

    type: Literal["macro_suggestion"] = "macro_suggestion"
    suggestion_id: str
    trigger_phrase: str
    step_count: int = Field(default=1, ge=1)
    app_or_domain: str = ""
    estimated_ms: int = Field(default=5, ge=0)


class UndoResultEvent(StrictProtocolModel):
    """Confirmation pill event emitted after executing a transactional undo."""

    type: Literal["undo_result"] = "undo_result"
    ok: bool
    description: str
    remaining: int = Field(default=0, ge=0)


class SkillProposalEvent(StrictProtocolModel):
    """Non-activating Bone Plate skill proposal or quiet 2000 ms receipt on hud-pill."""

    type: Literal["skill_proposal"] = "skill_proposal"
    skill_id: str
    app_label: str
    summary: str
    shortcut: str = ""
    provenance: Literal["USER_OVERRIDE", "SHADOW_VERIFIED", "VOICE_REPAIR", "IDLE_REFLECTOR"] = "USER_OVERRIDE"
    variant: Literal["proposal", "receipt"] = "proposal"
    ttl_ms: int = Field(default=2000, ge=0)


ServerEvent = Annotated[
    StateChangedEvent | AudioLevelEvent | TranscriptUpdateEvent | Tier0FlashEvent
    | OverlayHighlightEvent | OverlayClearEvent | ConfirmRequestEvent | QaAnswerEvent
    | BlindfoldStatusEvent | ActionResultEvent | ModeChangedEvent | StatusUpdateEvent
    | HoldStateEvent | PlanCardEvent | SurfaceCardEvent | RuntimeSettingsEvent
    | MacroSuggestionEvent | UndoResultEvent | SkillProposalEvent | VisualMemoryStatusEvent,
    Field(discriminator="type"),
]


# Client -> Server Events (Tauri v2 Overlay / CLI -> Daemon)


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
    """HUD toggle updating mic privacy mode or realtime Gemini Live mode at runtime."""

    type: Literal["update_runtime_settings"] = "update_runtime_settings"
    mic_privacy_mode: Literal["mic_only_on_trigger", "standby_gated"] | None = None
    live_mode_enabled: bool | None = None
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

ClientEvent = Annotated[
    TypedCommandEvent | ConfirmDecisionEvent | AbortRequestEvent | HudFocusChangedEvent
    | SetModeEvent | VoiceTriggerEvent | ResumeHoldEvent | RevisePlanEvent
    | UpdateRuntimeSettingsEvent | MacroDecisionEvent | SkillDecisionEvent
    | BrowserStateTriggerEvent | CircleAskEvent,
    Field(discriminator="type"),
]

WsEvent = Annotated[
    StateChangedEvent | AudioLevelEvent | TranscriptUpdateEvent | Tier0FlashEvent
    | OverlayHighlightEvent | OverlayClearEvent | ConfirmRequestEvent | QaAnswerEvent
    | BlindfoldStatusEvent | ActionResultEvent | ModeChangedEvent | StatusUpdateEvent
    | HoldStateEvent | PlanCardEvent | SurfaceCardEvent | RuntimeSettingsEvent
    | MacroSuggestionEvent | UndoResultEvent | SkillProposalEvent | VisualMemoryStatusEvent
    | TypedCommandEvent | ConfirmDecisionEvent | AbortRequestEvent | HudFocusChangedEvent
    | SetModeEvent | VoiceTriggerEvent | ResumeHoldEvent | RevisePlanEvent
    | UpdateRuntimeSettingsEvent | MacroDecisionEvent | SkillDecisionEvent
    | BrowserStateTriggerEvent | CircleAskEvent,
    Field(discriminator="type"),
]


class WsEnvelope(StrictProtocolModel):
    """Top-level versioned WebSocket frame exchanged over loopback IPC."""

    protocol_version: Literal["1.0"] = "1.0"
    seq: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    event: WsEvent
