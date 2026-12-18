"""OpenDive Tier-0/1.5 fast-path, System-1 client, safety gate, and daemon FSM."""

from __future__ import annotations

from collections.abc import Sequence

from opendive_protocol.actions import ActionPlan, MacrosFile
from opendive_protocol.events import TriggerSource
from opendive_router.command_form_filler import (
    COMMAND_FORM_SYSTEM_PROMPT,
    CommandFormFiller,
    fill_command_form_deterministic,
)
from opendive_router.discourse_triggers import (
    DiscourseIntent,
    DiscourseMatch,
    evaluate_discourse,
    strip_conversational_lead_in,
)
from opendive_router.parametric_fastpath import (
    BUILTIN_SEARCH_TEMPLATES,
    RecentActionMemory,
    match_parametric,
)
from opendive_router.phonetic_slot import (
    SlotMatchResult,
    double_metaphone_key,
    french_phonetic_key,
    resolve_phonetic_slot,
    strip_self_repairs,
)
from opendive_router.safety_gate import (
    BlindfoldMatch,
    SafetyDecision,
    blindfold_config_from_config,
    blindfold_config_from_safety,
    check_blindfold,
    check_name_floor_override,
    check_plan_safety,
    check_scoped_app,
    evaluate_systemone,
    is_clipboard_paste_action,
    is_denied_shell_text,
    is_destructive_utterance,
)
from opendive_router.state_machine import (
    DaemonStateMachine,
    InvalidTransitionError,
)
from opendive_router.structured_router import (
    LocalHeuristicDecider,
    StructuredChatRouter,
    StructuredEndpoint,
    scrub_secrets,
)
from opendive_router.systemone_client import (
    ProviderEndpoint,
    SystemOneCallOutcome,
    SystemOneClient,
    SystemOneError,
)
from opendive_router.tier0_fastpath import (
    BUILTIN_WEB_SHORTCUTS,
    AppEntryLike,
    looks_like_app_launch,
    match_tier0,
    should_escalate,
)


def match_fastpath(
    utterance: str,
    *,
    macros: MacrosFile | None = None,
    apps: Sequence[AppEntryLike] = (),
    trigger_source: TriggerSource = TriggerSource.VOICE,
    min_score: float = 88.0,
) -> ActionPlan | None:
    """Run Tier-0 exact/macro fast-path followed by Tier-1.5 parametric fast-path."""
    plan = match_tier0(
        utterance,
        macros=macros,
        apps=apps,
        trigger_source=trigger_source,
        min_score=min_score,
    )
    if plan is not None:
        return plan
    return match_parametric(
        utterance,
        macros=macros,
        trigger_source=trigger_source,
    )


__all__ = [
    "BUILTIN_SEARCH_TEMPLATES",
    "BUILTIN_WEB_SHORTCUTS",
    "COMMAND_FORM_SYSTEM_PROMPT",
    "AppEntryLike",
    "BlindfoldMatch",
    "CommandFormFiller",
    "DaemonStateMachine",
    "DiscourseIntent",
    "DiscourseMatch",
    "InvalidTransitionError",
    "LocalHeuristicDecider",
    "ProviderEndpoint",
    "RecentActionMemory",
    "SafetyDecision",
    "SlotMatchResult",
    "StructuredChatRouter",
    "StructuredEndpoint",
    "SystemOneCallOutcome",
    "SystemOneClient",
    "SystemOneError",
    "blindfold_config_from_config",
    "blindfold_config_from_safety",
    "check_blindfold",
    "check_name_floor_override",
    "check_plan_safety",
    "check_scoped_app",
    "double_metaphone_key",
    "evaluate_discourse",
    "evaluate_systemone",
    "fill_command_form_deterministic",
    "french_phonetic_key",
    "is_clipboard_paste_action",
    "is_denied_shell_text",
    "is_destructive_utterance",
    "looks_like_app_launch",
    "match_fastpath",
    "match_parametric",
    "match_tier0",
    "resolve_phonetic_slot",
    "scrub_secrets",
    "should_escalate",
    "strip_conversational_lead_in",
    "strip_self_repairs",
]
