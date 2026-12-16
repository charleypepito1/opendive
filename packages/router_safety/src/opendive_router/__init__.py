"""OpenDive Tier-0/1.5 fast-path, System-1 client, safety gate, and daemon FSM."""

from __future__ import annotations

from collections.abc import Sequence

from opendive_protocol.actions import ActionPlan, MacrosFile
from opendive_protocol.events import TriggerSource
from opendive_router.parametric_fastpath import BUILTIN_SEARCH_TEMPLATES, match_parametric
from opendive_router.safety_gate import (
    BlindfoldMatch,
    SafetyDecision,
    blindfold_config_from_safety,
    check_blindfold,
    check_plan_safety,
    evaluate_systemone,
    is_destructive_utterance,
)
from opendive_router.state_machine import (
    DaemonStateMachine,
    InvalidTransitionError,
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
    "AppEntryLike",
    "BlindfoldMatch",
    "DaemonStateMachine",
    "InvalidTransitionError",
    "ProviderEndpoint",
    "SafetyDecision",
    "SystemOneCallOutcome",
    "SystemOneClient",
    "SystemOneError",
    "blindfold_config_from_safety",
    "check_blindfold",
    "check_plan_safety",
    "evaluate_systemone",
    "is_destructive_utterance",
    "looks_like_app_launch",
    "match_fastpath",
    "match_parametric",
    "match_tier0",
    "should_escalate",
]
