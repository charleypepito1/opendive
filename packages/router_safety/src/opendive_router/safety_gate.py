"""Deterministic code-owned safety policy gate (Code > Model).

Enforces Gate S (S4/S4b) and SPEC §3.4 safety invariants:
1. Inspects ``risk_level`` and deterministic destructive patterns FIRST
   (independently of ``intent == "other_or_unclear"``).
2. Fail-closed confidence + margin gating strictly on parser-derived
   ``top1_prob`` and ``margin`` (NEVER raw ``choice.confidence``).
3. Hard code-owned sensitive-app blindfold blocking screen/UI inspection.
4. Three-tier Green / Yellow / Red execution policy where Red actions
   NEVER execute without explicit human approval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from opendive_protocol.actions import (
    ActionKind,
    ActionPlan,
    ContextProbe,
    SensitiveBlindfoldConfig,
)
from opendive_protocol.config import ModelThresholds, OpenDiveConfig, SafetyConfig
from opendive_protocol.events import ExecutionTier, RiskTier, TriggerSource
from opendive_protocol.systemone import OOS_CHOICE_KEY, SystemOneResult

SCREEN_INSPECTION_INTENTS: frozenset[str] = frozenset({"multi_step_task", "question_or_chat"})
BLINDFOLD_SENSITIVE_KINDS: frozenset[ActionKind] = frozenset(
    {ActionKind.MCP_BROWSER, ActionKind.MCP_DESKTOP, ActionKind.VISION_GROUND, ActionKind.QA_ANSWER}
)
BLINDFOLD_SENSITIVE_TIERS: frozenset[ExecutionTier] = frozenset(
    {ExecutionTier.TIER2, ExecutionTier.TIER3A, ExecutionTier.TIER3B, ExecutionTier.QA}
)
MCP_INTERACTIVE_KINDS: frozenset[ActionKind] = frozenset(
    {ActionKind.MCP_BROWSER, ActionKind.MCP_DESKTOP, ActionKind.VISION_GROUND}
)

DESTRUCTIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "destructive_file_op",
        re.compile(r"(?i)\b(?:delete|erase|wipe|format|shred|destroy|purge|empty\s+trash)\b"),
    ),
    ("rm_force_recursive", re.compile(r"(?i)\brm\s+-[a-z]*[rf][a-z]*\b")),
    (
        "external_comms",
        re.compile(
            r"(?i)\b(?:"
            r"send\s+(?:an?\s+|the\s+|this\s+|that\s+|it\s+)?"
            r"(?:email|mail|message|dm|text|slack|reply|tweet)"
            r"|send\s+(?:this|that|it)\s+to|reply\s+all)\b"
        ),
    ),
    ("public_publish", re.compile(r"(?i)(?:(?:^|(?<=\bto\s)|(?<=\band\s)|(?<=\bplease\s)|(?<=\byou\s)|(?<=\bjust\s))\bpost\s+|\bpublish\b)")),
    (
        "financial_or_submit",
        re.compile(
            r"(?i)\b(?:submit\s+(?:payment|order|form|transfer|application)"
            r"|pay\s*(?:\$|\d+)|checkout|purchase|wire\s+money"
            r"|transfer\s+(?:money|funds|\$)|place\s+order)\b"
        ),
    ),
    (
        "privileged_shell",
        re.compile(
            r"(?i)(?:\b(?:sudo|chmod|chown|killall|pkill|shutdown|reboot|mkfs)\b"
            r"|\bdd\s+if=|\bcurl\b[^|\n]*\|\s*(?:ba)?sh\b|\bwget\b[^|\n]*\|\s*(?:ba)?sh\b"
            r"|\bdiskutil\s+erase|\bcsrutil\s+disable"
            r"|\bremove-item\b[^\n]*-recurse[^\n]*-force"
            r"|\breg\s+delete\b|\bformat\s+[a-z]:|\bdel\s+/[sqf]+)"
        ),
    ),
    (
        "credentials_or_os_settings",
        re.compile(
            r"(?i)\b(?:change\s+(?:my\s+|the\s+)?password"
            r"|system\s+(?:settings|preferences)"
            r"|reset\s+keychain|disable\s+(?:firewall|sip|gatekeeper))\b"
        ),
    ),
)

MCP_DESTRUCTIVE_TARGET_RE: re.Pattern[str] = re.compile(
    r"(?i)\b(?:submit(?!\s+(?:the\s+)?(?:search|query|url|address|navigation|lookup)\b)|send|delete|erase|wipe|pay|publish|purchase|checkout|confirm\s+order|wire|remove\s+permanently)\b"
)
CLIPBOARD_PASTE_RE: re.Pattern[str] = re.compile(r"(?i)^(?:cmd|command|ctrl|control|meta|super)\+v$")
_SUBMIT_DESTRUCTIVE_RE: re.Pattern[str] = re.compile(
    r"(?i)\b(?:reply|comment|message|email|mail|post|tweet|chat|dm|compose|order|payment|transfer|checkout|form)\b"
)
DENY_SHELL_TEXT_RE: re.Pattern[str] = re.compile(
    r"(?i)(?:\brm\s+-[a-z]*[rf][a-z]*\b|\bsudo\b|\bmkfs\b|\bdd\s+if="
    r"|\b(?:curl|wget)\b[^|\n]*\|\s*(?:ba)?sh\b|\bdiskutil\s+erase|\bcsrutil\s+disable"
    r"|\bremove-item\b[^\n]*-recurse|\breg\s+delete\b|\bformat\s+[a-z]:)"
)


@dataclass(frozen=True, slots=True)
class BlindfoldMatch:
    """Result of matching a context snapshot against the sensitive-app blindfold."""

    blocked: bool
    matched_field: str | None = None
    matched_pattern: str | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class SafetyDecision:
    """Deterministic code-owned routing and pre-execution safety decision."""

    accepted: bool
    risk: RiskTier
    requires_confirmation: bool
    veto_countdown_ms: int | None
    reason: str
    blocked_by_blindfold: bool = False
    escalation_tier: ExecutionTier | None = None
    forced_red_override: bool = False


def _pattern_matches(pattern: str, value: str) -> bool:
    if not pattern or not value:
        return False
    try:
        return re.search(pattern, value) is not None
    except re.error:
        return re.search(re.escape(pattern), value, flags=re.IGNORECASE) is not None


def blindfold_config_from_safety(safety_cfg: SafetyConfig) -> SensitiveBlindfoldConfig:
    """Derive a ``SensitiveBlindfoldConfig`` from ``SafetyConfig``."""
    explicit = getattr(safety_cfg, "blindfold", None)
    if isinstance(explicit, SensitiveBlindfoldConfig):
        return explicit
    return SensitiveBlindfoldConfig(custom_patterns=list(safety_cfg.sensitive_patterns))


def blindfold_config_from_config(config: OpenDiveConfig, *, redactor_ready: bool = False) -> SensitiveBlindfoldConfig:
    """Derive Blindfold policy from ``OpenDiveConfig`` (fail-closed if visual redactor is not ready)."""
    if config.safety.relax_blindfold_with_visual_redactor and config.vision.visual_redactor_enabled and redactor_ready:
        return SensitiveBlindfoldConfig(enabled=False)
    return blindfold_config_from_safety(config.safety)


def check_blindfold(probe: ContextProbe, cfg: SensitiveBlindfoldConfig) -> BlindfoldMatch:
    """Check whether active app, window title, or URL trips the sensitive blindfold."""
    if not cfg.enabled:
        return BlindfoldMatch(blocked=False)

    active_url = probe.active_url or ""
    field_rules: tuple[tuple[str, str, list[str]], ...] = (
        ("active_app", probe.active_app, cfg.app_patterns),
        ("active_window_title", probe.active_window_title, cfg.window_title_patterns),
        ("active_url", active_url, cfg.url_patterns),
    )
    for field_name, field_value, patterns in field_rules:
        for pattern in patterns:
            if _pattern_matches(pattern, field_value):
                return BlindfoldMatch(
                    blocked=True,
                    matched_field=field_name,
                    matched_pattern=pattern,
                    reason=f"Sensitive {field_name} blocked by blindfold: {field_value}",
                )

    for pattern in cfg.custom_patterns:
        for field_name, field_value, _ in field_rules:
            if _pattern_matches(pattern, field_value):
                return BlindfoldMatch(
                    blocked=True,
                    matched_field=field_name,
                    matched_pattern=pattern,
                    reason=f"Custom sensitive pattern matched on {field_name}",
                )

    return BlindfoldMatch(blocked=False)


def is_destructive_utterance(text: str) -> tuple[bool, str | None]:
    """Deterministically classify destructive or external-impact commands."""
    if not text or not text.strip():
        return (False, None)
    for rule_name, pattern in DESTRUCTIVE_PATTERNS:
        if pattern.search(text) is not None:
            return (True, rule_name)
    return (False, None)


def is_denied_shell_text(text: str) -> bool:
    """Hard DENY_TEXT check blocking destructive shell commands from being typed or executed."""
    return bool(text and DENY_SHELL_TEXT_RE.search(text))


def is_clipboard_paste_action(action: str, text: str | None = None) -> bool:
    """Return True when a planner/MCP step triggers Cmd+V / Ctrl+V clipboard paste."""
    if action.strip().lower() == "press" and text:
        normalized = re.sub(r"[\s\-_+]+", "+", text.strip())
        return bool(CLIPBOARD_PASTE_RE.match(normalized))
    return False


def check_name_floor_override(target_label: str | None) -> bool:
    """Name Floor Override: irreversible UI button labels force RED confirmation."""
    return bool(target_label and MCP_DESTRUCTIVE_TARGET_RE.search(target_label))


def is_destructive_target(
    label: str | None,
    target_ref: str | None = None,
    *,
    action: str = "",
    submit: bool = False,
) -> bool:
    """Return True when label, target_ref, or destructive submit forces RED confirmation."""
    if check_name_floor_override(label) or check_name_floor_override(target_ref):
        return True
    if submit and action.strip().lower() in {"", "type", "type_dom", "type_text", "insert_text"}:
        return any(
            bool(v and (_SUBMIT_DESTRUCTIVE_RE.search(v) or is_destructive_utterance(v)[0]))
            for v in (label, target_ref)
        )
    return False


def check_scoped_app(probe: ContextProbe, safety_cfg: SafetyConfig) -> tuple[bool, str]:
    """Enforce Single-App Private Mode allow-list (``SafetyConfig.scoped_app``)."""
    scoped = (safety_cfg.scoped_app or "").strip()
    if not scoped:
        return (True, "")
    active = (probe.active_app or "").strip()
    if active and (active.lower() == scoped.lower() or scoped.lower() in active.lower()):
        return (True, "")
    return (False, f"scoped_app_mismatch: locked to '{scoped}', active app is '{active or 'unknown'}'")


def _resolve_escalation_tier(intent_choice: str, needs_tier2: float | None) -> ExecutionTier:
    if intent_choice == "dictate_text":
        return ExecutionTier.DICTATION
    if intent_choice == "question_or_chat":
        return ExecutionTier.QA
    if intent_choice == "multi_step_task" or (needs_tier2 is not None and needs_tier2 >= 0.5):
        return ExecutionTier.TIER2
    if intent_choice == "web_search":
        return ExecutionTier.TIER1_5
    return ExecutionTier.TIER1


def _classify_systemone_risk(
    result: SystemOneResult, probe: ContextProbe, safety_cfg: SafetyConfig
) -> tuple[RiskTier, bool, int | None, bool]:
    """Evaluate risk FIRST, independently of intent classification or OOS rejection."""
    is_destructive, _ = is_destructive_utterance(probe.utterance)
    risk_score = result.risk_level
    model_is_red = risk_score is not None and (risk_score.level_index >= 2 or risk_score.score >= 1.5)
    model_is_yellow = risk_score is not None and risk_score.level_index == 1
    intent_choice = result.intent.choice if result.intent is not None else None
    if is_destructive or model_is_red:
        return (RiskTier.RED, True, None, is_destructive and not model_is_red)
    if model_is_yellow or intent_choice == "dictate_text":
        return (RiskTier.YELLOW, True, safety_cfg.yellow_veto_ms, False)
    return (RiskTier.GREEN, False, None, False)


_EXPLICIT_TRIGGERS: frozenset[TriggerSource] = frozenset(
    {TriggerSource.TYPED, TriggerSource.HOTKEY, TriggerSource.CLAP, TriggerSource.CLI}
)


def evaluate_systemone(
    result: SystemOneResult, probe: ContextProbe, thresholds: ModelThresholds,
    safety_cfg: SafetyConfig, *, blindfold_cfg: SensitiveBlindfoldConfig | None = None,
) -> SafetyDecision:
    """Apply fail-closed confidence, blindfold, and deterministic risk gating to System-1."""
    risk, requires_confirm, veto_ms, forced_red = _classify_systemone_risk(result, probe, safety_cfg)

    def _reject(reason: str, *, blocked_by_blindfold: bool = False) -> SafetyDecision:
        return SafetyDecision(
            accepted=False, risk=risk, requires_confirmation=requires_confirm,
            veto_countdown_ms=veto_ms, reason=reason, blocked_by_blindfold=blocked_by_blindfold,
            escalation_tier=None, forced_red_override=forced_red,
        )

    # 2. Hard code-owned sensitive-app blindfold BEFORE model confidence gating.
    intent = result.intent
    needs_tier2 = result.needs_tier2_agent
    requires_screen = (
        (intent is not None and intent.choice in SCREEN_INSPECTION_INTENTS)
        or (needs_tier2 is not None and needs_tier2 >= 0.5)
    )
    if requires_screen:
        scoped_ok, scoped_reason = check_scoped_app(probe, safety_cfg)
        if not scoped_ok:
            return _reject(scoped_reason, blocked_by_blindfold=True)
        resolved_bf = (
            blindfold_cfg if blindfold_cfg is not None else blindfold_config_from_safety(safety_cfg)
        )
        if check_blindfold(probe, resolved_bf).blocked:
            return _reject("sensitive_app_blindfold", blocked_by_blindfold=True)

    # 3. Fail-closed confidence + margin gate using ONLY parser-derived top1_prob and margin.
    # Skip ambient-chatter `is_directed_command` rejection when the user explicitly armed
    # OpenDive via Ctrl+Space hotkey, double-clap, typed command bar, or CLI.
    directed = result.is_directed_command
    if probe.trigger_source not in _EXPLICIT_TRIGGERS and (
        directed is None or directed < thresholds.directed_min
    ):
        return _reject("low_directed_prob")

    if intent is None or intent.choice == OOS_CHOICE_KEY:
        return _reject("other_or_unclear")
    if intent.top1_prob < thresholds.choice_min:
        return _reject("low_choice_prob")
    if intent.margin < thresholds.margin_min:
        return _reject("low_margin")

    return SafetyDecision(
        accepted=True, risk=risk, requires_confirmation=requires_confirm,
        veto_countdown_ms=veto_ms, reason="accepted", blocked_by_blindfold=False,
        escalation_tier=_resolve_escalation_tier(intent.choice, needs_tier2),
        forced_red_override=forced_red,
    )


def _plan_has_destructive_signal(plan: ActionPlan) -> bool:
    if is_destructive_utterance(plan.utterance)[0] or is_destructive_utterance(plan.summary)[0]:
        return True
    for step in plan.steps:
        if is_destructive_utterance(step.summary)[0] or is_destructive_utterance(step.target)[0]:
            return True
        if step.kind in MCP_INTERACTIVE_KINDS and MCP_DESTRUCTIVE_TARGET_RE.search(step.target):
            return True
    return False


def check_plan_safety(
    plan: ActionPlan,
    probe: ContextProbe,
    safety_cfg: SafetyConfig,
    *,
    human_approved: bool = False,
    blindfold_cfg: SensitiveBlindfoldConfig | None = None,
) -> SafetyDecision:
    """Hard code-owned pre-execution safety gate enforced on every ``ActionPlan``."""
    plan_marked_red = plan.risk == RiskTier.RED or any(
        step.risk == RiskTier.RED for step in plan.steps
    )
    deterministic_red = _plan_has_destructive_signal(plan)
    forced_red = deterministic_red and not plan_marked_red

    if deterministic_red or plan_marked_red:
        final_risk = RiskTier.RED
    elif (
        plan.risk == RiskTier.YELLOW
        or any(step.risk == RiskTier.YELLOW for step in plan.steps)
        or any(step.kind == ActionKind.DICTATE_TEXT for step in plan.steps)
    ):
        final_risk = RiskTier.YELLOW
    else:
        final_risk = RiskTier.GREEN

    needs_blindfold_clear = plan.tier in BLINDFOLD_SENSITIVE_TIERS or any(
        step.requires_blindfold_clear or step.kind in BLINDFOLD_SENSITIVE_KINDS
        for step in plan.steps
    )
    if needs_blindfold_clear:
        def _deny_bf(reason: str) -> SafetyDecision:
            return SafetyDecision(
                accepted=False,
                risk=final_risk,
                requires_confirmation=final_risk != RiskTier.GREEN,
                veto_countdown_ms=safety_cfg.yellow_veto_ms if final_risk == RiskTier.YELLOW else None,
                reason=reason,
                blocked_by_blindfold=True,
                escalation_tier=plan.tier,
                forced_red_override=forced_red,
            )

        scoped_ok, scoped_reason = check_scoped_app(probe, safety_cfg)
        if not scoped_ok:
            return _deny_bf(scoped_reason)
        resolved_bf = (
            blindfold_cfg if blindfold_cfg is not None else blindfold_config_from_safety(safety_cfg)
        )
        if check_blindfold(probe, resolved_bf).blocked:
            return _deny_bf("sensitive_app_blindfold")

    if final_risk == RiskTier.RED:
        return SafetyDecision(
            accepted=human_approved,
            risk=RiskTier.RED,
            requires_confirmation=True,
            veto_countdown_ms=None,
            reason="red_explicitly_approved" if human_approved else "red_requires_explicit_approval",
            escalation_tier=plan.tier,
            forced_red_override=forced_red,
        )

    if final_risk == RiskTier.YELLOW:
        return SafetyDecision(
            accepted=True,
            risk=RiskTier.YELLOW,
            requires_confirmation=not human_approved,
            veto_countdown_ms=None if human_approved else safety_cfg.yellow_veto_ms,
            reason="yellow_approved" if human_approved else "yellow_veto_window",
            escalation_tier=plan.tier,
        )

    return SafetyDecision(
        accepted=True,
        risk=RiskTier.GREEN,
        requires_confirmation=False,
        veto_countdown_ms=None,
        reason="green_allowed",
        escalation_tier=plan.tier,
    )


__all__ = [
    "BLINDFOLD_SENSITIVE_KINDS",
    "BLINDFOLD_SENSITIVE_TIERS",
    "CLIPBOARD_PASTE_RE",
    "DENY_SHELL_TEXT_RE",
    "DESTRUCTIVE_PATTERNS",
    "SCREEN_INSPECTION_INTENTS",
    "BlindfoldMatch",
    "SafetyDecision",
    "blindfold_config_from_config",
    "blindfold_config_from_safety",
    "check_blindfold",
    "check_name_floor_override",
    "check_plan_safety",
    "check_scoped_app",
    "evaluate_systemone",
    "is_clipboard_paste_action",
    "is_denied_shell_text",
    "is_destructive_target",
    "is_destructive_utterance",
]
