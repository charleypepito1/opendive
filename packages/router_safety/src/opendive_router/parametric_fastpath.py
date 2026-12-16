"""Tier-1.5 offline parametric fast-path matcher (< 5 ms, zero network)."""

from __future__ import annotations

import re
from urllib.parse import quote_plus
from uuid import uuid4

from opendive_protocol.actions import (
    ActionKind,
    ActionPlan,
    MacroDefinition,
    MacrosFile,
    PlannedStep,
)
from opendive_protocol.events import ExecutionTier, RiskTier, TriggerSource
from opendive_router.tier0_fastpath import (
    TRAILING_PUNCT_RE,
    collapse_whitespace,
    should_escalate,
)

BUILTIN_SEARCH_TEMPLATES: dict[str, str] = {
    "google": "https://www.google.com/search?q={query}",
    "youtube": "https://www.youtube.com/results?search_query={query}",
    "github": "https://github.com/search?q={query}",
    "x": "https://x.com/search?q={query}",
    "twitter": "https://x.com/search?q={query}",
    "reddit": "https://www.reddit.com/search/?q={query}",
    "docs": "https://docs.python.org/3/search.html?q={query}",
}

BUILTIN_SEARCH_RE = re.compile(
    r"^search\s+(google|youtube|github|x|twitter|reddit|docs)\s+for\s+(.+)$",
    flags=re.IGNORECASE,
)

SET_VOLUME_RE = re.compile(
    r"^set(?:\s+the)?\s+volume\s+to\s+(\d{1,3})\s*%?$",
    flags=re.IGNORECASE,
)


def _new_action_id() -> str:
    return f"t15-{uuid4().hex[:12]}"


def _is_safe_http_url(url: str) -> bool:
    lower = url.strip().lower()
    return lower.startswith("https://") or lower.startswith("http://")


def _extract_template_query(cleaned: str, trigger: str) -> str | None:
    """Match ``<trigger> <query>`` or ``<trigger> for <query>`` preserving query case."""
    lower = cleaned.lower()
    trig = collapse_whitespace(trigger).lower()
    if not trig:
        return None

    if not trig.endswith(" for"):
        prefix_for = f"{trig} for "
        if lower.startswith(prefix_for):
            query = cleaned[len(prefix_for) :].strip()
            if query:
                return query

    prefix = f"{trig} "
    if lower.startswith(prefix):
        query = cleaned[len(prefix) :].strip()
        if query:
            return query

    return None


def _match_user_template_macro(
    utterance: str,
    cleaned: str,
    macros: MacrosFile,
    trigger_source: TriggerSource,
) -> ActionPlan | None:
    candidates: list[tuple[str, MacroDefinition]] = []
    for macro in macros.macros:
        if macro.kind != "open_url_template":
            continue
        for trigger in macro.triggers:
            norm_trigger = collapse_whitespace(trigger).lower()
            if norm_trigger:
                candidates.append((norm_trigger, macro))

    # Longest trigger prefix wins so specific templates override shorter ones.
    candidates.sort(key=lambda item: len(item[0]), reverse=True)

    for norm_trigger, macro in candidates:
        query = _extract_template_query(cleaned, norm_trigger)
        if query is None:
            continue
        encoded_query = quote_plus(query)
        url = macro.target.replace("{query}", encoded_query)
        if not _is_safe_http_url(url):
            return None

        site = macro.name.removeprefix("search_") if macro.name.startswith("search_") else macro.name
        summary = f"Search {site} for {query}"
        step = PlannedStep(
            step_id="step-1",
            kind=ActionKind.WEB_SEARCH,
            target=url,
            params={"site": site, "query": query, "macro": macro.name},
            summary=summary,
            risk=macro.risk,
        )
        return ActionPlan(
            action_id=_new_action_id(),
            utterance=utterance,
            tier=ExecutionTier.TIER1_5,
            risk=macro.risk,
            summary=summary,
            steps=[step],
            trigger_source=trigger_source,
            confidence=1.0,
            margin=1.0,
        )
    return None


def match_parametric(
    utterance: str,
    *,
    macros: MacrosFile | None = None,
    trigger_source: TriggerSource = TriggerSource.VOICE,
) -> ActionPlan | None:
    """Match Tier-1.5 parametric offline commands in < 5 ms, else return ``None``."""
    if should_escalate(utterance):
        return None

    cleaned = TRAILING_PUNCT_RE.sub("", collapse_whitespace(utterance)).strip()
    if not cleaned:
        return None

    # 1. Volume level pattern (`set volume to <0..100>%`).
    vol_match = SET_VOLUME_RE.match(cleaned)
    if vol_match is not None:
        raw_level = int(vol_match.group(1))
        level = max(0, min(100, raw_level))
        summary = f"Set volume to {level}%"
        step = PlannedStep(
            step_id="step-1",
            kind=ActionKind.VOLUME_CONTROL,
            target=str(level),
            params={"command": "set", "level": level},
            summary=summary,
            risk=RiskTier.GREEN,
        )
        return ActionPlan(
            action_id=_new_action_id(),
            utterance=utterance,
            tier=ExecutionTier.TIER1_5,
            risk=RiskTier.GREEN,
            summary=summary,
            steps=[step],
            trigger_source=trigger_source,
            confidence=1.0,
            margin=1.0,
        )

    # 2. User-defined `open_url_template` macros.
    if macros is not None:
        macro_plan = _match_user_template_macro(utterance, cleaned, macros, trigger_source)
        if macro_plan is not None:
            return macro_plan

    # 3. Built-in parametric web search grammar.
    search_match = BUILTIN_SEARCH_RE.match(cleaned)
    if search_match is not None:
        site = search_match.group(1).lower()
        query = search_match.group(2).strip()
        if not query:
            return None
        template = BUILTIN_SEARCH_TEMPLATES[site]
        url = template.replace("{query}", quote_plus(query))
        summary = f"Search {site} for {query}"
        step = PlannedStep(
            step_id="step-1",
            kind=ActionKind.WEB_SEARCH,
            target=url,
            params={"site": site, "query": query},
            summary=summary,
            risk=RiskTier.GREEN,
        )
        return ActionPlan(
            action_id=_new_action_id(),
            utterance=utterance,
            tier=ExecutionTier.TIER1_5,
            risk=RiskTier.GREEN,
            summary=summary,
            steps=[step],
            trigger_source=trigger_source,
            confidence=1.0,
            margin=1.0,
        )

    return None
