"""Tier-1.5 offline parametric fast-path matcher (< 5 ms, zero network)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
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
from opendive_router.tier0_bilingual import (
    BILINGUAL_FOLLOWUP_HALF,
    BILINGUAL_FOLLOWUP_REPEAT,
    BILINGUAL_VIEWPORT_SHORTCUTS,
    match_bilingual_parametric,
    normalize_bilingual_text,
    strip_bilingual_polite_prefix,
)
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

POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:hey\s+opendive|opendive|please|can\s+you|could\s+you|would\s+you|will\s+you|go\s+ahead\s+and)\s*,?\s*)+",
    flags=re.IGNORECASE,
)

BROWSER_TAB_FOCUS_RE = re.compile(
    r"^(?:open|switch(?:\s+to)?|go\s+to|focus|show|bring\s+up|click(?:\s+on)?)\s+"
    r"(?:the\s+|my\s+)?(.+?)\s+tab(?:\s+(?:on\s+(?:my\s+)?screen|in\s+\w+|that(?:'s| is)\s+open))?$",
    flags=re.IGNORECASE,
)

SCROLL_RE = re.compile(
    r"^(?:keep\s+)?(?:scroll(?:ing|ed)?|page)\s+(?:(slowly)\s+)?(down|up)"
    r"(?:[\s,]+(slowly|a\s+lot(?:\s+more)?|a\s+little(?:\s+more)?|a\s+bit(?:\s+more)?|some\s+more|even\s+more|more|further|slightly|please))*\s*$",
    flags=re.IGNORECASE,
)

VIEWPORT_SHORTCUTS: dict[str, tuple[str, str]] = {
    "open a new tab": ("new_tab", "Open a new tab"),
    "open new tab": ("new_tab", "Open a new tab"),
    "new tab": ("new_tab", "Open a new tab"),
    "close tab": ("close_tab", "Close current tab"),
    "close this tab": ("close_tab", "Close current tab"),
    "close the tab": ("close_tab", "Close current tab"),
    "reopen tab": ("reopen_tab", "Reopen closed tab"),
    "reopen closed tab": ("reopen_tab", "Reopen closed tab"),
    "next tab": ("next_tab", "Switch to next tab"),
    "previous tab": ("prev_tab", "Switch to previous tab"),
    "prev tab": ("prev_tab", "Switch to previous tab"),
    "go back": ("browser_back", "Navigate back"),
    "back": ("browser_back", "Navigate back"),
    "go forward": ("browser_forward", "Navigate forward"),
    "reload": ("browser_reload", "Reload page"),
    "reload page": ("browser_reload", "Reload page"),
    "refresh": ("browser_reload", "Refresh page"),
    "refresh page": ("browser_reload", "Refresh page"),
    "find on page": ("browser_find", "Open find bar"),
    "open find": ("browser_find", "Open find bar"),
    "undo": ("undo", "Undo"),
    "copy": ("copy", "Copy selection"),
    "copy that": ("copy", "Copy selection"),
    "zoom in": ("zoom_in", "Zoom in"),
    "zoom out": ("zoom_out", "Zoom out"),
    "reset zoom": ("zoom_reset", "Reset zoom"),
    "scroll to top": ("scroll_top", "Scroll to top"),
    "scroll to the top": ("scroll_top", "Scroll to top"),
    "scroll to bottom": ("scroll_bottom", "Scroll to bottom"),
    "scroll to the bottom": ("scroll_bottom", "Scroll to bottom"),
}

FOLLOWUP_REPEAT_PHRASES: frozenset[str] = frozenset(
    {"again", "do that again", "repeat", "one more time", "keep going", "keep scrolling", "some more"}
)
FOLLOWUP_HALF_PHRASES: frozenset[str] = frozenset(
    {"a little more", "little more", "slightly more", "more", "a bit more"}
)
DEFAULT_CONTEXT_TTL_S = 15.0


@dataclass(frozen=True, slots=True)
class RememberedAction:
    """Short-TTL (15 s) action memory for contextual follow-ups ('again', 'a little more')."""

    plan: ActionPlan
    timestamp_s: float


class RecentActionMemory:
    """15-second contextual follow-up cache inspired by Freefall's instant.py."""

    def __init__(self, ttl_s: float = DEFAULT_CONTEXT_TTL_S) -> None:
        self.ttl_s = max(1.0, float(ttl_s))
        self._last: RememberedAction | None = None

    def record(self, plan: ActionPlan, *, now_s: float | None = None) -> None:
        if plan.steps and plan.risk == RiskTier.GREEN:
            self._last = RememberedAction(
                plan=plan, timestamp_s=time.monotonic() if now_s is None else now_s
            )

    def clear(self) -> None:
        self._last = None

    def match_followup(
        self,
        utterance: str,
        *,
        trigger_source: TriggerSource = TriggerSource.VOICE,
        now_s: float | None = None,
    ) -> ActionPlan | None:
        if self._last is None:
            return None
        current = time.monotonic() if now_s is None else now_s
        if (current - self._last.timestamp_s) > self.ttl_s:
            self._last = None
            return None
        cleaned = normalize_bilingual_text(TRAILING_PUNCT_RE.sub("", collapse_whitespace(utterance)))
        is_repeat = cleaned in FOLLOWUP_REPEAT_PHRASES or cleaned in BILINGUAL_FOLLOWUP_REPEAT
        is_half = cleaned in FOLLOWUP_HALF_PHRASES or cleaned in BILINGUAL_FOLLOWUP_HALF
        if not (is_repeat or is_half):
            return None
        prev = self._last.plan
        new_steps: list[PlannedStep] = []
        for step in prev.steps:
            params = dict(step.params)
            if is_half:
                for key in ("dy", "dx", "amount"):
                    val = params.get(key)
                    if isinstance(val, (int, float)) and abs(val) >= 2:
                        params[key] = round(val / 2)
            new_steps.append(step.model_copy(update={"params": params}))
        summary = f"Repeat (half): {prev.summary}" if is_half else f"Repeat: {prev.summary}"
        return ActionPlan(
            action_id=_new_action_id(),
            utterance=utterance,
            tier=ExecutionTier.TIER1_5,
            risk=prev.risk,
            summary=summary,
            steps=new_steps,
            trigger_source=trigger_source,
            confidence=1.0,
            margin=1.0,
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


KNOWN_WEB_SITES: dict[str, str] = {
    "youtube": "https://www.youtube.com", "google": "https://www.google.com",
    "github": "https://github.com", "reddit": "https://www.reddit.com",
    "gmail": "https://mail.google.com", "wikipedia": "https://en.wikipedia.org",
    "amazon": "https://www.amazon.com", "netflix": "https://www.netflix.com",
    "twitch": "https://www.twitch.tv", "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai", "gemini": "https://gemini.google.com",
}
OPEN_SITE_RE = re.compile(r"^(?:open|go\s+to|launch|visit|ouvre|va\s+sur)\s+(?:the\s+)?(" + "|".join(KNOWN_WEB_SITES) + r")(?:\.com|\.org|\.tv|\.ai)?$", re.IGNORECASE)


def match_parametric(
    utterance: str,
    *,
    macros: MacrosFile | None = None,
    trigger_source: TriggerSource = TriggerSource.VOICE,
) -> ActionPlan | None:
    """Match Tier-1.5 parametric offline commands in < 5 ms, else return ``None``."""
    cleaned = TRAILING_PUNCT_RE.sub("", collapse_whitespace(utterance)).strip()
    cleaned = cleaned.rstrip("?").strip()
    if not cleaned:
        return None
    normalized = strip_bilingual_polite_prefix(POLITE_PREFIX_RE.sub("", cleaned).strip())
    if not normalized:
        normalized = cleaned

    # 0. Exact viewport tab/zoom shortcuts FIRST ("open a new tab", "next tab", "close tab", "zoom in")
    # so "open a new tab" never gets captured as a tab-search query ("a new").
    vp = VIEWPORT_SHORTCUTS.get(normalized.lower()) or BILINGUAL_VIEWPORT_SHORTCUTS.get(
        normalize_bilingual_text(normalized)
    )
    if vp is not None:
        cmd_key, summary = vp
        step = PlannedStep(
            step_id="step-1",
            kind=ActionKind.WINDOW_MANAGE,
            target=cmd_key,
            params={"command": cmd_key},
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

    # 0a. Open/switch to an already-open browser tab on screen (e.g. "can you open the youtube tab").
    tab_match = BROWSER_TAB_FOCUS_RE.match(normalized)
    if tab_match is not None and not any(m in normalized.lower() for m in (" and ", " then ")):
        tab_query = tab_match.group(1).strip()
        if tab_query:
            summary = f"Switch to {tab_query} tab"
            step = PlannedStep(
                step_id="step-1",
                kind=ActionKind.FOCUS_WINDOW,
                target=tab_query,
                params={"command": "focus_tab", "tab_query": tab_query},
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

    # 0b. Instant viewport scroll ("can you scroll down", "scroll down more", "scroll slowly down").
    scroll_match = SCROLL_RE.match(normalized)
    if scroll_match is not None:
        lower_norm = normalized.lower()
        direction = scroll_match.group(2).lower()
        if "slowly" in lower_norm:
            summary = f"Slow-scroll {direction}"
            step = PlannedStep(
                step_id="step-1",
                kind=ActionKind.WINDOW_MANAGE,
                target=direction,
                params={"command": "slow_scroll", "direction": direction, "steps": 14},
                summary=summary,
                risk=RiskTier.GREEN,
            )
        else:
            if "a lot" in lower_norm or "way" in lower_norm:
                amount = 2160  # 18 notches (~full page)
            elif "little" in lower_norm or "bit" in lower_norm or "slightly" in lower_norm:
                amount = 480   # 4 notches
            else:
                amount = 960   # 8 notches (~half a viewport on Windows/Chrome)
            summary = f"Scroll {direction}"
            step = PlannedStep(
                step_id="step-1",
                kind=ActionKind.WINDOW_MANAGE,
                target=direction,
                params={"command": "scroll", "direction": direction, "amount": amount},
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

    # 1. Volume level pattern (`set volume to <0..100>%`, including polite prefixes).
    vol_match = SET_VOLUME_RE.match(normalized)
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

    # 1b. Direct website open (`open YouTube`, `Can you open YouTube?`, `ouvre YouTube`).
    site_match = OPEN_SITE_RE.match(normalized)
    if site_match is not None and not any(m in normalized.lower() for m in (" and ", " then ", " et ", " puis ")):
        site_key = site_match.group(1).lower()
        url = KNOWN_WEB_SITES[site_key]
        step = PlannedStep(step_id="step-1", kind=ActionKind.WEB_SEARCH, target=url, params={"site": site_key, "url": url}, summary=f"Open {site_key}", risk=RiskTier.GREEN)
        return ActionPlan(action_id=_new_action_id(), utterance=utterance, tier=ExecutionTier.TIER1_5, risk=RiskTier.GREEN, summary=f"Open {site_key}", steps=[step], trigger_source=trigger_source, confidence=1.0, margin=1.0)

    if should_escalate(utterance):
        return match_bilingual_parametric(utterance, macros=macros, trigger_source=trigger_source)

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

    return match_bilingual_parametric(utterance, macros=macros, trigger_source=trigger_source)
