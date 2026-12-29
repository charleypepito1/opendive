"""Context-aware fast-path and CommandForm guards preventing browser hijack over native apps."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import opendive_router as _rtr
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe, MacrosFile
from opendive_protocol.events import TriggerSource
from opendive_router.parametric_fastpath import KNOWN_WEB_SITES

BROWSER_APP_HINTS: tuple[str, ...] = (
    "chrome",
    "chromium",
    "brave",
    "edge",
    "safari",
    "firefox",
    "arc",
    "opera",
)
EXPLICIT_BROWSER_RE = re.compile(
    r"\b(?:chrome|chromium|brave|safari|edge|firefox|browser)\b",
    flags=re.IGNORECASE,
)
_VISUAL_MANIP_VERB_RE = re.compile(
    r"^(?:(?:hey\s+opendive|opendive|ok(?:ay)?|hey|please|just|now)\s+|(?:can|could|would|will)\s+you\s+)*(?:draw|paint|sketch|drag)\b",
    flags=re.IGNORECASE,
)
_NON_VISUAL_SYS1_RE = re.compile(
    r"\b(?:minimize|maximize|restore|tile|snap|switch\s+to|focus|open\s+app|scroll|press|hit|undo|redo|copy|paste|enter|escape|tab)\b",
    flags=re.IGNORECASE,
)
_CONVO_LEAD_RE = re.compile(
    r"^(?:(?:now|okay|ok|alright|so|hey|wait|well|and|also|actually|um|uh|then|next|hey\s+opendive|opendive)[,\s]+)+",
    flags=re.IGNORECASE,
)
_POLITE_ACTION_RE = re.compile(
    r"^(?:(?:can|could|would|will)\s+you|please|do\s+you\s+mind|i\s+(?:want|need)\s+you\s+to|help\s+me(?:\s+to)?|peux[- ]tu|pourrais[- ]tu|est[- ]ce\s+que\s+tu\s+peux)\s+(?:please\s+|just\s+)?",
    flags=re.IGNORECASE,
)
_TRAILING_POLITE_RE = re.compile(r"(?:\s+(?:please|for\s+me|right\s+now))?\s*[?!.\s]+$", flags=re.IGNORECASE)
_QA_LEAD_RE = re.compile(
    r"^(?:what(?:'s|\s+is|\s+are|\s+does|\s+did|\s+time|\s+happened|\s+do)?\b|who(?:'s|\s+is)?\b|where(?:'s|\s+is)?\b|when(?:'s|\s+is)?\b|why(?:'s|\s+is|\s+did)?\b|how\s+(?:many|much|long|far|old|do|does|is|are)\b|is\s+(?:there|this|that|it)\b|are\s+there\b|does\s+(?:this|that|it)\b|do\s+you\s+see\b|tell\s+me\b|read\b|summarize\b|explain\b|describe\b|check\s+what\b|see\s+what\b|dis[- ]moi\b|lis\b|r[eé]sume\b|explique\b|combien\b|qu'est[- ]ce\b|quel(?:le)?s?\b)",
    flags=re.IGNORECASE,
)
_QA_IMPERATIVE_ACTION_RE = re.compile(
    r"\b(?:click|scroll|open|close|type|press|copy|select|drag|switch|answer|reply|respond|send|write|compose|put|save|export|list|post|submit|delete|repond(?:s|re)?|ecris|envoie)\b",
    flags=re.IGNORECASE,
)
_QA_READ_EXPAND_RE = re.compile(
    r"(?:\b(?:read|check|see)\b.+\b(?:description|comments?|(?:messages?|dms?|emails?|chats?|threads?)\s+from)\b|\blatest\s+(?:messages?|dms?|emails?)\s+from\b)",
    flags=re.IGNORECASE,
)
_MULTI_STEP_ACTION_VERB_RE = re.compile(
    r"^(?:(?:please|just|now|then|next|also|first|finally|go\s+ahead\s+and)\s+)*"
    r"(?:open|go\s+(?:to|into)|navigate(?:\s+to)?|visit|click(?:\s+on)?|double[\s-]?click|right[\s-]?click|"
    r"tap(?:\s+on)?|press|hit|type|enter|write|search(?:\s+for)?|look\s+(?:up|at)|find|play|watch|pause|resume|"
    r"scroll|close|switch(?:\s+to)?|focus|select|choose|pick|copy|paste|download|launch|start|minimize|"
    r"maximize|tile|snap|drag|move|check|show|see|get|grab|take|make|view|browse|inspect|scan|fill|answer|"
    r"reply(?:\s+to)?|respond(?:\s+to)?|compose|message|email|give|list|put|save|send|export|summarize|compare|"
    r"extract|collect|gather|add|create|tell|read|ouvre|ouvrir|va\s+sur|aller\s+sur|clique|cliquer|tape|cherche|"
    r"chercher|lance|lancer|ferme|fermer|regarde|regarder|joue|jouer|copie|colle|donne|liste|mets|sauvegarde|"
    r"repond(?:s|re)?|[eé]cris)\b",
    flags=re.IGNORECASE,
)
_MULTI_STEP_SPLIT_RE = re.compile(
    r"(?:\s*,\s*(?:and\s+then|and|then|et|puis|ensuite)\s+|\s*,\s+|\s+(?:and\s+then|then|and|puis|ensuite|et)\s+)",
    flags=re.IGNORECASE,
)
_EXPLICIT_SEQ_RE = re.compile(r"\b(?:and\s+then|then|puis|ensuite)\b", flags=re.IGNORECASE)
_COMPLEX_CROSS_APP_RE = re.compile(
    r"\b(?:and|then|into|in\s+my|to\s+my|from\s+.+\s+to|puis|ensuite|dans\s+mon|dans\s+ma)\b",
    flags=re.IGNORECASE,
)
_CROSS_APP_TRANSFER_RE = re.compile(
    r"\b(?:copy|move|put|list|save|write|export|extract|summarize|compare|send|give|collect|gather)\b"
    r".+\b(?:into|in\s+my|to\s+my|from\s+\S+\s+to)\b",
    flags=re.IGNORECASE,
)
_INFINITIVE_STEP_SPLIT_RE = re.compile(
    r"\s+to\s+(?=(?:check|find|see|get|list|copy|save|write|put|read|play|watch|open|close|edit|delete|send|extract|collect|gather|summarize|compare)\b)",
    flags=re.IGNORECASE,
)
_TRANSFER_SPLIT_RE = re.compile(r"\s+(?=(?:into|in\s+my|to\s+my)\b)", flags=re.IGNORECASE)
_WEB_NAV_SYS1_SKIP_RE = re.compile(
    r"\b(?:youtube|github|gmail|reddit|netflix|twitch|spotify\.com|x\.com|twitter|watch\s+history|"
    r"my\s+history|latest\s+video|first\s+video|website|https?://|[a-z0-9-]+\.(?:com|org|net|io|ai|dev|tv|ca|fr))\b",
    flags=re.IGNORECASE,
)
_INTERACTIVE_GAME_GOAL_RE = re.compile(
    r"\b(?:play\s+(?:(?:this|the|a|my|some)\s+)?(?:game(?:\s+of\s+\w+)?|match|round|rounds|puzzle|chess|checkers|solitaire|wordle|sudoku|"
    r"minesweeper|tetris|snake|2048|poker|blackjack|crossword|connections|strands|aim\s+trainer|aimlab|human\s+benchmark|geoguessr|"
    r"tic[\s-]?tac[\s-]?toe|krillion|balatro|skribbl|gartic|trivia|quiz)|"
    r"(?:beat|finish|solve|win)\s+(?:(?:this|the|a)\s+)?(?:game|puzzle|level|board|match|round|rounds|sudoku|wordle|crossword|chess|krillion)|"
    r"make\s+(?:(?:a|the|my|our)\s+)?(?:next\s+)?move)\b",
    flags=re.IGNORECASE,
)


def is_interactive_game_goal(utterance: str) -> bool:
    """Return True for ongoing interactive gameplay/puzzle goals that require multi-step vision."""
    return bool(_INTERACTIVE_GAME_GOAL_RE.search(utterance or ""))


def decompose_multi_step_plan(utterance: str) -> tuple[str, ...]:
    """Split a compound multi-step command into ordered action clauses (empty tuple if single-step)."""
    raw = " ".join((utterance or "").strip().split())
    if not raw or raw.lower().startswith(("dictate ", "type ")):
        return ()
    body = _TRAILING_POLITE_RE.sub("", _POLITE_ACTION_RE.sub("", _CONVO_LEAD_RE.sub("", raw).strip()).strip()).strip()
    if not body or is_screen_qa_utterance(raw):
        return ()
    parts = [p.strip(" ,;.") for p in _MULTI_STEP_SPLIT_RE.split(body) if p and p.strip(" ,;.")]
    if len(parts) < 2 and _MULTI_STEP_ACTION_VERB_RE.match(body) is not None:
        if len(inf_parts := [p.strip(" ,;.") for p in _INFINITIVE_STEP_SPLIT_RE.split(body, maxsplit=1) if p.strip()]) >= 2:
            return tuple(inf_parts[:6])
        if (
            len(body.split()) >= 7
            and _CROSS_APP_TRANSFER_RE.search(body) is not None
            and len(tx_parts := [p.strip(" ,;.") for p in _TRANSFER_SPLIT_RE.split(body, maxsplit=1) if p.strip()]) >= 2
        ):
            return tuple(tx_parts[:6])
    if len(parts) < 2 or _MULTI_STEP_ACTION_VERB_RE.match(parts[0]) is None:
        return ()
    verb_clauses = sum(1 for part in parts if _MULTI_STEP_ACTION_VERB_RE.match(part) is not None)
    # Match >=2 action-verb clauses, explicit 'then/puis', 3+ chained clauses, or long cross-app goals (>=9 words).
    if verb_clauses >= 2 or _EXPLICIT_SEQ_RE.search(body) is not None or len(parts) >= 3:
        return tuple(parts[:6])
    if len(body.split()) >= 9 and _COMPLEX_CROSS_APP_RE.search(body) is not None:
        return tuple(parts[:6])
    return ()


def is_multi_step_goal(utterance: str) -> bool:
    """Return True when ``utterance`` is a compound multi-step command or interactive gameplay loop."""
    return is_interactive_game_goal(utterance) or len(decompose_multi_step_plan(utterance)) >= 2


def should_skip_system1(utterance: str, *, ax_coverage_ratio: float, element_count: int) -> bool:
    """Skip 0-image single-step System-1 planning for multi-step, web-nav, visual, or sparse goals."""
    text = (utterance or "").strip()
    if is_multi_step_goal(text) or _VISUAL_MANIP_VERB_RE.match(text):
        return True
    if _WEB_NAV_SYS1_SKIP_RE.search(text) and not _NON_VISUAL_SYS1_RE.search(text):
        return True
    if ax_coverage_ratio < 0.15:
        if element_count == 0:
            return True
        if element_count < 3 and not _NON_VISUAL_SYS1_RE.search(text):
            return True
    return False


def is_screen_qa_utterance(text: str) -> bool:
    """Return True ONLY for genuine read-only Q&A questions, NEVER spoken action commands."""
    lower = text.strip().lower()
    if lower.startswith("[retry:"):
        return False
    body = _POLITE_ACTION_RE.sub("", _CONVO_LEAD_RE.sub("", lower).strip()).strip()
    if not _QA_LEAD_RE.match(body):
        return False
    return not (_QA_IMPERATIVE_ACTION_RE.search(body) or _QA_READ_EXPAND_RE.search(body))


def is_browser_active(probe: ContextProbe) -> bool:
    """Return True when the active window context is a web browser."""
    app_l = (probe.active_app or "").lower()
    return bool(probe.active_url) or any(tok in app_l for tok in BROWSER_APP_HINTS)


def should_allow_browser_tab_focus(tab_query: str, probe: ContextProbe, utterance: str) -> bool:
    """Allow browser ``focus_tab`` only when a browser is active, query is a known web site, or a browser is named."""
    if not (probe.active_app or "").strip() or is_browser_active(probe):
        return True
    if tab_query.strip().lower() in KNOWN_WEB_SITES:
        return True
    return bool(EXPLICIT_BROWSER_RE.search(utterance or ""))


def filter_fastpath_for_probe(
    plan: ActionPlan | None,
    probe: ContextProbe,
    utterance: str,
) -> ActionPlan | None:
    """Reject Tier-1.5 browser ``focus_tab`` hijacks when a native desktop app is active."""
    if plan is None or not plan.steps:
        return plan
    for step in plan.steps:
        if step.kind == ActionKind.FOCUS_WINDOW and str(step.params.get("command") or "") == "focus_tab":
            tab_query = str(step.params.get("tab_query") or step.target).strip()
            if not should_allow_browser_tab_focus(tab_query, probe, utterance):
                return None
    return plan


def strip_polite_for_fastpath(utterance: str) -> str:
    """Strip polite spoken wrappers ('Can you ...?', 'Now please ...') for Tier-0/1.5 fastpath."""
    raw = (utterance or "").strip()
    if not raw or raw.lower().startswith("dictate "):
        return raw
    body = _CONVO_LEAD_RE.sub("", raw).strip()
    body = _POLITE_ACTION_RE.sub("", body).strip()
    if not body or body == raw:
        return raw
    cleaned = _TRAILING_POLITE_RE.sub("", body).strip()
    if not cleaned or _QA_LEAD_RE.match(cleaned.lower()):
        return raw
    return cleaned


def match_fastpath_for_probe(
    action_memory: Any,
    cleaned: str,
    probe: ContextProbe,
    *,
    macros: MacrosFile | None,
    apps: Sequence[Any],
    trigger_source: TriggerSource,
    min_score: float,
) -> ActionPlan | None:
    """Match Tier-0/1.5 fastpath on raw and polite-stripped utterances with native-app guards."""
    if is_multi_step_goal(cleaned):
        return None
    plan = action_memory.match_followup(cleaned, trigger_source=trigger_source) or _rtr.match_fastpath(
        cleaned, macros=macros, apps=apps, trigger_source=trigger_source, min_score=min_score,
    )
    if plan is None:
        stripped = strip_polite_for_fastpath(cleaned)
        if stripped != cleaned:
            plan = _rtr.match_fastpath(
                stripped, macros=macros, apps=apps, trigger_source=trigger_source, min_score=min_score,
            )
    return filter_fastpath_for_probe(plan, probe, cleaned)


__all__ = [
    "BROWSER_APP_HINTS",
    "EXPLICIT_BROWSER_RE",
    "decompose_multi_step_plan",
    "filter_fastpath_for_probe",
    "is_browser_active",
    "is_multi_step_goal",
    "is_screen_qa_utterance",
    "match_fastpath_for_probe",
    "should_allow_browser_tab_focus",
    "should_skip_system1",
    "strip_polite_for_fastpath",
]
