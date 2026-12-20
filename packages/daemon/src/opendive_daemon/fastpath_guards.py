"""Context-aware fast-path and CommandForm guards preventing browser hijack over native apps."""

from __future__ import annotations

import re

from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe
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
    r"^(?:can\s+you|could\s+you|would\s+you|will\s+you|please|do\s+you\s+mind|peux[- ]tu|pourrais[- ]tu|est[- ]ce\s+que\s+tu\s+peux)\s+",
    flags=re.IGNORECASE,
)
_QA_LEAD_RE = re.compile(
    r"^(?:what(?:'s|\s+is|\s+are|\s+does|\s+did|\s+time|\s+happened|\s+do)?\b|who(?:'s|\s+is)?\b|where(?:'s|\s+is)?\b|when(?:'s|\s+is)?\b|why(?:'s|\s+is|\s+did)?\b|how\s+(?:many|much|long|far|old|do|does|is|are)\b|is\s+(?:there|this|that|it)\b|are\s+there\b|does\s+(?:this|that|it)\b|do\s+you\s+see\b|tell\s+me\b|read\b|summarize\b|explain\b|describe\b|check\s+what\b|see\s+what\b|dis[- ]moi\b|lis\b|r[eé]sume\b|explique\b|combien\b|qu'est[- ]ce\b|quel(?:le)?s?\b)",
    flags=re.IGNORECASE,
)
_QA_IMPERATIVE_ACTION_RE = re.compile(
    r"\b(?:click|scroll|open|close|type|press|copy|select|drag|switch)\b",
    flags=re.IGNORECASE,
)
_QA_READ_EXPAND_RE = re.compile(
    r"\bread\b.+\b(?:description|comments?)\b",
    flags=re.IGNORECASE,
)


def should_skip_system1(utterance: str, *, ax_coverage_ratio: float, element_count: int) -> bool:
    """Skip 0-image System-1 planning for inherently visual verbs or sparse low-AX canvases."""
    text = (utterance or "").strip()
    if _VISUAL_MANIP_VERB_RE.match(text):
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


__all__ = [
    "BROWSER_APP_HINTS",
    "EXPLICIT_BROWSER_RE",
    "filter_fastpath_for_probe",
    "is_browser_active",
    "is_screen_qa_utterance",
    "should_allow_browser_tab_focus",
    "should_skip_system1",
]
