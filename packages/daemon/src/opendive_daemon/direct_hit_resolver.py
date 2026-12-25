"""0 ms Direct-Hit UI Resolver over the Live Desktop G-Buffer (OpenDive v3.7).

Resolves unambiguous single-step direct click commands directly against cached RAM-only
G-Buffer elements without calling any VLM, while strictly enforcing Blindfold privacy,
cross-app focus checks, RED destructive-button confirmation, and ambiguity escalation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from opendive_daemon.desktop_gbuffer import (
    GBufferElement,
    GBufferSnapshot,
    bbox_iou,
    center_distance,
    query_snapshot_candidates,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import SafetyConfig
from opendive_router.safety_gate import (
    blindfold_config_from_safety,
    check_blindfold,
    check_name_floor_override,
    check_scoped_app,
)

ClickAction = Literal["click", "double_click", "right_click"]
HitStatus = Literal["hit", "ambiguous", "miss", "needs_confirmation", "blindfold_blocked"]

_MULTI_STEP_TOKENS: tuple[str, ...] = (
    " and then ", " then ", " and type ", " and press ", " and click ", " and open ",
    " and scroll ", " scroll ", " search ", " open the video ", " puis ", " ensuite ", " et tape ",
)
_LEADING_POLITE_RE = re.compile(
    r"^(?:(?:hey\s+opendive|opendive|ok(?:ay)?|hey|please|just|now)\s+|(?:can|could|would|will)\s+you\s+|go\s+ahead\s+and\s+|(?:s['\u2019]il\s+(?:te|vous)\s+pla[iî]t|svp)\s+|(?:est-ce\s+que\s+tu\s+peux|peux[- ]tu|pourrais[- ]tu|vas-y)\s+)+",
    re.I,
)
_TRAILING_POLITE_RE = re.compile(
    r"(?:\s+(?:please|for\s+me|s['\u2019]il\s+(?:te|vous)\s+pla[iî]t|svp))+$", re.I
)
_ACTION_PATTERNS: tuple[tuple[ClickAction, re.Pattern[str]], ...] = (
    ("double_click", re.compile(r"^(?:double[\s-]+click|double[\s-]+cliquez?|double[\s-]+cliquer?)(?:\s+(?:on|sur))?\s+(.+)$", re.I)),
    ("right_click", re.compile(r"^(?:right[\s-]+click|clic\s+droit|cliquez?\s+droit)(?:\s+(?:on|sur))?\s+(.+)$", re.I)),
    ("click", re.compile(r"^(?:click|press|tap|hit|cliquez?|cliquer|appuie|appuyez)(?:\s+(?:on|sur))?\s+(.+)$", re.I)),
)
_PRESS_VERB_RE = re.compile(r"^(?:press|hit|appuie|appuyez)\b", re.I)
_KEYBOARD_KEY_RE = re.compile(
    r"^(?:enter|return|esc|escape|tab|space|spacebar|backspace|delete|del|up|down|left|right|home|end|page\s*up|page\s*down|pgup|pgdn|f(?:[1-9]|1[0-2]))(?:\s+key)?$",
    re.I,
)
_MODIFIER_KEY_RE = re.compile(
    r"(?:\+|\b(?:ctrl|control|cmd|command|alt|option|shift|win|meta)\b)",
    re.I,
)
_APP_QUALIFIER_RE = re.compile(r"^(.+?)\s+(?:on|in|sur|dans)\s+([a-z0-9\"'“«][^\n]{0,48})$", re.I)
_QUOTED_APP_RE = re.compile(r'^((?:"[^"]+"|\'[^\']+\'|“[^”]+”|«[^»]+»))\s+(?:on|in|sur|dans)\s+(.+)$', re.I)
_QUOTED_RE = re.compile(r'^(?:"([^"]+)"|\'([^\']+)\'|“([^”]+)”|«([^»]+)»)$')
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|le|la|les)\s+|^(?:l['\u2019])", re.I)
_TRAILING_UI_NOUN_RE = re.compile(r"^(.+?)\s+(?:button|btn|link|tab|icon|option|bouton|lien|onglet)$", re.I)
_GENERIC_LOCATIONS: frozenset[str] = frozenset({
    "screen", "page", "window", "dialog", "popup", "modal", "menu", "toolbar", "sidebar",
    "browser", "tab", "top", "bottom", "left", "right", "this", "here", "there",
    "my screen", "the screen", "this screen", "the page", "this page", "my page",
    "the window", "this window", "the dialog", "this dialog", "the popup", "this popup",
    "ecran", "écran", "l'ecran", "l'écran", "la page", "cette page", "fenetre", "fenêtre", "la fenetre", "la fenêtre",
})
_GENERIC_PRONOUNS: frozenset[str] = frozenset({"it", "that", "this", "there", "here", "ça", "ca", "la", "là"})
_EXTRA_RED_UI_RE = re.compile(r"(?i)\b(?:uninstall|format|transfer)\b")
_SPATIAL_ICON_RE = re.compile(r"(?i)\b(?:next\s+to|beside|above|below|under|underneath|left\s+of|right\s+of|near|three\s+dots|dots|ellipsis|hamburger|kebab)\b")


@dataclass(frozen=True, slots=True)
class DirectClickIntent:
    """Parsed single-step direct UI click command."""

    action: ClickAction
    target_text: str
    target_app: str | None = None
    raw_utterance: str = ""


@dataclass(frozen=True, slots=True)
class DirectHitDecision:
    """Outcome of resolving a direct click utterance against a ``GBufferSnapshot``."""

    status: HitStatus
    intent: DirectClickIntent | None = None
    element: GBufferElement | None = None
    score: float = 0.0
    margin: float = 0.0
    candidates: tuple[GBufferElement, ...] = ()
    reason: str = ""
    requires_app_focus: str | None = None


def _unwrap_quotes(text: str) -> tuple[str, bool]:
    s = text.strip()
    if (m := _QUOTED_RE.match(s)) is None:
        return (s, False)
    return (next(g for g in m.groups() if g is not None).strip(), True)


def _split_app_qualifier(body: str) -> tuple[str, str | None]:
    """Split trailing ``on/in <App>`` outside quotes; ignore generic location nouns."""
    s = body.strip()
    if _QUOTED_RE.match(s) is not None:
        return (s, None)
    m = _QUOTED_APP_RE.match(s) or _APP_QUALIFIER_RE.match(s)
    if m is None:
        return (s, None)
    raw_target, raw_app = m.group(1).strip(), m.group(2).strip()
    clean_app = " ".join(_unwrap_quotes(raw_app.rstrip("?!.,; "))[0].split())
    app_low = clean_app.lower()
    if not clean_app or app_low.startswith(("to ", "for ", "with ")) or len(clean_app.split()) > 4:
        return (s, None)
    stripped_art = _LEADING_ARTICLE_RE.sub("", app_low).strip()
    if app_low in _GENERIC_LOCATIONS or stripped_art in _GENERIC_LOCATIONS:
        return (raw_target, None)
    return (raw_target, clean_app)


def parse_direct_click_intent(utterance: str) -> DirectClickIntent | None:
    """Parse an English or French single-step click command; return ``None`` otherwise."""
    raw = " ".join((utterance or "").strip().split())
    if not raw or any(tok in f" {raw.lower()} " for tok in _MULTI_STEP_TOKENS) or _SPATIAL_ICON_RE.search(raw):
        return None
    cleaned = _LEADING_POLITE_RE.sub("", raw.rstrip("?!.,; ").strip()).strip()
    cleaned = _TRAILING_POLITE_RE.sub("", cleaned).strip().rstrip("?!.,; ").strip()
    if not cleaned:
        return None

    action: ClickAction | None = None
    remainder = ""
    for candidate_action, pattern in _ACTION_PATTERNS:
        if (m := pattern.match(cleaned)) is not None:
            action, remainder = candidate_action, m.group(1).strip()
            break
    if action is None or not remainder:
        return None

    raw_target, target_app = _split_app_qualifier(remainder)
    target_text, was_quoted = _unwrap_quotes(raw_target.rstrip("?!.,; ").strip())
    has_explicit_ui_noun = False
    if not was_quoted:
        target_text = _LEADING_ARTICLE_RE.sub("", target_text).strip()
        if (nm := _TRAILING_UI_NOUN_RE.match(target_text)) is not None and nm.group(1).strip():
            target_text = nm.group(1).strip()
            has_explicit_ui_noun = True
        target_text, _ = _unwrap_quotes(target_text)
    target_text = " ".join(target_text.split())
    if not target_text or target_text.lower() in _GENERIC_PRONOUNS or len(target_text.split()) > 6:
        return None
    if (
        action == "click"
        and not was_quoted
        and not has_explicit_ui_noun
        and _PRESS_VERB_RE.match(cleaned) is not None
        and (_KEYBOARD_KEY_RE.match(target_text) is not None or _MODIFIER_KEY_RE.search(target_text) is not None)
    ):
        return None
    return DirectClickIntent(action=action, target_text=target_text, target_app=target_app, raw_utterance=utterance)


def _app_matches_context(target_app: str, probe: ContextProbe, snapshot: GBufferSnapshot) -> bool:
    needle = re.sub(r"[^a-z0-9]+", "", target_app.lower())
    if not needle:
        return True
    for ctx in (probe.active_app, probe.active_window_title, snapshot.app_id, snapshot.window_title):
        norm = re.sub(r"[^a-z0-9]+", "", (ctx or "").lower())
        if norm and (needle in norm or (len(norm) >= 3 and norm in needle)):
            return True
    return False


def _is_red_destructive_ui(label: str | None) -> bool:
    return bool(label and (check_name_floor_override(label) or _EXTRA_RED_UI_RE.search(label)))


def _spatially_same_control(a: GBufferElement, b: GBufferElement) -> bool:
    return bbox_iou(a.bounds, b.bounds) >= 0.45 or center_distance(a.bounds, b.bounds) <= 14.0


class DirectHitResolver:
    """Safety-gated 0 ms resolver matching direct click intents against a ``GBufferSnapshot``."""

    def __init__(self, *, min_score: float = 0.84, min_margin: float = 0.12) -> None:
        self.min_score = float(min_score)
        self.min_margin = float(min_margin)

    def resolve(
        self, utterance: str, snapshot: GBufferSnapshot, *, probe: ContextProbe, safety: SafetyConfig
    ) -> DirectHitDecision:
        """Resolve ``utterance`` against ``snapshot`` with Blindfold, focus, RED, and margin gates."""
        scoped_ok, scoped_reason = check_scoped_app(probe, safety)
        if not scoped_ok:
            return DirectHitDecision(status="blindfold_blocked", reason=scoped_reason)
        bf = check_blindfold(probe, blindfold_config_from_safety(safety))
        if bf.blocked:
            return DirectHitDecision(status="blindfold_blocked", reason=bf.reason or "sensitive_app_blindfold")

        intent = parse_direct_click_intent(utterance)
        if intent is None:
            return DirectHitDecision(status="miss", reason="not_direct_click_intent")

        if intent.target_app and not _app_matches_context(intent.target_app, probe, snapshot):
            return DirectHitDecision(status="miss", intent=intent, reason="target_app_not_focused", requires_app_focus=intent.target_app)

        scored = query_snapshot_candidates(snapshot, intent.target_text, limit=max(8, len(snapshot.elements)), include_disabled=False)
        if not scored or scored[0][1] < self.min_score:
            weak = tuple(el for el, sc in scored[:3] if sc >= 0.50)
            return DirectHitDecision(
                status="miss", intent=intent, score=scored[0][1] if scored else 0.0,
                candidates=weak, reason="below_min_score" if scored else "no_matching_elements",
            )

        top_el, top_score = scored[0]
        distinct_runners = [(el, sc) for el, sc in scored[1:] if not _spatially_same_control(top_el, el)]
        margin = round(top_score - (distinct_runners[0][1] if distinct_runners else 0.0), 4)

        if _is_red_destructive_ui(top_el.label) or _is_red_destructive_ui(intent.target_text):
            return DirectHitDecision(
                status="needs_confirmation", intent=intent, element=top_el, score=top_score,
                margin=margin, candidates=tuple(el for el, _ in scored[:3]), reason="red_destructive_ui",
            )

        if distinct_runners and margin < self.min_margin:
            ambig: list[GBufferElement] = [top_el]
            for cand_el, cand_sc in distinct_runners:
                if cand_sc < 0.50:
                    break
                if all(not _spatially_same_control(cand_el, ex) for ex in ambig):
                    ambig.append(cand_el)
                    if len(ambig) >= 3:
                        break
            return DirectHitDecision(
                status="ambiguous", intent=intent, element=None, score=top_score,
                margin=margin, candidates=tuple(ambig), reason="ambiguous_multiple_matches",
            )

        return DirectHitDecision(
            status="hit", intent=intent, element=top_el, score=top_score,
            margin=margin, candidates=(top_el,), reason="direct_hit",
        )


__all__ = [
    "ClickAction", "DirectClickIntent", "DirectHitDecision", "DirectHitResolver",
    "HitStatus", "parse_direct_click_intent",
]
