"""Bilingual EN / Québec French (fr-CA) / Franglais offline Tier-0 & Tier-1.5 grammar."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING
from urllib.parse import quote_plus
from uuid import uuid4

from opendive_protocol.actions import ActionKind, ActionPlan, MacrosFile, PlannedStep
from opendive_protocol.events import ExecutionTier, RiskTier, TriggerSource

if TYPE_CHECKING:
    from opendive_router.tier0_fastpath import AppEntryLike

VOICE_TRIGGER_SOURCES: frozenset[TriggerSource] = frozenset(
    {TriggerSource.VOICE, TriggerSource.CLAP, TriggerSource.HOTKEY, TriggerSource.WAKEWORD}
)

_APOSTROPHE_TRANS = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'"})
_LIGATURE_MAP: tuple[tuple[str, str], ...] = (("\u0153", "oe"), ("\u0152", "OE"), ("\u00e6", "ae"), ("\u00c6", "AE"))
_TRAILING_PUNCT_RE = re.compile(r"[.!]+$")

BILINGUAL_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:"
    r"s['\u2019]?\s*il\s+(?:te|vous)\s+pla[i\u00ee]t|stp|svp"
    r"|est[-\s]ce\s+que\s+tu\s+peux|peux[-\s]tu|pourrais[-\s]tu"
    r"|hey\s+opendive|opendive"
    r"|please|can\s+you|could\s+you|would\s+you|will\s+you|go\s+ahead\s+and"
    r")[\s,;:]+)+",
    flags=re.IGNORECASE,
)
_BILINGUAL_POLITE_SUFFIX_RE = re.compile(
    r"[\s,;:-]+(?:s['\u2019]?\s*il\s+(?:te|vous)\s+pla[i\u00ee]t|stp|svp)[.!?\s]*$",
    flags=re.IGNORECASE,
)
BILINGUAL_GOODBYE_SUFFIX_RE = re.compile(
    r"[\s,;:-]+(?:merci(?:\s+(?:beaucoup|bien))?|thank\s+you(?:\s+(?:very\s+much|so\s+much))?|thanks(?:\s+a\s+lot)?)[.!?\s]*$",
    flags=re.IGNORECASE,
)
_BILINGUAL_CONJUNCTION_RE = re.compile(
    r"(?:,\s+|\b(?:et|puis|ensuite|pis|and|then|after|before)\b|\bavant\s+(?:de|que)\b|\bapres\b)",
    flags=re.IGNORECASE,
)
_BILINGUAL_DESTRUCTIVE_OR_UI_RE = re.compile(
    r"\b(?:supprim\w*|effac\w*|detrui\w*|format\w*|envoi\w*|envoy\w*"
    r"|cliqu\w*|repond\w*|soumet\w*|publi\w*|transfer\w*|achet\w*|paye\w*"
    r"|delete|remove|send|submit|click|reply)\b",
    flags=re.IGNORECASE,
)
_BILINGUAL_QUESTION_PREFIX_RE = re.compile(
    r"^(?:qu'est[-\s]ce|quel(?:le)?s?|qui|quoi|pourquoi|comment|ou\s+(?:est|sont)|quand|combien|est[-\s]ce\s+que"
    r"|what(?:'s)?|who(?:'s)?|why|how(?:'s)?|where(?:'s)?|when(?:'s)?|is)\b",
    flags=re.IGNORECASE,
)


def _expand_phrases(groups: Sequence[tuple[tuple[str, ...], tuple[str, str]]]) -> dict[str, tuple[str, str]]:
    return {phrase: target for phrases, target in groups for phrase in phrases}


BILINGUAL_CANCEL_COMMANDS: frozenset[str] = frozenset(
    {"arrete", "arrete ca", "annule", "stop ca", "laisse faire", "laisse faire ca", "laisse tomber", "oublie ca"}
)

BILINGUAL_MEDIA_COMMANDS: dict[str, tuple[str, str]] = _expand_phrases([
    (("mets en pause", "mettre en pause", "en pause", "pause la musique", "mets la musique en pause"), ("pause", "Pause media playback")),
    (("lecture", "reprends", "reprendre", "reprends la musique", "joue la musique"), ("play", "Resume media playback")),
    (("piste suivante", "chanson suivante", "morceau suivant", "prochaine chanson", "prochaine piste", "passe la chanson", "skip la chanson"), ("next", "Skip to next track")),
    (("piste precedente", "chanson precedente", "morceau precedent", "piste d'avant", "chanson d'avant"), ("previous", "Go to previous track")),
])

BILINGUAL_VOLUME_COMMANDS: dict[str, tuple[str, str]] = _expand_phrases([
    (("monte le son", "monter le son", "monte le volume", "monter le volume", "augmente le son", "augmente le volume", "plus fort"), ("up", "Increase system volume")),
    (("baisse le son", "baisser le son", "baisse le volume", "baisser le volume", "diminue le son", "diminue le volume", "moins fort"), ("down", "Decrease system volume")),
    (("coupe le son", "couper le son", "coupe le volume", "mode muet", "muet", "mets en muet", "mute le son"), ("mute", "Mute system volume")),
    (("remets le son", "remettre le son", "remets le volume", "reactive le son", "active le son", "unmute le son"), ("unmute", "Unmute system volume")),
])

BILINGUAL_VIEWPORT_SHORTCUTS: dict[str, tuple[str, str]] = _expand_phrases([
    (("va a l'onglet d'avant", "aller a l'onglet d'avant", "onglet d'avant", "onglet precedent", "va a l'onglet precedent", "switch a l'autre tab", "switch sur l'autre tab", "autre onglet"), ("prev_tab", "Switch to previous tab")),
    (("prochain onglet", "onglet suivant", "va au prochain onglet", "va a l'onglet suivant", "switch au prochain tab"), ("next_tab", "Switch to next tab")),
    (("nouvel onglet", "ouvre un nouvel onglet", "ouvrir un nouvel onglet", "nouveau tab", "ouvre un nouveau tab"), ("new_tab", "Open a new tab")),
    (("ferme l'onglet", "fermer l'onglet", "ferme cet onglet", "ferme le tab", "close l'onglet", "close le tab"), ("close_tab", "Close current tab")),
    (("rouvre l'onglet", "rouvrir l'onglet", "reouvre l'onglet", "rouvre le dernier onglet", "rouvre le tab"), ("reopen_tab", "Reopen closed tab")),
    (("retourne en arriere", "retourner en arriere", "reviens en arriere", "page precedente", "retour arriere"), ("browser_back", "Navigate back")),
    (("page suivante", "avance d'une page"), ("browser_forward", "Navigate forward")),
    (("recharge la page", "recharger la page", "actualise", "actualiser", "actualise la page", "rafraichis la page", "refresh la page"), ("browser_reload", "Reload page")),
    (("copie", "copier", "copie ca"), ("copy", "Copy selection")),
    (("annule la derniere action", "annuler la derniere action", "defais"), ("undo", "Undo")),
    (("zoom avant", "zoome", "zoomer"), ("zoom_in", "Zoom in")),
    (("dezoome", "dezoomer", "zoom arriere"), ("zoom_out", "Zoom out")),
    (("taille normale", "zoom normal", "reset le zoom"), ("zoom_reset", "Reset zoom")),
    (("remonte en haut", "remonter en haut", "va tout en haut", "aller tout en haut", "remonte tout en haut"), ("scroll_top", "Scroll to top")),
    (("va en bas", "aller en bas", "va tout en bas", "aller tout en bas", "descends tout en bas"), ("scroll_bottom", "Scroll to bottom")),
])

BILINGUAL_SCROLL_COMMANDS: dict[str, tuple[str, str, int]] = {
    **dict.fromkeys(("descends", "descendre", "scroll en bas", "scrolle en bas", "scroll vers le bas"), ("scroll", "down", 960)),
    "descends un peu": ("scroll", "down", 480),
    **dict.fromkeys(("descends d'une page", "descendre d'une page", "descends beaucoup"), ("scroll", "down", 2160)),
    **dict.fromkeys(("descends lentement", "descendre lentement", "descends doucement"), ("slow_scroll", "down", 14)),
    **dict.fromkeys(("monte", "monter", "remonte", "remonter", "scroll en haut", "scrolle en haut", "scroll vers le haut"), ("scroll", "up", 960)),
    **dict.fromkeys(("monte un peu", "remonte un peu"), ("scroll", "up", 480)),
    **dict.fromkeys(("monte d'une page", "monter d'une page", "remonte d'une page"), ("scroll", "up", 2160)),
    **dict.fromkeys(("monte lentement", "remonte lentement"), ("slow_scroll", "up", 14)),
}

BILINGUAL_FOLLOWUP_REPEAT: frozenset[str] = frozenset({"encore", "recommence", "refais ca", "continue"})
BILINGUAL_FOLLOWUP_HALF: frozenset[str] = frozenset({"un peu plus", "encore un peu"})
BILINGUAL_SEARCH_TEMPLATES: dict[str, str] = {
    "google": "https://www.google.com/search?q={query}",
    "youtube": "https://www.youtube.com/results?search_query={query}",
    "github": "https://github.com/search?q={query}",
    "x": "https://x.com/search?q={query}",
    "twitter": "https://x.com/search?q={query}",
    "reddit": "https://www.reddit.com/search/?q={query}",
    "docs": "https://docs.python.org/3/search.html?q={query}",
}

FR_SET_VOLUME_RE = re.compile(
    r"^(?:(?:mets|mettre|regle|regler)\s+(?:le\s+)?)?(?:volume|son)\s+a\s+(\d{1,3})\s*%?$",
    flags=re.IGNORECASE,
)
FR_TAB_FOCUS_RE = re.compile(
    r"^(?:(?:va|aller)\s+(?:sur|[a\u00e0])\s+(?:l['\u2019]onglet|le\s+tab)|"
    r"(?:ouvre|ouvrir|focus)\s+(?:l['\u2019]onglet|le\s+tab)|"
    r"switch(?:e|er)?\s+(?:sur|vers|[a\u00e0])(?:\s+(?:l['\u2019]onglet|le\s+tab))?)\s+(.+)$",
    flags=re.IGNORECASE,
)
FR_APP_LAUNCH_RE = re.compile(r"^(ouvre|ouvrir|lance|lancer)\s+(.+)$", flags=re.IGNORECASE)
FR_SEARCH_SITE_QUERY_RE = re.compile(
    r"^(?:re)?cherch(?:e|er)\s+sur\s+(google|youtube|github|x|twitter|reddit|docs)\s+(.+)$",
    flags=re.IGNORECASE,
)
FR_SEARCH_QUERY_SITE_RE = re.compile(
    r"^(?:re)?cherch(?:e|er)\s+(.+?)\s+sur\s+(google|youtube|github|x|twitter|reddit|docs)$",
    flags=re.IGNORECASE,
)


def normalize_bilingual_text(text: str, *, lowercase: bool = True, strip_accents: bool = True) -> str:
    """Normalize apostrophes, whitespace, ligatures, and optional diacritics/casing."""
    out = " ".join(text.translate(_APOSTROPHE_TRANS).strip().split())
    for src, dst in _LIGATURE_MAP:
        if src in out:
            out = out.replace(src, dst)
    if strip_accents:
        out = "".join(ch for ch in unicodedata.normalize("NFD", out) if unicodedata.category(ch) != "Mn")
    return out.lower() if lowercase else out


def strip_bilingual_polite_prefix(text: str) -> str:
    """Strip EN/FR polite prefixes while preserving original casing and accents of the body."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    stripped = BILINGUAL_POLITE_PREFIX_RE.sub("", cleaned).strip()
    return stripped or cleaned


def strip_bilingual_goodbye(
    text: str, *, trigger_source: TriggerSource = TriggerSource.VOICE
) -> tuple[str, bool]:
    """Strip trailing EN/FR voice goodbye cues strictly for voice modalities (never TYPED/CLI)."""
    raw = text.strip()
    if not raw or trigger_source not in VOICE_TRIGGER_SOURCES:
        return (raw, False)
    m = BILINGUAL_GOODBYE_SUFFIX_RE.search(raw)
    if m is None:
        return (raw, False)
    head = raw[: m.start()].strip(" ,;:-")
    return (head, True) if head else (raw, False)


def _prepare_bilingual_body(text: str, trigger_source: TriggerSource) -> tuple[str, str, bool]:
    """Return ``(cased_body, norm_body, had_polite_prefix)`` or empty strings if escalated."""
    work, _ = strip_bilingual_goodbye(text, trigger_source=trigger_source)
    work = " ".join(work.strip().split())
    if not work:
        return ("", "", False)
    body = strip_bilingual_polite_prefix(work)
    had_polite = body != work
    body = _BILINGUAL_POLITE_SUFFIX_RE.sub("", body).strip() or body
    has_qmark = "?" in body
    body = body.rstrip("?").strip() if had_polite else body
    body = _TRAILING_PUNCT_RE.sub("", body).strip()
    norm = normalize_bilingual_text(body)
    if (
        not norm
        or ("?" in body)
        or (has_qmark and not had_polite)
        or _BILINGUAL_QUESTION_PREFIX_RE.match(norm) is not None
        or _BILINGUAL_CONJUNCTION_RE.search(norm) is not None
        or _BILINGUAL_DESTRUCTIVE_OR_UI_RE.search(norm) is not None
    ):
        return ("", "", had_polite)
    return (body, norm, had_polite)


def should_escalate_bilingual(utterance: str, *, trigger_source: TriggerSource = TriggerSource.VOICE) -> bool:
    """Return True if a bilingual utterance is compound, destructive, or an open question."""
    _, norm, _ = _prepare_bilingual_body(utterance, trigger_source)
    return not norm


def extract_bilingual_launch_target(
    utterance: str, *, trigger_source: TriggerSource = TriggerSource.VOICE
) -> tuple[str, str] | None:
    """Extract ``(canonical_verb, target_norm)`` for French ``ouvre`` / ``lance`` commands."""
    body, norm, _ = _prepare_bilingual_body(utterance, trigger_source)
    if not norm or norm in BILINGUAL_VIEWPORT_SHORTCUTS or FR_TAB_FOCUS_RE.match(body) is not None:
        return None
    m = FR_APP_LAUNCH_RE.match(norm)
    if m is None:
        return None
    verb = "launch" if m.group(1).startswith("lanc") else "open"
    target = m.group(2).strip()
    return (verb, target) if target else None


def _build_plan(
    *, utterance: str, tier: ExecutionTier, kind: ActionKind, target: str,
    summary: str, params: dict[str, object], trigger_source: TriggerSource,
) -> ActionPlan:
    prefix = "t0" if tier == ExecutionTier.TIER0 else "t15"
    step = PlannedStep(step_id="step-1", kind=kind, target=target, params=params, summary=summary, risk=RiskTier.GREEN)
    return ActionPlan(
        action_id=f"{prefix}-{uuid4().hex[:12]}", utterance=utterance, tier=tier, risk=RiskTier.GREEN,
        summary=summary, steps=[step], trigger_source=trigger_source, confidence=1.0, margin=1.0,
    )


def match_bilingual_tier0(
    utterance: str, *, macros: MacrosFile | None = None, apps: Sequence[AppEntryLike] = (),
    trigger_source: TriggerSource = TriggerSource.VOICE, min_score: float = 88.0,
) -> ActionPlan | None:
    """Match bilingual Tier-0 cancel, media, fixed volume, and French app-launch commands."""
    _, norm, _ = _prepare_bilingual_body(utterance, trigger_source)
    if not norm:
        return None
    if norm in BILINGUAL_CANCEL_COMMANDS:
        return _build_plan(
            utterance=utterance, tier=ExecutionTier.TIER0, kind=ActionKind.CANCEL,
            target="active_task", summary="Cancel active task", params={"command": norm}, trigger_source=trigger_source,
        )
    if norm in BILINGUAL_MEDIA_COMMANDS:
        cmd, summary = BILINGUAL_MEDIA_COMMANDS[norm]
        return _build_plan(
            utterance=utterance, tier=ExecutionTier.TIER0, kind=ActionKind.MEDIA_CONTROL,
            target=cmd, summary=summary, params={"command": cmd}, trigger_source=trigger_source,
        )
    if norm in BILINGUAL_VOLUME_COMMANDS:
        cmd, summary = BILINGUAL_VOLUME_COMMANDS[norm]
        return _build_plan(
            utterance=utterance, tier=ExecutionTier.TIER0, kind=ActionKind.VOLUME_CONTROL,
            target=cmd, summary=summary, params={"command": cmd}, trigger_source=trigger_source,
        )
    launch = extract_bilingual_launch_target(utterance, trigger_source=trigger_source)
    if launch is not None:
        from opendive_router.tier0_fastpath import _match_launch_target

        verb, target_norm = launch
        return _match_launch_target(
            utterance=utterance, verb=verb, target_norm=target_norm,
            macros=macros, apps=apps, trigger_source=trigger_source, min_score=min_score,
        )
    return None


def match_bilingual_parametric(
    utterance: str, *, macros: MacrosFile | None = None, trigger_source: TriggerSource = TriggerSource.VOICE,
) -> ActionPlan | None:
    """Match bilingual tabs, browser nav/edit, scroll, set-volume, and web-search commands."""
    _ = macros
    body, norm, _ = _prepare_bilingual_body(utterance, trigger_source)
    if not norm:
        return None
    if norm in BILINGUAL_VIEWPORT_SHORTCUTS:
        cmd_key, summary = BILINGUAL_VIEWPORT_SHORTCUTS[norm]
        return _build_plan(
            utterance=utterance, tier=ExecutionTier.TIER1_5, kind=ActionKind.WINDOW_MANAGE,
            target=cmd_key, summary=summary, params={"command": cmd_key}, trigger_source=trigger_source,
        )
    if norm in BILINGUAL_SCROLL_COMMANDS:
        cmd_key, direction, amt = BILINGUAL_SCROLL_COMMANDS[norm]
        params: dict[str, object] = (
            {"command": "slow_scroll", "direction": direction, "steps": amt}
            if cmd_key == "slow_scroll"
            else {"command": "scroll", "direction": direction, "amount": amt}
        )
        return _build_plan(
            utterance=utterance, tier=ExecutionTier.TIER1_5, kind=ActionKind.WINDOW_MANAGE, target=direction,
            summary=f"Slow-scroll {direction}" if cmd_key == "slow_scroll" else f"Scroll {direction}",
            params=params, trigger_source=trigger_source,
        )
    if (vol := FR_SET_VOLUME_RE.match(norm)) is not None:
        level = max(0, min(100, int(vol.group(1))))
        return _build_plan(
            utterance=utterance, tier=ExecutionTier.TIER1_5, kind=ActionKind.VOLUME_CONTROL, target=str(level),
            summary=f"Set volume to {level}%", params={"command": "set", "level": level}, trigger_source=trigger_source,
        )
    if (tab := FR_TAB_FOCUS_RE.match(body)) is not None and (tab_query := tab.group(1).strip()):
        return _build_plan(
            utterance=utterance, tier=ExecutionTier.TIER1_5, kind=ActionKind.FOCUS_WINDOW, target=tab_query,
            summary=f"Switch to {tab_query} tab", params={"command": "focus_tab", "tab_query": tab_query},
            trigger_source=trigger_source,
        )
    if (sq := FR_SEARCH_SITE_QUERY_RE.match(body)) is not None:
        site, query = sq.group(1).lower(), sq.group(2).strip()
    elif (qs := FR_SEARCH_QUERY_SITE_RE.match(body)) is not None:
        query, site = qs.group(1).strip(), qs.group(2).lower()
    else:
        return None
    if not query:
        return None
    url = BILINGUAL_SEARCH_TEMPLATES[site].replace("{query}", quote_plus(query))
    return _build_plan(
        utterance=utterance, tier=ExecutionTier.TIER1_5, kind=ActionKind.WEB_SEARCH, target=url,
        summary=f"Search {site} for {query}", params={"site": site, "query": query}, trigger_source=trigger_source,
    )


def match_bilingual_command(
    text: str, *, macros: MacrosFile | None = None, apps: Sequence[AppEntryLike] = (),
    trigger_source: TriggerSource = TriggerSource.VOICE, min_score: float = 88.0,
) -> ActionPlan | None:
    """Match any bilingual EN / fr-CA / Franglais Tier-0 or Tier-1.5 command offline."""
    plan = match_bilingual_tier0(text, macros=macros, apps=apps, trigger_source=trigger_source, min_score=min_score)
    return plan if plan is not None else match_bilingual_parametric(text, macros=macros, trigger_source=trigger_source)


__all__ = [
    "BILINGUAL_CANCEL_COMMANDS", "BILINGUAL_FOLLOWUP_HALF", "BILINGUAL_FOLLOWUP_REPEAT",
    "BILINGUAL_GOODBYE_SUFFIX_RE", "BILINGUAL_MEDIA_COMMANDS", "BILINGUAL_POLITE_PREFIX_RE",
    "BILINGUAL_SCROLL_COMMANDS", "BILINGUAL_VIEWPORT_SHORTCUTS", "BILINGUAL_VOLUME_COMMANDS",
    "VOICE_TRIGGER_SOURCES", "extract_bilingual_launch_target", "match_bilingual_command",
    "match_bilingual_parametric", "match_bilingual_tier0", "normalize_bilingual_text",
    "should_escalate_bilingual", "strip_bilingual_goodbye", "strip_bilingual_polite_prefix",
]
