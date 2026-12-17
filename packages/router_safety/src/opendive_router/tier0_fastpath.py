"""Tier-0 offline deterministic fast-path matcher (< 5 ms, zero network)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol
from uuid import uuid4

from rapidfuzz import fuzz

from opendive_protocol.actions import (
    ActionKind,
    ActionPlan,
    MacroDefinition,
    MacrosFile,
    PlannedStep,
)
from opendive_protocol.events import ExecutionTier, RiskTier, TriggerSource
from opendive_router.tier0_bilingual import (
    extract_bilingual_launch_target,
    match_bilingual_tier0,
)


class AppEntryLike(Protocol):
    """Structural protocol matching ``opendive_os.base.AppEntry``."""

    @property
    def name(self) -> str: ...

    @property
    def path(self) -> str: ...

    @property
    def bundle_id(self) -> str | None: ...

    @property
    def aliases(self) -> tuple[str, ...]: ...


DICTATE_RE = re.compile(r"^\s*dictate\s+(.+?)\s*$", flags=re.IGNORECASE | re.DOTALL)
APP_LAUNCH_RE = re.compile(r"^(open|launch|switch to|focus)\s+(.+)$", flags=re.IGNORECASE)
TRAILING_PUNCT_RE = re.compile(r"[.!]+$")

CONJUNCTION_MARKERS: tuple[str, ...] = (" and ", " then ", " after ", " before ", ", ")
UI_OR_MULTISTEP_RE = re.compile(
    r"\b(?:this|that|click|reply|delete|send|submit)\b",
    flags=re.IGNORECASE,
)
QUESTION_PREFIX_RE = re.compile(
    r"^(?:what(?:'s)?|who(?:'s)?|why|how(?:'s)?|where(?:'s)?|when(?:'s)?|is|can you)\s+",
    flags=re.IGNORECASE,
)

CANCEL_COMMANDS: frozenset[str] = frozenset({
    "stop", "cancel", "abort", "never mind", "nevermind",
    "that's good", "all good", "you're good", "that's enough", "c'est bon", "arrête",
})

MEDIA_COMMANDS: dict[str, tuple[str, str]] = {
    "pause": ("pause", "Pause media playback"),
    "pause music": ("pause", "Pause media playback"),
    "pause the music": ("pause", "Pause media playback"),
    "play": ("play", "Play media"),
    "play music": ("play", "Play media"),
    "play the music": ("play", "Play media"),
    "resume": ("play", "Resume media playback"),
    "resume music": ("play", "Resume media playback"),
    "toggle music": ("toggle", "Toggle media playback"),
    "play pause": ("toggle", "Toggle media playback"),
    "next track": ("next", "Skip to next track"),
    "next song": ("next", "Skip to next track"),
    "skip track": ("next", "Skip to next track"),
    "skip song": ("next", "Skip to next track"),
    "previous track": ("previous", "Go to previous track"),
    "prev track": ("previous", "Go to previous track"),
    "previous song": ("previous", "Go to previous track"),
    "prev song": ("previous", "Go to previous track"),
}

VOLUME_COMMANDS: dict[str, tuple[str, str]] = {
    "mute": ("mute", "Mute system volume"),
    "mute volume": ("mute", "Mute system volume"),
    "mute the volume": ("mute", "Mute system volume"),
    "mute audio": ("mute", "Mute system volume"),
    "unmute": ("unmute", "Unmute system volume"),
    "unmute volume": ("unmute", "Unmute system volume"),
    "unmute the volume": ("unmute", "Unmute system volume"),
    "toggle mute": ("toggle_mute", "Toggle system mute"),
    "volume up": ("up", "Increase system volume"),
    "turn volume up": ("up", "Increase system volume"),
    "turn the volume up": ("up", "Increase system volume"),
    "volume down": ("down", "Decrease system volume"),
    "turn volume down": ("down", "Decrease system volume"),
    "turn the volume down": ("down", "Decrease system volume"),
}

# Built-in offline web bookmarks used when no user macro or installed app matches.
BUILTIN_WEB_SHORTCUTS: dict[str, tuple[str, str]] = {
    "twitter": ("Twitter / X", "https://x.com"),
    "x": ("X", "https://x.com"),
    "github": ("GitHub", "https://github.com"),
    "youtube": ("YouTube", "https://www.youtube.com"),
    "google": ("Google", "https://www.google.com"),
    "reddit": ("Reddit", "https://www.reddit.com"),
}

_MACRO_KIND_TO_ACTION: dict[str, ActionKind] = {
    "open_app": ActionKind.OPEN_APP,
    "open_url": ActionKind.OPEN_URL,
    "media_control": ActionKind.MEDIA_CONTROL,
    "volume_control": ActionKind.VOLUME_CONTROL,
    "window_manage": ActionKind.WINDOW_MANAGE,
    "clipboard": ActionKind.CLIPBOARD,
}

_MEDIA_TARGET_ALIASES: dict[str, str] = {
    "play_pause": "toggle",
    "playpause": "toggle",
    "prev": "previous",
}


def collapse_whitespace(text: str) -> str:
    """Collapse internal whitespace and trim leading/trailing spaces."""
    return " ".join(text.strip().split())


def should_escalate(utterance: str) -> bool:
    """Return True if an utterance contains guards requiring System-1 escalation."""
    cleaned = collapse_whitespace(utterance)
    if not cleaned:
        return True
    lower = cleaned.lower()
    if "?" in lower or QUESTION_PREFIX_RE.match(lower) is not None:
        return True
    if any(marker in lower for marker in CONJUNCTION_MARKERS):
        return True
    return UI_OR_MULTISTEP_RE.search(lower) is not None


def looks_like_app_launch(utterance: str) -> bool:
    """Return True if the utterance matches EN or FR app-launch forms."""
    cleaned = TRAILING_PUNCT_RE.sub("", collapse_whitespace(utterance)).strip()
    return APP_LAUNCH_RE.match(cleaned) is not None or extract_bilingual_launch_target(utterance) is not None


def _single_step_plan(
    *,
    utterance: str,
    kind: ActionKind,
    target: str,
    summary: str,
    risk: RiskTier = RiskTier.GREEN,
    params: dict[str, object] | None = None,
    trigger_source: TriggerSource = TriggerSource.VOICE,
    confidence: float = 1.0,
) -> ActionPlan:
    step = PlannedStep(
        step_id="step-1",
        kind=kind,
        target=target,
        params=dict(params) if params else {},
        summary=summary,
        risk=risk,
    )
    return ActionPlan(
        action_id=f"t0-{uuid4().hex[:12]}",
        utterance=utterance,
        tier=ExecutionTier.TIER0,
        risk=risk,
        summary=summary,
        steps=[step],
        trigger_source=trigger_source,
        confidence=confidence,
        margin=1.0,
    )


def _plan_from_macro(
    macro: MacroDefinition,
    *,
    utterance: str,
    trigger_source: TriggerSource,
    verb: str | None = None,
    confidence: float = 1.0,
) -> ActionPlan | None:
    action_kind = _MACRO_KIND_TO_ACTION.get(macro.kind)
    if action_kind is None:
        return None
    if action_kind == ActionKind.OPEN_APP and verb in {"switch to", "focus"}:
        action_kind = ActionKind.FOCUS_WINDOW

    params: dict[str, object] = {"macro": macro.name}
    target = macro.target
    if action_kind == ActionKind.MEDIA_CONTROL:
        cmd = _MEDIA_TARGET_ALIASES.get(target.strip().lower(), target.strip().lower())
        params["command"] = cmd
        target = cmd
    elif action_kind == ActionKind.VOLUME_CONTROL:
        cmd = target.strip().lower()
        params["command"] = cmd
        target = cmd
    elif action_kind in {ActionKind.WINDOW_MANAGE, ActionKind.CLIPBOARD}:
        params["command"] = target.strip().lower()
    elif action_kind in {ActionKind.OPEN_APP, ActionKind.FOCUS_WINDOW}:
        params["app_name"] = target

    return _single_step_plan(
        utterance=utterance,
        kind=action_kind,
        target=target,
        summary=macro.description or f"Run macro {macro.name}",
        risk=macro.risk,
        params=params,
        trigger_source=trigger_source,
        confidence=confidence,
    )


def _plan_from_app(
    app: AppEntryLike,
    *,
    utterance: str,
    verb: str,
    trigger_source: TriggerSource,
    score: float,
) -> ActionPlan:
    focus_only = verb in {"switch to", "focus"}
    kind = ActionKind.FOCUS_WINDOW if focus_only else ActionKind.OPEN_APP
    params: dict[str, object] = {
        "app_name": app.name,
        "path": app.path,
        "match_score": round(score, 2),
    }
    if app.bundle_id is not None:
        params["bundle_id"] = app.bundle_id
    return _single_step_plan(
        utterance=utterance,
        kind=kind,
        target=app.name,
        summary=f"Focus {app.name}" if focus_only else f"Open {app.name}",
        params=params,
        trigger_source=trigger_source,
        confidence=round(min(1.0, max(0.0, score / 100.0)), 4),
    )


def _macro_target_aliases(macro: MacroDefinition) -> list[str]:
    aliases: list[str] = [macro.name.replace("_", " ").strip().lower()]
    if macro.kind == "open_app":
        aliases.append(macro.target.strip().lower())
    for trigger in macro.triggers:
        norm = collapse_whitespace(trigger).lower()
        launch = APP_LAUNCH_RE.match(norm)
        if launch is not None:
            aliases.append(launch.group(2).strip().lower())
        elif norm.startswith("go to "):
            aliases.append(norm.removeprefix("go to ").strip())
        else:
            aliases.append(norm)
    return [alias for alias in aliases if alias]


MIN_FUZZY_TARGET_LEN = 3
FUZZY_TIE_MARGIN = 2.0


def _launch_macros(macros: MacrosFile | None) -> list[MacroDefinition]:
    return [m for m in (macros.macros if macros is not None else ()) if m.kind in {"open_app", "open_url"}]


def _exact_launch_target(
    utterance: str,
    verb: str,
    target_norm: str,
    launch_macros: Sequence[MacroDefinition],
    apps: Sequence[AppEntryLike],
    trigger_source: TriggerSource,
) -> ActionPlan | None:
    for macro in launch_macros:
        if target_norm in _macro_target_aliases(macro):
            return _plan_from_macro(macro, utterance=utterance, trigger_source=trigger_source, verb=verb)
    for app in apps:
        if target_norm in (app.name.lower(), *(alias.lower() for alias in app.aliases)):
            return _plan_from_app(app, utterance=utterance, verb=verb, trigger_source=trigger_source, score=100.0)
    builtin = BUILTIN_WEB_SHORTCUTS.get(target_norm)
    if builtin is not None:
        label, url = builtin
        return _single_step_plan(
            utterance=utterance, kind=ActionKind.OPEN_URL, target=url, summary=f"Open {label}",
            params={"shortcut": target_norm}, trigger_source=trigger_source,
        )
    return None


def _rank_fuzzy_launch_candidates(
    utterance: str,
    verb: str,
    target_norm: str,
    launch_macros: Sequence[MacroDefinition],
    apps: Sequence[AppEntryLike],
    trigger_source: TriggerSource,
    min_score: float,
) -> list[tuple[float, str, ActionPlan]]:
    """Return distinct qualifying fuzzy launch candidates sorted descending by score."""
    if len(target_norm) < MIN_FUZZY_TARGET_LEN:
        return []
    by_target: dict[tuple[str, str], tuple[float, str, ActionPlan]] = {}
    for macro in launch_macros:
        key = ("app" if macro.kind == "open_app" else "url", macro.target.strip().lower())
        score = max((float(fuzz.WRatio(target_norm, a)) for a in _macro_target_aliases(macro)), default=0.0)
        if score < min_score:
            continue
        plan = _plan_from_macro(
            macro, utterance=utterance, trigger_source=trigger_source, verb=verb,
            confidence=round(min(1.0, score / 100.0), 4),
        )
        if plan is not None and (key not in by_target or score > by_target[key][0]):
            by_target[key] = (score, macro.target, plan)
    for app in apps:
        key = ("app", app.name.strip().lower())
        cands = [c for c in (app.name.lower(), *(alias.lower() for alias in app.aliases)) if c]
        score = max((float(fuzz.WRatio(target_norm, c)) for c in cands), default=0.0)
        if score >= min_score and (key not in by_target or score > by_target[key][0]):
            by_target[key] = (
                score, app.name,
                _plan_from_app(app, utterance=utterance, verb=verb, trigger_source=trigger_source, score=score),
            )
    return sorted(by_target.values(), key=lambda item: (-item[0], item[1].lower()))


def find_fuzzy_launch_ties(
    utterance: str,
    *,
    macros: MacrosFile | None = None,
    apps: Sequence[AppEntryLike] = (),
    trigger_source: TriggerSource = TriggerSource.VOICE,
    min_score: float = 88.0,
    tie_margin: float = FUZZY_TIE_MARGIN,
) -> list[tuple[str, float]]:
    """Return ``[(target_name, score), ...]`` when fuzzy app launch is ambiguously tied."""
    cmd = TRAILING_PUNCT_RE.sub("", collapse_whitespace(utterance)).strip().lower()
    m = APP_LAUNCH_RE.match(cmd)
    if m is not None and not should_escalate(utterance):
        verb, target_norm = m.group(1).lower(), m.group(2).strip().lower()
    else:
        bilingual = extract_bilingual_launch_target(utterance, trigger_source=trigger_source)
        if bilingual is None:
            return []
        verb, target_norm = bilingual
    if len(target_norm) < MIN_FUZZY_TARGET_LEN:
        return []
    lm = _launch_macros(macros)
    if _exact_launch_target(utterance, verb, target_norm, lm, apps, trigger_source) is not None:
        return []
    ranked = _rank_fuzzy_launch_candidates(utterance, verb, target_norm, lm, apps, trigger_source, min_score)
    if len(ranked) < 2 or (ranked[0][0] - ranked[1][0]) > tie_margin:
        return []
    top = ranked[0][0]
    return [(name, round(score, 2)) for score, name, _ in ranked if (top - score) <= tie_margin]


def _match_launch_target(
    *,
    utterance: str,
    verb: str,
    target_norm: str,
    macros: MacrosFile | None,
    apps: Sequence[AppEntryLike],
    trigger_source: TriggerSource,
    min_score: float,
    tie_margin: float = FUZZY_TIE_MARGIN,
) -> ActionPlan | None:
    lm = _launch_macros(macros)
    exact = _exact_launch_target(utterance, verb, target_norm, lm, apps, trigger_source)
    if exact is not None:
        return exact
    ranked = _rank_fuzzy_launch_candidates(utterance, verb, target_norm, lm, apps, trigger_source, min_score)
    if not ranked or (len(ranked) >= 2 and (ranked[0][0] - ranked[1][0]) <= tie_margin):
        return None
    best_score, _, best_plan = ranked[0]
    if len(ranked) >= 2:
        margin = round(min(1.0, max(0.0, (best_score - ranked[1][0]) / 100.0)), 4)
        return best_plan.model_copy(update={"margin": margin})
    return best_plan


def match_tier0(
    utterance: str,
    *,
    macros: MacrosFile | None = None,
    apps: Sequence[AppEntryLike] = (),
    trigger_source: TriggerSource = TriggerSource.VOICE,
    min_score: float = 88.0,
) -> ActionPlan | None:
    """Match unambiguous Tier-0 offline commands in < 5 ms, else return ``None``."""
    # Gate S S4b verified exception: raw dictation may include conjunctions/questions.
    if (dictate_match := DICTATE_RE.match(utterance)) is not None:
        text = dictate_match.group(1)
        preview = text if len(text) <= 48 else f"{text[:45]}..."
        return _single_step_plan(
            utterance=utterance, kind=ActionKind.DICTATE_TEXT, target="focused_field",
            summary=f"Dictate: {preview}", risk=RiskTier.YELLOW,
            params={"text": text}, trigger_source=trigger_source,
        )
    cmd = TRAILING_PUNCT_RE.sub("", collapse_whitespace(utterance)).replace("\u2019", "'").strip().lower()
    if not cmd:
        return None
    if cmd in CANCEL_COMMANDS:
        return _single_step_plan(
            utterance=utterance, kind=ActionKind.CANCEL, target="active_task",
            summary="Cancel active task", params={"command": cmd}, trigger_source=trigger_source,
        )
    if should_escalate(utterance):
        return match_bilingual_tier0(
            utterance, macros=macros, apps=apps, trigger_source=trigger_source, min_score=min_score
        )
    if cmd in MEDIA_COMMANDS:
        media_cmd, summary = MEDIA_COMMANDS[cmd]
        return _single_step_plan(
            utterance=utterance, kind=ActionKind.MEDIA_CONTROL, target=media_cmd,
            summary=summary, params={"command": media_cmd}, trigger_source=trigger_source,
        )
    if cmd in VOLUME_COMMANDS:
        vol_cmd, summary = VOLUME_COMMANDS[cmd]
        return _single_step_plan(
            utterance=utterance, kind=ActionKind.VOLUME_CONTROL, target=vol_cmd,
            summary=summary, params={"command": vol_cmd}, trigger_source=trigger_source,
        )
    if macros is not None:
        for macro in macros.macros:
            if macro.kind != "open_url_template" and any(collapse_whitespace(t).lower() == cmd for t in macro.triggers):
                return _plan_from_macro(macro, utterance=utterance, trigger_source=trigger_source)
    if (launch_match := APP_LAUNCH_RE.match(cmd)) is not None:
        verb, target_norm = launch_match.group(1).lower(), launch_match.group(2).strip().lower()
        if target_norm:
            return _match_launch_target(
                utterance=utterance, verb=verb, target_norm=target_norm,
                macros=macros, apps=apps, trigger_source=trigger_source, min_score=min_score,
            )
    return match_bilingual_tier0(
        utterance, macros=macros, apps=apps, trigger_source=trigger_source, min_score=min_score
    )
