"""Passive 12-second post-HOLD/Undo override compiler and intra-retry contrast miner (0-LLM)."""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, MutableMapping, Sequence
from dataclasses import dataclass

from opendive_daemon import triage_gate as _tg
from opendive_router import skill_schema as _ss
from opendive_router.skill_schema import DomQuirkMode, SkillProvenance, SkillTier, TypedSkillRule

DEFAULT_OBSERVATION_WINDOW_S: float = 12.0
_MOD_ORDER: tuple[str, ...] = ("Ctrl", "Cmd", "Alt", "Shift")
_MOD_ALIASES: dict[str, str] = {
    "ctrl": "Ctrl", "control": "Ctrl", "lctrl": "Ctrl", "rctrl": "Ctrl",
    "cmd": "Cmd", "command": "Cmd", "meta": "Cmd", "super": "Cmd", "win": "Cmd",
    "alt": "Alt", "option": "Alt", "opt": "Alt", "lalt": "Alt", "ralt": "Alt",
    "shift": "Shift", "lshift": "Shift", "rshift": "Shift",
}
_SPECIAL_KEYS: dict[str, str] = {
    "esc": "Esc", "escape": "Esc", "/": "Slash", "slash": "Slash", "enter": "Enter", "return": "Enter",
}
_FUNC_KEY_RE = re.compile(r"^f([1-9]|1[0-2])$", re.IGNORECASE)
_ALNUM_SINGLE_RE = re.compile(r"^[a-z0-9]$", re.IGNORECASE)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_PATH_ID_RE = re.compile(r"/([0-9]+|[0-9a-f]{8}-[0-9a-f-]{27}|[0-9a-f]{16,})(?=/|$)", re.IGNORECASE)


def _sanitize_url_path_template(raw_path: str) -> str:
    base = (raw_path or "").split("?", 1)[0].split("#", 1)[0].strip()
    if "://" in base:
        parts = base.split("://", 1)[1].split("/", 1)
        base = "/" + parts[1] if len(parts) > 1 else "/"
    return _PATH_ID_RE.sub("/{id}", base)[:120] if base else ""


def _make_skill_id(app_id: str, intent_verb: str, tag: str) -> str:
    body = "_".join((_SLUG_RE.sub("_", app_id.lower()).strip("_")[:14] or "app", _SLUG_RE.sub("_", intent_verb.lower()).strip("_")[:18] or "act", _SLUG_RE.sub("_", tag.lower()).strip("_")[:12] or "rule")).strip("_")[:48]
    return f"sk_{(body + '_rule')[:4] if len(body) < 4 else body}"


def filter_modifier_chord(key_name: str, modifiers: Iterable[str] = ()) -> str | None:
    """Allow ONLY modifier shortcut chords, F1..F12, or Esc; drop raw typing & blocked chords."""
    raw_key, raw_mods = (key_name or "").strip(), list(modifiers)
    if not raw_key:
        return None
    if not raw_mods and "+" in raw_key:
        parts = [p.strip() for p in raw_key.split("+") if p.strip()]
        if len(parts) < 2:
            return None
        raw_mods, raw_key = parts[:-1], parts[-1]
    if (low_key := raw_key.lower()) in _MOD_ALIASES:
        return None
    norm_mods: set[str] = set()
    for mod in raw_mods:
        if (canon := _MOD_ALIASES.get(str(mod).strip().lower())) is None:
            return None
        norm_mods.add(canon)
    ordered = [m for m in _MOD_ORDER if m in norm_mods]
    if (m := _FUNC_KEY_RE.fullmatch(raw_key)) is not None:
        canon_key, is_alnum = f"F{int(m.group(1))}", False
    elif low_key in _SPECIAL_KEYS:
        canon_key, is_alnum = _SPECIAL_KEYS[low_key], False
    elif _ALNUM_SINGLE_RE.fullmatch(raw_key):
        canon_key, is_alnum = raw_key.upper(), True
    else:
        return None
    if not ordered:
        return canon_key if (canon_key == "Esc" or _FUNC_KEY_RE.fullmatch(canon_key)) else None
    if is_alnum and ordered == ["Shift"]:
        return None
    chord = "+".join((*ordered, canon_key))
    if chord in _ss.BLOCKED_CHORDS:
        return None
    return chord if (canon_key == "Esc" or _ss.SAFE_SHORTCUT_RE.match(chord)) else None


@dataclass(frozen=True, slots=True)
class KeyChordObservation:
    chord: str
    observed_at: float
    source: str = "passive_hook"


@dataclass(frozen=True, slots=True)
class OverrideDiffSnapshot:
    app_id: str
    etld_plus_1: str = ""
    intent_verb: str = ""
    url_path_template: str = ""
    focused_aria_role: str = ""
    blindfold_active: bool = False
    is_private_window: bool = False
    is_password_field: bool = False
    injection_alert: bool = False
    reason_code: str = ""
    outcome: str = ""
    captured_at: float = 0.0

    def is_security_blocked(self) -> bool:
        return (
            self.blindfold_active or self.is_private_window or self.is_password_field
            or self.injection_alert or _tg.is_sensitive_etld(self.etld_plus_1)
        )


class OverrideObservationWindow:
    """Passive 12-second post-HOLD/Undo observation buffer with immediate Blindfold RAM purge."""

    def __init__(
        self, before: OverrideDiffSnapshot, *, trigger: str = "HOLD",
        opened_at: float | None = None, window_s: float = DEFAULT_OBSERVATION_WINDOW_S,
    ) -> None:
        self.trigger, self.opened_at = (trigger.strip().upper() or "HOLD"), (time.monotonic() if opened_at is None else float(opened_at))
        self.window_s = max(0.1, min(DEFAULT_OBSERVATION_WINDOW_S, float(window_s)))
        self._before: OverrideDiffSnapshot | None = before
        self._after: OverrideDiffSnapshot | None = None
        self._chords: list[KeyChordObservation] = []
        self._purged = self._closed = False
        if before.is_security_blocked():
            self.purge()

    @property
    def purged(self) -> bool:
        return self._purged

    @property
    def before(self) -> OverrideDiffSnapshot | None:
        return self._before

    @property
    def after(self) -> OverrideDiffSnapshot | None:
        return self._after

    @property
    def chords(self) -> tuple[KeyChordObservation, ...]:
        return tuple(self._chords)

    def purge(self) -> None:
        self._before = self._after = None
        self._chords.clear()
        self._purged = self._closed = True

    def is_active(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else float(now)
        return not (self._purged or self._closed) and 0.0 <= (ts - self.opened_at) <= self.window_s

    def record_key_event(
        self, key_name: str, modifiers: Sequence[str] = (), *, now: float | None = None, blindfold_active: bool = False,
    ) -> KeyChordObservation | None:
        if blindfold_active:
            self.purge()
            return None
        ts = time.monotonic() if now is None else float(now)
        if not self.is_active(ts) or (chord := filter_modifier_chord(key_name, modifiers)) is None:
            return None
        obs = KeyChordObservation(chord=chord, observed_at=ts)
        self._chords.append(obs)
        return obs

    def record_after_snapshot(self, after: OverrideDiffSnapshot, *, now: float | None = None) -> bool:
        if after.is_security_blocked():
            self.purge()
            return False
        if not self.is_active(time.monotonic() if now is None else float(now)):
            return False
        self._after = after
        return True

    def compile(self, *, health_counters: MutableMapping[str, int] | None = None) -> TypedSkillRule | None:
        rule = compile_override_to_skill(self, health_counters=health_counters)
        self._closed = True
        return rule


def compile_override_to_skill(
    window_or_before: OverrideObservationWindow | OverrideDiffSnapshot,
    after: OverrideDiffSnapshot | None = None,
    chords: Sequence[KeyChordObservation | str] = (),
    *, trigger: str = "HOLD", health_counters: MutableMapping[str, int] | None = None,
) -> TypedSkillRule | None:
    """Compile a passive post-HOLD/Undo observation into a 0-token TypedSkillRule (0 LLM calls)."""
    window: OverrideObservationWindow | None = None
    if isinstance(window_or_before, OverrideObservationWindow):
        window = window_or_before
        if window.purged or window.before is None:
            return None
        before: OverrideDiffSnapshot = window.before
        after_snap = after if after is not None else window.after
        raw_chords: Sequence[KeyChordObservation | str] = chords if chords else window.chords
        eff_trigger = window.trigger
    else:
        before, after_snap, raw_chords, eff_trigger = window_or_before, after, chords, trigger.upper()

    if before.is_security_blocked() or (after_snap is not None and after_snap.is_security_blocked()):
        if window is not None:
            window.purge()
        return None
    filtered = [
        norm for item in raw_chords
        if (norm := filter_modifier_chord(item.chord if isinstance(item, KeyChordObservation) else str(item))) is not None
    ]
    b_path = _sanitize_url_path_template(before.url_path_template)
    a_path = _sanitize_url_path_template(after_snap.url_path_template) if after_snap else ""
    diff = after_snap is not None and (
        (after_snap.focused_aria_role and after_snap.focused_aria_role != before.focused_aria_role) or (a_path and a_path != b_path)
    )
    decision = _tg.triage_episode(
        _tg.TriageInput(
            app_id=before.app_id, etld_plus_1=before.etld_plus_1, intent_verb=before.intent_verb,
            reason_code=before.reason_code or ("HELD_BY_USER" if eff_trigger == "HOLD" else ""),
            outcome=before.outcome, blindfold_active=before.blindfold_active,
            is_private_window=before.is_private_window, is_password_field=before.is_password_field,
            injection_alert=before.injection_alert, undo_triggered=(eff_trigger == "UNDO"),
            hold_followed_by_completion=bool(filtered or diff),
        ),
        health_counters=health_counters,
    )
    if decision.purge_in_ram:
        if window is not None:
            window.purge()
        return None
    etld = _tg.normalize_etld_plus_1(before.etld_plus_1)
    if not decision.allow_skill_mutation or not filtered or (after_snap is not None and etld and (a_etld := _tg.normalize_etld_plus_1(after_snap.etld_plus_1)) and a_etld != etld):
        return None
    app_id, intent_verb = before.app_id.strip(), (before.intent_verb or (after_snap.intent_verb if after_snap else "")).strip().lower()
    if not app_id or not intent_verb:
        return None
    chosen = filtered[-1]
    is_esc = chosen == "Esc" or chosen.endswith("+Esc")
    if not is_esc and (chosen in _ss.BLOCKED_CHORDS or not _ss.SAFE_SHORTCUT_RE.match(chosen)):
        return None
    return TypedSkillRule(
        skill_id=_make_skill_id(app_id, intent_verb, "modal_esc" if is_esc else chosen), app_id=app_id, etld_plus_1=etld,
        intent_verb=intent_verb, preferred_tier=SkillTier.HOTKEY, preferred_shortcut="" if is_esc else chosen,
        dom_quirk_mode=DomQuirkMode.MODAL_DISMISS_ESC if is_esc else DomQuirkMode.NONE, planner_hint="", provenance=SkillProvenance.USER_OVERRIDE_CHORD,
    )


def compile_intra_retry_contrast(
    app_id: str, etld_plus_1: str, intent_verb: str, failed_tier: SkillTier | str,
    verified_tier: SkillTier | str, *, dom_quirk_mode: DomQuirkMode | str = DomQuirkMode.NONE,
    preferred_shortcut: str = "", blindfold_active: bool = False, reason_code: str = "TARGET_STALE",
    health_counters: MutableMapping[str, int] | None = None,
) -> TypedSkillRule | None:
    """Compile an intra-session (failed_tier -> verified_tier) contrast into a TypedSkillRule."""
    failed = failed_tier if isinstance(failed_tier, SkillTier) else SkillTier(str(failed_tier))
    verified = verified_tier if isinstance(verified_tier, SkillTier) else SkillTier(str(verified_tier))
    quirk = dom_quirk_mode if isinstance(dom_quirk_mode, DomQuirkMode) else DomQuirkMode(str(dom_quirk_mode))
    decision = _tg.triage_episode(
        _tg.TriageInput(app_id=app_id, etld_plus_1=etld_plus_1, intent_verb=intent_verb, reason_code=reason_code, blindfold_active=blindfold_active, recrop_attempt=1),
        health_counters=health_counters,
    )
    clean_app, clean_verb = app_id.strip(), intent_verb.strip().lower()
    if not decision.allow_skill_mutation or (failed == verified and quirk == DomQuirkMode.NONE) or not clean_app or not clean_verb:
        return None
    return TypedSkillRule(
        skill_id=_make_skill_id(clean_app, clean_verb, verified.value), app_id=clean_app,
        etld_plus_1=_tg.normalize_etld_plus_1(etld_plus_1), intent_verb=clean_verb, preferred_tier=verified,
        preferred_shortcut=preferred_shortcut, dom_quirk_mode=quirk, planner_hint="", provenance=SkillProvenance.INTRA_RETRY,
    )


__all__ = [
    "DEFAULT_OBSERVATION_WINDOW_S", "KeyChordObservation", "OverrideDiffSnapshot",
    "OverrideObservationWindow", "compile_intra_retry_contrast", "compile_override_to_skill", "filter_modifier_chord",
]
