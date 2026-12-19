"""Unified zero-bloat facade coordinating OpenDive v3.5/v3.6 self-improvement modules."""

from __future__ import annotations

import contextlib
import importlib
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from opendive_daemon import idle_reflector as _ir
from opendive_daemon import override_compiler as _oc
from opendive_daemon import shadow_replay as _sr
from opendive_daemon import triage_gate as _tg
from opendive_protocol.events import (
    SkillDecisionEvent,
    SkillProposalEvent,
    UndoResultEvent,
    WsEnvelope,
)
from opendive_router.bandit_router import ExperienceStore
from opendive_router.gepa_compiler import (
    GepaEvalCase,
    GepaMutation,
    GepaScorer,
    compile_gepa_base_prompt,
)
from opendive_router.phonetic_bilingual import BilingualAliasIndex, build_compact_whisper_glossary
from opendive_router.skill_schema import SkillTier, TypedSkillRule

_DEFAULT_TIERS: tuple[SkillTier, ...] = (
    SkillTier.HOTKEY, SkillTier.WEBMCP, SkillTier.DOM_MAP, SkillTier.NATIVE_AX, SkillTier.VISION,
)
_MAX_RECENT_A2_EPISODES: int = 64


def _detect_temporal(utterance: str, temporal_fn: Callable[[str], bool] | None = None) -> bool:
    """Detect temporal multi-frame cues via injected hook or lazy optional import."""
    if temporal_fn is not None:
        return bool(temporal_fn(utterance))
    try:
        fn = getattr(importlib.import_module("opendive_mcp.temporal_vision"), "needs_temporal_frames", None)
        return bool(fn(utterance)) if callable(fn) else False
    except Exception:
        return False


@dataclass(frozen=True, slots=True)
class PreparedTurn:
    """Pre-turn phonetic resolution, temporal flag, bandit tier ranking, and ASR glossary."""

    utterance: str
    resolved_target: str | None
    target_kind: str | None
    resolution_source: str
    is_temporal: bool
    ranked_tiers: tuple[SkillTier, ...]
    preferred_tier: SkillTier
    app_id: str
    etld_plus_1: str
    intent_verb: str
    whisper_glossary: str


@dataclass(slots=True)
class TurnOutcome:
    """Post-turn execution outcome fed into the deterministic triage & learning plane."""

    app_id: str
    etld_plus_1: str = ""
    window_title: str = ""
    intent_verb: str = ""
    tier_used: SkillTier = SkillTier.DOM_MAP
    verified: bool = True
    latency_ms: float = 0.0
    reason_code: str = ""
    outcome: str = "ok"
    user_override_or_undo: bool = False
    blindfold_active: bool = False
    is_private_window: bool = False
    is_password_field: bool = False
    injection_alert: bool = False
    recrop_attempt: int = 0
    failed_tier: SkillTier | None = None
    active_skill_id: str | None = None
    structural_targets: Sequence[Mapping[str, Any]] = ()
    verified_cmd: Mapping[str, Any] | None = None
    voice_repair_within_s: float | None = None
    previous_utterance: str = ""
    phonetic_distance: float | None = None
    episode_id: str = ""


@dataclass(frozen=True, slots=True)
class IdleReflectionSummary:
    """Summary returned by idle housekeeping, optional GEPA compilation, and reflection."""

    ran: bool
    reason: str
    staged_skill_id: str | None = None
    archived_count: int = 0
    gepa_digest: str | None = None
    envelopes: tuple[WsEnvelope, ...] = ()


class LearningRuntime:
    """5-method facade wiring phonetic aliases, Wilson-UCB bandit, triage, override, replay, and reflection."""

    def __init__(
        self, skills_dir: Path | str, *, db_path: Path | str | None = None,
        aliases_path: Path | str | None = None, known_apps: Sequence[str] = (),
        known_bookmarks: Sequence[str] = (), min_idle_seconds: float = 180.0,
        temporal_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self.skills_dir = Path(skills_dir)
        self.db_path = Path(db_path) if db_path is not None else self.skills_dir / "experience.sqlite3"
        self.aliases_path = Path(aliases_path) if aliases_path is not None else self.skills_dir / "aliases.toml"
        self.min_idle_seconds, self._temporal_fn = float(min_idle_seconds), temporal_fn
        self._lock = threading.RLock()
        self.store = ExperienceStore(self.db_path)
        self.alias_index = BilingualAliasIndex(apps=known_apps, bookmarks=known_bookmarks, aliases_path=self.aliases_path)
        self.scheduler = _ir.IdleReflectorScheduler(_ir.IdleReflectorPolicy(min_idle_seconds=self.min_idle_seconds))
        self._pending_proposals: dict[str, tuple[TypedSkillRule, list[dict[str, Any]]]] = {}
        self._recent_a2_episodes: list[dict[str, Any]] = []
        self._health_counters: dict[str, int] = {}
        self._seq, self._episode_seq = 0, 0

    def close(self) -> None:
        with self._lock:
            self.store.close()

    def __enter__(self) -> LearningRuntime:
        return self

    def __exit__(self, _t: type[BaseException] | None, _e: BaseException | None, _tb: TracebackType | None) -> None:
        self.close()

    def _emit(self, event: SkillProposalEvent | UndoResultEvent, *, now: int | None = None) -> WsEnvelope:
        self._seq += 1
        return WsEnvelope(seq=self._seq, timestamp_ms=int(time.time() * 1000) if now is None else max(0, int(now) * 1000), event=event)

    def prepare_turn(
        self, utterance: str, *, app_id: str = "", etld_plus_1: str = "",
        intent_verb: str = "click", candidate_tiers: Sequence[SkillTier | str] = _DEFAULT_TIERS,
    ) -> PreparedTurn:
        """Resolve bilingual aliases, detect temporal cues, rank bandit tiers, and build ASR glossary."""
        tiers = list(dict.fromkeys(r if isinstance(r, SkillTier) else SkillTier(str(r)) for r in candidate_tiers)) or list(_DEFAULT_TIERS)
        norm_app, norm_etld = app_id.strip(), _tg.normalize_etld_plus_1(etld_plus_1)
        norm_verb = (intent_verb or "click").strip().lower() or "click"
        with self._lock:
            res = self.alias_index.resolve(utterance)
            preferred = self.store.select_tier(norm_app or "desktop", norm_etld, norm_verb, tiers)
            glossary = build_compact_whisper_glossary(norm_app, self.alias_index.aliases)
        return PreparedTurn(
            utterance=utterance, resolved_target=res.canonical_target,
            target_kind=res.target_kind.value if res.target_kind is not None else None,
            resolution_source=res.source, is_temporal=_detect_temporal(utterance, self._temporal_fn),
            ranked_tiers=(preferred, *(t for t in tiers if t != preferred)), preferred_tier=preferred,
            app_id=norm_app, etld_plus_1=norm_etld, intent_verb=norm_verb,
            whisper_glossary=glossary,
        )

    def record_turn_outcome(self, turn: PreparedTurn, outcome: TurnOutcome, *, now: int | None = None) -> list[WsEnvelope]:
        """Triage a completed turn, update SQLite/TOML safely under CaMeL, and emit HUD envelopes."""
        with self._lock:
            return self._record_turn_outcome_locked(turn, outcome, now=now)

    def _record_turn_outcome_locked(self, turn: PreparedTurn, outcome: TurnOutcome, *, now: int | None = None) -> list[WsEnvelope]:
        app_id = (outcome.app_id or turn.app_id or "desktop").strip()
        raw_etld = outcome.etld_plus_1 or turn.etld_plus_1
        etld = _tg.normalize_etld_plus_1(raw_etld)
        intent_verb = (outcome.intent_verb or turn.intent_verb or "click").strip().lower() or "click"
        eff_recrop = outcome.recrop_attempt or int(outcome.failed_tier is not None and outcome.failed_tier != outcome.tier_used)
        decision = _tg.triage_episode(
            _tg.TriageInput(
                app_id=app_id, etld_plus_1=raw_etld, window_title=outcome.window_title,
                user_utterance=turn.utterance, intent_verb=intent_verb, reason_code=outcome.reason_code,
                outcome=outcome.outcome, blindfold_active=outcome.blindfold_active,
                is_private_window=outcome.is_private_window, is_password_field=outcome.is_password_field,
                injection_alert=outcome.injection_alert, recrop_attempt=eff_recrop,
                undo_triggered=outcome.user_override_or_undo, voice_repair_within_s=outcome.voice_repair_within_s,
                phonetic_distance=outcome.phonetic_distance,
            ),
            health_counters=self._health_counters,
        )
        if decision.verdict in (_tg.TriageVerdict.SECURITY_HARD_DROP, _tg.TriageVerdict.CONFOUNDED_NO_ENTRY):
            return []
        if decision.verdict == _tg.TriageVerdict.CLASS_B_OS_FAULT:
            self.store.increment_health_counter(decision.health_counter_key, app_id, now=now)
            return []
        if decision.verdict == _tg.TriageVerdict.CLASS_A1_LEXICAL_REPAIR:
            if (alias := self.alias_index.mine_voice_repair(outcome.previous_utterance, turn.utterance)) is None:
                return []
            self.alias_index.save_aliases(self.aliases_path)
            return [self._emit(SkillProposalEvent(
                skill_id=alias.alias_id, app_label=alias.canonical_target, provenance="VOICE_REPAIR", variant="receipt",
                summary=f"Learned alias '{alias.heard_phrase}' -> '{alias.canonical_target}'",
            ), now=now)]

        envelopes: list[WsEnvelope] = []
        if decision.allow_bandit_update:
            self.store.record_arm_outcome(
                app_id, etld, intent_verb, outcome.tier_used, verified=outcome.verified,
                latency_ms=outcome.latency_ms, user_override_or_undo=outcome.user_override_or_undo, now=now,
            )
        clean = _tg.strip_taint_for_learning({
            "app_id": app_id, "etld_plus_1": etld, "intent_verb": intent_verb,
            "reason_code": outcome.reason_code, "outcome": outcome.outcome, "user_utterance": turn.utterance,
        })
        self._episode_seq += 1
        cmd: dict[str, Any] = {
            "app_id": clean.get("app_id", app_id), "etld_plus_1": clean.get("etld_plus_1", etld),
            "intent_verb": clean.get("intent_verb", intent_verb), "tier": outcome.tier_used.value,
            **(dict(outcome.verified_cmd) if outcome.verified_cmd is not None else {}),
        }
        _sr.record_shadow_episode(
            self.store, episode_id=outcome.episode_id.strip() or f"ep_{self._episode_seq}",
            app_id=str(clean.get("app_id", app_id)), etld_plus_1=str(clean.get("etld_plus_1", etld)),
            user_utterance=str(clean.get("user_utterance", turn.utterance)), structural_targets=outcome.structural_targets,
            verified_cmd=cmd, blindfold_active=outcome.blindfold_active, is_private_window=outcome.is_private_window,
            is_password_field=outcome.is_password_field, injection_alert=outcome.injection_alert,
            window_title=outcome.window_title, now=now,
        )
        if outcome.active_skill_id:
            try:
                roll = self.store.record_skill_outcome(
                    outcome.active_skill_id, helped=outcome.verified and not outcome.user_override_or_undo, now=now,
                )
            except KeyError:
                roll = None
            if roll is not None and roll.rolled_back:
                with contextlib.suppress(KeyError):
                    _sr.rollback_skill_revision(self.store, self.skills_dir, skill_id=outcome.active_skill_id, now=now)
                envelopes.append(self._emit(UndoResultEvent(
                    ok=True, description=f"Auto-rolled back skill {outcome.active_skill_id} ({roll.reason})", remaining=0,
                ), now=now))
        if decision.verdict == _tg.TriageVerdict.CLASS_A2_STRATEGY_MISS:
            a2: dict[str, Any] = {**clean, "recrop_attempt": eff_recrop, "undo_triggered": bool(outcome.user_override_or_undo)}
            if outcome.failed_tier is not None:
                a2["failed_tier"] = outcome.failed_tier.value
                if outcome.verified and outcome.failed_tier != outcome.tier_used:
                    a2["verified_tier"] = outcome.tier_used.value
            elif not outcome.verified:
                a2["failed_tier"] = outcome.tier_used.value
            self._recent_a2_episodes.append(a2)
            del self._recent_a2_episodes[:-_MAX_RECENT_A2_EPISODES]
            if outcome.failed_tier is not None and outcome.failed_tier != outcome.tier_used:
                rule = _oc.compile_intra_retry_contrast(
                    app_id, etld, intent_verb, outcome.failed_tier, outcome.tier_used,
                    blindfold_active=outcome.blindfold_active, reason_code=outcome.reason_code or "TARGET_STALE",
                    health_counters=self._health_counters,
                )
                if rule is not None:
                    self._pending_proposals[rule.skill_id] = (rule, [{
                        "app_id": rule.app_id, "etld_plus_1": rule.etld_plus_1, "intent_verb": rule.intent_verb,
                        "failed_tier": outcome.failed_tier.value, "verified_tier": outcome.tier_used.value,
                    }])
                    envelopes.append(self._emit(SkillProposalEvent(
                        skill_id=rule.skill_id, app_label=rule.app_id, shortcut=rule.preferred_shortcut,
                        summary=f"Prefer {rule.preferred_tier.value} over {outcome.failed_tier.value} for {rule.intent_verb}",
                        provenance="SHADOW_VERIFIED", variant="proposal",
                    ), now=now))
        return envelopes

    def handle_user_override(
        self, reason: str, chord: str, turn: PreparedTurn, *, after_aria_role: str = "",
        blindfold_active: bool = False, is_private_window: bool = False,
        is_password_field: bool = False, now: int | None = None,
    ) -> list[WsEnvelope]:
        """Compile a post-HOLD/Undo modifier shortcut chord into a pending #skill-toast proposal."""
        t0 = float(now) if now is not None else time.monotonic()
        before = _oc.OverrideDiffSnapshot(
            app_id=turn.app_id, etld_plus_1=turn.etld_plus_1, intent_verb=turn.intent_verb,
            blindfold_active=blindfold_active, is_private_window=is_private_window,
            is_password_field=is_password_field, captured_at=t0,
        )
        window = _oc.OverrideObservationWindow(before, trigger="UNDO" if "undo" in (reason or "").lower() else "HOLD", opened_at=t0)
        window.record_key_event(chord, now=t0 + 0.2, blindfold_active=blindfold_active)
        if after_aria_role:
            window.record_after_snapshot(_oc.OverrideDiffSnapshot(
                app_id=turn.app_id, etld_plus_1=turn.etld_plus_1, intent_verb=turn.intent_verb,
                focused_aria_role=after_aria_role, blindfold_active=blindfold_active,
                is_private_window=is_private_window, is_password_field=is_password_field, captured_at=t0 + 0.5,
            ), now=t0 + 0.5)
        if (rule := window.compile(health_counters=self._health_counters)) is None:
            return []
        with self._lock:
            self._pending_proposals[rule.skill_id] = (rule, [{
                "app_id": rule.app_id, "etld_plus_1": rule.etld_plus_1,
                "intent_verb": rule.intent_verb, "expected_tier": rule.preferred_tier.value,
                **({"expected_shortcut": rule.preferred_shortcut} if rule.preferred_shortcut else {}),
            }])
            return [self._emit(SkillProposalEvent(
                skill_id=rule.skill_id, app_label=rule.app_id, shortcut=rule.preferred_shortcut,
                summary=f"Prefer {rule.preferred_shortcut or 'Esc'} for {rule.intent_verb}",
                provenance="USER_OVERRIDE", variant="proposal",
            ), now=now)]

    def handle_skill_decision(self, event: SkillDecisionEvent, *, now: int | None = None) -> WsEnvelope | None:
        """Process #skill-toast Save / Dismiss / Undo actions with fail-closed Shadow Replay."""
        with self._lock:
            if event.decision == "dismiss":
                self._pending_proposals.pop(event.skill_id, None)
                return None
            if event.decision == "save":
                if (pending := self._pending_proposals.get(event.skill_id)) is None:
                    return None
                rule, target_failures = pending
                if not _sr.evaluate_shadow_replay(rule, self.store, target_failures).passed:
                    self._pending_proposals.pop(event.skill_id, None)
                    return None
                _sr.promote_skill_atomic(rule, self.store, self.skills_dir, reason=f"user_approved:{rule.provenance.value}", now=now)
                self._pending_proposals.pop(event.skill_id, None)
                return self._emit(SkillProposalEvent(
                    skill_id=rule.skill_id, app_label=rule.app_id, summary=f"Saved skill {rule.skill_id}",
                    shortcut=rule.preferred_shortcut, provenance="SHADOW_VERIFIED", variant="receipt",
                ), now=now)
            try:
                rb = _sr.rollback_skill_revision(self.store, self.skills_dir, skill_id=event.skill_id, now=now)
                return self._emit(UndoResultEvent(ok=True, description=f"Rolled back skill {rb.skill_id}", remaining=0), now=now)
            except KeyError:
                return self._emit(UndoResultEvent(ok=False, description=f"No revision found for skill {event.skill_id}", remaining=0), now=now)

    def maybe_run_idle_reflection(
        self, idle_seconds: float, *, battery_paused: bool = False,
        reflector_fn: Callable[[str], str | Mapping[str, Any]] | None = None,
        ram_gb: float = 8.0, is_windows: bool = False, online: bool = True,
        gepa_seed: str | None = None, gepa_mutations: Sequence[GepaMutation] = (),
        gepa_cases: Sequence[GepaEvalCase] = (), gepa_scorer: GepaScorer | None = None,
        now: int | None = None,
    ) -> IdleReflectionSummary:
        """Archive stale skills, optionally run GEPA prompt compilation, and stage idle reflections."""
        if battery_paused:
            return IdleReflectionSummary(False, "battery_paused")
        if idle_seconds < self.min_idle_seconds:
            return IdleReflectionSummary(False, "insufficient_idle_time")
        with self._lock:
            archived = len(self.store.archive_stale_skills(now=now))
            gepa_digest = (
                compile_gepa_base_prompt(gepa_seed, gepa_mutations, gepa_cases, gepa_scorer).digest
                if (gepa_seed and gepa_cases and gepa_scorer is not None) else None
            )
            staged_skill_id, envelopes, reason = None, [], "housekeeping_complete"
            if reflector_fn is not None:
                backend = _ir.select_reflector_backend(ram_gb, is_windows, online)
                ref = _ir.reflect_and_stage(
                    self._recent_a2_episodes, self.store, reflector_fn, scheduler=self.scheduler,
                    idle_seconds=idle_seconds, ram_gb=ram_gb, backend=backend, now=now,
                )
                reason = ref.reason
                if ref.staged and ref.rule is not None:
                    rule = ref.rule
                    staged_skill_id = rule.skill_id
                    scoped = [
                        {"app_id": rule.app_id, "etld_plus_1": rule.etld_plus_1, "intent_verb": rule.intent_verb,
                         **({"failed_tier": ep["failed_tier"]} if isinstance(ep.get("failed_tier"), str) else {})}
                        for ep in self._recent_a2_episodes
                        if ep.get("app_id") == rule.app_id and ep.get("etld_plus_1", "") == rule.etld_plus_1 and ep.get("intent_verb") == rule.intent_verb
                    ] or [{"app_id": rule.app_id, "etld_plus_1": rule.etld_plus_1, "intent_verb": rule.intent_verb, "expected_tier": rule.preferred_tier.value}]
                    self._pending_proposals[rule.skill_id] = (rule, scoped)
                    envelopes.append(self._emit(SkillProposalEvent(
                        skill_id=rule.skill_id, app_label=rule.app_id, shortcut=rule.preferred_shortcut,
                        summary=f"Idle reflection suggests {rule.preferred_tier.value} for {rule.intent_verb}",
                        provenance="IDLE_REFLECTOR", variant="proposal",
                    ), now=now))
            return IdleReflectionSummary(True, reason, staged_skill_id, archived, gepa_digest, tuple(envelopes))


__all__ = ["IdleReflectionSummary", "LearningRuntime", "PreparedTurn", "TurnOutcome"]
