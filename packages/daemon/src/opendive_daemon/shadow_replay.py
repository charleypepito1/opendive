"""64-episode taint-stripped Shadow Replay ring buffer and atomic TOML revision manager."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opendive_daemon import triage_gate as _tg
from opendive_router import skill_schema as _ss
from opendive_router.bandit_router import ExperienceStore
from opendive_router.skill_schema import DomQuirkMode, SkillStatus, SkillTier, TypedSkillRule

MAX_SHADOW_EPISODES_PER_SCOPE: int = 64
GLOBAL_CONTROL_APP_ID: str = "__global_control__"
FREEZE_MARKER_NAME: str = ".frozen"
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_ALLOWED_TARGET_KEYS: frozenset[str] = frozenset({"ref", "id", "role", "aria_role", "tag", "tier", "supported_tiers", "disallowed_tiers", "intent_verb", "shortcut"})
_ALLOWED_CMD_KEYS: frozenset[str] = frozenset({
    "app_id", "etld_plus_1", "intent_verb", "tier", "preferred_tier", "required_tier", "disallowed_tiers",
    "shortcut", "preferred_shortcut", "required_shortcut", "dom_quirk_mode", "requires_dom_quirk", "action", "method", "target_ref",
})


@dataclass(frozen=True, slots=True)
class ShadowReplayResult:
    passed: bool
    resolved_failures: int
    total_failures: int
    replayed_successes: int
    regression_count: int
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SkillRevisionRecord:
    revision_id: int
    skill_id: str
    toml_path: Path
    previous_toml_blob: str | None
    new_toml_blob: str
    sha256_after: str
    reason: str
    created_at: int


@dataclass(frozen=True, slots=True)
class RollbackResult:
    revision_id: int
    skill_id: str
    toml_path: Path
    restored_sha256: str
    file_removed: bool
    status: SkillStatus


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _app_slug(app_id: str, etld_plus_1: str) -> str:
    base = etld_plus_1.strip().lower() or app_id.strip().lower().removesuffix(".exe").removesuffix(".app")
    return _SLUG_RE.sub("_", base).strip("_")[:64] or "app"


def _sanitize_scalar(val: Any) -> Any:
    if isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        return " ".join(val.split())[:120]
    return [s for x in val[:16] if (s := _sanitize_scalar(x)) not in (None, "")] if isinstance(val, (list, tuple)) else None


def _sanitize_map(raw: Mapping[str, Any], allow: frozenset[str]) -> dict[str, Any]:
    return {str(k): cv for k, v in raw.items() if str(k) in allow and (cv := _sanitize_scalar(v)) is not None}


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _store_lock(store: ExperienceStore) -> Any:
    return getattr(store, "_lock", None) or contextlib.nullcontext()


def record_shadow_episode(
    store: ExperienceStore, *, episode_id: str, app_id: str, etld_plus_1: str = "",
    user_utterance: str, structural_targets: Sequence[Mapping[str, Any]] | Mapping[str, Any] = (),
    verified_cmd: Mapping[str, Any], blindfold_active: bool = False, is_private_window: bool = False,
    is_password_field: bool = False, injection_alert: bool = False, is_global_control: bool = False,
    window_title: str = "", now: int | None = None,
) -> bool:
    """Append a strictly taint-stripped episode into the 64-row per-scope SQLite ring buffer."""
    if (
        blindfold_active or is_private_window or is_password_field or injection_alert
        or _tg.is_sensitive_etld(etld_plus_1) or _tg.is_sensitive_app_or_title(app_id, window_title)
        or _tg.is_sensitive_utterance(user_utterance)
    ):
        return False
    clean = _tg.strip_taint_for_learning({"app_id": GLOBAL_CONTROL_APP_ID if is_global_control else app_id, "etld_plus_1": "" if is_global_control else etld_plus_1, "user_utterance": user_utterance})
    c_app, c_etld, c_utt = str(clean.get("app_id", "")).strip(), str(clean.get("etld_plus_1", "")).strip(), str(clean.get("user_utterance", "")).strip()
    if not episode_id.strip() or not c_app or not c_utt:
        return False
    c_targets: Any = _sanitize_map(structural_targets, _ALLOWED_TARGET_KEYS) if isinstance(structural_targets, Mapping) else [_sanitize_map(t, _ALLOWED_TARGET_KEYS) for t in list(structural_targets)[:24] if isinstance(t, Mapping)]
    ts, conn = (int(time.time()) if now is None else int(now)), store._conn
    with _store_lock(store):
        conn.execute(
            "INSERT OR REPLACE INTO shadow_episodes (episode_id, app_id, etld_plus_1, user_utterance, structural_targets, verified_cmd_json, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (episode_id.strip()[:80], c_app, c_etld, c_utt, json.dumps(c_targets, sort_keys=True), json.dumps(_sanitize_map(verified_cmd, _ALLOWED_CMD_KEYS), sort_keys=True), ts),
        )
        conn.execute(
            "DELETE FROM shadow_episodes WHERE app_id=? AND etld_plus_1=? AND episode_id NOT IN ("
            "SELECT episode_id FROM shadow_episodes WHERE app_id=? AND etld_plus_1=? ORDER BY recorded_at DESC, rowid DESC LIMIT ?)",
            (c_app, c_etld, c_app, c_etld, MAX_SHADOW_EPISODES_PER_SCOPE),
        )
        conn.commit()
    return True


def _episode_resolves_failure(cand: TypedSkillRule, ep: Mapping[str, Any]) -> tuple[bool, str]:
    ep_app, ep_etld = str(ep.get("app_id", "")).strip(), _tg.normalize_etld_plus_1(str(ep.get("etld_plus_1", "")))
    if ep_app != cand.app_id or str(ep.get("intent_verb", "")).strip().lower() != cand.intent_verb or not _ss.validate_origin_scope(cand, ep_etld):
        return (False, "scope_or_intent_mismatch")
    if (exp_t := ep.get("expected_tier") or ep.get("verified_tier")) and cand.preferred_tier.value != str(exp_t):
        return (False, f"tier_mismatch:{exp_t}")
    if (exp_sc := ep.get("expected_shortcut") or ep.get("verified_shortcut")) and cand.preferred_shortcut != str(exp_sc):
        return (False, f"shortcut_mismatch:{exp_sc}")
    if isinstance((avail := ep.get("available_tiers")), Sequence) and not isinstance(avail, str) and cand.preferred_tier.value not in {str(x) for x in avail}:
        return (False, "tier_unavailable")
    if str(ep.get("failed_tier", "")).strip() == cand.preferred_tier.value and cand.dom_quirk_mode == DomQuirkMode.NONE and not cand.preferred_shortcut:
        return (False, "repeats_failed_strategy")
    return (True, "")


def _check_buffered_regression(cand: TypedSkillRule, cmd: Mapping[str, Any], targets: Any) -> str | None:
    if str(cmd.get("intent_verb", "")).strip().lower() != cand.intent_verb:
        return None
    if isinstance((dis := cmd.get("disallowed_tiers")), Sequence) and not isinstance(dis, str) and cand.preferred_tier.value in {str(x) for x in dis}:
        return "disallowed_tier_regression"
    if (req_t := cmd.get("required_tier")) and cand.preferred_tier.value != str(req_t):
        return f"required_tier_regression:{req_t}"
    if (req_sc := cmd.get("required_shortcut")) and cand.preferred_shortcut != str(req_sc):
        return f"required_shortcut_regression:{req_sc}"
    if (req_q := cmd.get("requires_dom_quirk")) and cand.dom_quirk_mode.value != str(req_q):
        return f"dom_quirk_regression:{req_q}"
    if isinstance(targets, Mapping) and isinstance((sup := targets.get("supported_tiers")), Sequence) and not isinstance(sup, str) and cand.preferred_tier.value not in {str(x) for x in sup}:
        return "unsupported_tier_regression"
    orig_tier, orig_sc = str(cmd.get("tier") or cmd.get("preferred_tier") or ""), str(cmd.get("shortcut") or cmd.get("preferred_shortcut") or "")
    if orig_tier == SkillTier.HOTKEY.value and orig_sc and cand.preferred_shortcut and orig_sc != cand.preferred_shortcut:
        return f"conflicting_hotkey:{orig_sc}"
    return None


def evaluate_shadow_replay(
    candidate: TypedSkillRule, store: ExperienceStore, target_failed_episodes: Sequence[Mapping[str, Any]],
) -> ShadowReplayResult:
    """Deterministic zero-actuation paired replay: resolve all target failures with 0 regressions."""
    if _tg.is_sensitive_etld(candidate.etld_plus_1) or not target_failed_episodes:
        return ShadowReplayResult(False, 0, len(target_failed_episodes), 0, 0, ("sensitive_origin_blocked" if _tg.is_sensitive_etld(candidate.etld_plus_1) else "no_target_failures",))
    reasons: list[str] = []
    resolved = 0
    for idx, ep in enumerate(target_failed_episodes):
        ok, why = _episode_resolves_failure(candidate, ep)
        resolved += int(ok)
        if not ok:
            reasons.append(f"failure[{idx}]:{why}")
    with _store_lock(store):
        rows = store._conn.execute(
            "SELECT episode_id, app_id, etld_plus_1, structural_targets, verified_cmd_json FROM shadow_episodes "
            "WHERE (app_id=? AND etld_plus_1=?) OR app_id=? ORDER BY recorded_at DESC",
            (candidate.app_id, _tg.normalize_etld_plus_1(candidate.etld_plus_1), GLOBAL_CONTROL_APP_ID),
        ).fetchall()
    regressions = 0
    for row in rows:
        if str(row["app_id"]) != candidate.app_id or not _ss.validate_origin_scope(candidate, str(row["etld_plus_1"])):
            continue
        cmd, targets = json.loads(str(row["verified_cmd_json"])), json.loads(str(row["structural_targets"]))
        if isinstance(cmd, Mapping) and (reg := _check_buffered_regression(candidate, cmd, targets)):
            regressions += 1
            reasons.append(f"episode[{row['episode_id']}]:{reg}")
    return ShadowReplayResult(resolved == len(target_failed_episodes) and regressions == 0 and not reasons, resolved, len(target_failed_episodes), len(rows), regressions, tuple(reasons))


def promote_skill_atomic(
    rule: TypedSkillRule, store: ExperienceStore, skills_dir: Path, *,
    reason: str, mac_bundle_id: str = "", now: int | None = None,
) -> SkillRevisionRecord:
    """Validate, atomically write apps/<slug>.toml, log skill_revisions, and activate in skill_metrics."""
    if (skills_dir / FREEZE_MARKER_NAME).exists():
        raise RuntimeError("Skill learning is frozen; run `opendive skills freeze --unfreeze` first.")
    v = TypedSkillRule.model_validate(rule.model_dump())
    if _tg.is_sensitive_etld(v.etld_plus_1) or not _ss.validate_origin_scope(v, v.etld_plus_1):
        raise ValueError(f"Invalid or sensitive origin scope: {v.etld_plus_1!r}")
    toml_path = skills_dir / "apps" / f"{_app_slug(v.app_id, v.etld_plus_1)}.toml"
    prev_blob = toml_path.read_text(encoding="utf-8") if toml_path.exists() else None
    if prev_blob is not None:
        ex = _ss.load_app_skill_toml(prev_blob)
        if not _ss.validate_origin_scope(v, ex.etld_plus_1):
            raise ValueError(f"Cross-origin promotion rejected for {toml_path.name}")
        kept = [r for r in ex.rules if r.skill_id != v.skill_id and not (r.app_id == v.app_id and r.etld_plus_1 == v.etld_plus_1 and r.intent_verb == v.intent_verb)]
        updated = _ss.AppSkillFile(app_id=ex.app_id, mac_bundle_id=ex.mac_bundle_id or mac_bundle_id, etld_plus_1=ex.etld_plus_1, rules=(*kept, v), workflows=ex.workflows)
    else:
        updated = _ss.AppSkillFile(app_id=v.app_id, mac_bundle_id=mac_bundle_id, etld_plus_1=v.etld_plus_1, rules=(v,))
    new_blob = _ss.dump_app_skill_toml(updated)
    sha_after, ts, clean_reason = _sha256_text(new_blob), (int(time.time()) if now is None else int(now)), (reason.strip() or "shadow_promoted")
    _atomic_write_text(toml_path, new_blob)
    with _store_lock(store):
        cur = store._conn.execute(
            "INSERT INTO skill_revisions (skill_id, toml_path, previous_toml_blob, new_toml_blob, sha256_after, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (v.skill_id, str(toml_path), prev_blob, new_blob, sha_after, clean_reason, ts),
        )
        store._conn.commit()
    store.register_skill(v.skill_id, v.app_id, v.etld_plus_1, v.intent_verb, provenance=v.provenance, status=SkillStatus.ACTIVE, token_cost=len(v.planner_hint.split()), now=ts)
    return SkillRevisionRecord(int(cur.lastrowid or 0), v.skill_id, toml_path, prev_blob, new_blob, sha_after, clean_reason, ts)


def rollback_skill_revision(
    store: ExperienceStore, skills_dir: Path, *,
    skill_id: str | None = None, revision_id: int | None = None, now: int | None = None,
) -> RollbackResult:
    """Restore prior TOML revision atomically (verifying SHA-256) and mark skill ROLLED_BACK."""
    conn = store._conn
    with _store_lock(store):
        if (rev := revision_id) is not None:
            row = conn.execute("SELECT * FROM skill_revisions WHERE revision_id=?", (int(rev),)).fetchone()
        elif skill_id is not None:
            row = conn.execute("SELECT * FROM skill_revisions WHERE skill_id=? ORDER BY revision_id DESC LIMIT 1", (skill_id,)).fetchone()
        else:
            row = conn.execute("SELECT * FROM skill_revisions ORDER BY revision_id DESC LIMIT 1").fetchone()
        if row is None:
            raise KeyError("No matching skill revision found to roll back.")
        toml_path = Path(str(row["toml_path"])).resolve()
        if skills_dir.resolve() not in toml_path.parents:
            raise ValueError(f"Refusing rollback outside skills_dir: {toml_path}")
        if (prev_blob := row["previous_toml_blob"]) is None:
            toml_path.unlink(missing_ok=True)
            restored_sha, removed = "", True
        else:
            prev_text = str(prev_blob)
            expected_sha = _sha256_text(prev_text)
            _atomic_write_text(toml_path, prev_text)
            if (actual_sha := _sha256_text(toml_path.read_text(encoding="utf-8"))) != expected_sha:
                raise OSError(f"SHA-256 verification failed after rollback: {actual_sha} != {expected_sha}")
            restored_sha, removed = actual_sha, False
        ts, rev_sid = (int(time.time()) if now is None else int(now)), str(row["skill_id"])
        conn.execute("UPDATE skill_metrics SET status=?, last_used_at=? WHERE skill_id=?", (SkillStatus.ROLLED_BACK.value, ts, rev_sid))
        conn.commit()
    return RollbackResult(int(row["revision_id"]), rev_sid, toml_path, restored_sha, removed, SkillStatus.ROLLED_BACK)


__all__ = [
    "FREEZE_MARKER_NAME", "GLOBAL_CONTROL_APP_ID", "MAX_SHADOW_EPISODES_PER_SCOPE", "RollbackResult", "ShadowReplayResult",
    "SkillRevisionRecord", "evaluate_shadow_replay", "promote_skill_atomic", "record_shadow_episode", "rollback_skill_revision",
]
