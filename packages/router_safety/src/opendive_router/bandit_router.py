"""Deterministic Wilson-UCB tool-tier bandit and decayed Wilson auto-rollback store."""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

from opendive_router.skill_schema import SkillProvenance, SkillStatus, SkillTier

DECAY_GAMMA, PRIOR_ALPHA0, PRIOR_BETA0 = 0.95, 2.0, 0.7
WILSON_Z, NOISE_DELTA, DEFAULT_BASELINE_P0 = 1.282, 0.05, 0.75
_REWARD_FLOOR, _REWARD_SPAN = -0.65, 1.65

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS bandit_arms (
    app_id TEXT NOT NULL, etld_plus_1 TEXT NOT NULL DEFAULT '', intent_verb TEXT NOT NULL,
    tier TEXT NOT NULL CHECK (tier IN ('HOTKEY','WEBMCP','DOM_MAP','NATIVE_AX','VISION')),
    pulls INTEGER NOT NULL DEFAULT 1, reward_sum REAL NOT NULL DEFAULT 0.70, updated_at INTEGER NOT NULL,
    PRIMARY KEY (app_id, etld_plus_1, intent_verb, tier)
);
CREATE TABLE IF NOT EXISTS skill_metrics (
    skill_id TEXT PRIMARY KEY, app_id TEXT NOT NULL, etld_plus_1 TEXT NOT NULL DEFAULT '',
    intent_verb TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('STAGED','ACTIVE','ROLLED_BACK','ARCHIVED')),
    source_provenance TEXT NOT NULL CHECK (source_provenance IN ('USER_OVERRIDE_CHORD','VOICE_REPAIR','INTRA_RETRY','IDLE_REFLECTOR','USER_TOAST')),
    alpha_decayed REAL NOT NULL DEFAULT 2.0, beta_decayed REAL NOT NULL DEFAULT 0.7,
    baseline_p0 REAL NOT NULL DEFAULT 0.75, helped_total INTEGER NOT NULL DEFAULT 0,
    hurt_total INTEGER NOT NULL DEFAULT 0, consecutive_hurts INTEGER NOT NULL DEFAULT 0,
    token_cost INTEGER NOT NULL DEFAULT 0 CHECK (token_cost <= 80),
    created_at INTEGER NOT NULL, last_used_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS shadow_episodes (
    episode_id TEXT PRIMARY KEY, app_id TEXT NOT NULL, etld_plus_1 TEXT NOT NULL DEFAULT '',
    user_utterance TEXT NOT NULL, structural_targets TEXT NOT NULL,
    verified_cmd_json TEXT NOT NULL, recorded_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS skill_revisions (
    revision_id INTEGER PRIMARY KEY AUTOINCREMENT, skill_id TEXT NOT NULL, toml_path TEXT NOT NULL,
    previous_toml_blob TEXT, new_toml_blob TEXT NOT NULL, sha256_after TEXT NOT NULL,
    reason TEXT NOT NULL, created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS runtime_health_counters (
    fault_code TEXT PRIMARY KEY, count INTEGER NOT NULL DEFAULT 0,
    last_app_id TEXT NOT NULL DEFAULT '', last_seen_at INTEGER NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class SkillRollStatus:
    """Result of updating a skill's decayed Wilson-score circuit breaker."""
    skill_id: str
    status: SkillStatus
    rolled_back: bool
    reason: str
    alpha_decayed: float
    beta_decayed: float
    wilson_ub: float
    helped_total: int
    hurt_total: int
    consecutive_hurts: int


def compute_reward(verified: bool, latency_ms: float, user_override_or_undo: bool) -> float:
    """Multi-objective bandit reward: I(verified) - 0.15*(ms/1000) - 0.50*I(override_or_undo)."""
    return (1.0 if verified else 0.0) - 0.15 * (max(0.0, latency_ms) / 1000.0) - (0.50 if user_override_or_undo else 0.0)


def wilson_upper_bound(p_hat: float, n: float, z: float = WILSON_Z) -> float:
    """One-sided Wilson score upper bound in pure Python (math.sqrt only)."""
    if n <= 0.0:
        return 1.0
    p, z2 = max(0.0, min(1.0, p_hat)), z * z
    denom, center = 1.0 + z2 / n, p + z2 / (2.0 * n)
    rad = z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    return min(1.0, (center + rad) / denom)


def _norm_etld(etld_plus_1: str) -> str:
    return etld_plus_1.strip().lower().rstrip(".")


class ExperienceStore:
    """SQLite-backed contextual bandit router and decayed Wilson auto-rollback ledger."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else Path.home() / ".config" / "opendive" / "skills" / "experience.sqlite3"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> ExperienceStore:
        return self

    def __exit__(self, _t: type[BaseException] | None, _e: BaseException | None, _tb: TracebackType | None) -> None:
        self.close()

    def select_tier(
        self, app_id: str, etld_plus_1: str, intent_verb: str, candidate_tiers: Sequence[SkillTier | str]
    ) -> SkillTier:
        """Deterministically pick the highest Wilson-UCB tier given current SQLite state."""
        tiers: list[SkillTier] = []
        for raw in candidate_tiers:
            t = raw if isinstance(raw, SkillTier) else SkillTier(str(raw))
            if t not in tiers:
                tiers.append(t)
        if not tiers:
            raise ValueError("candidate_tiers must not be empty")
        with self._lock:
            rows = self._conn.execute(
                "SELECT tier, pulls, reward_sum FROM bandit_arms WHERE app_id=? AND etld_plus_1=? AND intent_verb=?",
                (app_id, _norm_etld(etld_plus_1), intent_verb),
            ).fetchall()
        stats = {SkillTier(r["tier"]): (int(r["pulls"]), float(r["reward_sum"])) for r in rows}
        for tier in tiers:
            if tier not in stats or stats[tier][0] <= 0:
                return tier
        total_pulls = sum(stats[t][0] for t in tiers)
        z = math.sqrt(max(WILSON_Z * WILSON_Z, 2.0 * math.log(total_pulls + 1.0)))
        best_tier, best_score = tiers[0], -1.0
        for tier in tiers:
            pulls, r_sum = stats[tier]
            p_hat = max(0.0, min(1.0, ((r_sum / pulls) - _REWARD_FLOOR) / _REWARD_SPAN))
            score = wilson_upper_bound(p_hat, float(pulls), z=z)
            if score > best_score:
                best_tier, best_score = tier, score
        return best_tier

    def record_arm_outcome(
        self, app_id: str, etld_plus_1: str, intent_verb: str, tier: SkillTier | str, *,
        verified: bool, latency_ms: float, user_override_or_undo: bool = False, now: int | None = None,
    ) -> float:
        """Record one bandit outcome and return its scalar reward."""
        t = tier if isinstance(tier, SkillTier) else SkillTier(str(tier))
        reward = compute_reward(verified, latency_ms, user_override_or_undo)
        ts = int(time.time()) if now is None else int(now)
        with self._lock:
            self._conn.execute(
                "INSERT INTO bandit_arms (app_id, etld_plus_1, intent_verb, tier, pulls, reward_sum, updated_at) "
                "VALUES (?, ?, ?, ?, 1, ?, ?) ON CONFLICT(app_id, etld_plus_1, intent_verb, tier) DO UPDATE SET "
                "pulls = pulls + 1, reward_sum = reward_sum + excluded.reward_sum, updated_at = excluded.updated_at",
                (app_id, _norm_etld(etld_plus_1), intent_verb, t.value, reward, ts),
            )
            self._conn.commit()
        return reward

    def register_skill(
        self, skill_id: str, app_id: str, etld_plus_1: str, intent_verb: str, *,
        provenance: SkillProvenance = SkillProvenance.INTRA_RETRY, status: SkillStatus = SkillStatus.ACTIVE,
        baseline_p0: float = DEFAULT_BASELINE_P0, token_cost: int = 0, now: int | None = None,
    ) -> None:
        """Register or reset a learned skill in skill_metrics with the post-shadow prior."""
        ts = int(time.time()) if now is None else int(now)
        with self._lock:
            self._conn.execute(
                "INSERT INTO skill_metrics (skill_id, app_id, etld_plus_1, intent_verb, status, source_provenance, "
                "alpha_decayed, beta_decayed, baseline_p0, helped_total, hurt_total, consecutive_hurts, token_cost, "
                "created_at, last_used_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?, ?, ?) "
                "ON CONFLICT(skill_id) DO UPDATE SET status=excluded.status, source_provenance=excluded.source_provenance, "
                "alpha_decayed=excluded.alpha_decayed, beta_decayed=excluded.beta_decayed, baseline_p0=excluded.baseline_p0, "
                "helped_total=0, hurt_total=0, consecutive_hurts=0, token_cost=excluded.token_cost, last_used_at=excluded.last_used_at",
                (skill_id, app_id, _norm_etld(etld_plus_1), intent_verb, status.value, provenance.value,
                 PRIOR_ALPHA0, PRIOR_BETA0, float(baseline_p0), int(token_cost), ts, ts),
            )
            self._conn.commit()

    def record_skill_outcome(self, skill_id: str, helped: bool, *, now: int | None = None) -> SkillRollStatus:
        """Update decayed Wilson stats and auto-rollback on consecutive hurts or low W_UB."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM skill_metrics WHERE skill_id=?", (skill_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown skill_id: {skill_id}")
            alpha = DECAY_GAMMA * float(row["alpha_decayed"]) + (1.0 if helped else 0.0)
            beta = DECAY_GAMMA * float(row["beta_decayed"]) + (0.0 if helped else 1.0)
            helped_total = int(row["helped_total"]) + (1 if helped else 0)
            hurt_total = int(row["hurt_total"]) + (0 if helped else 1)
            consecutive_hurts = 0 if helped else int(row["consecutive_hurts"]) + 1
            w_ub = wilson_upper_bound(alpha / (alpha + beta), alpha + beta, z=WILSON_Z)
            status, rolled_back, reason = SkillStatus(row["status"]), False, ""
            if consecutive_hurts >= 3:
                status, rolled_back, reason = SkillStatus.ROLLED_BACK, True, "consecutive_hurts"
            elif hurt_total >= 2 and w_ub < (float(row["baseline_p0"]) - NOISE_DELTA):
                status, rolled_back, reason = SkillStatus.ROLLED_BACK, True, "wilson_upper_bound"
            ts = int(time.time()) if now is None else int(now)
            self._conn.execute(
                "UPDATE skill_metrics SET status=?, alpha_decayed=?, beta_decayed=?, helped_total=?, "
                "hurt_total=?, consecutive_hurts=?, last_used_at=? WHERE skill_id=?",
                (status.value, alpha, beta, helped_total, hurt_total, consecutive_hurts, ts, skill_id),
            )
            self._conn.commit()
        return SkillRollStatus(skill_id, status, rolled_back, reason, alpha, beta, w_ub, helped_total, hurt_total, consecutive_hurts)

    def archive_stale_skills(self, max_age_days: int = 45, *, now: int | None = None) -> list[str]:
        """Move STAGED/ACTIVE skills unused for > max_age_days into ARCHIVED."""
        cutoff = (int(time.time()) if now is None else int(now)) - max_age_days * 86400
        with self._lock:
            rows = self._conn.execute(
                "SELECT skill_id FROM skill_metrics WHERE status IN ('STAGED','ACTIVE') AND last_used_at < ?",
                (cutoff,),
            ).fetchall()
            stale_ids = [str(r["skill_id"]) for r in rows]
            if stale_ids:
                self._conn.execute(
                    "UPDATE skill_metrics SET status='ARCHIVED' WHERE status IN ('STAGED','ACTIVE') AND last_used_at < ?",
                    (cutoff,),
                )
                self._conn.commit()
        return stale_ids

    def increment_health_counter(self, fault_code: str, app_id: str = "", *, now: int | None = None) -> int:
        """Increment a Class B OS/runtime fault counter without touching skill metrics."""
        ts = int(time.time()) if now is None else int(now)
        with self._lock:
            self._conn.execute(
                "INSERT INTO runtime_health_counters (fault_code, count, last_app_id, last_seen_at) VALUES (?, 1, ?, ?) "
                "ON CONFLICT(fault_code) DO UPDATE SET count = count + 1, last_app_id = excluded.last_app_id, last_seen_at = excluded.last_seen_at",
                (fault_code, app_id, ts),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT count FROM runtime_health_counters WHERE fault_code=?", (fault_code,)).fetchone()
        return int(row["count"]) if row is not None else 1
