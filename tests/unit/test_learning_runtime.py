"""Unit tests for v3.6 Sprint 2B: LearningRuntime facade and MoG ORT provider hygiene."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from opendive_daemon.learning_runtime import LearningRuntime, TurnOutcome
from opendive_daemon.mog_grounder import (
    ORT_CUDA_ARENA_STRATEGY,
    ORT_CUDA_MEM_LIMIT_BYTES,
    MogGrounder,
    build_mog_ort_providers,
    default_icon_model_path,
    default_ort_cache_dir,
)
from opendive_protocol.events import SkillDecisionEvent, SkillProposalEvent, UndoResultEvent
from opendive_router.gepa_compiler import GepaEvalCase
from opendive_router.skill_schema import (
    AliasTargetKind,
    PhoneticAlias,
    SkillProvenance,
    SkillStatus,
    SkillTier,
    load_app_skill_toml,
)


def _table_count(rt: LearningRuntime, table: str) -> int:
    row = rt.store._conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
    return int(row["n"]) if row is not None else 0


def test_prepare_turn_en_and_fr_ca_phonetic_resolution(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path, known_apps=["Spotify", "Obsidian"], known_bookmarks=["youtube.com"]) as rt:
        en = rt.prepare_turn("open spotifi", app_id="Finder")
        assert en.resolved_target == "Spotify" and en.target_kind == AliasTargetKind.INSTALLED_APP.value
        fr = rt.prepare_turn("ouvre youtube point com", app_id="Chrome", etld_plus_1="youtube.com")
        assert fr.resolved_target == "youtube.com" and fr.target_kind == AliasTargetKind.BOOKMARK_DOMAIN.value
        assert fr.etld_plus_1 == "youtube.com"


def test_prepare_turn_bandit_tier_shifts_after_outcomes(tmp_path: Path) -> None:
    tiers = (SkillTier.DOM_MAP, SkillTier.NATIVE_AX)
    with LearningRuntime(tmp_path) as rt:
        t0 = rt.prepare_turn("click send", app_id="Slack", intent_verb="click", candidate_tiers=tiers)
        assert t0.preferred_tier == SkillTier.DOM_MAP
        for i in range(6):
            rt.record_turn_outcome(t0, TurnOutcome(app_id="Slack", intent_verb="click", tier_used=SkillTier.DOM_MAP, verified=False, latency_ms=900.0, episode_id=f"d{i}"), now=1000 + i)
            rt.record_turn_outcome(t0, TurnOutcome(app_id="Slack", intent_verb="click", tier_used=SkillTier.NATIVE_AX, verified=True, latency_ms=80.0, episode_id=f"n{i}"), now=1010 + i)
        t1 = rt.prepare_turn("click send", app_id="Slack", intent_verb="click", candidate_tiers=tiers)
        assert t1.preferred_tier == SkillTier.NATIVE_AX and t1.ranked_tiers == (SkillTier.NATIVE_AX, SkillTier.DOM_MAP)


def test_prepare_turn_whisper_glossary_under_25_tokens(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        for i in range(25):
            rt.alias_index.add_alias(PhoneticAlias(
                alias_id=f"al_app_{i:02d}", heard_phrase=f"heard app {i}", canonical_target=f"CustomTool{i}",
            ))
        turn = rt.prepare_turn("click build", app_id="VSCode")
        assert turn.whisper_glossary.startswith("VSCode")
        assert len(turn.whisper_glossary.split()) < 25


def test_prepare_turn_temporal_hook_and_fallback(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path, temporal_fn=lambda u: "just flashed" in u.lower()) as rt:
        assert rt.prepare_turn("what error just flashed?").is_temporal is True
        assert rt.prepare_turn("just click submit").is_temporal is False
    with LearningRuntime(tmp_path) as rt_default:
        assert isinstance(rt_default.prepare_turn("click save").is_temporal, bool)


def test_record_turn_security_hard_drop_blindfold(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("click submit", app_id="Chrome", etld_plus_1="example.com")
        envs = rt.record_turn_outcome(turn, TurnOutcome(app_id="Chrome", etld_plus_1="example.com", blindfold_active=True), now=1000)
        assert envs == []
        for tbl in ("bandit_arms", "shadow_episodes", "skill_metrics", "runtime_health_counters"):
            assert _table_count(rt, tbl) == 0


def test_record_turn_security_hard_drop_incognito(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("open tab", app_id="Chrome", etld_plus_1="example.com")
        assert rt.record_turn_outcome(turn, TurnOutcome(app_id="Chrome", is_private_window=True), now=1000) == []
        assert _table_count(rt, "bandit_arms") == 0 and _table_count(rt, "shadow_episodes") == 0


def test_record_turn_security_hard_drop_password_and_injection(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("click login", app_id="Chrome", etld_plus_1="example.com")
        assert rt.record_turn_outcome(turn, TurnOutcome(app_id="Chrome", is_password_field=True), now=1000) == []
        assert rt.record_turn_outcome(turn, TurnOutcome(app_id="Chrome", injection_alert=True), now=1001) == []
        assert _table_count(rt, "bandit_arms") == 0 and _table_count(rt, "shadow_episodes") == 0


def test_record_turn_security_hard_drop_sensitive_bank_etld(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        for bank in ("https://chase.com/transfer", "desjardins.com"):
            turn = rt.prepare_turn("click transfer", app_id="Chrome", etld_plus_1=bank)
            assert rt.record_turn_outcome(turn, TurnOutcome(app_id="Chrome", etld_plus_1=bank), now=1000) == []
        assert _table_count(rt, "bandit_arms") == 0 and _table_count(rt, "shadow_episodes") == 0


def test_record_turn_class_b_os_fault_health_counter_only(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("click menu", app_id="Finder")
        envs = rt.record_turn_outcome(turn, TurnOutcome(app_id="Finder", reason_code="TCC_ACCESSIBILITY_MISSING", verified=False), now=1000)
        assert envs == []
        row = rt.store._conn.execute("SELECT count, last_app_id FROM runtime_health_counters WHERE fault_code='TCC_ACCESSIBILITY_MISSING'").fetchone()
        assert row is not None and int(row["count"]) == 1 and str(row["last_app_id"]) == "Finder"
        assert _table_count(rt, "bandit_arms") == 0 and _table_count(rt, "shadow_episodes") == 0


def test_record_turn_confounded_abort_no_entry(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("click send", app_id="Mail")
        assert rt.record_turn_outcome(turn, TurnOutcome(app_id="Mail", reason_code="DOUBLE_ESC", verified=False), now=1000) == []
        assert _table_count(rt, "bandit_arms") == 0 and _table_count(rt, "shadow_episodes") == 0


def test_record_turn_class_a1_voice_repair_persists_aliases_toml(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path, known_apps=["Spotify"]) as rt:
        turn = rt.prepare_turn("no wait open spotify", app_id="Finder")
        envs = rt.record_turn_outcome(turn, TurnOutcome(
            app_id="Finder", previous_utterance="open spotifi", voice_repair_within_s=3.2, phonetic_distance=0.18,
        ), now=2000)
        assert len(envs) == 1
        ev = envs[0].event
        assert isinstance(ev, SkillProposalEvent) and ev.provenance == "VOICE_REPAIR" and ev.variant == "receipt"
        assert ev.app_label == "Spotify" and rt.aliases_path.is_file()
    with LearningRuntime(tmp_path) as rt2:
        assert rt2.prepare_turn("spotifi").resolved_target == "Spotify"


def test_record_turn_class_a2_intra_retry_proposes_skill_toast(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("click reply", app_id="Slack", intent_verb="click")
        envs = rt.record_turn_outcome(turn, TurnOutcome(
            app_id="Slack", intent_verb="click", failed_tier=SkillTier.DOM_MAP, tier_used=SkillTier.NATIVE_AX,
            verified=True, recrop_attempt=1, reason_code="TARGET_STALE",
        ), now=3000)
        assert len(envs) == 1 and isinstance(envs[0].event, SkillProposalEvent)
        assert envs[0].event.variant == "proposal" and envs[0].event.provenance == "SHADOW_VERIFIED"
        assert envs[0].event.skill_id in rt._pending_proposals


def test_record_turn_decayed_wilson_auto_rollback_after_3_hurts(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("open search", app_id="Obsidian", intent_verb="search")
        prop = rt.handle_user_override("HOLD", "Cmd+K", turn, now=4000)
        sid = prop[0].event.skill_id  # type: ignore[union-attr]
        assert rt.handle_skill_decision(SkillDecisionEvent(skill_id=sid, decision="save"), now=4005) is not None
        toml_file = tmp_path / "apps" / "obsidian.toml"
        assert toml_file.is_file()
        last_envs: list[Any] = []
        for idx in range(3):
            last_envs = rt.record_turn_outcome(turn, TurnOutcome(
                app_id="Obsidian", intent_verb="search", tier_used=SkillTier.HOTKEY,
                verified=False, user_override_or_undo=True, active_skill_id=sid,
            ), now=4010 + idx)
        undo_evs = [e.event for e in last_envs if isinstance(e.event, UndoResultEvent)]
        assert len(undo_evs) == 1 and undo_evs[0].ok is True
        assert not toml_file.exists()
        status = rt.store._conn.execute("SELECT status FROM skill_metrics WHERE skill_id=?", (sid,)).fetchone()
        assert status is not None and str(status["status"]) == SkillStatus.ROLLED_BACK.value


def test_handle_user_override_valid_chord_emits_proposal(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("quick switcher", app_id="Obsidian", intent_verb="search")
        envs = rt.handle_user_override("HOLD", "Cmd+K", turn, after_aria_role="searchbox", now=5000)
        assert len(envs) == 1 and isinstance(envs[0].event, SkillProposalEvent)
        ev = envs[0].event
        assert ev.provenance == "USER_OVERRIDE" and ev.variant == "proposal" and ev.shortcut == "Cmd+K"


def test_handle_user_override_rejects_raw_typing_and_blocked_chords(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("toggle fullscreen", app_id="Chrome", etld_plus_1="youtube.com", intent_verb="fullscreen")
        for bad_key in ("f", "Shift+A", "Cmd+Q", "Alt+F4", "Ctrl+W"):
            assert rt.handle_user_override("HOLD", bad_key, turn, now=5100) == []


def test_handle_user_override_blindfold_and_private_purged(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("find", app_id="Chrome", etld_plus_1="example.com", intent_verb="search")
        assert rt.handle_user_override("HOLD", "Cmd+K", turn, blindfold_active=True, now=5200) == []
        assert rt.handle_user_override("HOLD", "Cmd+K", turn, is_private_window=True, now=5201) == []
        bank_turn = rt.prepare_turn("find", app_id="Chrome", etld_plus_1="chase.com", intent_verb="search")
        assert rt.handle_user_override("HOLD", "Cmd+K", bank_turn, now=5202) == []


def test_handle_skill_decision_save_passes_shadow_replay_atomic_toml(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("search docs", app_id="Notion", etld_plus_1="notion.so", intent_verb="search")
        prop = rt.handle_user_override("HOLD", "Cmd+K", turn, now=6000)
        sid = prop[0].event.skill_id  # type: ignore[union-attr]
        receipt = rt.handle_skill_decision(SkillDecisionEvent(skill_id=sid, decision="save"), now=6010)
        assert receipt is not None and isinstance(receipt.event, SkillProposalEvent)
        assert receipt.event.variant == "receipt" and receipt.event.provenance == "SHADOW_VERIFIED"
        toml_path = tmp_path / "apps" / "notion_so.toml"
        assert toml_path.is_file()
        parsed = load_app_skill_toml(toml_path.read_text(encoding="utf-8"))
        assert len(parsed.rules) == 1 and parsed.rules[0].skill_id == sid and parsed.rules[0].preferred_shortcut == "Cmd+K"
        assert _table_count(rt, "skill_revisions") == 1
        row = rt.store._conn.execute("SELECT status FROM skill_metrics WHERE skill_id=?", (sid,)).fetchone()
        assert row is not None and str(row["status"]) == SkillStatus.ACTIVE.value


def test_handle_skill_decision_save_fails_closed_on_regression(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("search workspace", app_id="Slack", intent_verb="search")
        rt.record_turn_outcome(turn, TurnOutcome(
            app_id="Slack", intent_verb="search", tier_used=SkillTier.HOTKEY,
            verified=True, verified_cmd={"intent_verb": "search", "tier": "HOTKEY", "shortcut": "Cmd+G"},
        ), now=6100)
        prop = rt.handle_user_override("HOLD", "Cmd+K", turn, now=6110)
        sid = prop[0].event.skill_id  # type: ignore[union-attr]
        assert rt.handle_skill_decision(SkillDecisionEvent(skill_id=sid, decision="save"), now=6120) is None
        assert not (tmp_path / "apps" / "slack.toml").exists()
        assert _table_count(rt, "skill_revisions") == 0


def test_handle_skill_decision_dismiss_drops_proposal(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("open palette", app_id="VSCode", intent_verb="palette")
        sid = rt.handle_user_override("HOLD", "Cmd+P", turn, now=6200)[0].event.skill_id  # type: ignore[union-attr]
        assert rt.handle_skill_decision(SkillDecisionEvent(skill_id=sid, decision="dismiss"), now=6205) is None
        assert sid not in rt._pending_proposals
        assert rt.handle_skill_decision(SkillDecisionEvent(skill_id=sid, decision="save"), now=6210) is None


def test_handle_skill_decision_undo_rolls_back_toml_and_marks_rolled_back(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path) as rt:
        turn = rt.prepare_turn("search notes", app_id="Obsidian", intent_verb="search")
        sid = rt.handle_user_override("HOLD", "Cmd+K", turn, now=6300)[0].event.skill_id  # type: ignore[union-attr]
        assert rt.handle_skill_decision(SkillDecisionEvent(skill_id=sid, decision="save"), now=6305) is not None
        assert (tmp_path / "apps" / "obsidian.toml").is_file()
        undo_env = rt.handle_skill_decision(SkillDecisionEvent(skill_id=sid, decision="undo"), now=6310)
        assert undo_env is not None and isinstance(undo_env.event, UndoResultEvent) and undo_env.event.ok is True
        assert not (tmp_path / "apps" / "obsidian.toml").exists()
        row = rt.store._conn.execute("SELECT status FROM skill_metrics WHERE skill_id=?", (sid,)).fetchone()
        assert row is not None and str(row["status"]) == SkillStatus.ROLLED_BACK.value
        miss = rt.handle_skill_decision(SkillDecisionEvent(skill_id="sk_nonexistent", decision="undo"), now=6315)
        assert miss is not None and isinstance(miss.event, UndoResultEvent) and miss.event.ok is False


def test_idle_reflection_skips_when_battery_paused_or_insufficient_idle(tmp_path: Path) -> None:
    with LearningRuntime(tmp_path, min_idle_seconds=180.0) as rt:
        s_bat = rt.maybe_run_idle_reflection(300.0, battery_paused=True, now=7000)
        assert s_bat.ran is False and s_bat.reason == "battery_paused"
        s_short = rt.maybe_run_idle_reflection(120.0, battery_paused=False, now=7000)
        assert s_short.ran is False and s_short.reason == "insufficient_idle_time"


def test_idle_reflection_stages_proposal_runs_gepa_and_archives_stale(tmp_path: Path) -> None:
    now_ts = 10_000_000
    with LearningRuntime(tmp_path, min_idle_seconds=180.0) as rt:
        rt.store.register_skill("sk_old_unused", "Notes", "", "click", provenance=SkillProvenance.INTRA_RETRY, now=now_ts - 60 * 86400)
        turn = rt.prepare_turn("click submit", app_id="Figma", intent_verb="click")
        for idx in range(2):
            rt.record_turn_outcome(turn, TurnOutcome(
                app_id="Figma", intent_verb="click", tier_used=SkillTier.DOM_MAP,
                verified=False, recrop_attempt=1, reason_code="TARGET_STALE",
            ), now=now_ts - 10 + idx)

        def _reflector(_prompt: str) -> str:
            return json.dumps({
                "skill_id": "sk_figma_click_ax", "app_id": "Figma", "etld_plus_1": "",
                "intent_verb": "click", "preferred_tier": "NATIVE_AX", "dom_quirk_mode": "NONE",
            })

        cases = [GepaEvalCase("c1", "click submit", "click", app_id="Figma")]
        summary = rt.maybe_run_idle_reflection(
            240.0, reflector_fn=_reflector, gepa_seed="Route desktop voice intents concisely.",
            gepa_mutations=["Route desktop voice intents with exact tool tiers."],
            gepa_cases=cases, gepa_scorer=lambda p, _c: 1.0 if "exact" in p else 0.7, now=now_ts,
        )
        assert summary.ran is True and summary.archived_count == 1
        assert summary.gepa_digest is not None and len(summary.gepa_digest) == 64
        assert summary.staged_skill_id == "sk_figma_click_ax" and len(summary.envelopes) == 1
        ev = summary.envelopes[0].event
        assert isinstance(ev, SkillProposalEvent) and ev.provenance == "IDLE_REFLECTOR" and ev.variant == "proposal"
        saved = rt.handle_skill_decision(SkillDecisionEvent(skill_id="sk_figma_click_ax", decision="save"), now=now_ts + 5)
        assert saved is not None and (tmp_path / "apps" / "figma.toml").is_file()


def test_mog_grounder_cuda_384mib_ksameasrequested() -> None:
    assert ORT_CUDA_MEM_LIMIT_BYTES == 402_653_184
    assert ORT_CUDA_ARENA_STRATEGY == "kSameAsRequested"
    providers = build_mog_ort_providers(["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert len(providers) == 2 and providers[1] == "CPUExecutionProvider"
    ep_name, ep_opts = providers[0]
    assert ep_name == "CUDAExecutionProvider"
    assert ep_opts["gpu_mem_limit"] == 402_653_184
    assert ep_opts["arena_extend_strategy"] == "kSameAsRequested"


def test_mog_grounder_coreml_cache_dir_and_opendive_models_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_root = tmp_path / "E_OpenDive_models"
    models_root.mkdir()
    monkeypatch.setenv("OPENDIVE_MODELS_DIR", str(models_root))
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "ignored_cache"))

    assert default_icon_model_path() == models_root / "icon_detect_v3.onnx"
    assert default_ort_cache_dir() == models_root / "cache"

    coreml_providers = build_mog_ort_providers(["CoreMLExecutionProvider", "CPUExecutionProvider"], cache_dir=default_ort_cache_dir())
    assert coreml_providers[0][0] == "CoreMLExecutionProvider"
    assert coreml_providers[0][1]["ModelFormat"] == "MLProgram"
    assert coreml_providers[0][1]["MLComputeUnits"] == "CPUAndNeuralEngine"
    assert coreml_providers[0][1]["ModelCacheDirectory"] == str(models_root / "cache")

    (models_root / "icon_detect_v3.onnx").write_bytes(b"fake-onnx")
    captured: dict[str, Any] = {}

    class _Opts:
        intra_op_num_threads = 0
        inter_op_num_threads = 0
        execution_mode = None
        enable_cpu_mem_arena = True

    class _FakeSession:
        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="images", shape=[1, 3, 640, 640])]

        def run(self, *_a: Any) -> list[np.ndarray]:
            return []

    fake_ort = types.SimpleNamespace(
        SessionOptions=_Opts,
        ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL="SEQ"),
        get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        InferenceSession=lambda p, sess_options, providers: (
            captured.update(path=p, opts=sess_options, providers=providers) or _FakeSession()
        ),
    )
    monkeypatch.setattr("opendive_daemon.mog_grounder.importlib.import_module", lambda _n: fake_ort)
    g = MogGrounder()
    assert g.ready is True and captured["path"] == str(models_root / "icon_detect_v3.onnx")
    assert captured["providers"][0][0] == "CoreMLExecutionProvider"
    assert captured["providers"][0][1]["ModelCacheDirectory"] == str(models_root / "cache")
