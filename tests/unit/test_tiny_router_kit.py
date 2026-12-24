"""Unit tests for OpenDive's TIO tiny-router dataset kit, CANDID GBNF pruning, and pre-grammar gating."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

from opendive_router.gbnf_grammar import (
    build_command_form_gbnf,
    build_llama_completion_grammar_payload,
    sanitize_allowed_actions,
)
from opendive_router.safety_gate import is_destructive_utterance

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from tiny_router.build_dataset import UNSEEN_APPS, UNSEEN_CREATORS, UNSEEN_SITES, build_all  # noqa: E402
from tiny_router.build_dataset_v2 import build_v2  # noqa: E402
from tiny_router.eval_adversarial import build_adversarial_suite  # noqa: E402
from tiny_router.noise_augment import apply_stt_noise, make_self_repair  # noqa: E402
from tiny_router.schema import (  # noqa: E402
    EvalCase,
    PreGrammarConfidence,
    allowed_actions_for_context,
    extract_pre_grammar_confidence,
    fit_confidence_gate,
    format_prompt_for_llama,
    infer_prompt_format,
    score_prediction,
)


def test_candid_gbnf_pruning_always_preserves_vis_and_pre_grammar_flags() -> None:
    pruned = sanitize_allowed_actions(["nav", "app", "invalid_shell_exec"])
    assert pruned == ("nav", "app", "vis")
    grammar = build_command_form_gbnf(target_ids=(), allowed_actions=["nav", "app"])
    assert '"\\"nav\\""' in grammar
    assert '"\\"vis\\""' in grammar
    assert '"\\"click\\""' not in grammar

    payload = build_llama_completion_grammar_payload(
        "hello",
        target_ids=("e1",),
        allowed_actions=("click", "vis"),
        n_probs=10,
        post_sampling_probs=False,
    )
    assert payload["n_probs"] == 10
    assert payload["post_sampling_probs"] is False
    assert "tools" not in payload


def test_allowed_actions_prunes_click_and_tab_when_unreachable() -> None:
    no_el_actions = allowed_actions_for_context([], "Notes", ("Notes", "Finder"))
    assert "click" not in no_el_actions
    assert "type" not in no_el_actions
    assert "close_tab" not in no_el_actions
    assert "vis" in no_el_actions

    browser_actions = allowed_actions_for_context(
        [{"id": "e1", "src": "dom", "role": "button", "label": "History"}],
        "Brave Browser",
        ("Brave Browser",),
    )
    assert "click" in browser_actions
    assert "type" in browser_actions
    assert "close_tab" in browser_actions


def test_pre_grammar_confidence_detects_masked_uncertainty_and_garbled_arg() -> None:
    # Case 1: Strong action + strong argument
    strong_body = {
        "completion_probabilities": [
            {"token": '{"a":"', "logprob": -0.01},
            {
                "token": "nav",
                "logprob": math.log(0.94),
                "top_logprobs": [
                    {"token": "nav", "logprob": math.log(0.94)},
                    {"token": "vis", "logprob": math.log(0.03)},
                ],
            },
            {"token": '","t":"', "logprob": -0.01},
            {"token": "https://www.youtube.com", "logprob": math.log(0.88)},
            {"token": '"}', "logprob": -0.01},
        ]
    }
    conf_strong = extract_pre_grammar_confidence(strong_body)
    assert conf_strong.action_prob > 0.90
    assert conf_strong.action_margin > 3.0
    assert conf_strong.min_arg_prob > 0.85

    # Case 2: Model confident on action="type" (95%), but garbled voice argument token is only 18%!
    garbled_slot_body = {
        "completion_probabilities": [
            {"token": '{"a":"', "logprob": -0.01},
            {
                "token": "type",
                "logprob": math.log(0.95),
                "top_logprobs": [
                    {"token": "type", "logprob": math.log(0.95)},
                    {"token": "vis", "logprob": math.log(0.02)},
                ],
            },
            {"token": '","r":"', "logprob": -0.01},
            {"token": "e2", "logprob": math.log(0.92)},
            {"token": '","t":"', "logprob": -0.01},
            {"token": "garbled", "logprob": math.log(0.18)},
            {"token": '"}', "logprob": -0.01},
        ]
    }
    conf_garbled = extract_pre_grammar_confidence(garbled_slot_body)
    assert conf_garbled.action_prob > 0.90
    assert conf_garbled.min_arg_prob < 0.25


    # Case 3: BPE-split tokens (`","`, `r`, `":"`, `e`, `12`) still capture min_arg_prob!
    bpe_split_body = {
        "completion_probabilities": [
            {"token": '{"', "logprob": -0.01},
            {"token": 'a":"', "logprob": -0.01},
            {
                "token": "click",
                "logprob": math.log(0.96),
                "top_logprobs": [
                    {"token": "click", "logprob": math.log(0.96)},
                    {"token": "vis", "logprob": math.log(0.02)},
                ],
            },
            {"token": '","', "logprob": -0.01},
            {"token": "r", "logprob": -0.01},
            {"token": '":"', "logprob": -0.01},
            {"token": "e", "logprob": math.log(0.95)},
            {"token": "12", "logprob": math.log(0.22)},
            {"token": '"}', "logprob": -0.01},
        ]
    }
    conf_split = extract_pre_grammar_confidence(bpe_split_body)
    assert conf_split.action_prob > 0.92
    assert 0.18 < conf_split.min_arg_prob < 0.28


def test_build_v2_and_adversarial_suite_invariants(tmp_path: Path) -> None:
    adv = build_adversarial_suite()
    assert len(adv) == 40
    stats = build_v2(tmp_path, stage1_total=320, stage2_total=120, seed=77)
    assert stats["eval_golden_v2"] == 200
    assert stats["calib_platt"] == 400
    assert stats["train_stage2_tio"] == 120
    s1 = [json.loads(ln) for ln in (tmp_path / "train_stage1_sft.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Verify background i* icons now appear as distractors on non-icon click/type/abstain screens!
    has_bg_icon_distractor = any(
        r["category"] != "icon_cache" and any(e["src"] == "icon" for e in r["elements"])
        for r in s1
    )
    assert has_bg_icon_distractor
    # Verify visible dangerous-button abstentions are present!
    assert any(r["id"].startswith("v2dng-") and r["expected"]["a"] == "vis" for r in s1)
    # Zero unseen apps/creators leaked into train_stage1_sft!
    assert all(r["unseen"] is False for r in s1)


def test_fit_confidence_gate_caps_false_local_rate() -> None:
    samples = [
        (PreGrammarConfidence(0.96, 2.5, 0.90), True, False),
        (PreGrammarConfidence(0.91, 1.8, 0.82), True, False),
        (PreGrammarConfidence(0.85, 1.2, 0.75), True, False),
        (PreGrammarConfidence(0.40, 0.05, 0.80), False, True),
        (PreGrammarConfidence(0.90, 1.5, 0.20), False, True),
    ]
    gate = fit_confidence_gate(samples, max_false_local_rate=0.02)
    assert gate.allows_local(samples[0][0]) is True
    assert gate.allows_local(samples[3][0]) is False
    assert gate.allows_local(samples[4][0]) is False


def test_prompt_formats_and_auto_detection() -> None:
    assert infer_prompt_format("Ministral-3-3B-Instruct-2512-Q4_K_M.gguf") == "ministral"
    assert infer_prompt_format("BotPsy-0.8B-Q4_K_M.gguf") == "qwen3"
    assert infer_prompt_format("Qwen3-0.6B-Q4_K_M.gguf") == "qwen3"
    assert "[INST]" in format_prompt_for_llama("Utterance: hi", prompt_format="ministral")
    assert "<think>\n\n</think>" in format_prompt_for_llama("Utterance: hi", prompt_format="qwen3")


def test_noise_augment_and_build_dataset_zero_leak_invariants(tmp_path: Path) -> None:
    rng = random.Random(42)
    noisy = apply_stt_noise("open Discord", rng)
    assert noisy
    repaired = make_self_repair("open Steam", "open Discord", rng)
    assert "open Steam" in repaired and "open Discord" in repaired

    stats = build_all(tmp_path, stage1_count=200, stage2_count=80, seed=123)
    assert stats["eval_golden"] == 140
    assert stats["calib_platt"] == 200
    assert stats["train_stage2_tio"] == 80

    unseen_terms = {a.lower() for a in UNSEEN_APPS} | {u.lower() for _, u in UNSEEN_SITES} | {u.lower() for _, u in UNSEEN_CREATORS}

    for fname in ("train_stage1_sft.jsonl", "val_sft.jsonl", "train_stage2_tio.jsonl"):
        rows = [json.loads(ln) for ln in (tmp_path / fname).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert rows
        for row in rows:
            assert row["unseen"] is False
            utt_low = row["utterance"].lower()
            exp_t = str(row["expected"].get("t") or "").lower()
            assert exp_t not in unseen_terms
            if row["expected"]["a"] != "vis":
                assert not is_destructive_utterance(utt_low)[0]

    eval_rows = [json.loads(ln) for ln in (tmp_path / "eval_golden.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(r["unseen"] for r in eval_rows)
    assert any(r["noisy_voice"] for r in eval_rows)
    assert any(r["expected"]["a"] == "vis" for r in eval_rows)


def test_score_prediction_flags_wrong_local_as_false_local() -> None:
    case = EvalCase(
        case_id="c1",
        category="gbuffer_click",
        unseen=False,
        utterance="click History",
        active_app="Brave Browser",
        open_windows=("Brave Browser",),
        elements=({"id": "e1", "src": "dom", "role": "link", "label": "History"},),
        expected={"a": "click", "r": "e1"},
    )
    assert score_prediction(case, {"a": "click", "r": "e1"}) == (True, False)
    assert score_prediction(case, {"a": "click", "r": "e9"}) == (False, True)
    assert score_prediction(case, {"a": "vis"}) == (False, False)
