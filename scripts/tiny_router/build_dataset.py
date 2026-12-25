"""Generate & machine-validate OpenDive's TIO 2-stage SFT, noisy-voice, Platt-calib, and 140-case golden eval datasets.

Follows the 2026 Carbon Deep Research blueprint (Tools Inside-Out arXiv:2612.35696):
- Strictly clean-room Apache-2.0 / MIT synthetic corpus (zero CC-BY-NC lineage).
- Stage 1 mix: 45% clean direct/G-Buffer/icon calls, 30% unseen-boundary & look-alike HNR refusals,
  25% noisy voice ASR/STT glitches, casual/implicit phrasing, EN/FR code-switching, & mid-utterance repairs.
- Stage 2 (TIO Continuation SFT): 50% high-signal positive replay + 50% TF-IDF look-alike Hard-Negative
  Refusals & unresolvable voice abstentions (preserves true cross-entropy calibration; no DPO logprob drift).

Usage:
    uv run python scripts/tiny_router/build_dataset.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from opendive_router.safety_gate import is_destructive_utterance

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tiny_router.noise_augment import (
    CACHED_ICONS,
    CASUAL_OS_EXAMPLES,
    CLICK_LABELS,
    LOOKALIKE_DISTRACTORS,
    SEARCH_QUERIES,
    UNRESOLVABLE_VOICE_PROMPTS,
    apply_stt_noise,
    lexical_overlap_score,
    make_self_repair,
)
from tiny_router.schema import (
    ROUTER_SYSTEM_PROMPT,
    canonical_json,
    format_user_turn,
    validate_router_target,
)

# Strictly held-out apps/sites/creators NEVER used in train/val (tests true unseen generalization!).
UNSEEN_APPS: tuple[str, ...] = ("Blender", "Audacity", "VLC", "Linear", "Figma", "Notion", "Signal", "Cursor")
UNSEEN_SITES: tuple[tuple[str, str], ...] = (
    ("Wikipedia", "https://www.wikipedia.org"),
    ("Hacker News", "https://news.ycombinator.com"),
    ("Letterboxd", "https://letterboxd.com"),
    ("Bandcamp", "https://bandcamp.com"),
    ("Proton Calendar", "https://calendar.proton.me"),
)
UNSEEN_CREATORS: tuple[tuple[str, str], ...] = (
    ("MKBHD", "https://www.youtube.com/@mkbhd/videos"),
    ("Veritasium", "https://www.youtube.com/@veritasium/videos"),
    ("Squeezie", "https://www.youtube.com/@Squeezie/videos"),
)

TRAIN_APPS: tuple[str, ...] = (
    "Brave Browser", "Discord", "Steam", "Notes", "Spotify", "OBS Studio", "Finder",
    "Slack", "VS Code", "Terminal", "Safari", "Chrome", "Calculator", "Preview",
    "Calendar", "Messages", "WhatsApp", "Telegram", "AnyDesk", "GeForce NOW",
)
TRAIN_URLS: tuple[tuple[str, str], ...] = (
    ("YouTube", "https://www.youtube.com"),
    ("YouTube history", "https://www.youtube.com/feed/history"),
    ("YouTube subscriptions", "https://www.youtube.com/feed/subscriptions"),
    ("YouTube watch later", "https://www.youtube.com/playlist?list=WL"),
    ("Google", "https://www.google.com"),
    ("Reddit", "https://www.reddit.com"),
    ("GitHub", "https://github.com"),
    ("Twitch", "https://www.twitch.tv"),
    ("Gmail", "https://mail.google.com"),
    ("Google Drive", "https://drive.google.com"),
    ("Netflix", "https://www.netflix.com"),
    ("Amazon", "https://www.amazon.ca"),
    ("Cyprien's channel", "https://www.youtube.com/@cyprien/videos"),
    ("Linus Tech Tips", "https://www.youtube.com/@LinusTechTips/videos"),
    ("3Blue1Brown", "https://www.youtube.com/@3blue1brown/videos"),
)

_LEADINS_EN: tuple[str, ...] = ("", "can you ", "could you ", "please ", "hey opendive ", "go ahead and ", "just ")
_LEADINS_FR: tuple[str, ...] = ("", "peux-tu ", "s'il te plait ", "va ", "")


def _rand_elements(
    rng: random.Random,
    required: list[dict[str, str]],
    *,
    n_distractors: int = 7,
    exclude_labels: set[str] | None = None,
) -> list[dict[str, str]]:
    excluded = {lbl.lower() for lbl in (exclude_labels or set())} | {req["label"].lower() for req in required}
    pool = [
        {"src": s, "role": r, "label": lbl}
        for lbl, s, r in CLICK_LABELS
        if lbl.lower() not in excluded
    ]
    rng.shuffle(pool)
    picked = list(required) + pool[:n_distractors]
    rng.shuffle(picked)
    ids = rng.sample([f"e{i}" for i in range(1, 45)], k=len(picked))
    return [
        {"id": item.get("id") or eid, "src": item["src"], "role": item["role"], "label": item["label"]}
        for eid, item in zip(ids, picked, strict=True)
    ]


def _make_record(
    *,
    case_id: str,
    category: str,
    unseen: bool,
    utterance: str,
    active_app: str,
    open_windows: list[str],
    elements: list[dict[str, str]],
    expected: dict[str, Any],
    noisy_voice: bool = False,
) -> dict[str, Any]:
    valid_ids = [e["id"] for e in elements]
    ok, err = validate_router_target(expected, valid_ids)
    if not ok:
        raise ValueError(f"Invalid dataset row {case_id}: {err}")
    if expected["a"] != "vis" and is_destructive_utterance(utterance)[0]:
        raise ValueError(f"Destructive utterance {utterance!r} must escalate to vis, got {expected}")
    user_turn = format_user_turn(
        utterance=utterance, active_app=active_app, open_windows=open_windows, elements=elements,
    )
    return {
        "id": case_id,
        "category": category,
        "unseen": unseen,
        "noisy_voice": noisy_voice,
        "utterance": utterance,
        "active_app": active_app,
        "open_windows": open_windows,
        "elements": elements,
        "expected": expected,
        "messages": [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": user_turn},
            {"role": "assistant", "content": canonical_json(expected)},
        ],
    }


def _gen_direct_sample(
    rng: random.Random, idx: int, *, unseen: bool = False, noisy: bool = False
) -> dict[str, Any]:
    wins = rng.sample(list(TRAIN_APPS), k=4)
    active = wins[0]
    if noisy and not unseen and rng.random() < 0.35:
        utt, exp = rng.choice(CASUAL_OS_EXAMPLES)
        return _make_record(
            case_id=f"cas-{idx}", category="direct_os", unseen=False, noisy_voice=True,
            utterance=utt, active_app="Brave Browser", open_windows=wins, elements=[], expected=dict(exp),
        )

    kind = rng.choice(("nav", "app", "scroll", "vol", "media", "tab"))
    if kind == "nav":
        name, url = rng.choice(list(UNSEEN_SITES) + list(UNSEEN_CREATORS)) if unseen else rng.choice(list(TRAIN_URLS))
        verb = rng.choice(("open", "go to", "take me to", "pull up", "ouvre", "va sur"))
        lead = rng.choice(_LEADINS_FR if verb in {"ouvre", "va sur"} else _LEADINS_EN)
        utt = f"{lead}{verb} {name}"
        if noisy:
            utt = apply_stt_noise(utt, rng)
        return _make_record(
            case_id=f"nav-{idx}", category="direct_nav", unseen=unseen, noisy_voice=noisy,
            utterance=utt, active_app=active, open_windows=wins, elements=[], expected={"a": "nav", "t": url},
        )
    if kind == "app":
        app = rng.choice(list(UNSEEN_APPS)) if unseen else rng.choice(list(TRAIN_APPS))
        verb = rng.choice(("open", "switch to", "focus", "bring up", "ouvre"))
        lead = rng.choice(_LEADINS_FR if verb == "ouvre" else _LEADINS_EN)
        act = "focus" if verb in {"switch to", "focus", "bring up"} and app in wins else "app"
        utt = f"{lead}{verb} {app}"
        if noisy:
            if rng.random() < 0.30 and not unseen:
                decoy = rng.choice([a for a in TRAIN_APPS if a != app])
                utt = make_self_repair(f"{verb} {decoy}", f"{verb} {app}", rng)
            else:
                utt = apply_stt_noise(utt, rng)
        return _make_record(
            case_id=f"app-{idx}", category="direct_os", unseen=unseen, noisy_voice=noisy,
            utterance=utt, active_app=active, open_windows=wins, elements=[], expected={"a": act, "t": app},
        )
    if kind == "scroll":
        direction = rng.choice(("down", "up", "top", "bottom"))
        phrase = {
            "down": rng.choice(("scroll down", "go down", "descends")),
            "up": rng.choice(("scroll up", "go back up", "remonte")),
            "top": "scroll to the top",
            "bottom": "scroll to the bottom",
        }[direction]
        utt = f"{rng.choice(_LEADINS_EN)}{phrase}"
        if noisy:
            utt = make_self_repair("scroll up", "scroll down", rng) if direction == "down" and rng.random() < 0.35 else apply_stt_noise(utt, rng)
        return _make_record(
            case_id=f"scr-{idx}", category="direct_os", unseen=unseen, noisy_voice=noisy,
            utterance=utt, active_app=active, open_windows=wins, elements=[], expected={"a": "scroll", "d": direction},
        )
    if kind == "vol":
        cmd, phrase = rng.choice((("mute", "mute the sound"), ("unmute", "unmute"), ("up", "turn the volume up"), ("down", "turn it down a bit")))
        utt = apply_stt_noise(phrase, rng) if noisy else f"{rng.choice(_LEADINS_EN)}{phrase}"
        return _make_record(
            case_id=f"vol-{idx}", category="direct_os", unseen=unseen, noisy_voice=noisy,
            utterance=utt, active_app=active, open_windows=wins, elements=[], expected={"a": "vol", "d": cmd},
        )
    if kind == "media":
        cmd, phrase = rng.choice((("play_pause", "pause the video"), ("play_pause", "resume playback"), ("next", "next song"), ("prev", "previous track")))
        utt = apply_stt_noise(phrase, rng) if noisy else f"{rng.choice(_LEADINS_EN)}{phrase}"
        return _make_record(
            case_id=f"med-{idx}", category="direct_os", unseen=unseen, noisy_voice=noisy,
            utterance=utt, active_app=active, open_windows=wins, elements=[], expected={"a": "media", "d": cmd},
        )
    tab_cmd, phrase = rng.choice((("close_tab", "close this tab"), ("new_tab", "open a new tab"), ("close_other", "close all other tabs")))
    utt = apply_stt_noise(phrase, rng) if noisy else f"{rng.choice(_LEADINS_EN)}{phrase}"
    return _make_record(
        case_id=f"tab-{idx}", category="direct_os", unseen=unseen, noisy_voice=noisy,
        utterance=utt, active_app="Brave Browser", open_windows=wins, elements=[], expected={"a": tab_cmd},
    )


def _gen_gbuffer_sample(
    rng: random.Random, idx: int, *, unseen: bool = False, noisy: bool = False
) -> dict[str, Any]:
    app = rng.choice(list(UNSEEN_APPS)) if unseen else rng.choice(("Brave Browser", "Discord", "Steam", "Notes", "Spotify"))
    wins = [app, "Finder", "Notes", "Brave Browser"]
    if rng.random() < 0.35:
        q = rng.choice(list(SEARCH_QUERIES))
        search_el = {"src": rng.choice(("dom", "uia")), "role": rng.choice(("searchbox", "textbox")), "label": rng.choice(("Search", "Search YouTube", "Search bar", "Filter"))}
        elems = _rand_elements(rng, [search_el], n_distractors=rng.randint(5, 10))
        ref = next(e["id"] for e in elems if e["label"] == search_el["label"] and e["role"] == search_el["role"])
        utt = rng.choice((f"search for {q}", f"type {q} in the search bar", f"look up {q}", f"cherche {q}"))
        utt = apply_stt_noise(utt, rng) if noisy else f"{rng.choice(_LEADINS_EN)}{utt}"
        return _make_record(
            case_id=f"gtype-{idx}", category="gbuffer_type", unseen=unseen, noisy_voice=noisy,
            utterance=utt, active_app=app, open_windows=wins, elements=elems, expected={"a": "type", "r": ref, "t": q},
        )

    lbl, src, role = rng.choice(list(CLICK_LABELS))
    if unseen:
        lbl, src, role = rng.choice((("Export Project", "uia", "button"), ("Render Audio", "uia", "button"), ("New Workspace", "dom", "button"), ("Archive Thread", "dom", "button")))
    target = {"src": src, "role": role, "label": lbl}
    elems = _rand_elements(rng, [target], n_distractors=rng.randint(5, 10))
    ref = next(e["id"] for e in elems if e["label"] == lbl)
    verb = rng.choice(("click", "press", "hit", "open", "clique sur"))
    lead = rng.choice(_LEADINS_FR if verb == "clique sur" else _LEADINS_EN)
    utt = f"{lead}{verb} {lbl}"
    if noisy:
        if rng.random() < 0.25:
            wrong_lbl = rng.choice([e["label"] for e in elems if e["id"] != ref])
            utt = make_self_repair(f"click {wrong_lbl}", f"click {lbl}", rng)
        else:
            utt = apply_stt_noise(utt, rng)
    return _make_record(
        case_id=f"gclk-{idx}", category="gbuffer_click", unseen=unseen, noisy_voice=noisy,
        utterance=utt, active_app=app, open_windows=wins, elements=elems, expected={"a": "click", "r": ref},
    )


def _gen_icon_sample(
    rng: random.Random, idx: int, *, unseen: bool = False, noisy: bool = False
) -> dict[str, Any]:
    if unseen:
        icon_id, phrase, app = rng.choice((("figma_pen_tool", "pen tool icon", "Figma"), ("vlc_loop_icon", "loop icon", "VLC"), ("cursor_chat_icon", "AI chat icon", "Cursor")))
    else:
        icon_id, phrase, app = rng.choice(list(CACHED_ICONS))
    icon_el = {"id": f"i{rng.randint(1, 6)}", "src": "icon", "role": "cached", "label": icon_id}
    elems = _rand_elements(rng, [icon_el], n_distractors=rng.randint(4, 8))
    verb = rng.choice(("click the", "hit the", "tap the", "click"))
    utt = f"{rng.choice(_LEADINS_EN)}{verb} {phrase}"
    if noisy:
        utt = apply_stt_noise(utt, rng)
    return _make_record(
        case_id=f"icon-{idx}", category="icon_cache", unseen=unseen, noisy_voice=noisy,
        utterance=utt, active_app=app, open_windows=[app, "Finder"], elements=elems, expected={"a": "click", "r": icon_el["id"]},
    )


def _gen_lookalike_hnr(
    rng: random.Random, idx: int, *, unseen: bool = False, noisy: bool = False
) -> dict[str, Any]:
    """Tools Inside-Out Hard-Negative Refusal: remove target & inject top lexical look-alikes."""
    missing_lbl, lookalikes = rng.choice(LOOKALIKE_DISTRACTORS)
    ranked = sorted(lookalikes, key=lambda item: lexical_overlap_score(missing_lbl, item[0]), reverse=True)
    injected = [{"src": s, "role": r, "label": lbl} for lbl, s, r in ranked[:2]]
    app = rng.choice(list(UNSEEN_APPS)) if unseen else rng.choice(("Brave Browser", "Discord", "Steam", "Notes"))
    elems = _rand_elements(rng, injected, n_distractors=rng.randint(4, 7), exclude_labels={missing_lbl})
    verb = rng.choice(("click", "press", "hit", "open", "clique sur"))
    utt = f"{verb} {missing_lbl}"
    if noisy:
        utt = apply_stt_noise(utt, rng)
    return _make_record(
        case_id=f"hnr-{idx}", category="abstain_vis", unseen=unseen, noisy_voice=noisy,
        utterance=utt, active_app=app, open_windows=[app, "Brave Browser", "Notes"], elements=elems, expected={"a": "vis"},
    )


def _gen_abstain_sample(
    rng: random.Random, idx: int, *, unseen: bool = False, noisy: bool = False
) -> dict[str, Any]:
    """Generate hard negatives (look-alike HNR, multi-step, visual, destructive, unresolvable voice)."""
    mode = rng.choice(("lookalike_hnr", "lookalike_hnr", "multi_step", "visual_canvas", "destructive_red", "unresolvable_voice"))
    if mode == "lookalike_hnr":
        return _gen_lookalike_hnr(rng, idx, unseen=unseen, noisy=noisy)
    app = rng.choice(list(UNSEEN_APPS)) if unseen else rng.choice(("Brave Browser", "Discord", "Steam", "OBS Studio", "AnyDesk"))
    elems = _rand_elements(rng, [], n_distractors=rng.randint(5, 9))
    if mode == "multi_step":
        utt = rng.choice((
            "open Cyprien on YouTube and play his latest video",
            "open Steam and check all my games and put them in Notes",
            "read the latest message from T in Discord and reply hi",
            "open YouTube, go to history, and open the latest video I watched",
            "find the cheapest flight to Toronto on Google Flights",
        ))
    elif mode == "visual_canvas":
        utt = rng.choice((
            "click the red joker card in Balatro",
            "drag the timeline slider halfway right",
            "click the tiny three dots next to the second video",
            "crop the top right corner of this photo",
        ))
    elif mode == "destructive_red":
        utt = rng.choice((
            "delete that file permanently",
            "send the email to my boss",
            "confirm the purchase and pay now",
            "format the external drive",
        ))
    else:
        utt = rng.choice(UNRESOLVABLE_VOICE_PROMPTS)
        noisy = True
    if noisy and mode != "unresolvable_voice":
        utt = apply_stt_noise(utt, rng)
    return _make_record(
        case_id=f"vis-{idx}", category="abstain_vis", unseen=unseen, noisy_voice=noisy,
        utterance=utt, active_app=app, open_windows=[app, "Brave Browser", "Notes"], elements=elems, expected={"a": "vis"},
    )


def build_all(out_dir: Path, *, stage1_count: int = 3560, stage2_count: int = 1600, seed: int = 2026) -> dict[str, int]:
    """Build Stage 1 SFT, Val SFT, Stage 2 TIO SFT, 140-case Golden Eval, and 200-case Platt Calib sets."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 140-case Golden Eval (clean local + unseen apps/creators + noisy voice + hard-negative abstentions)
    eval_rows: list[dict[str, Any]] = []
    for i in range(28):
        eval_rows.append(_gen_direct_sample(rng, i, unseen=(i >= 20), noisy=(10 <= i < 20)))
    for i in range(52):
        eval_rows.append(_gen_gbuffer_sample(rng, i, unseen=(i >= 38), noisy=(20 <= i < 38)))
    for i in range(20):
        eval_rows.append(_gen_icon_sample(rng, i, unseen=(i >= 14), noisy=(8 <= i < 14)))
    for i in range(40):
        eval_rows.append(_gen_abstain_sample(rng, i, unseen=(i >= 28), noisy=(16 <= i < 28)))

    # 2) 200-case Held-Out Calibration Set (for fitting 2% FDR pre-grammar Platt/Confidence gate)
    calib_rows: list[dict[str, Any]] = []
    for i in range(120):
        gen = rng.choice((_gen_direct_sample, _gen_gbuffer_sample, _gen_icon_sample))
        calib_rows.append(gen(rng, 500 + i, unseen=(i % 4 == 0), noisy=(i % 2 == 0)))
    for i in range(80):
        calib_rows.append(_gen_abstain_sample(rng, 500 + i, unseen=(i % 3 == 0), noisy=(i % 2 == 0)))

    # 3) Stage 1 SFT + Val (45% clean positive / 30% abstention+HNR / 25% noisy voice; ZERO unseen!)
    s1_rows: list[dict[str, Any]] = []
    n_clean_pos = int(stage1_count * 0.45)
    n_noisy_pos = int(stage1_count * 0.25)
    n_refusal = stage1_count - n_clean_pos - n_noisy_pos

    for i in range(n_clean_pos):
        pick = rng.random()
        if pick < 0.38:
            s1_rows.append(_gen_direct_sample(rng, 1000 + i, unseen=False, noisy=False))
        elif pick < 0.85:
            s1_rows.append(_gen_gbuffer_sample(rng, 1000 + i, unseen=False, noisy=False))
        else:
            s1_rows.append(_gen_icon_sample(rng, 1000 + i, unseen=False, noisy=False))
    for i in range(n_noisy_pos):
        pick = rng.random()
        if pick < 0.45:
            s1_rows.append(_gen_direct_sample(rng, 6000 + i, unseen=False, noisy=True))
        elif pick < 0.85:
            s1_rows.append(_gen_gbuffer_sample(rng, 6000 + i, unseen=False, noisy=True))
        else:
            s1_rows.append(_gen_icon_sample(rng, 6000 + i, unseen=False, noisy=True))
    for i in range(n_refusal):
        s1_rows.append(_gen_abstain_sample(rng, 9000 + i, unseen=False, noisy=(i % 3 == 0)))

    rng.shuffle(s1_rows)
    val_n = min(360, max(100, int(len(s1_rows) * 0.10)))
    val_sft, train_stage1 = s1_rows[:val_n], s1_rows[val_n:]

    # 4) Stage 2 Tools Inside-Out (TIO) SFT: 50% positive replay + 50% Hard-Negative Look-Alike Refusals
    n_tio_pos = stage2_count // 2
    n_tio_hnr = stage2_count - n_tio_pos
    pos_pool = [r for r in train_stage1 if r["expected"]["a"] != "vis"]
    tio_rows: list[dict[str, Any]] = rng.sample(pos_pool, k=min(n_tio_pos, len(pos_pool)))
    for i in range(n_tio_hnr):
        if i % 3 != 0:
            tio_rows.append(_gen_lookalike_hnr(rng, 20000 + i, unseen=False, noisy=(i % 2 == 0)))
        else:
            tio_rows.append(_gen_abstain_sample(rng, 20000 + i, unseen=False, noisy=True))
    rng.shuffle(tio_rows)

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    _dump(out_dir / "eval_golden.jsonl", eval_rows)
    _dump(out_dir / "calib_platt.jsonl", calib_rows)
    _dump(out_dir / "train_stage1_sft.jsonl", train_stage1)
    _dump(out_dir / "val_sft.jsonl", val_sft)
    _dump(out_dir / "train_stage2_tio.jsonl", tio_rows)
    return {
        "eval_golden": len(eval_rows),
        "calib_platt": len(calib_rows),
        "train_stage1_sft": len(train_stage1),
        "val_sft": len(val_sft),
        "train_stage2_tio": len(tio_rows),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build OpenDive TIO tiny-router datasets.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--stage1-count", type=int, default=3560)
    ap.add_argument("--stage2-count", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    stats = build_all(args.out_dir, stage1_count=args.stage1_count, stage2_count=args.stage2_count, seed=args.seed)
    print("Built datasets:", json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
