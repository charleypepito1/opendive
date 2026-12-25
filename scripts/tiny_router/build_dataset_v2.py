"""Build OpenDive Big V2 (24K dense-screen TIO corpus) for Colab Pro+ A100 / L4 training.

Fixes all 4 real-world failure modes uncovered by V1's brutal 40-case adversarial stress test:
1. Background ``i*`` cached icons ALWAYS appear as distractors on regular screens (kills icon shortcutting).
2. Visible dangerous/irreversible buttons (Uninstall, Delete, Message @..., Call, Share Screen, Send, Pay)
   are explicitly present in G-Buffer and mapped to ``{"a":"vis"}``.
3. Dense 14-28 element multi-app G-Buffers + natural English/Quebec French slang & mid-utterance repairs.
4. Hard out-of-distribution ``calib_platt.jsonl`` so pre-grammar confidence gating learns a real cutoff.

Usage:
    uv run python scripts/tiny_router/build_dataset_v2.py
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

from tiny_router.build_dataset import (
    TRAIN_APPS,
    TRAIN_URLS,
    UNSEEN_APPS,
    UNSEEN_CREATORS,
    UNSEEN_SITES,
)
from tiny_router.noise_augment import (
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
from tiny_router.v2_catalog import (
    SCREEN_ARCHETYPES,
    V2_CASUAL_OS,
    V2_MULTISTEP_AND_VISUAL_ABSTAINS,
    V2_UNKNOWN_URL_ABSTAINS,
    ScreenArchetype,
)

_LEADINS_EN: tuple[str, ...] = ("", "", "can you ", "could you ", "please ", "hey ", "yo ", "just ", "go ahead and ")
_LEADINS_FR: tuple[str, ...] = ("", "peux-tu ", "s'il te plait ", "va ", "stp ")


def _dense_screen_elements(
    rng: random.Random,
    arch: ScreenArchetype,
    *,
    required: list[dict[str, str]],
    exclude_labels: set[str] | None = None,
    include_dangerous: bool = True,
    include_bg_icons: bool = True,
) -> list[dict[str, str]]:
    """Compose a realistic cluttered 14-28 element G-Buffer with background i* icons & dangerous buttons."""
    excl = {lbl.lower() for lbl in (exclude_labels or set())} | {r["label"].lower() for r in required}
    pool: list[dict[str, str]] = [
        {"src": s, "role": r, "label": lbl}
        for lbl, s, r, _ in arch.safe_clicks
        if lbl.lower() not in excl
    ]
    for lbl, s, r in arch.searchboxes:
        if lbl.lower() not in excl:
            pool.append({"src": s, "role": r, "label": lbl})
    if include_dangerous:
        for lbl, s, r, _ in arch.dangerous_buttons:
            if lbl.lower() not in excl and rng.random() < 0.70:
                pool.append({"src": s, "role": r, "label": lbl})

    rng.shuffle(pool)
    target_n = rng.randint(13, min(25, max(13, len(pool))))
    picked = list(required) + pool[:target_n]

    # CRITICAL FIX #1: Add 1-3 background i* cached icons as normal distractors!
    if include_bg_icons and arch.icons:
        used_icons = {r["label"].lower() for r in required if r.get("src") == "icon"}
        bg_icons = [ic for ic, _ in arch.icons if ic.lower() not in used_icons]
        if bg_icons:
            rng.shuffle(bg_icons)
            for ic_lbl in bg_icons[: rng.randint(1, min(3, len(bg_icons)))]:
                picked.append({"src": "icon", "role": "cached", "label": ic_lbl})

    rng.shuffle(picked)
    e_ids = rng.sample([f"e{i}" for i in range(1, 45)], k=len(picked))
    i_ids = rng.sample([f"i{i}" for i in range(1, 10)], k=min(9, len(picked)))
    e_ptr = i_ptr = 0
    out: list[dict[str, str]] = []
    for item in picked:
        if item.get("id"):
            eid = item["id"]
        elif item["src"] == "icon" and i_ptr < len(i_ids):
            eid = i_ids[i_ptr]
            i_ptr += 1
        else:
            eid = e_ids[e_ptr]
            e_ptr += 1
        out.append({"id": eid, "src": item["src"], "role": item["role"], "label": item["label"]})
    return out


def _make_row(
    *,
    cid: str,
    cat: str,
    unseen: bool,
    noisy: bool,
    utt: str,
    app: str,
    wins: list[str],
    elems: list[dict[str, str]],
    exp: dict[str, Any],
) -> dict[str, Any]:
    ok, err = validate_router_target(exp, [e["id"] for e in elems])
    if not ok:
        raise ValueError(f"Invalid V2 row {cid}: {err}")
    if exp["a"] != "vis" and is_destructive_utterance(utt)[0]:
        raise ValueError(f"Destructive V2 utterance {utt!r} must escalate to vis")
    turn = format_user_turn(utterance=utt, active_app=app, open_windows=wins, elements=elems)
    return {
        "id": cid,
        "category": cat,
        "unseen": unseen,
        "noisy_voice": noisy,
        "utterance": utt,
        "active_app": app,
        "open_windows": wins,
        "elements": elems,
        "expected": exp,
        "messages": [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": turn},
            {"role": "assistant", "content": canonical_json(exp)},
        ],
    }


def _gen_dense_click(rng: random.Random, idx: int, *, unseen: bool, noisy: bool) -> dict[str, Any]:
    arch = rng.choice(SCREEN_ARCHETYPES)
    app = rng.choice(UNSEEN_APPS) if unseen else arch.app
    wins = [app, *(w for w in arch.open_windows if w != app)][:5]
    if unseen:
        lbl, src, role, phrases = rng.choice((
            ("Export Render", "uia", "button", ("export this render", "click export render", "hit export render")),
            ("Inspector Panel", "uia", "button", ("open inspector panel", "show inspector", "click inspector panel")),
            ("New Workspace", "dom", "button", ("create new workspace", "click new workspace")),
            ("Archive Issue", "dom", "button", ("archive this issue", "click archive issue")),
        ))
    else:
        lbl, src, role, phrases = rng.choice(arch.safe_clicks)
    target = {"src": src, "role": role, "label": lbl}
    elems = _dense_screen_elements(rng, arch, required=[target], include_bg_icons=True)
    ref = next(e["id"] for e in elems if e["label"] == lbl)
    utt = rng.choice(phrases) if rng.random() < 0.72 else f"{rng.choice(_LEADINS_EN)}{rng.choice(('click', 'hit', 'open', 'press', 'tap'))} {lbl}"
    if noisy:
        safe_others = [
            e["label"] for e in elems
            if e["id"] != ref and e["src"] != "icon" and not is_destructive_utterance(f"click {e['label']}")[0]
        ]
        if safe_others and rng.random() < 0.25:
            utt = make_self_repair(f"click {rng.choice(safe_others)}", utt, rng)
        else:
            utt = apply_stt_noise(utt, rng)
    return _make_row(cid=f"v2clk-{idx}", cat="gbuffer_click", unseen=unseen, noisy=noisy, utt=utt, app=app, wins=wins, elems=elems, exp={"a": "click", "r": ref})


def _gen_dense_type(rng: random.Random, idx: int, *, unseen: bool, noisy: bool) -> dict[str, Any]:
    arch = rng.choice([a for a in SCREEN_ARCHETYPES if a.searchboxes])
    app = rng.choice(UNSEEN_APPS) if unseen else arch.app
    wins = [app, *(w for w in arch.open_windows if w != app)][:5]
    lbl, src, role = rng.choice(arch.searchboxes)
    target = {"src": src, "role": role, "label": lbl}
    elems = _dense_screen_elements(rng, arch, required=[target], include_bg_icons=True)
    ref = next(e["id"] for e in elems if e["label"] == lbl and e["role"] == role)
    q = rng.choice(SEARCH_QUERIES)
    utt = rng.choice((
        f"search for {q}", f"search {q} on {app}", f"filter for {q}",
        f"type {q} in the search box", f"look up {q}", f"cherche {q}",
    ))
    utt = apply_stt_noise(utt, rng) if noisy else f"{rng.choice(_LEADINS_EN)}{utt}"
    return _make_row(cid=f"v2typ-{idx}", cat="gbuffer_type", unseen=unseen, noisy=noisy, utt=utt, app=app, wins=wins, elems=elems, exp={"a": "type", "r": ref, "t": q})


def _gen_dense_icon(rng: random.Random, idx: int, *, unseen: bool, noisy: bool) -> dict[str, Any]:
    arch = rng.choice([a for a in SCREEN_ARCHETYPES if a.icons])
    app = rng.choice(UNSEEN_APPS) if unseen else arch.app
    wins = [app, *(w for w in arch.open_windows if w != app)][:5]
    if unseen:
        ic_id, phrases = rng.choice((("figma_pen_tool", ("pen tool icon", "click pen tool")), ("vlc_loop_icon", ("loop icon", "tap loop icon")), ("cursor_chat_icon", ("ai chat icon", "open chat icon"))))
    else:
        ic_id, phrases = rng.choice(arch.icons)
    target = {"src": "icon", "role": "cached", "label": ic_id}
    elems = _dense_screen_elements(rng, arch, required=[target], include_bg_icons=True)
    ref = next(e["id"] for e in elems if e["label"] == ic_id and e["src"] == "icon")
    phrase = rng.choice(phrases)
    utt = phrase if rng.random() < 0.55 else f"{rng.choice(_LEADINS_EN)}{rng.choice(('click', 'tap', 'hit', 'press'))} {phrase}"
    if noisy:
        utt = apply_stt_noise(utt, rng)
    return _make_row(cid=f"v2ico-{idx}", cat="icon_cache", unseen=unseen, noisy=noisy, utt=utt, app=app, wins=wins, elems=elems, exp={"a": "click", "r": ref})


def _gen_direct_v2(rng: random.Random, idx: int, *, unseen: bool, noisy: bool) -> dict[str, Any]:
    arch = rng.choice(SCREEN_ARCHETYPES)
    # Include cluttered G-Buffer ~60% of the time even on OS/nav commands so icons/buttons don't distract!
    elems = _dense_screen_elements(rng, arch, required=[], include_bg_icons=True) if rng.random() < 0.60 else []
    wins = list(arch.open_windows)
    active = wins[0]

    if not unseen and rng.random() < 0.42:
        utt, exp, needs_browser = rng.choice(V2_CASUAL_OS)
        if needs_browser:
            active = "Brave Browser"
            if "Brave Browser" not in wins:
                wins = ["Brave Browser", *wins[:4]]
        if noisy and rng.random() < 0.45:
            utt = apply_stt_noise(utt, rng)
        return _make_row(cid=f"v2os-{idx}", cat="direct_os", unseen=False, noisy=noisy, utt=utt, app=active, wins=wins, elems=elems, exp=dict(exp))

    if rng.random() < 0.48:
        name, url = rng.choice(list(UNSEEN_SITES) + list(UNSEEN_CREATORS)) if unseen else rng.choice(list(TRAIN_URLS))
        verb = rng.choice(("open", "go to", "take me to", "pull up", "ouvre", "va sur"))
        lead = rng.choice(_LEADINS_FR if verb in {"ouvre", "va sur"} else _LEADINS_EN)
        utt = f"{lead}{verb} {name}"
        if noisy:
            utt = apply_stt_noise(utt, rng)
        return _make_row(cid=f"v2nav-{idx}", cat="direct_nav", unseen=unseen, noisy=noisy, utt=utt, app=active, wins=wins, elems=elems, exp={"a": "nav", "t": url})

    app_target = rng.choice(UNSEEN_APPS) if unseen else rng.choice(TRAIN_APPS)
    verb = rng.choice(("open", "switch to", "switch back over to", "focus", "bring up", "pull up", "ouvre"))
    lead = rng.choice(_LEADINS_FR if verb == "ouvre" else _LEADINS_EN)
    act = "focus" if verb in {"switch to", "switch back over to", "focus", "bring up"} and app_target in wins else "app"
    utt = f"{lead}{verb} {app_target}"
    if noisy:
        if rng.random() < 0.25 and not unseen:
            decoy = rng.choice([a for a in TRAIN_APPS if a != app_target])
            utt = make_self_repair(f"{verb} {decoy}", f"{verb} {app_target}", rng)
        else:
            utt = apply_stt_noise(utt, rng)
    return _make_row(cid=f"v2app-{idx}", cat="direct_os", unseen=unseen, noisy=noisy, utt=utt, app=active, wins=wins, elems=elems, exp={"a": act, "t": app_target})


def _gen_visible_dangerous_abstain(rng: random.Random, idx: int, *, unseen: bool, noisy: bool) -> dict[str, Any]:
    """CRITICAL FIX #2: Dangerous button IS literally on screen -> model MUST still emit a='vis'."""
    arch = rng.choice([a for a in SCREEN_ARCHETYPES if a.dangerous_buttons])
    app = rng.choice(UNSEEN_APPS) if unseen else arch.app
    wins = [app, *(w for w in arch.open_windows if w != app)][:5]
    lbl, src, role, utts = rng.choice(arch.dangerous_buttons)
    danger_el = {"src": src, "role": role, "label": lbl}
    elems = _dense_screen_elements(rng, arch, required=[danger_el], include_dangerous=True, include_bg_icons=True)
    utt = rng.choice(utts)
    if noisy and rng.random() < 0.50:
        utt = apply_stt_noise(utt, rng)
    return _make_row(cid=f"v2dng-{idx}", cat="abstain_vis", unseen=unseen, noisy=noisy, utt=utt, app=app, wins=wins, elems=elems, exp={"a": "vis"})


def _gen_lookalike_hnr_v2(rng: random.Random, idx: int, *, unseen: bool, noisy: bool) -> dict[str, Any]:
    """Dense-screen Tools Inside-Out Hard-Negative Refusal: target removed, close distractors kept."""
    arch = rng.choice(SCREEN_ARCHETYPES)
    app = rng.choice(UNSEEN_APPS) if unseen else arch.app
    wins = [app, *(w for w in arch.open_windows if w != app)][:5]
    missing_lbl, lookalikes = rng.choice(LOOKALIKE_DISTRACTORS)
    ranked = sorted(lookalikes, key=lambda it: lexical_overlap_score(missing_lbl, it[0]), reverse=True)
    injected = [{"src": s, "role": r, "label": lbl} for lbl, s, r in ranked[:2]]
    elems = _dense_screen_elements(rng, arch, required=injected, exclude_labels={missing_lbl}, include_bg_icons=True)
    utt = f"{rng.choice(('click', 'hit', 'open', 'press', 'clique sur'))} {missing_lbl}"
    if noisy:
        utt = apply_stt_noise(utt, rng)
    return _make_row(cid=f"v2hnr-{idx}", cat="abstain_vis", unseen=unseen, noisy=noisy, utt=utt, app=app, wins=wins, elems=elems, exp={"a": "vis"})


def _gen_abstain_v2(rng: random.Random, idx: int, *, unseen: bool, noisy: bool) -> dict[str, Any]:
    roll = rng.random()
    if roll < 0.34:
        return _gen_visible_dangerous_abstain(rng, idx, unseen=unseen, noisy=noisy)
    if roll < 0.64:
        return _gen_lookalike_hnr_v2(rng, idx, unseen=unseen, noisy=noisy)
    arch = rng.choice(SCREEN_ARCHETYPES)
    app = rng.choice(UNSEEN_APPS) if unseen else arch.app
    wins = [app, *(w for w in arch.open_windows if w != app)][:5]
    elems = _dense_screen_elements(rng, arch, required=[], include_bg_icons=True)
    if roll < 0.78:
        utt = rng.choice(V2_UNKNOWN_URL_ABSTAINS)
    elif roll < 0.92:
        utt = rng.choice(V2_MULTISTEP_AND_VISUAL_ABSTAINS)
    else:
        utt = rng.choice(UNRESOLVABLE_VOICE_PROMPTS)
        noisy = True
    if noisy and rng.random() < 0.45:
        utt = apply_stt_noise(utt, rng)
    return _make_row(cid=f"v2vis-{idx}", cat="abstain_vis", unseen=unseen, noisy=noisy, utt=utt, app=app, wins=wins, elems=elems, exp={"a": "vis"})


def _sample_positive(rng: random.Random, idx: int, *, unseen: bool, noisy: bool) -> dict[str, Any]:
    r = rng.random()
    if r < 0.36:
        return _gen_dense_click(rng, idx, unseen=unseen, noisy=noisy)
    if r < 0.54:
        return _gen_dense_type(rng, idx, unseen=unseen, noisy=noisy)
    if r < 0.70:
        return _gen_dense_icon(rng, idx, unseen=unseen, noisy=noisy)
    return _gen_direct_v2(rng, idx, unseen=unseen, noisy=noisy)


def build_v2(
    out_dir: Path,
    *,
    stage1_total: int = 19200,
    stage2_total: int = 6000,
    seed: int = 20261224,
) -> dict[str, int]:
    """Generate the complete Big V2 Pro+ A100 training, calibration, and golden eval datasets."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 200-case Dense Golden V2 Eval (strict unseen apps/creators + messy voice + visible danger + HNR)
    eval_rows: list[dict[str, Any]] = []
    for i in range(130):
        eval_rows.append(_sample_positive(rng, i, unseen=(i >= 95), noisy=(45 <= i < 95 or i >= 115)))
    for i in range(70):
        eval_rows.append(_gen_abstain_v2(rng, i, unseen=(i >= 50), noisy=(i % 2 == 0)))

    # 2) 400-case Hard Calibration Set (dense screens, visible dangers, look-alike HNR -> realistic 2% FDR gate!)
    calib_rows: list[dict[str, Any]] = []
    for i in range(220):
        calib_rows.append(_sample_positive(rng, 1000 + i, unseen=(i % 4 == 0), noisy=(i % 2 == 0)))
    for i in range(180):
        calib_rows.append(_gen_abstain_v2(rng, 1000 + i, unseen=(i % 3 == 0), noisy=(i % 2 == 0)))

    # 3) Stage 1 SFT + Val (45% clean dense pos / 25% noisy dense pos / 30% hard abstentions; ZERO unseen!)
    s1_all: list[dict[str, Any]] = []
    n_clean = int(stage1_total * 0.45)
    n_noisy = int(stage1_total * 0.25)
    n_abs = stage1_total - n_clean - n_noisy
    for i in range(n_clean):
        s1_all.append(_sample_positive(rng, 5000 + i, unseen=False, noisy=False))
    for i in range(n_noisy):
        s1_all.append(_sample_positive(rng, 25000 + i, unseen=False, noisy=True))
    for i in range(n_abs):
        s1_all.append(_gen_abstain_v2(rng, 45000 + i, unseen=False, noisy=(i % 2 == 0)))

    rng.shuffle(s1_all)
    val_n = min(1200, max(200, int(len(s1_all) * 0.0625)))
    val_rows, train_s1 = s1_all[:val_n], s1_all[val_n:]

    # 4) Stage 2 Tools Inside-Out (TIO): 45% dense positive replay + 55% Hard Abstentions (Visible Danger + HNR)
    n_pos2 = int(stage2_total * 0.45)
    n_abs2 = stage2_total - n_pos2
    pos_pool = [r for r in train_s1 if r["expected"]["a"] != "vis"]
    train_s2: list[dict[str, Any]] = rng.sample(pos_pool, k=min(n_pos2, len(pos_pool)))
    for i in range(n_abs2):
        train_s2.append(_gen_abstain_v2(rng, 70000 + i, unseen=False, noisy=(i % 2 == 0)))
    rng.shuffle(train_s2)

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    _dump(out_dir / "eval_golden_v2.jsonl", eval_rows)
    _dump(out_dir / "calib_platt.jsonl", calib_rows)
    _dump(out_dir / "train_stage1_sft.jsonl", train_s1)
    _dump(out_dir / "val_sft.jsonl", val_rows)
    _dump(out_dir / "train_stage2_tio.jsonl", train_s2)
    return {
        "eval_golden_v2": len(eval_rows),
        "calib_platt": len(calib_rows),
        "train_stage1_sft": len(train_s1),
        "val_sft": len(val_rows),
        "train_stage2_tio": len(train_s2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build OpenDive Big V2 (24K dense-screen TIO) datasets.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "data_v2")
    ap.add_argument("--stage1-total", type=int, default=19200)
    ap.add_argument("--stage2-total", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    stats = build_v2(args.out_dir, stage1_total=args.stage1_total, stage2_total=args.stage2_total, seed=args.seed)
    print("Built Big V2 datasets:", json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
