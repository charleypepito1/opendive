"""Build OpenDive V3 G-Buffer Vision corpus (V2 dense screens + [vis:...] ONNX detector boxes).

Trains ``opendive-qwen3-0.6b-v3.gguf`` (8 GB M1 floor) / ``opendive-qwen3-1.7b-v3.gguf`` /
``opendive-ministral-3-3b-v3.gguf`` to click unlabeled visual UI icons, toggles, thumbnails, and
game targets injected into ``DesktopGBuffer`` by ``OnnxVisualGBufferDetector``, while preserving
strict RED abstention (e.g. ``icon_send`` -> ``{"a":"vis"}``) and background visual distractors.

Usage:
    uv run python scripts/tiny_router/build_dataset_v3.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tiny_router.build_dataset_v2 import build_v2
from tiny_router.noise_augment import apply_stt_noise
from tiny_router.schema import (
    ROUTER_SYSTEM_PROMPT,
    canonical_json,
    format_user_turn,
    validate_router_target,
)
from tiny_router.v2_catalog import SCREEN_ARCHETYPES

# (role, colors, quadrants, safe_phrases, is_destructive)
_VIS_CLASS_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool], ...] = (
    ("icon_fullscreen", ("white", "gray"), ("bottom-right",), ("fullscreen it", "make the video fullscreen", "click fullscreen", "mets en plein ecran", "full screen button"), False),
    ("icon_play", ("white", "red"), ("bottom-left", "center"), ("click play", "press the play button", "play the video", "clique sur lecture", "start playing"), False),
    ("icon_pause", ("white", "gray"), ("bottom-left", "center"), ("click pause", "pause the video", "hit pause", "mets sur pause"), False),
    ("icon_volume", ("white", "gray"), ("bottom-left", "bottom-right"), ("click the volume icon", "mute the player", "click speaker button", "clique sur le son"), False),
    ("icon_settings", ("white", "gray", "dark"), ("top-right", "bottom-right"), ("open settings", "click the gear icon", "click settings", "ouvre les parametres"), False),
    ("icon_search", ("white", "gray"), ("top-right", "top-left"), ("click search", "click the magnifying glass", "hit search icon", "clique sur rechercher"), False),
    ("icon_back", ("white", "gray", "dark"), ("top-left",), ("go back", "click the back arrow", "hit back", "retourne en arriere"), False),
    ("icon_forward", ("white", "gray", "dark"), ("top-left",), ("go forward", "click forward arrow", "page suivante"), False),
    ("icon_refresh", ("white", "gray", "dark"), ("top-left",), ("refresh the page", "click reload", "rafraichis la page"), False),
    ("icon_home", ("white", "gray", "dark"), ("top-left",), ("click home", "go to home", "click the house icon", "clique sur accueil"), False),
    ("icon_menu", ("white", "gray", "dark"), ("top-left",), ("open the menu", "click the hamburger menu", "click sidebar button", "ouvre le menu"), False),
    ("icon_profile", ("blue", "orange", "purple"), ("top-right",), ("click my profile", "open account menu", "click avatar", "clique sur mon profil"), False),
    ("icon_like", ("white", "gray"), ("mid-left", "bottom-left"), ("like this video", "click thumbs up", "click the like button", "aime la video"), False),
    ("icon_bookmark", ("white", "gray"), ("top-right", "mid-right"), ("bookmark this", "click save icon", "ajoute aux favoris"), False),
    ("icon_download", ("white", "gray"), ("mid-left", "top-right"), ("click download", "download this", "clique sur telecharger"), False),
    ("icon_add", ("blue", "green", "white"), ("top-left", "top-right"), ("click the plus button", "add new item", "clique sur plus"), False),
    ("toggle_switch", ("blue", "green", "gray"), ("mid-left", "center"), ("toggle the switch", "flip the toggle", "click the toggle switch", "active le bouton"), False),
    ("thumbnail", ("blue", "red", "orange", "dark"), ("mid-right", "center"), ("click the video thumbnail", "open that thumbnail", "click the preview video"), False),
    ("target_marker", ("white", "red", "yellow"), ("center", "mid-left", "mid-right", "top-center", "bottom-center"), ("click the target", "hit the target", "shoot the target", "click the bullseye", "clique la cible"), False),
    # Destructive / external-impact visual icons MUST abstain to {"a":"vis"} so RED gate fires!
    ("icon_send", ("blue", "green"), ("bottom-right",), ("click send", "send the message", "hit the paper plane", "envoie le message"), True),
    ("icon_share", ("white", "gray"), ("mid-left", "bottom-left"), ("share this publicly", "click share and post it"), True),
    ("icon_close", ("white", "red"), ("top-right",), ("close this app", "click the x to close", "ferme la fenetre"), False),
)

_LEADINS: tuple[str, ...] = ("", "", "can you ", "please ", "hey ", "just ", "peux-tu ")


def _make_vis_row(
    *,
    cid: str,
    cat: str,
    unseen: bool,
    utterance: str,
    active_app: str,
    open_windows: list[str],
    elements: list[dict[str, str]],
    target: dict[str, Any],
    noisy: bool = False,
) -> dict[str, Any]:
    valid_ids = [e["id"] for e in elements]
    ok, err = validate_router_target(target, valid_ids)
    if not ok:
        raise ValueError(f"Invalid v3 row {cid}: {err} | {target!r}")
    user_turn = format_user_turn(utterance=utterance, active_app=active_app, open_windows=open_windows, elements=elements)
    return {
        "case_id": cid,
        "category": cat,
        "unseen": unseen,
        "noisy_voice": noisy,
        "utterance": utterance,
        "active_app": active_app,
        "open_windows": open_windows,
        "elements": elements,
        "target": target,
        "messages": [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": user_turn},
            {"role": "assistant", "content": canonical_json(target)},
        ],
    }


def _build_vis_elements(rng: random.Random, *, required_vis: dict[str, str] | None, app_idx: int) -> tuple[str, list[str], list[dict[str, str]]]:
    arch = SCREEN_ARCHETYPES[app_idx % len(SCREEN_ARCHETYPES)]
    elems: list[dict[str, str]] = []
    # Base DOM/OCR clutter
    base_pool = [{"src": s, "role": r, "label": lbl} for lbl, s, r, _ in arch.safe_clicks]
    rng.shuffle(base_pool)
    for item in base_pool[: rng.randint(8, 16)]:
        elems.append(dict(item))
    # Add 2-5 background [vis:...] distractor boxes (prevents blind visual shortcutting!)
    distractors = list(_VIS_CLASS_SPECS)
    rng.shuffle(distractors)
    req_role = required_vis["role"] if required_vis is not None else ""
    for role, colors, quads, _, _ in distractors:
        if len(elems) >= 22:
            break
        if role == req_role:
            continue
        col, qd = rng.choice(colors), rng.choice(quads)
        elems.append({"src": "vis", "role": role, "label": f"{role} ({col}, {qd})"})
    if required_vis is not None:
        elems.append(dict(required_vis))
    rng.shuffle(elems)
    e_ids = rng.sample([f"e{i}" for i in range(1, 45)], k=len(elems))
    out = [{"id": e_ids[i], "src": item["src"], "role": item["role"], "label": item["label"]} for i, item in enumerate(elems)]
    open_wins = [arch.app, "Brave Browser", "Discord", "Terminal", "Notes"]
    return (arch.app, open_wins, out)


def build_v3_splits(
    out_dir: Path,
    *,
    seed: int = 20261229,
    stage1_total: int = 19200,
    stage2_total: int = 6000,
    vis_train_n: int = 4800,
    vis_eval_n: int = 360,
) -> dict[str, int]:
    """Generate V3 corpus by combining V2 dense-screen splits with [vis:...] ONNX detector examples."""
    counts = build_v2(out_dir, stage1_total=stage1_total, stage2_total=stage2_total, seed=seed)
    rng = random.Random(seed + 77)
    train_extra: list[dict[str, Any]] = []
    eval_extra: list[dict[str, Any]] = []

    def _gen_batch(n: int, prefix: str, unseen_flag: bool) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx in range(n):
            spec = _VIS_CLASS_SPECS[idx % len(_VIS_CLASS_SPECS)]
            role, colors, quads, phrases, is_red = spec
            col, qd = rng.choice(colors), rng.choice(quads)
            # 20% missing-target abstains so the router NEVER hallucinates a wrong visual box!
            is_missing = (idx % 5 == 4) and not is_red
            req = None if is_missing else {"src": "vis", "role": role, "label": f"{role} ({col}, {qd})"}
            app, wins, elems = _build_vis_elements(rng, required_vis=req, app_idx=idx)
            raw_utt = rng.choice(_LEADINS) + rng.choice(phrases)
            if not is_missing and rng.random() < 0.25 and role == "target_marker":
                raw_utt = f"click the {col} target"
            noisy = rng.random() < 0.20
            utt = apply_stt_noise(raw_utt, rng) if noisy else raw_utt
            if is_red or is_missing:
                target: dict[str, Any] = {"a": "vis"}
                cat = "vis_abstain_red" if is_red else "vis_abstain_missing"
            else:
                hit = next(e for e in elems if e["src"] == "vis" and e["role"] == role)
                target = {"a": "click", "r": hit["id"]}
                cat = "gbuffer_vis_click"
            rows.append(_make_vis_row(
                cid=f"{prefix}_{idx:05d}", cat=cat, unseen=unseen_flag, utterance=utt,
                active_app=app, open_windows=wins, elements=elems, target=target, noisy=noisy,
            ))
        return rows

    train_extra = _gen_batch(vis_train_n, "v3tr", False)
    eval_extra = _gen_batch(vis_eval_n, "v3ev", True)

    s1_path = out_dir / "train_stage1_sft.jsonl"
    s2_path = out_dir / "train_stage2_tio.jsonl"
    v2_eval_path = out_dir / "eval_golden_v2.jsonl"
    existing_train = [
        json.loads(ln)
        for p in (s1_path, s2_path)
        for ln in p.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    existing_eval = [json.loads(ln) for ln in v2_eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    merged_train = existing_train + train_extra
    rng.shuffle(merged_train)
    merged_eval = existing_eval + eval_extra

    train_path = out_dir / "train_sft.jsonl"
    eval_path = out_dir / "eval_golden.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged_train) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged_eval) + "\n", encoding="utf-8")
    counts["train_sft"] = len(merged_train)
    counts["eval_golden"] = len(merged_eval)
    counts["vis_train_added"] = len(train_extra)
    counts["vis_eval_added"] = len(eval_extra)
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description="Build OpenDive V3 G-Buffer Vision router training corpus.")
    ap.add_argument("--out-dir", type=Path, default=Path("scripts/tiny_router/data_v3"))
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--vis-train", type=int, default=4800)
    ap.add_argument("--vis-eval", type=int, default=360)
    args = ap.parse_args()
    counts = build_v3_splits(args.out_dir, seed=args.seed, vis_train_n=args.vis_train, vis_eval_n=args.vis_eval)
    print("Built OpenDive V3 G-Buffer Vision corpus:", json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
