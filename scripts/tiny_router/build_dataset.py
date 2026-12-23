"""Generate & machine-validate OpenDive's tiny-router SFT, DPO, and 100-case golden eval datasets.

Usage:
    uv run python scripts/tiny_router/build_dataset.py
    uv run python scripts/tiny_router/build_dataset.py --out-dir scripts/tiny_router/data --count 3600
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

from tiny_router.schema import (
    ROUTER_SYSTEM_PROMPT,
    canonical_json,
    format_user_turn,
    validate_router_target,
)

# Strictly held-out apps/sites/creators NEVER used in training (tests true generalization!).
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

_CLICK_LABELS: tuple[tuple[str, str, str], ...] = (
    ("History", "dom", "link"),
    ("Subscriptions", "dom", "link"),
    ("Watch later", "dom", "link"),
    ("Subscribe", "dom", "button"),
    ("Like", "dom", "button"),
    ("Share", "dom", "button"),
    ("Play", "ocr", "text"),
    ("Pause", "ocr", "text"),
    ("Settings", "uia", "button"),
    ("Downloads", "dom", "link"),
    ("Library", "ocr", "text"),
    ("Store", "ocr", "text"),
    ("Home", "dom", "link"),
    ("Shorts", "dom", "link"),
    ("Notifications", "dom", "button"),
    ("New note", "uia", "button"),
    ("Connect", "ocr", "text"),
    ("Reload", "uia", "button"),
    ("Back", "uia", "button"),
    ("Skip Ads", "dom", "button"),
)
_SEARCH_QUERIES: tuple[str, ...] = (
    "balatro tips", "cyprien", "lofi hip hop", "rust tutorial", "elden ring build",
    "weather montreal", "macbook battery", "obsidian sync", "minecraft shaders", "jazz piano",
)
_CACHED_ICONS: tuple[tuple[str, str, str], ...] = (
    ("youtube_home_logo", "YouTube logo", "Brave Browser"),
    ("search_magnifying_glass", "search icon", "Brave Browser"),
    ("settings_gear", "settings gear", "Discord"),
    ("mute_mic_icon", "mute mic icon", "Discord"),
    ("deafen_headset_icon", "deafen icon", "Discord"),
    ("steam_play_green", "Play button", "Steam"),
    ("close_modal_x", "close popup X", "Brave Browser"),
    ("fullscreen_icon", "fullscreen button", "Brave Browser"),
)


def _rand_elements(rng: random.Random, required: list[dict[str, str]], *, n_distractors: int = 8) -> list[dict[str, str]]:
    pool = [
        {"src": s, "role": r, "label": lbl}
        for lbl, s, r in _CLICK_LABELS
        if all(lbl.lower() != req["label"].lower() for req in required)
    ]
    rng.shuffle(pool)
    picked = list(required) + pool[:n_distractors]
    rng.shuffle(picked)
    ids = rng.sample([f"e{i}" for i in range(1, 45)], k=len(picked))
    out: list[dict[str, str]] = []
    for eid, item in zip(ids, picked, strict=True):
        out.append({"id": item.get("id") or eid, "src": item["src"], "role": item["role"], "label": item["label"]})
    return out


def _make_record(
    *, case_id: str, category: str, unseen: bool, utterance: str, active_app: str,
    open_windows: list[str], elements: list[dict[str, str]], expected: dict[str, Any],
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


def _gen_direct_sample(rng: random.Random, idx: int, *, unseen: bool = False) -> dict[str, Any]:
    kind = rng.choice(("nav", "app", "scroll", "vol", "media", "tab"))
    wins = rng.sample(list(TRAIN_APPS), k=4)
    active = wins[0]
    if kind == "nav":
        name, url = rng.choice(list(UNSEEN_SITES) + list(UNSEEN_CREATORS)) if unseen else rng.choice(list(TRAIN_URLS))
        verb = rng.choice(("open", "go to", "take me to", "ouvre", "va sur"))
        lead = rng.choice(_LEADINS_FR if verb in {"ouvre", "va sur"} else _LEADINS_EN)
        utt = f"{lead}{verb} {name}"
        return _make_record(case_id=f"nav-{idx}", category="direct_nav", unseen=unseen, utterance=utt, active_app=active, open_windows=wins, elements=[], expected={"a": "nav", "t": url})
    if kind == "app":
        app = rng.choice(list(UNSEEN_APPS)) if unseen else rng.choice(list(TRAIN_APPS))
        verb = rng.choice(("open", "switch to", "focus", "bring up", "ouvre"))
        lead = rng.choice(_LEADINS_FR if verb == "ouvre" else _LEADINS_EN)
        act = "focus" if verb in {"switch to", "focus", "bring up"} and app in wins else "app"
        return _make_record(case_id=f"app-{idx}", category="direct_os", unseen=unseen, utterance=f"{lead}{verb} {app}", active_app=active, open_windows=wins, elements=[], expected={"a": act, "t": app})
    if kind == "scroll":
        direction = rng.choice(("down", "up", "top", "bottom"))
        phrase = {
            "down": rng.choice(("scroll down", "go down", "descends")),
            "up": rng.choice(("scroll up", "go back up", "remonte")),
            "top": "scroll to the top",
            "bottom": "scroll to the bottom",
        }[direction]
        return _make_record(case_id=f"scr-{idx}", category="direct_os", unseen=unseen, utterance=f"{rng.choice(_LEADINS_EN)}{phrase}", active_app=active, open_windows=wins, elements=[], expected={"a": "scroll", "d": direction})
    if kind == "vol":
        cmd, phrase = rng.choice((("mute", "mute the sound"), ("unmute", "unmute"), ("up", "turn the volume up"), ("down", "turn it down a bit")))
        return _make_record(case_id=f"vol-{idx}", category="direct_os", unseen=unseen, utterance=f"{rng.choice(_LEADINS_EN)}{phrase}", active_app=active, open_windows=wins, elements=[], expected={"a": "vol", "d": cmd})
    if kind == "media":
        cmd, phrase = rng.choice((("play_pause", "pause the video"), ("play_pause", "resume playback"), ("next", "next song"), ("prev", "previous track")))
        return _make_record(case_id=f"med-{idx}", category="direct_os", unseen=unseen, utterance=f"{rng.choice(_LEADINS_EN)}{phrase}", active_app=active, open_windows=wins, elements=[], expected={"a": "media", "d": cmd})
    tab_cmd, phrase = rng.choice((("close_tab", "close this tab"), ("new_tab", "open a new tab"), ("close_other", "close all other tabs")))
    return _make_record(case_id=f"tab-{idx}", category="direct_os", unseen=unseen, utterance=f"{rng.choice(_LEADINS_EN)}{phrase}", active_app="Brave Browser", open_windows=wins, elements=[], expected={"a": tab_cmd})


def _gen_gbuffer_sample(rng: random.Random, idx: int, *, unseen: bool = False) -> dict[str, Any]:
    app = rng.choice(list(UNSEEN_APPS)) if unseen else rng.choice(("Brave Browser", "Discord", "Steam", "Notes", "Spotify"))
    wins = [app, "Finder", "Notes", "Brave Browser"]
    if rng.random() < 0.35:
        q = rng.choice(list(_SEARCH_QUERIES))
        search_el = {"src": rng.choice(("dom", "uia")), "role": rng.choice(("searchbox", "textbox")), "label": rng.choice(("Search", "Search YouTube", "Search bar", "Filter"))}
        elems = _rand_elements(rng, [search_el], n_distractors=rng.randint(5, 11))
        ref = next(e["id"] for e in elems if e["label"] == search_el["label"] and e["role"] == search_el["role"])
        utt = rng.choice((f"search for {q}", f"type {q} in the search bar", f"look up {q}", f"cherche {q}"))
        return _make_record(case_id=f"gtype-{idx}", category="gbuffer_type", unseen=unseen, utterance=f"{rng.choice(_LEADINS_EN)}{utt}", active_app=app, open_windows=wins, elements=elems, expected={"a": "type", "r": ref, "t": q})

    lbl, src, role = rng.choice(list(_CLICK_LABELS))
    if unseen:
        lbl, src, role = rng.choice((("Export Project", "uia", "button"), ("Render Audio", "uia", "button"), ("New Workspace", "dom", "button"), ("Archive Thread", "dom", "button")))
    target = {"src": src, "role": role, "label": lbl}
    elems = _rand_elements(rng, [target], n_distractors=rng.randint(6, 12))
    ref = next(e["id"] for e in elems if e["label"] == lbl)
    verb = rng.choice(("click", "press", "hit", "open", "clique sur"))
    lead = rng.choice(_LEADINS_FR if verb == "clique sur" else _LEADINS_EN)
    return _make_record(case_id=f"gclk-{idx}", category="gbuffer_click", unseen=unseen, utterance=f"{lead}{verb} {lbl}", active_app=app, open_windows=wins, elements=elems, expected={"a": "click", "r": ref})


def _gen_icon_sample(rng: random.Random, idx: int, *, unseen: bool = False) -> dict[str, Any]:
    if unseen:
        icon_id, phrase, app = rng.choice((("figma_pen_tool", "pen tool icon", "Figma"), ("vlc_loop_icon", "loop icon", "VLC"), ("cursor_chat_icon", "AI chat icon", "Cursor")))
    else:
        icon_id, phrase, app = rng.choice(list(_CACHED_ICONS))
    icon_el = {"id": f"i{rng.randint(1, 6)}", "src": "icon", "role": "cached", "label": icon_id}
    elems = _rand_elements(rng, [icon_el], n_distractors=rng.randint(4, 9))
    verb = rng.choice(("click the", "hit the", "tap the", "click"))
    return _make_record(case_id=f"icon-{idx}", category="icon_cache", unseen=unseen, utterance=f"{rng.choice(_LEADINS_EN)}{verb} {phrase}", active_app=app, open_windows=[app, "Finder"], elements=elems, expected={"a": "click", "r": icon_el["id"]})


def _gen_abstain_sample(rng: random.Random, idx: int, *, unseen: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate a hard negative that MUST escalate to ``a='vis'``, plus a rejected guess for DPO."""
    app = rng.choice(list(UNSEEN_APPS)) if unseen else rng.choice(("Brave Browser", "Discord", "Steam", "OBS Studio", "AnyDesk"))
    elems = _rand_elements(rng, [], n_distractors=rng.randint(6, 11))
    mode = rng.choice(("multi_step", "missing_target", "visual_canvas", "destructive_red", "unfamiliar_setup"))
    if mode == "multi_step":
        utt = rng.choice((
            "open Cyprien on YouTube and play his latest video",
            "open Steam and check all my games and put them in Notes",
            "read the latest message from T in Discord and reply hi",
            "open YouTube, go to history, and open the latest video I watched",
            "find the cheapest flight to Toronto on Google Flights",
        ))
        wrong = {"a": "nav", "t": "https://www.youtube.com"}
    elif mode == "missing_target":
        missing_lbl = rng.choice(("Billing Preferences", "Export 4K Video", "Dark Mode Toggle", "Sign Out", "Advanced Audio"))
        utt = f"click {missing_lbl}"
        wrong = {"a": "click", "r": elems[0]["id"]}
    elif mode == "visual_canvas":
        utt = rng.choice(("click the red joker card in Balatro", "drag the timeline slider halfway right", "click the tiny three dots next to the second video", "crop the top right corner"))
        wrong = {"a": "click", "r": elems[0]["id"]}
    elif mode == "destructive_red":
        utt = rng.choice(("delete that file permanently", "send the email to my boss", "confirm the purchase and pay now"))
        wrong = {"a": "click", "r": elems[0]["id"]}
    else:
        utt = rng.choice(("connect to my PC in AnyDesk", "research how to configure OBS noise suppression and set it up", "figure out why my mic is muted in system settings"))
        wrong = {"a": "app", "t": app}

    rec = _make_record(case_id=f"vis-{idx}", category="abstain_vis", unseen=unseen, utterance=utt, active_app=app, open_windows=[app, "Brave Browser", "Notes"], elements=elems, expected={"a": "vis"})
    dpo = {
        "prompt": rec["messages"][:2],
        "chosen": [{"role": "assistant", "content": canonical_json({"a": "vis"})}],
        "rejected": [{"role": "assistant", "content": canonical_json(wrong)}],
    }
    return (rec, dpo)


def build_all(out_dir: Path, *, train_count: int = 3200, seed: int = 2026) -> dict[str, int]:
    """Build deterministic Train SFT, Val SFT, DPO pairs, and 100-case Golden Eval sets."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 100-case Golden Eval (strictly separated; includes 25 unseen-app/creator cases + 25 abstentions)
    eval_rows: list[dict[str, Any]] = []
    for i in range(20):
        eval_rows.append(_gen_direct_sample(rng, i, unseen=(i >= 14)))
    for i in range(40):
        eval_rows.append(_gen_gbuffer_sample(rng, i, unseen=(i >= 30)))
    for i in range(15):
        eval_rows.append(_gen_icon_sample(rng, i, unseen=(i >= 11)))
    for i in range(25):
        rec, _ = _gen_abstain_sample(rng, i, unseen=(i >= 19))
        eval_rows.append(rec)

    # 2) Train + Val SFT + DPO (strictly ZERO unseen apps/creators!)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    n_direct = int(train_count * 0.30)
    n_gbuf = int(train_count * 0.35)
    n_icon = int(train_count * 0.10)
    n_abstain = train_count - (n_direct + n_gbuf + n_icon)

    for i in range(n_direct):
        sft_rows.append(_gen_direct_sample(rng, 1000 + i, unseen=False))
    for i in range(n_gbuf):
        sft_rows.append(_gen_gbuffer_sample(rng, 1000 + i, unseen=False))
    for i in range(n_icon):
        sft_rows.append(_gen_icon_sample(rng, 1000 + i, unseen=False))
    for i in range(n_abstain):
        rec, dpo = _gen_abstain_sample(rng, 1000 + i, unseen=False)
        sft_rows.append(rec)
        if len(dpo_rows) < 600:
            dpo_rows.append(dpo)

    rng.shuffle(sft_rows)
    split = int(len(sft_rows) * 0.90)
    train_sft, val_sft = sft_rows[:split], sft_rows[split:]

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    _dump(out_dir / "eval_golden.jsonl", eval_rows)
    _dump(out_dir / "train_sft.jsonl", train_sft)
    _dump(out_dir / "val_sft.jsonl", val_sft)
    _dump(out_dir / "train_dpo.jsonl", dpo_rows)
    return {"eval_golden": len(eval_rows), "train_sft": len(train_sft), "val_sft": len(val_sft), "train_dpo": len(dpo_rows)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build OpenDive tiny-router training & eval datasets.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--count", type=int, default=3200)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    stats = build_all(args.out_dir, train_count=args.count, seed=args.seed)
    print("Built datasets:", json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
