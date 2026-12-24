"""Noisy voice ASR/STT augmentations and TF-IDF look-alike Hard-Negative Refusals (TIO)."""

from __future__ import annotations

import random
import re

# Clean-room click/search/icon training catalogs shared with build_dataset.py.
CLICK_LABELS: tuple[tuple[str, str, str], ...] = (
    ("History", "dom", "link"), ("Subscriptions", "dom", "link"), ("Watch later", "dom", "link"),
    ("Subscribe", "dom", "button"), ("Like", "dom", "button"), ("Share", "dom", "button"),
    ("Play", "ocr", "text"), ("Pause", "ocr", "text"), ("Settings", "uia", "button"),
    ("Downloads", "dom", "link"), ("Library", "ocr", "text"), ("Store", "ocr", "text"),
    ("Home", "dom", "link"), ("Shorts", "dom", "link"), ("Notifications", "dom", "button"),
    ("New note", "uia", "button"), ("Connect", "ocr", "text"), ("Reload", "uia", "button"),
    ("Back", "uia", "button"), ("Skip Ads", "dom", "button"),
)
SEARCH_QUERIES: tuple[str, ...] = (
    "balatro tips", "cyprien", "lofi hip hop", "rust tutorial", "elden ring build",
    "weather montreal", "macbook battery", "obsidian sync", "minecraft shaders", "jazz piano",
)
CACHED_ICONS: tuple[tuple[str, str, str], ...] = (
    ("youtube_home_logo", "YouTube logo", "Brave Browser"),
    ("search_magnifying_glass", "search icon", "Brave Browser"),
    ("settings_gear", "settings gear", "Discord"),
    ("mute_mic_icon", "mute mic icon", "Discord"),
    ("deafen_headset_icon", "deafen icon", "Discord"),
    ("steam_play_green", "Play button", "Steam"),
    ("close_modal_x", "close popup X", "Brave Browser"),
    ("fullscreen_icon", "fullscreen button", "Brave Browser"),
)

# Realistic STT homophones, word-splits, and conversational filler artifacts.
_STT_GLITCH_MAP: dict[str, tuple[str, ...]] = {
    "discord": ("their discord", "dis cord", "my discord", "the discord"),
    "youtube": ("you tube", "u tube", "my youtube", "the youtube"),
    "reddit": ("read it", "red it", "my reddit"),
    "brave browser": ("brave", "bro browser", "my brave"),
    "spotify": ("spot if i", "my spotify", "spotify app"),
    "steam": ("stream", "my steam", "the steam"),
    "whatsapp": ("what's up", "whats app"),
    "obs studio": ("obs", "o b s", "obs studio"),
    "geforce now": ("g force now", "geforce"),
    "anydesk": ("any desk", "annie desk"),
    "history": ("his story", "my history", "the history"),
    "subscriptions": ("subscription", "my subs", "the subscriptions"),
    "settings": ("setting", "the settings"),
    "downloads": ("download", "my downloads"),
    "cyprien": ("sip rien", "cyprian", "cyprien"),
    "balatro": ("ballatro", "balatro"),
}

_CASUAL_PREFIXES: tuple[str, ...] = (
    "uhh ", "yo ", "hey ", "like ", "um can you ", "can you like ",
    "yo pull up ", "ok ", "alright ", "just like ",
)
_CASUAL_SUFFIXES: tuple[str, ...] = (
    "", "", "", " real quick", " please", " thanks", " for me", " man", " la",
)

# Look-alike distractor pairs for Tools Inside-Out (arXiv:2612.35696) Hard-Negative Refusals.
LOOKALIKE_DISTRACTORS: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    ("History", (("Watch History Settings", "dom", "button"), ("Clear Browsing Data", "dom", "button"), ("Downloads", "dom", "link"))),
    ("Subscriptions", (("Subscribe", "dom", "button"), ("Memberships", "dom", "link"), ("Notifications", "dom", "button"))),
    ("Subscribe", (("Subscriptions", "dom", "link"), ("Share", "dom", "button"), ("Save", "dom", "button"))),
    ("Settings", (("Account Status", "uia", "button"), ("Help Center", "dom", "link"), ("Profile", "dom", "button"))),
    ("Downloads", (("Uploads", "dom", "link"), ("Library", "ocr", "text"), ("Bookmarks", "dom", "link"))),
    ("Play", (("Playlist", "dom", "link"), ("Queue", "dom", "button"), ("Replay", "dom", "button"))),
    ("Skip Ads", (("Ad Info", "dom", "button"), ("Subtitles", "dom", "button"), ("Next", "dom", "button"))),
    ("New note", (("All Notes", "uia", "button"), ("Folders", "uia", "button"), ("Delete Note", "uia", "button"))),
    ("Export Project", (("Import Project", "uia", "button"), ("Project Info", "uia", "button"), ("Save As", "uia", "button"))),
    ("Connect", (("Disconnect", "ocr", "text"), ("Connection Info", "ocr", "text"), ("Devices", "ocr", "text"))),
)

# Implicit/casual single-turn commands mapped cleanly to compact router actions.
CASUAL_OS_EXAMPLES: tuple[tuple[str, dict[str, str]], ...] = (
    ("too loud", {"a": "vol", "d": "down"}),
    ("way too loud turn it down", {"a": "vol", "d": "down"}),
    ("cant hear anything turn it up", {"a": "vol", "d": "up"}),
    ("quiet", {"a": "vol", "d": "mute"}),
    ("shut up the audio", {"a": "vol", "d": "mute"}),
    ("baisse le son un peu", {"a": "vol", "d": "down"}),
    ("monte le volume", {"a": "vol", "d": "up"}),
    ("coupe le son", {"a": "vol", "d": "mute"}),
    ("shut that tab", {"a": "close_tab"}),
    ("kill this tab", {"a": "close_tab"}),
    ("ferme cet onglet la", {"a": "close_tab"}),
    ("give me a fresh tab", {"a": "new_tab"}),
    ("ouvre un nouvel onglet", {"a": "new_tab"}),
    ("pause it", {"a": "media", "d": "play_pause"}),
    ("unpause", {"a": "media", "d": "play_pause"}),
    ("mets sur pause", {"a": "media", "d": "play_pause"}),
    ("next one", {"a": "media", "d": "next"}),
    ("skip this track", {"a": "media", "d": "next"}),
    ("go back a song", {"a": "media", "d": "prev"}),
    ("keep going down", {"a": "scroll", "d": "down"}),
    ("scroll back up a bit", {"a": "scroll", "d": "up"}),
    ("all the way to the top", {"a": "scroll", "d": "top"}),
    ("all the way down", {"a": "scroll", "d": "bottom"}),
)

# Unresolvable / garbled voice transcripts that MUST escalate to a='vis' (never guess!).
UNRESOLVABLE_VOICE_PROMPTS: tuple[str, ...] = (
    "uhh click the thing next to the uhh blue icon",
    "open that one video from earlier with the guy talking",
    "search for mmm wait no nevermind click over there",
    "can you fix whatever is blocking the screen right now",
    "press the little button on the left side of that card",
    "open my messages and check what he just sent me",
    "clique sur le petit bouton la bas a gauche",
    "check why the sound isnt working in this app",
)


def apply_stt_noise(utterance: str, rng: random.Random) -> str:
    """Apply realistic ASR homophones, lowercase stripping, fillers, or minor drops."""
    text = utterance.strip().lower()
    # Replace known app/element names with realistic STT mishearings ~65% of the time.
    replaced = False
    for key, variants in _STT_GLITCH_MAP.items():
        if re.search(rf"\b{re.escape(key)}\b", text) and rng.random() < 0.70:
            text = re.sub(rf"\b{re.escape(key)}\b", rng.choice(variants), text, count=1)
            replaced = True
            break
    if not replaced or rng.random() < 0.55:
        text = f"{rng.choice(_CASUAL_PREFIXES)}{text}"
    text = f"{text}{rng.choice(_CASUAL_SUFFIXES)}"
    return " ".join(text.split())


def make_self_repair(wrong_phrase: str, right_phrase: str, rng: random.Random) -> str:
    """Synthesize Talk2Agent-style mid-utterance self-repair where the final intent wins."""
    bridge = rng.choice((
        ", no wait ", " uhh actually ", " sorry I meant ", " no no ", " wait ",
    ))
    return f"{wrong_phrase.strip()}{bridge}{right_phrase.strip()}"


def lexical_overlap_score(a: str, b: str) -> float:
    """Cheap deterministic character-trigram cosine proxy for TF-IDF look-alike retrieval."""
    def _ngrams(s: str) -> set[str]:
        clean = f"  {s.lower().strip()}  "
        return {clean[i : i + 3] for i in range(max(1, len(clean) - 2))}

    ga, gb = _ngrams(a), _ngrams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / ((len(ga) * len(gb)) ** 0.5)
