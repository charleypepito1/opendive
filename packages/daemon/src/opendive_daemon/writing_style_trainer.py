"""Per-user local 15-message writing-voice analyzer & onboarding trainer (zero hardcoded persona)."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from opendive_daemon.writing_style import (
    MAX_EXAMPLE_CHARS,
    MAX_STYLE_EXAMPLES,
    StyleExample,
    WritingStyleProfile,
    load_writing_style,
    resolve_writing_style_path,
    save_writing_style,
)
from opendive_router.structured_router import scrub_secrets

DEFAULT_TRAIN_MAX_MESSAGES = 15

_LINE_PREFIX_RE = re.compile(
    r"^(?:\[\d{1,2}:\d{2}(?:\s*[AP]M)?\]\s*|\d{1,2}:\d{2}(?:\s*[AP]M)?\s*[-|:]?\s*|(?:me|you)\s*:\s*|[-*]\s+|\d+[.)]\s+)+",
    re.IGNORECASE,
)
_FRENCH_WORDS_RE = re.compile(
    r"\b(?:salut|bonjour|merci|ouais|oui|non|je|tu|nous|vous|c'est|ca|ça|pas|pour|avec|demain|aujourd'hui|bien|très|tres|désolé|desole|aussi|quoi|fait|vais|peux|svp)\b",
    re.IGNORECASE,
)
_ENGLISH_WORDS_RE = re.compile(
    r"\b(?:hey|hi|thanks|yeah|yep|sure|sounds|good|will|can|tomorrow|today|just|going|about|with|for|let|know|see|you|got|it)\b",
    re.IGNORECASE,
)
_EMAIL_MARKER_RE = re.compile(r"(?i)(?:^subject\s*:|^hi\s+\w+,|^hello\s+\w+,|\bregards\b|\bsincerely\b|\battached\b)")
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def parse_pasted_messages(raw: str, *, max_messages: int = DEFAULT_TRAIN_MAX_MESSAGES) -> list[str]:
    """Split user-pasted recent messages/emails into up to ``max_messages`` clean, secret-scrubbed samples."""
    text = (raw or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
    raw_items = blocks if len(blocks) >= 2 else [ln.strip() for ln in text.splitlines() if ln.strip()]
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        one_line = " ".join(ln.strip() for ln in item.splitlines() if ln.strip())
        one_line = _LINE_PREFIX_RE.sub("", one_line).strip()
        if len(one_line) >= 2 and one_line[0] == '"' and one_line[-1] == '"':
            one_line = one_line[1:-1].strip()
        one_line = scrub_secrets(one_line)[:MAX_EXAMPLE_CHARS]
        if len(one_line) < 2:
            continue
        key = one_line.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(one_line)
        if len(cleaned) >= max(1, int(max_messages)):
            break
    return cleaned


def _infer_channel(messages: Sequence[str], requested: str) -> Literal["email", "chat"]:
    req = (requested or "auto").strip().lower()
    if req in {"email", "chat"}:
        return "email" if req == "email" else "chat"
    email_hits = sum(1 for m in messages if _EMAIL_MARKER_RE.search(m) or len(m.split()) >= 22)
    return "email" if email_hits * 2 >= len(messages) else "chat"


def _synthesize_voice_summary(messages: Sequence[str]) -> tuple[str, list[str]]:
    """Derive a concise, objective voice description strictly from a user's own pasted samples."""
    words_per_msg = [len(m.split()) for m in messages]
    avg_words = sum(words_per_msg) / max(1, len(words_per_msg))
    alpha_msgs = [m for m in messages if any(ch.isalpha() for ch in m)]
    lower_ratio = sum(1 for m in alpha_msgs if next(ch for ch in m if ch.isalpha()).islower()) / max(1, len(alpha_msgs))
    period_ratio = sum(1 for m in messages if m.rstrip().endswith(".")) / max(1, len(messages))
    exclam_ratio = sum(1 for m in messages if "!" in m) / max(1, len(messages))
    emoji_ratio = sum(1 for m in messages if _EMOJI_RE.search(m)) / max(1, len(messages))

    joined = " ".join(messages)
    fr_hits = len(_FRENCH_WORDS_RE.findall(joined))
    en_hits = len(_ENGLISH_WORDS_RE.findall(joined))

    traits: list[str] = []
    if avg_words <= 8.5:
        traits.append("very short replies (under ~8 words)")
    elif avg_words <= 18.0:
        traits.append("concise, direct replies")
    else:
        traits.append("clear, complete sentences")

    if lower_ratio >= 0.55:
        traits.append("relaxed lowercase phrasing")
    else:
        traits.append("standard capitalization")

    if period_ratio < 0.25:
        traits.append("usually skips trailing periods")
    if exclam_ratio >= 0.45:
        traits.append("upbeat punctuation")
    elif exclam_ratio <= 0.1:
        traits.append("calm, low-key tone (minimal exclamation marks)")
    if emoji_ratio >= 0.3:
        traits.append("light emoji use")
    else:
        traits.append("minimal or no emojis")

    if fr_hits >= 2 and en_hits >= 2:
        traits.append("bilingual English/French")
    elif fr_hits >= 2 and en_hits == 0:
        traits.append("French")

    return (", ".join(traits), traits)


def export_writing_style_json(path: Path | None = None) -> dict[str, Any]:
    """Return a JSON-serializable snapshot of the current user's local writing style."""
    target = path or resolve_writing_style_path()
    prof = load_writing_style(target)
    return {
        "ok": True,
        "path": str(target),
        "configured": target.is_file() and len(prof.examples) > 0,
        "enabled": prof.enabled,
        "no_ai_slop": prof.no_ai_slop,
        "no_em_dashes": prof.no_em_dashes,
        "chat_style": prof.chat_style,
        "email_style": prof.email_style,
        "sign_off_email": prof.sign_off_email,
        "tone_rules": list(prof.tone_rules),
        "banned_phrases": list(prof.banned_phrases),
        "examples_count": len(prof.examples),
        "examples": [{"channel": ex.channel, "context": ex.context, "reply": ex.reply} for ex in prof.examples],
    }


def analyze_messages_into_style(
    messages_or_raw: str | Sequence[str],
    *,
    channel: Literal["auto", "chat", "email"] = "auto",
    no_ai_slop: bool = True,
    no_em_dashes: bool = True,
    sign_off_email: str | None = None,
    replace_examples: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    """Analyze up to 15 real messages locally and save a personalized per-user ``writing_style.toml``."""
    target = path or resolve_writing_style_path()
    messages = (
        parse_pasted_messages(messages_or_raw, max_messages=DEFAULT_TRAIN_MAX_MESSAGES)
        if isinstance(messages_or_raw, str)
        else parse_pasted_messages("\n\n".join(messages_or_raw), max_messages=DEFAULT_TRAIN_MAX_MESSAGES)
    )
    prof = load_writing_style(target)
    prof.no_ai_slop = bool(no_ai_slop)
    prof.no_em_dashes = bool(no_em_dashes)
    if sign_off_email is not None:
        prof.sign_off_email = scrub_secrets(sign_off_email.strip())[:60]

    resolved_ch: Literal["email", "chat"] | None = None
    voice_summary = ""
    if messages:
        resolved_ch = _infer_channel(messages, channel)
        voice_summary, _ = _synthesize_voice_summary(messages)
        if channel == "auto":
            prof.chat_style = voice_summary
            if resolved_ch == "email":
                prof.email_style = voice_summary
        elif resolved_ch == "email":
            prof.email_style = voice_summary
        else:
            prof.chat_style = voice_summary

        base_examples = [] if replace_examples else list(prof.examples)
        seen = {ex.reply.lower() for ex in base_examples}
        for msg in messages:
            if msg.lower() not in seen:
                seen.add(msg.lower())
                base_examples.append(StyleExample(channel=resolved_ch, reply=msg, context="from setup samples"))
        prof.examples = base_examples[-MAX_STYLE_EXAMPLES:]

    save_writing_style(prof, target)
    out = export_writing_style_json(target)
    out["trained_count"] = len(messages)
    out["detected_channel"] = resolved_ch or channel
    out["voice_summary"] = voice_summary or (prof.email_style if channel == "email" else prof.chat_style)
    return out


def reset_writing_style(path: Path | None = None) -> dict[str, Any]:
    """Reset the current user's ``writing_style.toml`` to clean, neutral anti-slop defaults."""
    target = path or resolve_writing_style_path()
    save_writing_style(WritingStyleProfile(), target)
    out = export_writing_style_json(target)
    out["reset"] = True
    return out


def handle_extended_style_cli(args: Any) -> int | None:
    """Handle JSON, 15-message training, and reset flags for ``opendive style``."""
    target = resolve_writing_style_path()
    if getattr(args, "reset", False):
        res = reset_writing_style(target)
        print(json.dumps(res) if getattr(args, "as_json", False) else f"Reset writing style to neutral defaults at {target}")
        return 0

    if getattr(args, "train_json_stdin", False):
        raw_in = sys.stdin.read().strip()
        payload = json.loads(raw_in) if raw_in else {}
        if not isinstance(payload, dict):
            print(json.dumps({"ok": False, "error": "Expected JSON object on stdin"}))
            return 1
        if payload.get("reset"):
            print(json.dumps(reset_writing_style(target)))
            return 0
        raw_msgs = payload.get("messages_text")
        if raw_msgs is None and isinstance(payload.get("messages"), list):
            raw_msgs = [str(x) for x in payload["messages"]]
        ch_val = str(payload.get("channel") or "auto").strip().lower()
        ch: Literal["auto", "chat", "email"] = "email" if ch_val == "email" else ("chat" if ch_val == "chat" else "auto")
        res = analyze_messages_into_style(
            raw_msgs or "",
            channel=ch,
            no_ai_slop=bool(payload.get("no_ai_slop", True)),
            no_em_dashes=bool(payload.get("no_em_dashes", True)),
            sign_off_email=str(payload["sign_off_email"]) if payload.get("sign_off_email") is not None else None,
            replace_examples=bool(payload.get("replace_examples", False)),
            path=target,
        )
        print(json.dumps(res))
        return 0

    if train_file := getattr(args, "train_file", None):
        raw_txt = Path(train_file).expanduser().read_text(encoding="utf-8")
        ch_arg = str(getattr(args, "channel", "auto") or "auto").lower()
        ch_lit: Literal["auto", "chat", "email"] = "email" if ch_arg == "email" else ("chat" if ch_arg == "chat" else "auto")
        res = analyze_messages_into_style(raw_txt, channel=ch_lit, path=target)
        print(json.dumps(res) if getattr(args, "as_json", False) else f"Trained on {res['trained_count']} messages ({res['voice_summary']}) -> {target}")
        return 0

    if getattr(args, "as_json", False):
        print(json.dumps(export_writing_style_json(target)))
        return 0

    return None


__all__ = [
    "DEFAULT_TRAIN_MAX_MESSAGES",
    "analyze_messages_into_style",
    "export_writing_style_json",
    "handle_extended_style_cli",
    "parse_pasted_messages",
    "reset_writing_style",
]
