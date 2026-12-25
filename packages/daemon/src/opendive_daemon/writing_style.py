"""Personal writing-style profile, deterministic anti-slop cleaner, and edit-to-learn voice memory."""

from __future__ import annotations

import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from opendive_router.structured_router import scrub_secrets

MAX_STYLE_EXAMPLES = 20
MAX_PROMPT_EXAMPLES = 5
MAX_RULE_CHARS = 180
MAX_EXAMPLE_CHARS = 240

DEFAULT_BANNED_PHRASES: tuple[str, ...] = (
    "I hope this email finds you well", "I hope this message finds you well", "I hope you are doing well",
    "Thank you for reaching out", "Thanks for reaching out", "Please don't hesitate to",
    "Please let me know if you have any questions", "I'd be happy to", "Certainly", "Absolutely",
    "Delve", "Best regards", "Warm regards", "Kind regards",
)

DEFAULT_TONE_RULES: tuple[str, ...] = (
    "Write like a real human, never like an AI assistant.",
    "Never use em-dashes, en-dashes, corporate fluff, or padded intros/outros.",
    "Keep replies short, natural, and direct.",
    "Match the language of the conversation (English or French).",
)

DEFAULT_CHAT_STYLE = "casual, short, direct, natural texting style, no formal greetings or sign-offs"
DEFAULT_EMAIL_STYLE = "concise, friendly, direct, plain human wording, skip robotic openings and stiff sign-offs"

_EMAIL_APP_HINTS: tuple[str, ...] = ("mail", "gmail", "outlook", "spark", "thunderbird", "superhuman", "proton")
_CHAT_APP_HINTS: tuple[str, ...] = ("discord", "messages", "slack", "whatsapp", "telegram", "teams", "messenger", "signal")
_WRITING_GOAL_RE = re.compile(
    r"(?i)\b(?:answer|reply|respond|message|dm|text|email|mail|write\s+(?:back|to|an?\s+email|a\s+message)|send\s+(?:a\s+|an\s+|the\s+)?(?:message|email|mail|reply|dm|text)|draft|comment)\b"
)
_URL_OR_CMD_RE = re.compile(r"^(?:https?://|www\.|/|~|\./|git\s|cd\s|ls\s|uv\s|npm\s|python)", re.IGNORECASE)
_CHANGE_PREFIX_RE = re.compile(
    r"^(?:Confirm irreversible action:\s*)?(?:Send email|Send message|Write email|Delete|Submit|Publish|Complete payment|Approve action|type\s*(?:&\s*send)?)\s*:\s*",
    re.IGNORECASE,
)
_SLOP_OPENER_RE = re.compile(
    r"^(?:"
    r"i\s+hope\s+this\s+(?:email|message)\s+finds\s+you\s+well"
    r"|i\s+hope\s+you(?:'re|\s+are)\s+doing\s+well"
    r"|thank\s+you\s+for\s+reaching\s+out"
    r"|thanks\s+for\s+reaching\s+out"
    r"|certainly|absolutely|of\s+course"
    r")[!.,;:\s]+",
    re.IGNORECASE,
)
_DASH_BETWEEN_DIGITS_RE = re.compile(r"(\d)\s*[\u2013\u2014]\s*(\d)")
_EM_EN_DASH_RE = re.compile(r"\s*[\u2013\u2014]+\s*")


@dataclass(frozen=True, slots=True)
class StyleExample:
    """One real example of how the user actually writes in email or chat."""

    channel: Literal["email", "chat"]
    reply: str
    context: str = ""


@dataclass(slots=True)
class WritingStyleProfile:
    """Local user-owned writing style rules and learned voice examples."""

    enabled: bool = True
    no_ai_slop: bool = True
    no_em_dashes: bool = True
    chat_style: str = DEFAULT_CHAT_STYLE
    email_style: str = DEFAULT_EMAIL_STYLE
    sign_off_email: str = ""
    tone_rules: list[str] = field(default_factory=lambda: list(DEFAULT_TONE_RULES))
    banned_phrases: list[str] = field(default_factory=lambda: list(DEFAULT_BANNED_PHRASES))
    examples: list[StyleExample] = field(default_factory=list)


def resolve_writing_style_path() -> Path:
    """Return the local user config path for ``writing_style.toml`` (isolated by env/XDG/HOME)."""
    override = os.environ.get("OPENDIVE_WRITING_STYLE_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    cfg_dir = os.environ.get("OPENDIVE_CONFIG_DIR", "").strip()
    if cfg_dir:
        return Path(cfg_dir).expanduser() / "writing_style.toml"
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "opendive" / "writing_style.toml"
    return Path.home() / ".config" / "opendive" / "writing_style.toml"


def _toml_quote(value: str) -> str:
    return json.dumps(value.replace("\r", ""), ensure_ascii=False)


def _serialize_style_toml(profile: WritingStyleProfile) -> str:
    lines = [
        "# OpenDive Personal Writing Style (per-user, local-only, never uploaded)",
        f"enabled = {'true' if profile.enabled else 'false'}",
        f"no_ai_slop = {'true' if profile.no_ai_slop else 'false'}",
        f"no_em_dashes = {'true' if profile.no_em_dashes else 'false'}",
        f"chat_style = {_toml_quote(profile.chat_style)}",
        f"email_style = {_toml_quote(profile.email_style)}",
        f"sign_off_email = {_toml_quote(profile.sign_off_email)}",
        "tone_rules = [",
        *(f"  {_toml_quote(r[:MAX_RULE_CHARS])}," for r in profile.tone_rules if r.strip()),
        "]",
        "banned_phrases = [",
        *(f"  {_toml_quote(p[:100])}," for p in profile.banned_phrases if p.strip()),
        "]",
    ]
    for ex in profile.examples[-MAX_STYLE_EXAMPLES:]:
        lines.extend(["", "[[examples]]", f"channel = {_toml_quote(ex.channel)}", f"context = {_toml_quote(ex.context[:120])}", f"reply = {_toml_quote(ex.reply[:MAX_EXAMPLE_CHARS])}"])
    return "\n".join(lines) + "\n"


def load_writing_style(path: Path | None = None) -> WritingStyleProfile:
    """Load ``writing_style.toml`` if present; otherwise return crisp anti-slop defaults."""
    target = path or resolve_writing_style_path()
    if not target.is_file():
        return WritingStyleProfile()
    try:
        raw = tomllib.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return WritingStyleProfile()
    examples: list[StyleExample] = []
    for item in raw.get("examples", []) if isinstance(raw.get("examples"), list) else []:
        if not isinstance(item, dict):
            continue
        reply = str(item.get("reply") or "").strip()
        if not reply:
            continue
        ch_raw = str(item.get("channel") or "chat").strip().lower()
        ch: Literal["email", "chat"] = "email" if ch_raw == "email" else "chat"
        examples.append(StyleExample(channel=ch, reply=reply[:MAX_EXAMPLE_CHARS], context=str(item.get("context") or "").strip()[:120]))
    tone_rules = [str(x).strip() for x in raw.get("tone_rules", DEFAULT_TONE_RULES) if str(x).strip()] if isinstance(raw.get("tone_rules"), list) else list(DEFAULT_TONE_RULES)
    banned = [str(x).strip() for x in raw.get("banned_phrases", DEFAULT_BANNED_PHRASES) if str(x).strip()] if isinstance(raw.get("banned_phrases"), list) else list(DEFAULT_BANNED_PHRASES)
    return WritingStyleProfile(
        enabled=bool(raw.get("enabled", True)),
        no_ai_slop=bool(raw.get("no_ai_slop", True)),
        no_em_dashes=bool(raw.get("no_em_dashes", True)),
        chat_style=str(raw.get("chat_style", DEFAULT_CHAT_STYLE)).strip() or DEFAULT_CHAT_STYLE,
        email_style=str(raw.get("email_style", DEFAULT_EMAIL_STYLE)).strip() or DEFAULT_EMAIL_STYLE,
        sign_off_email=str(raw.get("sign_off_email", "")).strip(),
        tone_rules=tone_rules,
        banned_phrases=banned,
        examples=examples[-MAX_STYLE_EXAMPLES:],
    )


def save_writing_style(profile: WritingStyleProfile, path: Path | None = None) -> Path:
    """Persist ``WritingStyleProfile`` atomically with ``0600`` POSIX permissions."""
    target = path or resolve_writing_style_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    body = _serialize_style_toml(profile)
    tmp = target.with_suffix(".toml.tmp")
    if os.name == "posix":
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(target)
        os.chmod(target, 0o600)
    else:
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(target)
    return target


def detect_writing_channel(*, goal: str = "", active_app: str = "", label: str = "") -> Literal["email", "chat"] | None:
    """Infer whether the current task/app is an email or chat writing context."""
    app_l = f"{active_app} {label}".lower()
    goal_l = (goal or "").lower()
    if any(h in app_l for h in _EMAIL_APP_HINTS) or re.search(r"\b(?:email|mail|inbox|gmail)\b", goal_l):
        return "email"
    if any(h in app_l for h in _CHAT_APP_HINTS):
        return "chat"
    if _WRITING_GOAL_RE.search(goal_l):
        return "chat"
    return None


def is_reply_or_writing_context(goal: str, active_app: str = "", label: str = "") -> bool:
    """Return True when the user is replying to or composing a message/email."""
    if _WRITING_GOAL_RE.search(goal or ""):
        return True
    hay = f"{active_app} {label}".lower()
    return any(h in hay for h in (*_EMAIL_APP_HINTS, *_CHAT_APP_HINTS))


def sanitize_reply_text(
    text: str,
    profile: WritingStyleProfile | None = None,
    *,
    is_reply: bool = True,
) -> str:
    """Deterministically enforce no em/en-dashes and strip robotic AI-slop openers on outbound replies."""
    if not text or not is_reply:
        return text
    stripped = text.strip()
    if not stripped or _URL_OR_CMD_RE.match(stripped):
        return text
    prof = profile if profile is not None else load_writing_style()
    if not prof.enabled:
        return text
    out = text
    if prof.no_em_dashes:
        out = _DASH_BETWEEN_DIGITS_RE.sub(r"\1-\2", out)
        out = _EM_EN_DASH_RE.sub(", ", out)
        out = re.sub(r",\s*,+", ", ", out)
    if prof.no_ai_slop:
        # Strip canned AI opener sentences only when real content remains after them.
        candidate = _SLOP_OPENER_RE.sub("", out.lstrip()).strip()
        if len(candidate) >= 6:
            out = candidate
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out or text


def format_style_for_planner(
    profile: WritingStyleProfile | None = None,
    *,
    goal: str = "",
    active_app: str = "",
) -> str:
    """Render a compact prompt block for the visual planner when composing/replying."""
    if not is_reply_or_writing_context(goal, active_app):
        return ""
    prof = profile if profile is not None else load_writing_style()
    if not prof.enabled:
        return ""
    channel = detect_writing_channel(goal=goal, active_app=active_app) or "chat"
    lines = [f"[USER WRITING STYLE ({channel}) - sound exactly like the user, NOT an AI]:"]
    lines.append(f"- Channel voice: {prof.email_style if channel == 'email' else prof.chat_style}")
    if prof.no_em_dashes:
        lines.append("- HARD RULE: NEVER use em-dashes or en-dashes (use commas, periods, or short sentences).")
    if prof.no_ai_slop and prof.banned_phrases:
        banned_sample = "; ".join(f'"{p}"' for p in prof.banned_phrases[:10])
        lines.append(f"- NO AI SLOP: Never use phrases like {banned_sample}.")
    for rule in prof.tone_rules[:5]:
        lines.append(f"- {rule[:MAX_RULE_CHARS]}")
    if channel == "email" and prof.sign_off_email:
        lines.append(f'- Email sign-off: "{prof.sign_off_email}"')
    matched = [ex for ex in prof.examples if ex.channel == channel] or list(prof.examples)
    if matched:
        lines.append("- Real examples of how the user writes (match this exact tone, length, and phrasing):")
        for ex in matched[-MAX_PROMPT_EXAMPLES:]:
            ctx = f" ({ex.context})" if ex.context else ""
            lines.append(f'  * "{ex.reply}"{ctx}')
    return "\n".join(lines)


def extract_reply_text_from_change(value: str) -> str:
    """Extract clean reply text from a user-edited ``pending_change`` slot."""
    cleaned = _CHANGE_PREFIX_RE.sub("", (value or "").strip()).strip()
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
        cleaned = cleaned[1:-1].strip()
    return cleaned


def learn_from_reply_edit(
    edited_reply: str,
    *,
    original_draft: str = "",
    active_app: str = "",
    goal: str = "",
    blindfolded: bool = False,
    path: Path | None = None,
) -> bool:
    """Persist a user-edited reply into ``writing_style.toml`` so OpenDive learns their real voice."""
    if blindfolded or not is_reply_or_writing_context(goal, active_app):
        return False
    clean_reply = scrub_secrets(extract_reply_text_from_change(edited_reply)).strip()
    if len(clean_reply) < 3 or _URL_OR_CMD_RE.match(clean_reply):
        return False
    clean_orig = extract_reply_text_from_change(original_draft).strip()
    if clean_orig and clean_reply.lower() == clean_orig.lower():
        return False
    prof = load_writing_style(path)
    if not prof.enabled:
        return False
    channel = detect_writing_channel(goal=goal, active_app=active_app) or "chat"
    if any(ex.reply.lower() == clean_reply.lower() for ex in prof.examples):
        return False
    ctx = f"in {active_app}" if active_app else ""
    prof.examples.append(StyleExample(channel=channel, reply=clean_reply[:MAX_EXAMPLE_CHARS], context=ctx[:120]))
    prof.examples = prof.examples[-MAX_STYLE_EXAMPLES:]
    save_writing_style(prof, path)
    return True


def add_style_example(
    reply: str,
    *,
    channel: Literal["email", "chat"] = "email",
    context: str = "",
    path: Path | None = None,
) -> WritingStyleProfile:
    """Add a real user writing example directly to ``writing_style.toml``."""
    prof = load_writing_style(path)
    clean = scrub_secrets((reply or "").strip())[:MAX_EXAMPLE_CHARS]
    if clean and not any(ex.reply.lower() == clean.lower() for ex in prof.examples):
        prof.examples.append(StyleExample(channel=channel, reply=clean, context=scrub_secrets(context.strip())[:120]))
        prof.examples = prof.examples[-MAX_STYLE_EXAMPLES:]
        save_writing_style(prof, path)
    return prof


def add_style_rule(rule: str, *, path: Path | None = None) -> WritingStyleProfile:
    """Add a personal writing rule to ``writing_style.toml``."""
    prof = load_writing_style(path)
    clean = scrub_secrets((rule or "").strip())[:MAX_RULE_CHARS]
    if clean and not any(r.lower() == clean.lower() for r in prof.tone_rules):
        prof.tone_rules.append(clean)
        save_writing_style(prof, path)
    return prof


def apply_revised_visual_text(pending_action: Any, new_change: str) -> Any:
    """Return an updated ``PendingDirectAction`` with edited reply text when revising a visual ``type`` step."""
    if pending_action is None or getattr(pending_action, "kind", None) != "visual_step":
        return pending_action
    vstep = getattr(pending_action, "visual_step", None)
    if not isinstance(vstep, dict) or vstep.get("action") != "type":
        return pending_action
    new_text = extract_reply_text_from_change(new_change)
    if not new_text:
        return pending_action
    updated_step = dict(vstep)
    updated_step["text"] = new_text
    return pending_action.model_copy(update={"visual_step": updated_step})


_STYLE_VOICE_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:remember|save|set|add|update)\s+(?:my\s+)?"
    r"(?:(email|chat|message|writing|reply)\s+)?(?:writing\s+)?style(?:\s+rule)?\s*[:,-]?\s*(.+)$"
)


def try_apply_voice_style_rule(utterance: str, *, path: Path | None = None) -> str | None:
    """Handle direct voice/typed rules like 'remember my email style: keep it short and casual'."""
    m = _STYLE_VOICE_RE.match((utterance or "").strip())
    if not m:
        return None
    kind = (m.group(1) or "writing").strip().lower()
    body = m.group(2).strip().strip("\"'")
    if len(body) < 3:
        return None
    if kind == "email":
        prof = load_writing_style(path)
        prof.email_style = scrub_secrets(body)[:MAX_RULE_CHARS]
        save_writing_style(prof, path)
        return f"Saved your email style: {prof.email_style}"
    if kind in {"chat", "message"}:
        prof = load_writing_style(path)
        prof.chat_style = scrub_secrets(body)[:MAX_RULE_CHARS]
        save_writing_style(prof, path)
        return f"Saved your chat style: {prof.chat_style}"
    add_style_rule(body, path=path)
    return f"Saved your writing rule: {body[:120]}"


def register_style_subparser(subparsers: Any) -> None:
    """Register ``opendive style`` CLI subcommand cleanly without bloating ``cli.py``."""
    sp = subparsers.add_parser("style", help="View or train your personal writing style (no AI slop, no em-dashes)")
    sp.add_argument("--show", action="store_true", help="Print current writing_style.toml path and settings")
    sp.add_argument("--add-example", default=None, help="Add a real email/chat reply example written by you")
    sp.add_argument("--channel", choices=["auto", "email", "chat"], default="auto", help="Channel for examples or training")
    sp.add_argument("--context", default="", help="Optional short context for --add-example")
    sp.add_argument("--add-rule", default=None, help="Add a personal writing rule")
    sp.add_argument("--ban", default=None, help="Ban a cliché/slop phrase")
    sp.add_argument("--sign-off", default=None, help="Set your email sign-off (empty string for none)")
    sp.add_argument("--train-file", default=None, help="Analyze up to 15 pasted messages from a text file")
    sp.add_argument("--train-json-stdin", action="store_true", help="Train/update style from JSON payload on stdin")
    sp.add_argument("--reset", action="store_true", help="Reset writing style to neutral defaults")
    sp.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")


def run_style_cli(args: Any) -> int:
    """Execute ``opendive style`` subcommand."""
    from opendive_daemon.writing_style_trainer import handle_extended_style_cli

    if (rc := handle_extended_style_cli(args)) is not None:
        return rc
    target = resolve_writing_style_path()
    changed = False
    if getattr(args, "add_example", None):
        ch: Literal["email", "chat"] = "chat" if args.channel == "chat" else "email"
        add_style_example(str(args.add_example), channel=ch, context=str(args.context or ""), path=target)
        changed = True
    if getattr(args, "add_rule", None):
        add_style_rule(str(args.add_rule), path=target)
        changed = True
    if getattr(args, "ban", None):
        prof = load_writing_style(target)
        phrase = str(args.ban).strip()[:100]
        if phrase and phrase.lower() not in {p.lower() for p in prof.banned_phrases}:
            prof.banned_phrases.append(phrase)
            save_writing_style(prof, target)
            changed = True
    if getattr(args, "sign_off", None) is not None:
        prof = load_writing_style(target)
        prof.sign_off_email = str(args.sign_off).strip()[:60]
        save_writing_style(prof, target)
        changed = True
    if not target.is_file() and (getattr(args, "show", False) or not changed):
        save_writing_style(load_writing_style(target), target)
    prof = load_writing_style(target)
    print(f"Writing style file: {target}")
    print(f"Anti-slop: {prof.no_ai_slop} | No em-dashes: {prof.no_em_dashes} | Examples: {len(prof.examples)}")
    print(f"Email style: {prof.email_style}")
    print(f"Chat style:  {prof.chat_style}")
    if prof.sign_off_email:
        print(f"Sign-off:    {prof.sign_off_email}")
    return 0


__all__ = [
    "DEFAULT_BANNED_PHRASES", "DEFAULT_CHAT_STYLE", "DEFAULT_EMAIL_STYLE", "DEFAULT_TONE_RULES",
    "StyleExample", "WritingStyleProfile", "add_style_example", "add_style_rule", "apply_revised_visual_text",
    "detect_writing_channel", "extract_reply_text_from_change", "format_style_for_planner",
    "is_reply_or_writing_context", "learn_from_reply_edit", "load_writing_style", "register_style_subparser",
    "resolve_writing_style_path", "run_style_cli", "sanitize_reply_text", "save_writing_style", "try_apply_voice_style_rule",
]
