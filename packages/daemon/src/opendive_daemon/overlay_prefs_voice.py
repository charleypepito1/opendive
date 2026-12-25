"""Instant Tier-0 voice self-customization for OpenDive's cursor, animations, and HUD."""

from __future__ import annotations

import ctypes
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_protocol import events as ev
from opendive_protocol.events import DaemonState, ExecutionTier
from opendive_protocol.overlay_prefs import CursorShape, HudAnchor, HudForm, OverlayPrefs

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

_POLITE_RE = re.compile(
    r"^(?:(?:hey\s+)?opendive[,\s]+)?(?:can\s+you|could\s+you|would\s+you|please|peux[- ]tu|pourrais[- ]tu)\s+",
    re.IGNORECASE,
)
_CURSOR_NOUN_RE = re.compile(r"\b(?:cursor|pointer|curseur|pointeur)\b", re.IGNORECASE)
_TRAIL_NOUN_RE = re.compile(r"\b(?:trail|tail|comet|ribbon|tra[iî]n[eé]e)\b", re.IGNORECASE)
_LABEL_NOUN_RE = re.compile(r"\b(?:action\s+labels?|labels?|badges?|tags?|click\s+badges?|etiquettes?)\b", re.IGNORECASE)
_ANIM_NOUN_RE = re.compile(r"\b(?:animations?|motion|overlay\s+animations?)\b", re.IGNORECASE)
_ACK_NOUN_RE = re.compile(r"\b(?:voice\s+acks?|voice\s+acknowledg\w*|spoken\s+acks?|voice\s+replies|voice\s+responses?|acknowledg\w*)\b", re.IGNORECASE)
_THEME_RAIL_RE = re.compile(r"\b(?:precision\s+rail|minimal\s+rail|rail\s+(?:mode|theme|style|preset|hud)|clean\s+rail|minimal\s+theme|non[- ]?invasive\s+(?:mode|preset|theme|hud))\b", re.IGNORECASE)
_THEME_ORB_RE = re.compile(r"\b(?:ambient\s+orb|companion\s+orb|star[- ]?orb|orb\s+(?:mode|theme|style|preset|hud)|companion\s+(?:mode|theme|preset))\b", re.IGNORECASE)
_THEME_TOGGLE_RE = re.compile(
    r"\b(?:(?:switch|change|swap|flip|toggle|try|show(?:\s+me)?|give\s+me|use)\s+(?:to\s+)?(?:the\s+|your\s+|my\s+|a\s+)?(?:(?:other|different|another|new)\s+)?(?:hud|h\.?\s*u\.?\s*d\.?|hood|theme|styles?|preset|look|appearance|ui|overlay|bar)|"
    r"(?:other|different|another)\s+(?:hud|h\.?\s*u\.?\s*d\.?|hood|theme|style|preset)|"
    r"(?:don'?t\s+like|dislike|hate|sick\s+of|tired\s+of)\s+(?:your|this|the)\s+(?:hud|h\.?\s*u\.?\s*d\.?|hood|theme|style|look|ui|overlay|design)|"
    r"(?:your|this|the)\s+(?:hud|h\.?\s*u\.?\s*d\.?|theme|style|look)\s+(?:is\s+)?(?:ugly|bad|annoying|too\s+much|weird|awful|terrible)|"
    r"switch\s+back\s+(?:to\s+(?:the\s+)?)?(?:other|previous|old)\s+(?:hud|theme|style)|change\s+(?:the\s+|your\s+)?hud\s+back)\b",
    re.IGNORECASE,
)
_EXTERNAL_STYLE_RE = re.compile(r"\b(?:style|theme|look|bar|ui)\s+(?:of|for|in|on)\b", re.IGNORECASE)
_HUD_NOUN_RE = re.compile(
    r"\b(?:(?:your\s+)?(?:answers?|replies|responses?|hud|pill|bar|overlay|notifications?|cards?|popups?|dot|r[eé]ponses?)|the\s+(?:hud|pill|overlay|dot|answer\s+(?:box|card)))\b",
    re.IGNORECASE,
)
_SELF_QUAL_RE = re.compile(r"\b(?:your|opendive(?:'s)?|overlay|hud|the\s+agent|tes|ton|ta)\b", re.IGNORECASE)
_UNAMBIGUOUS_OPENDIVE_RE = re.compile(
    r"\b(?:hud|overlay|pill|opendive|precision\s+rail|minimal\s+rail|clean\s+rail|ambient\s+orb|companion\s+orb|star[- ]?orb|voice\s+acks?|voice\s+acknowledg\w*|spoken\s+acks?|voice\s+replies|voice\s+responses?|action\s+labels?|click\s+badges?|cursor\s+trail)\b",
    re.IGNORECASE,
)
_EXPLICIT_SELF_FORM_RE = re.compile(
    r"\b(?:turn\s+(?:it\s+|back\s+)?into\s+(?:a\s+|an\s+)?(?:dot|orb|pill|compact)|(?:dot|pill|compact)\s+mode|switch\s+(?:back\s+)?to\s+(?:a\s+|the\s+)?(?:dot|pill|compact)|be\s+a\s+(?:dot|orb|pill))\b",
    re.IGNORECASE,
)
_HERE_RE = re.compile(r"\b(?:right\s+here|here|where\s+my\s+(?:mouse|cursor|pointer)\s+is|by\s+my\s+mouse|ici|l[aà])\b", re.IGNORECASE)
_FOLLOW_RE = re.compile(r"\b(?:follow(?:ing|s)?\s+(?:my\s+|the\s+)?(?:cursor|mouse|pointer)|suis\s+(?:ma\s+souris|mon\s+curseur))\b", re.IGNORECASE)
_STOP_FOLLOW_RE = re.compile(r"\b(?:stop\s+following|unfollow|don'?t\s+follow|stay\s+still|ne\s+suis\s+plus)\b", re.IGNORECASE)
_RESET_RE = re.compile(r"\b(?:reset|default|normal|original|r[eé]initialis\w*)\b", re.IGNORECASE)
_BIGGER_RE = re.compile(r"\b(?:bigger|larger|increase|grow|huge|giant|scale\s+up|plus\s+grand\w*|agrandi\w*|gros\w*)\b", re.IGNORECASE)
_SMALLER_RE = re.compile(r"\b(?:smaller|tinier|tiny|decrease|shrink|scale\s+down|plus\s+petit\w*|r[eé]dui\w*)\b", re.IGNORECASE)
_HIDE_RE = re.compile(r"\b(?:hide|disable|turn\s+off|remove|no\s+|without|cache\w*|d[eé]sactiv\w*|masqu\w*)\b", re.IGNORECASE)
_SHOW_RE = re.compile(r"\b(?:show|enable|turn\s+on|bring\s+back|affiche\w*|activ\w*|montr\w*)\b", re.IGNORECASE)
_MINIMAL_RE = re.compile(r"\b(?:minimal(?:\s+(?:mode|overlay|ui|hud))?|less\s+clutter|cleaner\s+overlay)\b", re.IGNORECASE)
_FASTER_RE = re.compile(r"\b(?:faster|quicker|speed\s+up|snappier|plus\s+rapide\w*)\b", re.IGNORECASE)
_SLOWER_RE = re.compile(r"\b(?:slower|slow\s+down|calmer|gentler|plus\s+lent\w*)\b", re.IGNORECASE)
_FACTOR_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:x|times)\b|\b(double|half)\b", re.IGNORECASE)
_MOVE_VERB_RE = re.compile(r"\b(?:put|move|place|dock|anchor|snap|pin|show|keep|mets|d[eé]place|placez)\b", re.IGNORECASE)
_FORM_VERB_RE = re.compile(r"\b(?:turn\s+(?:it\s+|back\s+)?into|change\s+(?:it\s+|the\s+\w+\s+|your\s+\w+\s+)?(?:to|into)|switch\s+(?:back\s+)?to|make\s+(?:it|the\s+\w+|your\s+\w+)\s+(?:a|an)|be\s+a|use\s+(?:a|the)|mode|form|shape)\b", re.IGNORECASE)

_HUD_FORM_PATTERNS: tuple[tuple[re.Pattern[str], HudForm, str], ...] = (
    (re.compile(r"\b(?:dot|orb|point|circle)\b", re.I), "dot", "dot"),
    (re.compile(r"\b(?:compact|slim|mini\s+bar)\b", re.I), "compact", "compact"),
    (re.compile(r"\b(?:pill|bar|full\s+bar|standard)\b", re.I), "pill", "pill"),
)
_CURSOR_SHAPE_PATTERNS: tuple[tuple[re.Pattern[str], CursorShape, str], ...] = (
    (re.compile(r"\b(?:dot|orb|circle|point)\b", re.I), "dot", "dot"),
    (re.compile(r"\b(?:ring|halo)\b", re.I), "ring", "ring"),
    (re.compile(r"\b(?:crosshair|reticle|cross)\b", re.I), "crosshair", "crosshair"),
    (re.compile(r"\b(?:arrow|pointer\s+shape)\b", re.I), "arrow", "arrow"),
)
_ANCHOR_PATTERNS: tuple[tuple[re.Pattern[str], HudAnchor, str], ...] = (
    (re.compile(r"\b(?:top[- ]?left|upper[- ]?left|haut[- ]?gauche)\b", re.I), "top_left", "top left"),
    (re.compile(r"\b(?:top[- ]?right|upper[- ]?right|haut[- ]?droite)\b", re.I), "top_right", "top right"),
    (re.compile(r"\b(?:top[- ]?center|top[- ]?middle|center[- ]?top|en\s+haut)\b", re.I), "top_center", "top center"),
    (re.compile(r"\b(?:bottom[- ]?left|lower[- ]?left|bas[- ]?gauche)\b", re.I), "bottom_left", "bottom left"),
    (re.compile(r"\b(?:bottom[- ]?right|lower[- ]?right|bas[- ]?droite)\b", re.I), "bottom_right", "bottom right"),
    (re.compile(r"\b(?:bottom[- ]?center|bottom[- ]?middle|center[- ]?bottom|en\s+bas)\b", re.I), "bottom_center", "bottom center"),
    (re.compile(r"\b(?:down|bottom|lower|to\s+the\s+bottom|at\s+the\s+bottom)\b", re.I), "bottom_center", "bottom"),
    (re.compile(r"\b(?:up|top|higher|to\s+the\s+top|at\s+the\s+top)\b", re.I), "top_center", "top"),
    (re.compile(r"\b(?:to\s+the\s+left|on\s+the\s+left|left\s+side)\b", re.I), "bottom_left", "left"),
    (re.compile(r"\b(?:to\s+the\s+right|on\s+the\s+right|right\s+side)\b", re.I), "bottom_right", "right"),
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return round(max(lo, min(hi, value)), 2)


def get_current_pointer_logical() -> tuple[float, float] | None:
    """Return the live mouse pointer position in logical screen coordinates (macOS & Windows)."""
    if sys.platform == "darwin":
        try:
            class _CGPoint(ctypes.Structure):
                _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cg.CGEventCreate.argtypes = [ctypes.c_void_p]
            cg.CGEventCreate.restype = ctypes.c_void_p
            cg.CGEventGetLocation.argtypes = [ctypes.c_void_p]
            cg.CGEventGetLocation.restype = _CGPoint
            cg.CFRelease.argtypes = [ctypes.c_void_p]
            ev_ref = cg.CGEventCreate(None)
            if not ev_ref:
                return None
            try:
                pt = cg.CGEventGetLocation(ev_ref)
                return (round(float(pt.x), 1), round(float(pt.y), 1))
            finally:
                cg.CFRelease(ev_ref)
        except Exception:
            return None
    if sys.platform.startswith("win"):
        try:
            class _POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            pt = _POINT()
            if not user32.GetCursorPos(ctypes.byref(pt)):
                return None
            scale = 1.0
            try:
                hmon = user32.MonitorFromPoint(pt, 2)
                dpi_x, dpi_y = ctypes.c_uint(96), ctypes.c_uint(96)
                shcore = ctypes.windll.shcore  # type: ignore[attr-defined]
                if hmon and shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y)) == 0 and dpi_x.value >= 96:
                    scale = float(dpi_x.value) / 96.0
            except Exception:
                scale = 1.0
            return (round(float(pt.x) / scale, 1), round(float(pt.y) / scale, 1))
        except Exception:
            return None
    return None


def _extract_factor(text: str) -> float | None:
    m = _FACTOR_RE.search(text)
    if not m:
        return None
    if m.group(1):
        try:
            return float(m.group(1))
        except ValueError:
            return None
    word = (m.group(2) or "").lower()
    return 2.0 if word == "double" else (0.5 if word == "half" else None)


def parse_overlay_pref_command(
    utterance: str,
    current: OverlayPrefs,
    *,
    pointer_xy: tuple[float, float] | None = None,
) -> tuple[OverlayPrefs, str] | None:
    """Parse natural EN/FR voice self-customization commands into an updated ``OverlayPrefs``."""
    raw = utterance.strip()
    if not raw or len(raw) > 200:
        return None
    cleaned = _POLITE_RE.sub("", raw).strip(" ?!.")
    lower = cleaned.lower()

    has_follow = bool(_FOLLOW_RE.search(lower))
    has_stop_follow = bool(_STOP_FOLLOW_RE.search(lower))
    # Strip "follow my cursor" when checking if the user is targeting the agent cursor itself
    lower_no_follow = _FOLLOW_RE.sub("", lower)
    has_cursor = bool(_CURSOR_NOUN_RE.search(lower_no_follow))
    has_trail = bool(_TRAIL_NOUN_RE.search(lower))
    has_labels = bool(_LABEL_NOUN_RE.search(lower))
    has_anim = bool(_ANIM_NOUN_RE.search(lower))
    has_ack = bool(_ACK_NOUN_RE.search(lower))
    has_hud = bool(_HUD_NOUN_RE.search(lower))
    has_self = bool(_SELF_QUAL_RE.search(lower))
    has_minimal = bool(_MINIMAL_RE.search(lower))
    has_form_verb = bool(_FORM_VERB_RE.search(lower))
    has_form_mode = bool(re.search(r"\b(?:dot|pill|compact)\s+mode\b", lower))
    has_theme_explicit = bool(_THEME_RAIL_RE.search(lower) or _THEME_ORB_RE.search(lower))
    has_theme_toggle = bool(_THEME_TOGGLE_RE.search(lower)) and not (bool(_EXTERNAL_STYLE_RE.search(lower)) and not has_self and "hud" not in lower)
    has_theme = has_theme_explicit or has_theme_toggle

    if not (has_cursor or has_trail or has_labels or has_anim or has_ack or has_hud or has_minimal or has_follow or has_stop_follow or has_form_mode or has_theme):
        return None
    has_unambiguous = bool(
        _UNAMBIGUOUS_OPENDIVE_RE.search(lower)
        or has_minimal
        or has_theme
        or has_follow
        or has_stop_follow
        or _EXPLICIT_SELF_FORM_RE.search(lower)
    )
    has_active_dot_resize = (
        current.hud_form == "dot"
        and bool(re.search(r"\bthe\s+dot\b", lower))
        and bool(_BIGGER_RE.search(lower) or _SMALLER_RE.search(lower))
    )
    if not (has_self or has_unambiguous or has_active_dot_resize):
        return None

    # Full reset for overlay/HUD/animations
    if _RESET_RE.search(lower) and not (has_cursor and not (has_hud or has_anim)) and (has_hud or has_anim or "layout" in lower or "position" in lower):
        if has_hud and ("position" in lower or "location" in lower or "anchor" in lower or "where" in lower):
            return (current.model_copy(update={"hud_anchor": "auto", "hud_x": None, "hud_y": None}), "Reset HUD & answer position to default")
        return (OverlayPrefs(), "Reset overlay & HUD preferences to defaults")

    updates: dict[str, Any] = {}
    notes: list[str] = []

    if has_minimal:
        updates.update({"show_action_labels": False, "cursor_trail": False})
        notes.append("minimal overlay mode")

    if has_trail:
        if _HIDE_RE.search(lower):
            updates["cursor_trail"] = False
            notes.append("cursor trail hidden")
        elif _SHOW_RE.search(lower):
            updates["cursor_trail"] = True
            notes.append("cursor trail enabled")

    if has_labels and (_HIDE_RE.search(lower) or _SHOW_RE.search(lower)):
        show = not bool(_HIDE_RE.search(lower))
        updates["show_action_labels"] = show
        notes.append("action labels shown" if show else "action labels hidden")

    # Cursor shape, visibility & scale (only when targeting the agent cursor, not "follow my cursor")
    if has_cursor:
        if _RESET_RE.search(lower):
            updates.update({"cursor_scale": 1.0, "cursor_shape": "arrow", "cursor_enabled": True})
            notes.append("cursor reset to 1.0x arrow")
        elif _HIDE_RE.search(lower) and not has_trail:
            updates["cursor_enabled"] = False
            notes.append("overlay cursor hidden")
        elif _SHOW_RE.search(lower) and not (_BIGGER_RE.search(lower) or _SMALLER_RE.search(lower)) and not has_trail:
            updates["cursor_enabled"] = True
            notes.append("overlay cursor shown")
        if has_form_verb:
            for pat, shape, label in _CURSOR_SHAPE_PATTERNS:
                if pat.search(lower_no_follow):
                    updates.update({"cursor_shape": shape, "cursor_enabled": True})
                    notes.append(f"cursor shape: {label}")
                    break
        factor = _extract_factor(lower)
        if factor is not None:
            sc = _clamp(factor, 0.5, 2.5)
            updates.update({"cursor_scale": sc, "cursor_enabled": True})
            notes.append(f"cursor size {sc:.2g}x")
        elif _BIGGER_RE.search(lower):
            step = 0.6 if re.search(r"\b(?:huge|giant|way|much)\b", lower) else 0.35
            sc = _clamp(current.cursor_scale + step, 0.5, 2.5)
            updates.update({"cursor_scale": sc, "cursor_enabled": True})
            notes.append(f"cursor size {sc:.2g}x")
        elif _SMALLER_RE.search(lower):
            step = 0.35 if re.search(r"\b(?:tiny|way|much)\b", lower) else 0.25
            sc = _clamp(current.cursor_scale - step, 0.5, 2.5)
            updates.update({"cursor_scale": sc, "cursor_enabled": True})
            notes.append(f"cursor size {sc:.2g}x")

    if has_anim:
        if _FASTER_RE.search(lower):
            sp = _clamp(current.animation_speed + 0.3, 0.5, 2.0)
            updates["animation_speed"] = sp
            notes.append(f"animations {sp:.2g}x")
        elif _SLOWER_RE.search(lower):
            sp = _clamp(current.animation_speed - 0.25, 0.5, 2.0)
            updates["animation_speed"] = sp
            notes.append(f"animations {sp:.2g}x")

    if has_ack:
        if re.search(r"\b(?:text\s+only|hud\s+only|silent|quiet)\b", lower):
            updates["voice_acks"] = "text_only"
            notes.append("voice acks: text only")
        elif _HIDE_RE.search(lower):
            updates["voice_acks"] = "off"
            notes.append("voice acks off")
        elif _SHOW_RE.search(lower) or re.search(r"\bbrief\b", lower):
            updates["voice_acks"] = "brief"
            notes.append("voice acks: brief")

    # Follow cursor mode ("follow my cursor" / "stop following my cursor")
    if has_stop_follow:
        updates.update({"hud_anchor": "auto", "hud_x": None, "hud_y": None})
        notes.append("stopped following cursor")
    elif has_follow:
        updates.update({"hud_anchor": "follow_cursor", "hud_x": None, "hud_y": None})
        notes.append("following cursor")

    # HUD visual theme (explicit preset wins immediately; generic "change the HUD" / "don't like your style" toggles below if no specific size/form/position edit was requested)
    if _THEME_RAIL_RE.search(lower):
        updates["hud_theme"] = "rail"
        notes.append("Switched to Precision Rail")
    elif _THEME_ORB_RE.search(lower):
        updates["hud_theme"] = "orb"
        notes.append("Switched to Ambient Companion Orb")

    # HUD form ("turn into a dot", "switch back to pill", "compact bar")
    if not has_cursor and not has_theme_explicit and (has_form_verb or re.search(r"\b(?:dot|pill|compact)\s+mode\b", lower)):
        for pat, form, label in _HUD_FORM_PATTERNS:
            if pat.search(lower_no_follow):
                updates["hud_form"] = form
                notes.append(f"HUD form: {label}")
                break

    # HUD placement & scale (skip size if cursor already claimed bigger/smaller)
    if has_hud and not has_cursor:
        if "hud_anchor" not in updates:
            if _HERE_RE.search(lower) and (_MOVE_VERB_RE.search(lower) or has_self or "hud" in lower or "pill" in lower or "answer" in lower or "dot" in lower):
                if pointer_xy is not None:
                    px, py = round(float(pointer_xy[0]), 1), round(float(pointer_xy[1]), 1)
                    updates.update({"hud_anchor": "custom", "hud_x": px, "hud_y": py})
                    notes.append(f"HUD anchored here ({int(px)}, {int(py)})")
            else:
                for pat, anchor, label in _ANCHOR_PATTERNS:
                    if pat.search(lower):
                        updates.update({"hud_anchor": anchor, "hud_x": None, "hud_y": None})
                        notes.append(f"HUD moved to {label}")
                        break
        factor = _extract_factor(lower)
        if factor is not None:
            sc = _clamp(factor, 0.65, 1.6)
            updates["hud_scale"] = sc
            notes.append(f"HUD scale {round(sc * 100)}%")
        elif _BIGGER_RE.search(lower):
            sc = _clamp(current.hud_scale + 0.15, 0.65, 1.6)
            updates["hud_scale"] = sc
            notes.append(f"HUD scale {round(sc * 100)}%")
        elif _SMALLER_RE.search(lower):
            sc = _clamp(current.hud_scale - 0.15, 0.65, 1.6)
            updates["hud_scale"] = sc
            notes.append(f"HUD scale {round(sc * 100)}%")

    if not updates and has_theme_toggle:
        next_theme = "rail" if current.hud_theme == "orb" else "orb"
        updates["hud_theme"] = next_theme
        label = "Precision Rail" if next_theme == "rail" else "Ambient Companion Orb"
        notes.append(f"Switched to {label} (say 'change the HUD' to flip back)")
    if not updates:
        return None
    raw_summary = "; ".join(notes)
    summary = raw_summary[0].upper() + raw_summary[1:] if raw_summary else ""
    return (current.model_copy(update=updates), summary)


def _format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return f"{val:.2f}" if isinstance(val, float) else str(val)
    return f'"{str(val).replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"'


def persist_overlay_prefs(prefs: OverlayPrefs, config_path: Path | None) -> bool:
    """Safely upsert the ``[overlay.prefs]`` TOML table in ``config.toml``."""
    if config_path is None:
        return False
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        existing = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
        out, skip = [], False
        for line in existing.splitlines():
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                skip = stripped == "[overlay.prefs]"
                if skip:
                    continue
            if not skip:
                out.append(line)
        while out and not out[-1].strip():
            out.pop()
        block = ["[overlay.prefs]", *(f"{k} = {_format_toml_value(v)}" for k, v in prefs.model_dump().items() if v is not None)]
        config_path.write_text(("\n".join(out) + "\n\n" if out else "") + "\n".join(block) + "\n", encoding="utf-8")
        return True
    except Exception:
        return False


def try_dispatch_overlay_pref(
    daemon: HeadlessDaemon,
    cleaned: str,
    *,
    stt_ms: float,
    t_route: float,
    started: float,
    pointer_xy: tuple[float, float] | None = None,
) -> DispatchOutcome | None:
    """Handle instant Tier-0 voice overlay/HUD customization commands when matched."""
    current = daemon.config.overlay.prefs
    resolved_ptr = pointer_xy
    if resolved_ptr is None and _HERE_RE.search(cleaned):
        resolved_ptr = get_current_pointer_logical()
        if resolved_ptr is None and daemon._last_trigger_ref is not None:
            cand = getattr(daemon._last_trigger_ref, "pointer_xy", None) or getattr(daemon._last_trigger_ref, "pointer", None)
            if isinstance(cand, tuple) and len(cand) == 2:
                resolved_ptr = (float(cand[0]), float(cand[1]))
    parsed = parse_overlay_pref_command(cleaned, current, pointer_xy=resolved_ptr)
    if parsed is None:
        return None
    new_prefs, summary = parsed
    daemon._pending_question = None
    new_overlay = daemon.config.overlay.model_copy(update={"prefs": new_prefs})
    daemon.config = daemon.config.model_copy(update={"overlay": new_overlay})
    if daemon.agent_loop is not None:
        daemon.agent_loop.config = daemon.config
    cfg_path = getattr(daemon, "config_path", None)
    if cfg_path is not None:
        persist_overlay_prefs(new_prefs, cfg_path)
    on_prefs = getattr(daemon, "_on_overlay_prefs_changed", None)
    if callable(on_prefs):
        on_prefs(new_prefs)
    else:
        daemon._emit(
            ev.RuntimeSettingsEvent(
                mic_privacy_mode=daemon.config.audio.mic_privacy_mode,
                global_hotkey=daemon.config.overlay.global_hotkey,
                overlay_prefs=new_prefs,
            )
        )
    router_ms = (time.perf_counter() - t_route) * 1000.0
    total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
    aid = f"pref-{uuid4().hex[:8]}"
    if daemon.fsm.state != DaemonState.IDLE:
        daemon._emit(daemon.fsm.complete("overlay_pref_updated"))
    daemon._emit(ev.Tier0FlashEvent(command=cleaned, action_summary=summary, latency_ms=max(0.0, total_ms)))
    daemon._emit(ev.ActionResultEvent(action_id=aid, status="ok", message=summary, tier=ExecutionTier.TIER0, latency_ms=max(0.0, total_ms)))
    daemon.recent_actions.append(summary)
    daemon.latency_logger.log(stage="overlay_pref", utterance=cleaned, tier=ExecutionTier.TIER0.value, total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms)
    return DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=aid, tier=ExecutionTier.TIER0.value, message=summary, total_ms=total_ms)


__all__ = [
    "get_current_pointer_logical",
    "parse_overlay_pref_command",
    "persist_overlay_prefs",
    "try_dispatch_overlay_pref",
]
