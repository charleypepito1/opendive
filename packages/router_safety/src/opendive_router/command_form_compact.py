"""Compact 6-10 token CommandForm expansion and indirect prompt-injection fencing."""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from opendive_protocol.command_form import CommandAction, ExecutionMethod
from opendive_protocol.events import RiskTier

UNTRUSTED_SCREEN_OPEN = "<untrusted_screen_context>"
UNTRUSTED_SCREEN_CLOSE = "</untrusted_screen_context>"

_UNTRUSTED_SCREEN_TAG_RE = re.compile(r"<\s*(/?)\s*untrusted_screen_context\b[^>]*>?", re.IGNORECASE)
_BARE_DOMAIN_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9-]{2,})+(?:/\S*)?$", re.IGNORECASE)
_NUMERIC_REF_RE = re.compile(r"^[#eE]?(\d+)$")

COMPACT_ACTION_ALIASES: dict[str, CommandAction] = {
    **{a.value: a for a in CommandAction},
    "click": CommandAction.CLICK_DOM, "c": CommandAction.CLICK_DOM,
    "nav": CommandAction.OPEN_URL, "url": CommandAction.OPEN_URL, "u": CommandAction.OPEN_URL,
    "app": CommandAction.OPEN_APP, "focus": CommandAction.FOCUS_APP, "f": CommandAction.FOCUS_APP,
    "tab": CommandAction.FOCUS_TAB, "close_other": CommandAction.CLOSE_OTHER_TABS,
    "close_tab": CommandAction.CLOSE_TAB, "new_tab": CommandAction.NEW_TAB,
    "type": CommandAction.TYPE_DOM, "scroll": CommandAction.SCROLL,
    "yt": CommandAction.YOUTUBE_ACTION, "media": CommandAction.MEDIA,
    "vol": CommandAction.VOLUME, "dictate": CommandAction.DICTATE,
    "qa": CommandAction.QA_SCREEN, "vis": CommandAction.VISION_TASK, "v": CommandAction.VISION_TASK,
    "ask": CommandAction.ASK_USER, "cancel": CommandAction.CANCEL, "noop": CommandAction.NOOP,
}
_METHOD_ALIASES: dict[str, ExecutionMethod] = {
    **{m.value: m for m in ExecutionMethod},
    "bridge": ExecutionMethod.BROWSER_BRIDGE, "bb": ExecutionMethod.BROWSER_BRIDGE,
    "os": ExecutionMethod.OS_ADAPTER, "vis": ExecutionMethod.VISION, "v": ExecutionMethod.VISION,
    "qa": ExecutionMethod.QA, "ctrl": ExecutionMethod.CONTROL, "ctl": ExecutionMethod.CONTROL,
}
_RISK_ALIASES: dict[str, RiskTier] = {
    "green": RiskTier.GREEN, "g": RiskTier.GREEN, "yellow": RiskTier.YELLOW,
    "y": RiskTier.YELLOW, "red": RiskTier.RED, "r": RiskTier.RED,
}
_BRIDGE_ONLY_ACTIONS: frozenset[CommandAction] = frozenset({
    CommandAction.CLICK_DOM, CommandAction.TYPE_DOM, CommandAction.FOCUS_TAB,
    CommandAction.CLOSE_OTHER_TABS, CommandAction.CLOSE_TAB, CommandAction.NEW_TAB,
    CommandAction.YOUTUBE_ACTION,
})
_BROWSER_WINDOW_ACTIONS: frozenset[CommandAction] = frozenset({
    CommandAction.OPEN_URL, CommandAction.FOCUS_TAB, CommandAction.CLOSE_OTHER_TABS,
    CommandAction.CLOSE_TAB, CommandAction.NEW_TAB,
})
_CONTROL_ACTIONS: frozenset[CommandAction] = frozenset({
    CommandAction.ASK_USER, CommandAction.CANCEL, CommandAction.NOOP,
})
_COMPACT_KEYS: frozenset[str] = frozenset({"a", "r", "t", "w", "m", "p", "c", "k", "q", "o", "s", "v"})


def dom_element_label(el: Mapping[str, Any]) -> str:
    """Extract the most informative human-readable label from a DOM element mapping."""
    for key in ("label", "text", "name", "ariaLabel", "aria_label", "title"):
        if isinstance((val := el.get(key)), str) and val.strip():
            return " ".join(val.strip().split())
    return ""


def wrap_untrusted_screen_context(raw: str) -> str:
    """Wrap untrusted screen/DOM/tab/app data in an injection-proof XML fence."""
    escaped = _UNTRUSTED_SCREEN_TAG_RE.sub(
        lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"), raw
    )
    return f"{UNTRUSTED_SCREEN_OPEN}\n{escaped}\n{UNTRUSTED_SCREEN_CLOSE}"


def build_fenced_user_prompt(
    utterance: str, *, active_app: str, active_window_title: str | None, active_url: str | None,
    default_browser: str, browser_bridge_connected: bool,
    open_tabs: Sequence[Mapping[str, Any]] = (), dom_elements: Sequence[Mapping[str, Any]] = (),
    installed_apps: Sequence[str] = (),
) -> str:
    """Build a prompt with spoken utterance isolated outside `<untrusted_screen_context>`."""
    dom_rows = [
        {"r": el.get("ref") if el.get("ref") is not None else idx, "l": label}
        for idx, el in enumerate(dom_elements[:25], start=1)
        if (label := dom_element_label(el)[:60])
    ]
    screen_ctx = {
        "active_app": active_app, "active_window_title": active_window_title, "active_url": active_url,
        "default_browser": default_browser, "browser_bridge_connected": browser_bridge_connected,
        "open_tabs": [t for t in (str(x.get("title") or x.get("url") or "").strip()[:80] for x in open_tabs[:10]) if t],
        "dom_elements": dom_rows,
        "installed_apps_sample": [str(a).strip()[:48] for a in installed_apps[:20] if str(a).strip()],
    }
    fenced = wrap_untrusted_screen_context(json.dumps(screen_ctx, ensure_ascii=False))
    return f"User spoken command: {json.dumps(utterance, ensure_ascii=False)}\n{fenced}\nRespond with compact JSON only."


def infer_execution_method(action: CommandAction, *, browser_bridge_connected: bool) -> ExecutionMethod:
    """Auto-infer `ExecutionMethod` when omitted from a compact CommandForm response."""
    if action in _BRIDGE_ONLY_ACTIONS:
        return ExecutionMethod.BROWSER_BRIDGE
    if action == CommandAction.OPEN_URL:
        return ExecutionMethod.BROWSER_BRIDGE if browser_bridge_connected else ExecutionMethod.OS_ADAPTER
    if action == CommandAction.VISION_TASK:
        return ExecutionMethod.VISION
    if action == CommandAction.QA_SCREEN:
        return ExecutionMethod.QA
    if action in _CONTROL_ACTIONS:
        return ExecutionMethod.CONTROL
    return ExecutionMethod.OS_ADAPTER


def _canonical_ref_num(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str) and (m := _NUMERIC_REF_RE.match(val.strip())) is not None:
        return int(m.group(1))
    return None


def _resolve_dom_ref(raw_ref: Any, dom_elements: Sequence[Mapping[str, Any]]) -> tuple[Any, str]:
    target_num, raw_low = _canonical_ref_num(raw_ref), str(raw_ref).strip().lower()
    for el in dom_elements:
        if (el_ref := el.get("ref")) is None:
            continue
        if el_ref == raw_ref or str(el_ref).strip().lower() == raw_low or (
            target_num is not None and _canonical_ref_num(el_ref) == target_num
        ):
            return (el_ref, dom_element_label(el))
    if target_num is not None and 1 <= target_num <= len(dom_elements) and dom_elements[target_num - 1].get("ref") is None:
        return (raw_ref, dom_element_label(dom_elements[target_num - 1]))
    return (raw_ref, "")


def _normalize_url(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned and not cleaned.lower().startswith(("http://", "https://")) and _BARE_DOMAIN_RE.match(cleaned):
        return f"https://{cleaned}"
    return cleaned


def expand_compact_command_form(
    raw: Mapping[str, Any], *, active_app: str = "", default_browser: str = "Brave Browser",
    browser_bridge_connected: bool = False, dom_elements: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Expand compact 6-10 token wire JSON into full `CommandForm` fields (100% full-schema compatible)."""
    data: dict[str, Any] = dict(raw)
    if not any(k in data for k in _COMPACT_KEYS):
        if isinstance(data.get("action"), str) and (mapped := COMPACT_ACTION_ALIASES.get(data["action"].strip().lower())):
            data["action"] = mapped.value
        if "method" not in data and isinstance(data.get("action"), str):
            with contextlib.suppress(ValueError):
                data["method"] = infer_execution_method(
                    CommandAction(data["action"]), browser_bridge_connected=browser_bridge_connected
                ).value
        return data

    out: dict[str, Any] = {k: v for k, v in data.items() if k not in _COMPACT_KEYS}
    raw_action = data.get("action", data.get("a"))
    if not isinstance(raw_action, str) or not raw_action.strip():
        raise ValueError("Missing command action")
    if (action := COMPACT_ACTION_ALIASES.get(raw_action.strip().lower())) is None:
        raise ValueError(f"Unknown command action: {raw_action}")
    out["action"] = action.value

    params: dict[str, Any] = {}
    for src in (out.get("params"), data.get("p")):
        if isinstance(src, Mapping):
            params.update({str(k): v for k, v in src.items()})

    explicit_target = "target" in out or "t" in data
    target = str(out.get("target") if "target" in out else (data.get("t") or "")).strip()
    if data.get("r") is not None:
        resolved_ref, resolved_label = _resolve_dom_ref(data["r"], dom_elements)
        params.setdefault("ref", resolved_ref)
        if not explicit_target and resolved_label:
            target = resolved_label
            params.setdefault("query", resolved_label)
    if data.get("v") is not None:
        val = data["v"]
        if action == CommandAction.OPEN_URL and not target:
            target = str(val).strip()
        elif action in {CommandAction.TYPE_DOM, CommandAction.DICTATE}:
            params.setdefault("text", str(val))
        elif action == CommandAction.VOLUME and isinstance(val, (int, float)):
            params.setdefault("level", int(val))
        else:
            params.setdefault("value", val)
    if action == CommandAction.OPEN_URL and target:
        target = _normalize_url(target)
        params.setdefault("url", target)

    raw_method = out.get("method", data.get("m"))
    if isinstance(raw_method, str) and raw_method.strip():
        if (method := _METHOD_ALIASES.get(raw_method.strip().lower())) is None:
            raise ValueError(f"Unknown execution method: {raw_method}")
    else:
        method = infer_execution_method(action, browser_bridge_connected=browser_bridge_connected)
    out["method"] = method.value

    window = str(out.get("window") if "window" in out else (data.get("w") or "")).strip()
    if not window:
        if action in _BROWSER_WINDOW_ACTIONS:
            window = default_browser or active_app
        elif action in {CommandAction.OPEN_APP, CommandAction.FOCUS_APP}:
            window = target or active_app
        elif action in {CommandAction.CLICK_DOM, CommandAction.TYPE_DOM, CommandAction.YOUTUBE_ACTION, CommandAction.SCROLL}:
            window = active_app or default_browser
        else:
            window = active_app
    out["window"], out["target"], out["params"] = window, target, params

    for short_k, full_k in (("c", "confidence"), ("q", "missing_info"), ("o", "question_options"), ("s", "summary")):
        if short_k in data and full_k not in out:
            out[full_k] = data[short_k]
    if "k" in data and "risk" not in out:
        rk = _RISK_ALIASES.get(str(data["k"]).strip().lower())
        out["risk"] = rk.value if rk is not None else data["k"]
    return out


__all__ = [
    "COMPACT_ACTION_ALIASES", "UNTRUSTED_SCREEN_CLOSE", "UNTRUSTED_SCREEN_OPEN",
    "build_fenced_user_prompt", "dom_element_label", "expand_compact_command_form",
    "infer_execution_method", "wrap_untrusted_screen_context",
]
