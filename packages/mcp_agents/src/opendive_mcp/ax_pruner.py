"""AX/DOM snapshot token pruner and anti-injection ``<untrusted_ui_state>`` wrapper."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from opendive_protocol.events import ScreenRect

UNTRUSTED_OPEN_TAG = "<untrusted_ui_state>"
UNTRUSTED_CLOSE_TAG = "</untrusted_ui_state>"

_UNTRUSTED_TAG_RE = re.compile(r"<\s*(/?)\s*untrusted_ui_state\b[^>]*>?", re.IGNORECASE)
_REF_TOKEN_RE = re.compile(r"(\[ref=[^\]]+\]|ref=[A-Za-z0-9_.:-]+|@e\d+)", re.IGNORECASE)
_BOUNDS_RE = re.compile(r"(bounds\s*[:=]\s*[\(\[\{][^\]\)\}]+[\)\]\}])", re.IGNORECASE)

_INTERACTIVE_ROLES = frozenset(
    {
        "button",
        "link",
        "textbox",
        "searchbox",
        "combobox",
        "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "tab",
        "checkbox",
        "radio",
        "switch",
        "slider",
        "spinbutton",
        "option",
        "listbox",
        "treeitem",
        "input",
        "select",
        "textarea",
        "axbutton",
        "axlink",
        "axtextfield",
        "axtextarea",
        "axcombobox",
        "axpopupbutton",
        "axmenuitem",
        "axcheckbox",
        "axradiobutton",
        "axtab",
        "axslider",
        "axrow",
    }
)

_CONTEXT_ROLES = frozenset(
    {
        "heading",
        "dialog",
        "alertdialog",
        "navigation",
        "main",
        "banner",
        "form",
        "toolbar",
        "window",
        "document",
        "axwindow",
        "axtoolbar",
        "axheading",
        "axsheet",
    }
)

_DECORATIVE_ROLES = frozenset(
    {
        "generic",
        "none",
        "presentation",
        "separator",
        "paragraph",
        "statictext",
        "axstatictext",
        "axgroup",
        "group",
        "img",
        "image",
        "figure",
        "text",
    }
)

_LINE_ROLE_RE = re.compile(r"^\s*(?:-\s*)?([A-Za-z][A-Za-z0-9_-]*)\b")
_HEADER_KEY_RE = re.compile(r"^\s*(?:page\s+url|page\s+title|url|title|app|window)\s*:", re.I)


@dataclass(frozen=True, slots=True)
class IndexedElement:
    """Sequential ``#N`` addressable element extracted from a pruned AX/DOM snapshot."""

    index: int
    ref: str
    role: str
    label: str
    bounds: ScreenRect | None = None
    enabled: bool = True


@dataclass(slots=True)
class PrunedSnapshot:
    """Result of pruning an AX or browser DOM snapshot to a token and node budget."""

    text: str
    wrapped_text: str
    original_tokens: int
    pruned_tokens: int
    kept_nodes: int
    dropped_nodes: int
    truncated: bool
    elements: dict[int, IndexedElement] = field(default_factory=dict)

    def resolve_target(self, target_ref: str | None) -> IndexedElement | None:
        """Resolve ``#N`` or raw ``ref`` into its ``IndexedElement``."""
        if not target_ref:
            return None
        cleaned = target_ref.strip()
        if cleaned.startswith("#") and cleaned[1:].isdigit():
            return self.elements.get(int(cleaned[1:]))
        for elem in self.elements.values():
            if elem.ref == cleaned:
                return elem
        return None


def estimate_tokens(text: str) -> int:
    """Deterministic, fast token estimate (~4 chars/token) for budget enforcement."""
    if not text:
        return 0
    return (len(text) + 3) // 4


def _escape_untrusted_tags(text: str) -> str:
    """Neutralize any embedded ``untrusted_ui_state`` tags, including nested tricks."""
    cleaned = text
    while True:
        updated = _UNTRUSTED_TAG_RE.sub(
            lambda m: "&lt;/untrusted_ui_state&gt;" if m.group(1) else "&lt;untrusted_ui_state&gt;",
            cleaned,
        )
        if updated == cleaned:
            return updated
        cleaned = updated


def wrap_untrusted_ui_state(snapshot_text: str) -> str:
    """Wrap UI snapshot text strictly inside ``<untrusted_ui_state>...</untrusted_ui_state>``."""
    safe_body = _escape_untrusted_tags(snapshot_text)
    if not safe_body:
        return f"{UNTRUSTED_OPEN_TAG}\n{UNTRUSTED_CLOSE_TAG}"
    return f"{UNTRUSTED_OPEN_TAG}\n{safe_body}\n{UNTRUSTED_CLOSE_TAG}"


def _format_bounds_value(raw_bounds: Any) -> str:
    if isinstance(raw_bounds, dict):
        x = raw_bounds.get("x", raw_bounds.get("left"))
        y = raw_bounds.get("y", raw_bounds.get("top"))
        w = raw_bounds.get("width", raw_bounds.get("w"))
        h = raw_bounds.get("height", raw_bounds.get("h"))
        if w is None and x is not None and "right" in raw_bounds:
            w = float(raw_bounds["right"]) - float(x)
        if h is None and y is not None and "bottom" in raw_bounds:
            h = float(raw_bounds["bottom"]) - float(y)
        if x is not None and y is not None and w is not None and h is not None:
            return f"bounds=({round(float(x))},{round(float(y))},{round(float(w))},{round(float(h))})"
    elif isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 4:
        nums = [round(float(v)) for v in raw_bounds]
        return f"bounds=({nums[0]},{nums[1]},{nums[2]},{nums[3]})"
    return ""


def _flatten_dict_tree(node: Any, depth: int, out: list[tuple[int, str]]) -> None:
    """Walk a structured AX/DOM dict tree and emit ``(priority, formatted_line)`` tuples."""
    if isinstance(node, list):
        for item in node:
            _flatten_dict_tree(item, depth, out)
        return
    if not isinstance(node, dict):
        return

    # Unwrap common container keys when the dict itself has no role/label/ref.
    role = str(node.get("role") or node.get("type") or "").strip()
    label = str(
        node.get("name")
        or node.get("label")
        or node.get("title")
        or node.get("value")
        or ""
    ).strip()
    ref = node.get("ref") or node.get("uid") or node.get("element_id")
    bounds_raw = node.get("bounds") or node.get("frame") or node.get("rect")
    bounds_str = _format_bounds_value(bounds_raw)
    focused = bool(node.get("focused") or node.get("selected") or node.get("active"))
    actions = node.get("actions") if isinstance(node.get("actions"), list) else []

    role_lower = role.lower()
    has_ref = isinstance(ref, str) and bool(ref.strip())
    is_interactive = (
        role_lower in _INTERACTIVE_ROLES
        or has_ref
        or bool(actions)
        or focused
    )
    is_context = role_lower in _CONTEXT_ROLES

    if role or label or has_ref:
        if is_interactive:
            priority = 2
        elif is_context and label:
            priority = 1
        elif role_lower not in _DECORATIVE_ROLES and label:
            priority = 0
        else:
            priority = -1

        if priority >= 0:
            indent = "  " * min(depth, 3)
            parts: list[str] = [f"{indent}- {role or 'node'}"]
            if label:
                clipped = label[:72] + ("..." if len(label) > 72 else "")
                parts.append(f'"{clipped}"')
            if has_ref:
                ref_s = str(ref).strip()
                parts.append(ref_s if ref_s.startswith("@") else f"[ref={ref_s}]")
            if focused:
                parts.append("[focused]")
            if bounds_str:
                parts.append(bounds_str)
            out.append((priority, " ".join(parts)))

    for child_key in ("children", "elements", "nodes", "items", "tree", "root", "snapshot"):
        if child_key in node:
            _flatten_dict_tree(node[child_key], depth + (1 if role else 0), out)


def _compact_text_line(line: str, max_chars: int = 120) -> str:
    """Preserve indentation (capped), interactive refs, and bounds while trimming bloat."""
    stripped = line.lstrip(" \t")
    raw_indent = len(line) - len(stripped)
    indent = " " * min(raw_indent, 6)
    if len(indent) + len(stripped) <= max_chars:
        return indent + stripped

    refs = _REF_TOKEN_RE.findall(stripped)
    bounds = _BOUNDS_RE.findall(stripped)
    suffix_parts = [tok for tok in (*refs, *bounds) if tok]
    suffix = (" " + " ".join(dict.fromkeys(suffix_parts))) if suffix_parts else ""
    head_budget = max(24, max_chars - len(indent) - len(suffix) - 3)
    head = stripped[:head_budget].rstrip()
    return f"{indent}{head}...{suffix}"


def _classify_text_lines(raw_text: str) -> list[tuple[int, str]]:
    """Assign retention priorities to lines of a YAML/text AX snapshot."""
    items: list[tuple[int, str]] = []
    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if _HEADER_KEY_RE.match(stripped):
            items.append((3, _compact_text_line(stripped, max_chars=120)))
            continue

        match = _LINE_ROLE_RE.match(stripped)
        role = match.group(1).lower() if match else ""
        has_ref = bool(_REF_TOKEN_RE.search(stripped))
        has_bounds = bool(_BOUNDS_RE.search(stripped))
        has_focus = "focused" in stripped.lower() or "active" in stripped.lower()

        if role in _INTERACTIVE_ROLES or has_ref or has_bounds or has_focus:
            if role in _DECORATIVE_ROLES and not has_ref and not has_bounds:
                continue
            items.append((2, _compact_text_line(raw_line, max_chars=120)))
        elif role in _CONTEXT_ROLES:
            items.append((1, _compact_text_line(raw_line, max_chars=100)))
        elif role in _DECORATIVE_ROLES or not role:
            continue
        else:
            items.append((0, _compact_text_line(raw_line, max_chars=90)))
    return items


def _select_under_budget(
    entries: list[tuple[int, str]],
    *,
    max_tokens: int,
    max_nodes: int,
) -> tuple[list[str], int, bool]:
    """Select highest-priority nodes in original order strictly within ``max_tokens`` & ``max_nodes``."""
    selected_indices: set[int] = set()
    budget_chars = max(16, max_tokens * 4 - 40)
    used_chars = 0

    for min_priority in (3, 2, 1, 0):
        for idx, (prio, line) in enumerate(entries):
            if prio != min_priority or idx in selected_indices:
                continue
            if len(selected_indices) >= max_nodes:
                break
            line_cost = len(line) + (1 if selected_indices else 0)
            if used_chars + line_cost > budget_chars:
                continue
            selected_indices.add(idx)
            used_chars += line_cost

    ordered = [entries[idx][1] for idx in sorted(selected_indices)]
    dropped = len(entries) - len(ordered)
    truncated = dropped > 0
    return ordered, dropped, truncated


_BOUNDS_NUM_RE = re.compile(
    r"bounds=\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)"
)
_QUOTED_LABEL_RE = re.compile(r'"([^"]*)"')
_REF_ID_RE = re.compile(r"(?:\[ref=([^\]]+)\]|ref=([A-Za-z0-9_.:-]+)|(@e\d+))", re.IGNORECASE)


def _index_selected_lines(lines: list[str]) -> tuple[list[str], dict[int, IndexedElement]]:
    """Assign sequential ``#1..#N`` tags to interactive lines for terse planner referencing."""
    indexed_lines: list[str] = []
    elements: dict[int, IndexedElement] = {}
    next_id = 1
    for line in lines:
        stripped = line.strip()
        role_m = _LINE_ROLE_RE.match(stripped)
        role = role_m.group(1) if role_m else ""
        ref_m = _REF_ID_RE.search(stripped)
        ref = next((g for g in ref_m.groups() if g), "") if ref_m else ""
        is_interactive = role.lower() in _INTERACTIVE_ROLES or bool(ref)
        if not is_interactive:
            indexed_lines.append(line)
            continue
        lbl_m = _QUOTED_LABEL_RE.search(stripped)
        label = lbl_m.group(1) if lbl_m else ""
        b_m = _BOUNDS_NUM_RE.search(stripped)
        bounds = (
            ScreenRect(x=float(b_m.group(1)), y=float(b_m.group(2)), width=float(b_m.group(3)), height=float(b_m.group(4)))
            if b_m
            else None
        )
        enabled = "[disabled]" not in stripped.lower() and "enabled=false" not in stripped.lower()
        idx = next_id
        next_id += 1
        elements[idx] = IndexedElement(
            index=idx, ref=ref or f"#{idx}", role=role or "node", label=label, bounds=bounds, enabled=enabled
        )
        lead_len = len(line) - len(line.lstrip(" "))
        indexed_lines.append(f"{line[:lead_len]}[#{idx}] {line[lead_len:]}")
    return indexed_lines, elements


def prune_ax_snapshot(
    raw: str | dict[str, Any],
    max_tokens: int = 1500,
    max_nodes: int = 250,
) -> PrunedSnapshot:
    """Prune an AX or Playwright snapshot to ``<= max_tokens`` and ``<= max_nodes``."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if max_nodes <= 0:
        raise ValueError("max_nodes must be positive")

    raw_text = json.dumps(raw, ensure_ascii=False) if isinstance(raw, dict) else raw
    original_tokens = estimate_tokens(raw_text)

    parsed_dict: dict[str, Any] | None = None
    if isinstance(raw, dict):
        parsed_dict = raw
    else:
        stripped = raw.lstrip()
        if stripped.startswith("{"):
            try:
                loaded = json.loads(stripped)
                if isinstance(loaded, dict):
                    parsed_dict = loaded
            except json.JSONDecodeError:
                parsed_dict = None

    entries: list[tuple[int, str]] = []
    if parsed_dict is not None:
        _flatten_dict_tree(parsed_dict, 0, entries)
        total_seen = max(len(entries), 1)
    else:
        entries = _classify_text_lines(raw_text)
        total_seen = sum(1 for line in raw_text.splitlines() if line.strip())

    elements: dict[int, IndexedElement] = {}
    # Fast path: already small enough in both tokens and node count.
    if not entries and raw_text.strip():
        compact = raw_text.strip()[: max_tokens * 4]
        pruned_text = compact
        dropped = 0
        kept = 1 if compact else 0
        truncated = len(compact) < len(raw_text.strip())
    else:
        selected, dropped_from_entries, truncated_entries = _select_under_budget(
            entries, max_tokens=max_tokens, max_nodes=max_nodes
        )
        indexed_selected, elements = _index_selected_lines(selected)
        dropped = max(dropped_from_entries, total_seen - len(selected))
        truncated = truncated_entries or dropped > 0
        pruned_text = "\n".join(indexed_selected)
        if truncated and dropped > 0:
            footer = f"... [pruned {dropped} nodes]"
            candidate = f"{pruned_text}\n{footer}" if pruned_text else footer
            if estimate_tokens(candidate) <= max_tokens:
                pruned_text = candidate
        kept = len(selected)

    # Hard invariant guarantee: never exceed max_tokens.
    while estimate_tokens(pruned_text) > max_tokens and pruned_text:
        if "\n" in pruned_text:
            pruned_text = pruned_text.rsplit("\n", 1)[0]
            kept = max(0, kept - 1)
            dropped += 1
            truncated = True
        else:
            pruned_text = pruned_text[: max(0, max_tokens * 4 - 3)]
            truncated = True
            break

    return PrunedSnapshot(
        text=pruned_text,
        wrapped_text=wrap_untrusted_ui_state(pruned_text),
        original_tokens=original_tokens,
        pruned_tokens=estimate_tokens(pruned_text),
        kept_nodes=kept,
        dropped_nodes=dropped,
        truncated=truncated,
        elements=elements,
    )
