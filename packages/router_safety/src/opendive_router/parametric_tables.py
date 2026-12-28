"""Static lookup tables and regex patterns for Tier-1.5 parametric fast-paths."""

from __future__ import annotations

import re

BUILTIN_SEARCH_TEMPLATES: dict[str, str] = {
    "google": "https://www.google.com/search?q={query}",
    "youtube": "https://www.youtube.com/results?search_query={query}",
    "github": "https://github.com/search?q={query}",
    "x": "https://x.com/search?q={query}",
    "twitter": "https://x.com/search?q={query}",
    "reddit": "https://www.reddit.com/search/?q={query}",
    "docs": "https://docs.python.org/3/search.html?q={query}",
}

BUILTIN_SEARCH_RE = re.compile(
    r"^search\s+(google|youtube|github|x|twitter|reddit|docs)\s+for\s+(.+)$",
    flags=re.IGNORECASE,
)

SET_VOLUME_RE = re.compile(
    r"^set(?:\s+the)?\s+volume\s+to\s+(\d{1,3})\s*%?$",
    flags=re.IGNORECASE,
)

POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:hey\s+opendive|opendive|actually|wait|hey|okay|ok|please|just|now|can\s+you|could\s+you|would\s+you|will\s+you|go\s+ahead\s+and)(?:\s*,\s*|\s+))+",
    flags=re.IGNORECASE,
)

BROWSER_TAB_FOCUS_RE = re.compile(
    r"^(?:open|switch(?:\s+to)?|go\s+to|focus|show|bring\s+up|click(?:\s+on)?)\s+"
    r"(?:the\s+|my\s+)?(.+?)\s+tab(?:\s+(?:on\s+(?:my\s+)?screen|in\s+\w+|that(?:'s| is)\s+open))?$",
    flags=re.IGNORECASE,
)
_BARE_OTHER_TAB_RE = re.compile(
    r"^(?:the\s+)?(?:other|another)\s+(.+?)\s+tab(?:\s+(?:on\s+(?:my\s+)?screen|in\s+\w+|that(?:'s| is)\s+open))?$",
    flags=re.IGNORECASE,
)
_OTHER_TAB_PREFIX_RE = re.compile(r"^(?:other|another)\s+(.+)$", re.IGNORECASE)
_RELATIVE_TAB_PREFIX_RE = re.compile(
    r"^(?:next|prev(?:ious)?|first|second|third|last|left|right)\s+",
    flags=re.IGNORECASE,
)
_TAB_CORRECTION_PREFIX_RE = re.compile(
    r"^(?:no|nope|nah)(?:\s*,\s*|\s+)(?=(?:the\s+)?(?:other|another|next|prev(?:ious)?|switch|change|go\s+to|open)\b.*\btabs?\b)",
    flags=re.IGNORECASE,
)

SCROLL_RE = re.compile(
    r"^(?:keep\s+)?(?:(?:scroll(?:ing|ed)?|page)(?:\s+back)?|go\s+back)\s+(?:(slowly)\s+)?(down|up)"
    r"(?:[\s,]+(slowly|(?:just\s+)?a\s+(?:little(?:\s+bit)?|tiny\s+bit|bit|lot)(?:\s+(?:more|further))?|"
    r"(?:just\s+)?(?:little(?:\s+bit)?|slightly|way)\s+(?:more|further)|some\s+more|even\s+more|more|further|slightly|"
    r"(?:in|at|on)\s+(?:the\s+)?(?:middle|center|centre|left|right)(?:\s+side)?(?:\s+of\s+(?:the\s+|my\s+)?(?:screen|page|window))?|"
    r"please|now))*\s*$",
    flags=re.IGNORECASE,
)

_SCROLL_REGION_RE = re.compile(
    r"\b(?:in|at|on|to|from)\s+(?:the\s+)?(middle|center|centre|left|right)"
    r"(?:\s+side)?(?:\s+of\s+(?:the\s+|my\s+)?(?:screen|page|window))?\b"
    r"|\b(?:au\s+(milieu|centre)|a\s+(gauche|droite))\b",
    flags=re.IGNORECASE,
)

VIEWPORT_SHORTCUTS: dict[str, tuple[str, str]] = {
    "open a new tab": ("new_tab", "Open a new tab"),
    "open new tab": ("new_tab", "Open a new tab"),
    "new tab": ("new_tab", "Open a new tab"),
    "close tab": ("close_tab", "Close current tab"),
    "close this tab": ("close_tab", "Close current tab"),
    "close the tab": ("close_tab", "Close current tab"),
    "reopen tab": ("reopen_tab", "Reopen closed tab"),
    "reopen closed tab": ("reopen_tab", "Reopen closed tab"),
    "next tab": ("next_tab", "Switch to next tab"),
    "switch tab": ("next_tab", "Switch to other tab"),
    "switch tabs": ("next_tab", "Switch to other tab"),
    "change tab": ("next_tab", "Switch to other tab"),
    "other tab": ("next_tab", "Switch to other tab"),
    "the other tab": ("next_tab", "Switch to other tab"),
    "another tab": ("next_tab", "Switch to other tab"),
    "switch to other tab": ("next_tab", "Switch to other tab"),
    "switch to the other tab": ("next_tab", "Switch to other tab"),
    "go to other tab": ("next_tab", "Switch to other tab"),
    "go to the other tab": ("next_tab", "Switch to other tab"),
    "open other tab": ("next_tab", "Switch to other tab"),
    "open the other tab": ("next_tab", "Switch to other tab"),
    "switch to next tab": ("next_tab", "Switch to next tab"),
    "go to next tab": ("next_tab", "Switch to next tab"),
    "previous tab": ("prev_tab", "Switch to previous tab"),
    "prev tab": ("prev_tab", "Switch to previous tab"),
    "switch to previous tab": ("prev_tab", "Switch to previous tab"),
    "go to previous tab": ("prev_tab", "Switch to previous tab"),
    "last tab": ("prev_tab", "Switch to previous tab"),
    "go back": ("browser_back", "Navigate back"),
    "back": ("browser_back", "Navigate back"),
    "go forward": ("browser_forward", "Navigate forward"),
    "reload": ("browser_reload", "Reload page"),
    "reload page": ("browser_reload", "Reload page"),
    "refresh": ("browser_reload", "Refresh page"),
    "refresh page": ("browser_reload", "Refresh page"),
    "find on page": ("browser_find", "Open find bar"),
    "open find": ("browser_find", "Open find bar"),
    "undo": ("undo", "Undo"),
    "copy": ("copy", "Copy selection"),
    "copy that": ("copy", "Copy selection"),
    "zoom in": ("zoom_in", "Zoom in"),
    "zoom out": ("zoom_out", "Zoom out"),
    "reset zoom": ("zoom_reset", "Reset zoom"),
    "scroll to top": ("scroll_top", "Scroll to top"),
    "scroll to the top": ("scroll_top", "Scroll to top"),
    "scroll to bottom": ("scroll_bottom", "Scroll to bottom"),
    "scroll to the bottom": ("scroll_bottom", "Scroll to bottom"),
}

FOLLOWUP_REPEAT_PHRASES: frozenset[str] = frozenset(
    {"again", "do that again", "repeat", "one more time", "keep going", "keep scrolling", "some more"}
)
FOLLOWUP_HALF_PHRASES: frozenset[str] = frozenset(
    {"a little more", "little more", "slightly more", "more", "a bit more"}
)
DEFAULT_CONTEXT_TTL_S = 15.0
