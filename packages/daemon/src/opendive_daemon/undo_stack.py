"""10-step transactional undo stack for OpenDive-initiated actions.

Records ONLY OpenDive's own actions and executes clean, platform-aware reverse
operations across browser tabs, navigation, DOM edits, dictation, and file moves.
"""

from __future__ import annotations

import contextlib
import re
import sys
import time
import unicodedata
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from opendive_os.native_actions import press_hotkey

UndoKind = Literal["close_tab", "navigate", "type_dom", "dictate", "file_move"]

_UNDO_PHRASES: frozenset[str] = frozenset({
    "undo", "undo that", "undo it", "undo last", "undo last action", "undo my last action",
    "annule", "annule ca", "annuler", "annuler ca",
    "defais", "defais ca", "defaire", "defaire ca",
    "reviens en arriere", "revenir en arriere",
})
_LEAD_IN_RE = re.compile(
    r"^(?:(?:hey|ok|okay)\s+opendive|opendive|please|can\s+you|could\s+you|"
    r"s\s*il\s+(?:te|vous)\s+plait|svp|peux\s+tu|pourrais\s+tu)\s+",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class UndoRecord:
    """Immutable snapshot of a single reversible OpenDive action."""

    action_id: str
    kind: UndoKind
    description: str
    app_name: str = ""
    url: str = ""
    tab_title: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))


@dataclass(frozen=True)
class UndoOutcome:
    """Structured result returned after popping and reversing one UndoRecord."""

    ok: bool
    description: str
    remaining: int
    kind: str = ""
    message: str = ""


def _fold_ascii(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def is_undo_utterance(text: str) -> bool:
    """Return True if ``text`` matches an EN or fr-CA transactional undo trigger."""
    raw = _fold_ascii(text or "").lower().replace("'", " ").replace("\u2019", " ")
    cleaned = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", raw)).strip()
    if not cleaned:
        return False
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _LEAD_IN_RE.sub("", cleaned).strip()
    return cleaned in _UNDO_PHRASES


def _coerce_hotkey_result(result: Any) -> tuple[bool, str]:
    if result is None:
        return (True, "")
    if isinstance(result, bool):
        return (result, "")
    if isinstance(result, tuple) and len(result) >= 2:
        return (bool(result[0]), str(result[1] or ""))
    if hasattr(result, "ok"):
        return (bool(getattr(result, "ok", False)), str(getattr(result, "message", "") or ""))
    return (True, str(result))


def _is_blindfold_error(exc: Exception) -> bool:
    return getattr(exc, "error_code", None) == "blindfold_blocked" or "blindfold" in type(exc).__name__.lower()


class TransactionalUndoStack:
    """Bounded 10-step ring buffer of reversible OpenDive actions."""

    def __init__(self, max_steps: int = 10, *, hotkey_runner: Callable[[str], Any] | None = None) -> None:
        self._max_steps = max(1, int(max_steps))
        self._stack: deque[UndoRecord] = deque(maxlen=self._max_steps)
        self._hotkey_runner: Callable[[str], Any] = hotkey_runner or press_hotkey

    @property
    def max_steps(self) -> int:
        return self._max_steps

    @property
    def remaining(self) -> int:
        return len(self._stack)

    def record(
        self, entry: UndoRecord | None = None, *, action_id: str = "", kind: UndoKind = "dictate",
        description: str = "", app_name: str = "", url: str = "", tab_title: str = "",
        params: dict[str, Any] | None = None, timestamp_ms: int | None = None,
    ) -> UndoRecord:
        """Push one OpenDive action onto the ring buffer (evicting oldest past max_steps)."""
        rec = entry if entry is not None else UndoRecord(
            action_id=action_id, kind=kind, description=description, app_name=app_name,
            url=url, tab_title=tab_title, params=dict(params) if params is not None else {},
            timestamp_ms=int(time.time() * 1000) if timestamp_ms is None else timestamp_ms,
        )
        self._stack.append(rec)
        return rec

    def peek(self) -> UndoRecord | None:
        return self._stack[-1] if self._stack else None

    def clear(self) -> None:
        self._stack.clear()

    def history(self) -> list[UndoRecord]:
        return list(self._stack)

    def _run_hotkey(self, combo: str, hotkey_runner: Callable[[str], Any] | None = None) -> tuple[bool, str]:
        return _coerce_hotkey_result((hotkey_runner or self._hotkey_runner)(combo))

    async def _try_bridge_call(
        self, browser_bridge: Any, method: str, params: dict[str, Any], *, safety: Any = None, probe: Any = None
    ) -> tuple[bool, bool, str]:
        if browser_bridge is None or not getattr(browser_bridge, "is_connected", False):
            return (False, False, "")
        try:
            res = await browser_bridge.call(method, params, safety=safety, probe=probe)
        except Exception as exc:
            return (True, False, str(exc)) if _is_blindfold_error(exc) else (False, False, str(exc))
        if isinstance(res, dict) and res.get("ok") is False:
            return (False, False, str(res.get("error") or res.get("message") or ""))
        return (True, True, "")

    async def undo_last(
        self, *, adapter: Any = None, browser_bridge: Any = None, safety: Any = None,
        probe: Any = None, platform: str | None = None, hotkey_runner: Callable[[str], Any] | None = None,
    ) -> UndoOutcome:
        """Pop the latest OpenDive action and execute its clean reverse operation."""
        _ = adapter
        if not self._stack:
            return UndoOutcome(ok=False, description="Nothing to undo", remaining=0, message="No recent OpenDive action to undo")
        rec = self._stack.pop()
        plat = (platform or sys.platform).lower()
        is_mac = plat == "darwin" or plat.startswith("mac")

        if rec.kind == "close_tab":
            desc = f'Reopened tab "{rec.tab_title or rec.url or "closed tab"}"'
            if rec.url:
                handled, ok, msg = await self._try_bridge_call(browser_bridge, "open_url", {"url": rec.url}, safety=safety, probe=probe)
                if handled:
                    return UndoOutcome(ok=ok, description=desc, remaining=self.remaining, kind=rec.kind, message=msg or desc)
            ok, msg = self._run_hotkey("cmd+shift+t" if is_mac else "ctrl+shift+t", hotkey_runner)
            return UndoOutcome(ok=ok, description=desc, remaining=self.remaining, kind=rec.kind, message=msg or desc)

        if rec.kind == "navigate":
            desc = f"Navigated back from {rec.url or rec.description}"
            handled, ok, msg = await self._try_bridge_call(browser_bridge, "history_back", {}, safety=safety, probe=probe)
            if handled:
                return UndoOutcome(ok=ok, description=desc, remaining=self.remaining, kind=rec.kind, message=msg or desc)
            ok, msg = self._run_hotkey("cmd+[" if is_mac else "alt+left", hotkey_runner)
            return UndoOutcome(ok=ok, description=desc, remaining=self.remaining, kind=rec.kind, message=msg or desc)

        if rec.kind in ("type_dom", "dictate"):
            desc = f"Undid {rec.description}"
            if rec.kind == "type_dom":
                handled, ok, msg = await self._try_bridge_call(browser_bridge, "undo_edit", {}, safety=safety, probe=probe)
                if handled:
                    return UndoOutcome(ok=ok, description=desc, remaining=self.remaining, kind=rec.kind, message=msg or desc)
            ok, msg = self._run_hotkey("cmd+z" if is_mac else "ctrl+z", hotkey_runner)
            return UndoOutcome(ok=ok, description=desc, remaining=self.remaining, kind=rec.kind, message=msg or desc)

        if rec.kind == "file_move":
            return self._undo_file_move(rec)

        return UndoOutcome(ok=False, description=f"Unsupported undo kind: {rec.kind}", remaining=self.remaining, kind=str(rec.kind))

    def _undo_file_move(self, rec: UndoRecord) -> UndoOutcome:
        src_raw = rec.params.get("src") or rec.params.get("source")
        dst_raw = rec.params.get("dst") or rec.params.get("dest") or rec.params.get("destination")
        if not src_raw or not dst_raw:
            return UndoOutcome(ok=False, description=f"Cannot reverse {rec.description}", remaining=self.remaining, kind=rec.kind, message="Missing src or dst path")
        src_path, dst_path = Path(str(src_raw)), Path(str(dst_raw))
        if not dst_path.exists():
            return UndoOutcome(ok=False, description=f"Cannot restore {src_path.name}", remaining=self.remaining, kind=rec.kind, message=f"Moved file not found at {dst_path}")
        if src_path.exists():
            return UndoOutcome(ok=False, description=f"Cannot restore {src_path.name}", remaining=self.remaining, kind=rec.kind, message=f"Refusing to overwrite existing {src_path}")
        with contextlib.suppress(OSError):
            src_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            dst_path.rename(src_path)
        except OSError as exc:
            return UndoOutcome(ok=False, description=f"Failed to restore {src_path.name}", remaining=self.remaining, kind=rec.kind, message=str(exc))
        desc = f"Restored {src_path.name} to {src_path.parent}"
        return UndoOutcome(ok=True, description=desc, remaining=self.remaining, kind=rec.kind, message=desc)


__all__ = ["TransactionalUndoStack", "UndoKind", "UndoOutcome", "UndoRecord", "is_undo_utterance"]
