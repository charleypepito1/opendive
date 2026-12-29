"""Learn-Once, Replay-Free deterministic multi-step workflow compiler and $0 replay engine.

Records verified, non-destructive multi-step desktop/browser trajectories from successful Vision/DOM runs,
auto-parameterizes user-supplied query/text slots (e.g. "search youtube for {query}"), persists safely
under CaMeL anti-poisoning rules, and replays matching future commands deterministically at $0 LLM cost
with automatic self-healing fallback to live Vision/DOM if any step fails.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from opendive_daemon.diag_log import log_diag
from opendive_daemon.workflow_replay import (
    _fill_param,
    _run_compiled_step,
    replay_compiled_workflow,
)
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_protocol.events import ScreenRect
from opendive_router import safety_gate as _sg
from opendive_router.skill_schema import BLOCKED_CHORDS, POISON_PATTERN_RE

CompiledAction = Literal[
    "open_url", "open_app", "focus_app", "window_manage", "press_hotkey",
    "dom_click", "dom_type", "scroll", "click_xy", "type_xy",
]

MAX_COMPILED_STEPS = 10
MAX_STORED_WORKFLOWS = 128
QUARANTINE_FAILURE_LIMIT = 2

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SAFE_URL_RE = re.compile(r"^https?://[^\s]{3,500}$", re.IGNORECASE)
_LEAD_FILLER_RE = re.compile(r"^(?:(?:hey\s+opendive|opendive|ok(?:ay)?|hey|yo|please|can\s+you|could\s+you|would\s+you|just|go\s+ahead\s+and)\s+)+", re.IGNORECASE)
_TRAIL_FILLER_RE = re.compile(r"(?:\s+(?:please|thanks|thank\s+you|for\s+me|right\s+now|again))?[.!?\s]*$", re.IGNORECASE)
_SELF_CONTAINED_START = frozenset({"open_url", "open_app", "focus_app"})


def normalize_utterance_key(text: str) -> str:
    """Normalize a command utterance into a stable lowercase template key."""
    first_line = (text or "").split("\n", 1)[0].strip()
    stripped = _TRAIL_FILLER_RE.sub("", _LEAD_FILLER_RE.sub("", first_line).strip()).strip()
    return " ".join(re.sub(r"[^a-z0-9\s./_-]", " ", stripped.lower()).split())


def extract_etld_scope(url: str | None) -> str:
    """Extract normalized host scope from an HTTP(S) URL (empty string for non-web)."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        host = (urlparse(raw).hostname or "").strip().lower().rstrip(".")
    except Exception:
        return ""
    if host.startswith("www."):
        host = host[4:]
    return host


def _check_safe_string(val: str, *, allow_url: bool = False) -> None:
    if not val:
        return
    if _CTRL_RE.search(val):
        raise ValueError("Control characters rejected in compiled workflow")
    if _sg.is_denied_shell_text(val):
        raise ValueError("DENY_TEXT shell pattern rejected in compiled workflow")
    if not allow_url and POISON_PATTERN_RE.search(val):
        raise ValueError("CaMeL anti-poisoning rule rejected compiled workflow text")


class CompiledStep(BaseModel):
    """Single closed-schema deterministic replay step (strictly non-destructive, CaMeL-safe)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: CompiledAction
    target: str = Field(default="", max_length=500)
    value: str = Field(default="", max_length=300)
    submit: bool = False
    rel_x: float | None = Field(default=None, ge=0.0, le=1.0)
    rel_y: float | None = Field(default=None, ge=0.0, le=1.0)
    icon_id: str = Field(default="", max_length=80)
    anchor_text: str = Field(default="", max_length=120)
    wait_ms: int = Field(default=0, ge=0, le=1500)

    @model_validator(mode="after")
    def _validate_safety(self) -> CompiledStep:
        if self.action == "open_url":
            if not _SAFE_URL_RE.fullmatch(self.target):
                raise ValueError(f"open_url step requires http/https URL: {self.target!r}")
            _check_safe_string(self.target, allow_url=True)
            return self
        _check_safe_string(self.target, allow_url=False)
        _check_safe_string(self.value, allow_url=False)
        if self.action == "press_hotkey":
            mod_alias = {"command": "cmd", "meta": "cmd", "super": "cmd", "control": "ctrl", "option": "alt"}
            parts = [mod_alias.get(p.strip().lower(), p.strip().lower()) for p in self.target.split("+") if p.strip()]
            norm = "+".join(p.title() for p in parts)
            if not parts or norm in BLOCKED_CHORDS or "+".join(parts) in {"cmd+v", "ctrl+v"}:
                raise ValueError(f"Blocked or unsafe hotkey in compiled workflow: {self.target!r}")
        if _sg.is_destructive_target(self.target, action=self.action, submit=self.submit):
            raise ValueError(f"Destructive target cannot be compiled: {self.target!r}")
        return self


class CompiledWorkflow(BaseModel):
    """Persisted deterministic multi-step workflow compiled from a verified execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow_id: str = Field(pattern=r"^cwf_[a-z0-9_]{6,48}$")
    template: str = Field(min_length=2, max_length=220)
    param_name: str = Field(default="", max_length=32)
    app_scope: str = Field(default="", max_length=120)
    etld_scope: str = Field(default="", max_length=120)
    steps: tuple[CompiledStep, ...] = Field(min_length=1, max_length=MAX_COMPILED_STEPS)
    verified_runs: int = Field(default=1, ge=1)
    replay_hits: int = Field(default=0, ge=0)
    consecutive_failures: int = Field(default=0, ge=0)
    quarantined: bool = False
    last_used_at: float = 0.0


def default_workflow_store_path() -> Path | None:
    """Resolve isolated compiled workflow store path (None/in-memory during pytest unless OPENDIVE_CACHE_DIR set)."""
    env_cache = os.environ.get("OPENDIVE_CACHE_DIR", "").strip()
    if env_cache:
        return Path(env_cache).expanduser() / "compiled_workflows.json"
    if os.environ.get("OPENDIVE_TEST_MODE") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
        return None
    return Path.home() / ".config" / "opendive" / "skills" / "compiled_workflows.json"


def record_visual_step_for_compiler(
    recorded: list[dict[str, Any]],
    step: VisualPlanStep,
    *,
    logical_xy: tuple[float, float] | None,
    cur_bounds: ScreenRect | None,
) -> None:
    """Capture a verified, non-destructive visual step in compact dict form for post-run compilation."""
    if step.is_destructive_ui or len(recorded) >= MAX_COMPILED_STEPS:
        return
    if _sg.is_destructive_target(step.label, step.target_ref, action=step.action, submit=step.submit):
        return
    if step.text and _sg.is_denied_shell_text(step.text):
        return
    rel_x = rel_y = None
    if logical_xy is not None and cur_bounds is not None and cur_bounds.width > 0 and cur_bounds.height > 0:
        rx = (logical_xy[0] - cur_bounds.x) / cur_bounds.width
        ry = (logical_xy[1] - cur_bounds.y) / cur_bounds.height
        if 0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0:
            rel_x, rel_y = round(rx, 4), round(ry, 4)

    act = step.action
    if act == "open_url" and step.text:
        raw_url = step.text.strip()
        url = raw_url if raw_url.lower().startswith(("http://", "https://")) else f"https://{raw_url}"
        recorded.append({"action": "open_url", "target": url, "wait_ms": 250})
    elif act in {"open_app", "focus_app"} and (step.text or step.label):
        recorded.append({"action": act, "target": (step.text or step.label).strip(), "wait_ms": 200})
    elif act == "window_manage" and step.text:
        recorded.append({"action": "window_manage", "target": step.text.strip(), "value": (step.label or "").strip(), "wait_ms": 100})
    elif act == "press" and step.text:
        recorded.append({"action": "press_hotkey", "target": step.text.strip(), "wait_ms": 80})
    elif act == "scroll":
        recorded.append({"action": "scroll", "target": (step.direction or "down").strip().lower(), "value": str(int(step.amount or 360)), "wait_ms": 60})
    elif act == "click":
        label = (step.label or step.target_ref or "").strip()
        if label:
            recorded.append({"action": "dom_click", "target": label, "rel_x": rel_x, "rel_y": rel_y, "wait_ms": 120})
        elif rel_x is not None and rel_y is not None:
            recorded.append({"action": "click_xy", "rel_x": rel_x, "rel_y": rel_y, "wait_ms": 120})
    elif act == "type" and step.text is not None:
        label = (step.label or step.target_ref or "").strip()
        kind: CompiledAction = "dom_type" if label else "type_xy"
        if kind == "dom_type" or (rel_x is not None and rel_y is not None):
            recorded.append({"action": kind, "target": label, "value": step.text, "submit": bool(step.submit), "rel_x": rel_x, "rel_y": rel_y, "wait_ms": 120})


def attach_anchors_to_last_step(
    recorded: list[dict[str, Any]],
    *,
    icon_id: str = "",
    anchor_text: str = "",
) -> None:
    """Attach learned visual icon patch ID and/or G-Buffer text anchor to the most recent recorded click/type."""
    if not recorded:
        return
    last = recorded[-1]
    if last.get("action") not in {"dom_click", "dom_type", "click_xy", "type_xy"}:
        return
    if icon_id:
        last["icon_id"] = icon_id[:80]
    if anchor_text and not _sg.is_destructive_target(anchor_text, action=str(last.get("action") or "")):
        last["anchor_text"] = anchor_text[:120]


def _parameterize_steps(norm_key: str, raw_steps: list[dict[str, Any]]) -> tuple[str, str, list[dict[str, Any]]]:
    """Auto-parameterize a single user-supplied query slot when typed text appears verbatim in the utterance."""
    for idx, st in enumerate(raw_steps):
        if st.get("action") in {"dom_type", "type_xy"}:
            typed_norm = normalize_utterance_key(str(st.get("value") or ""))
            if len(typed_norm) >= 3 and typed_norm != norm_key and re.search(rf"(?<!\w){re.escape(typed_norm)}(?!\w)", norm_key):
                template = re.sub(rf"(?<!\w){re.escape(typed_norm)}(?!\w)", "{query}", norm_key, count=1)
                if template != "{query}" and len(template.replace("{query}", "").strip()) >= 3:
                    updated = [dict(s) for s in raw_steps]
                    updated[idx]["value"] = "{query}"
                    return (template, "query", updated)
    return (norm_key, "", raw_steps)


def _match_template(template: str, param_name: str, norm_utt: str) -> dict[str, str] | None:
    if not param_name:
        return {} if norm_utt == template else None
    placeholder = "{" + param_name + "}"
    if placeholder not in template:
        return None
    parts = template.split(placeholder, 1)
    pat = f"^{re.escape(parts[0])}(?P<val>.+?){re.escape(parts[1])}$"
    if (m := re.match(pat, norm_utt)) is None:
        return None
    val = m.group("val").strip()
    if not val or len(val) > 200 or _sg.is_denied_shell_text(val) or POISON_PATTERN_RE.search(val):
        return None
    return {param_name: val}


class WorkflowStore:
    """Thread-safe atomic store of compiled deterministic workflows."""

    def __init__(self, path: Path | str | None = None, *, use_default_path: bool = True) -> None:
        self.path: Path | None = Path(path) if path is not None else (default_workflow_store_path() if use_default_path else None)
        self._lock = threading.RLock()
        self._workflows: dict[str, CompiledWorkflow] = {}
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        with contextlib.suppress(Exception):
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw[:MAX_STORED_WORKFLOWS]:
                    with contextlib.suppress(Exception):
                        wf = CompiledWorkflow.model_validate(item)
                        self._workflows[wf.workflow_id] = wf

    def _save_locked(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([w.model_dump(mode="json") for w in self._workflows.values()], indent=2)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(payload, encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o600)
        tmp.replace(self.path)

    def list_workflows(self) -> list[CompiledWorkflow]:
        with self._lock:
            return list(self._workflows.values())

    def save_workflow(self, wf: CompiledWorkflow) -> None:
        with self._lock:
            self._workflows[wf.workflow_id] = wf
            self._save_locked()

    def delete_workflow(self, workflow_id: str) -> bool:
        with self._lock:
            removed = self._workflows.pop(workflow_id, None) is not None
            if removed:
                self._save_locked()
            return removed

    def compile_and_save(
        self, utterance: str, recorded_steps: Sequence[Mapping[str, Any]], *,
        app_id: str = "", url: str = "", blindfold_active: bool = False,
    ) -> CompiledWorkflow | None:
        """Compile verified non-destructive steps into a reusable $0 workflow and persist atomically."""
        if blindfold_active or not recorded_steps or len(recorded_steps) > MAX_COMPILED_STEPS:
            return None
        if "[CO-WORK MODE:" in utterance or "[RETRY:" in utterance or "[DRAFT-ONLY MODE:" in utterance or _sg.is_destructive_utterance(utterance)[0]:
            return None
        norm_key = normalize_utterance_key(utterance)
        if len(norm_key) < 4 or len(norm_key) > 220:
            return None
        template, param_name, step_dicts = _parameterize_steps(norm_key, [dict(s) for s in recorded_steps])
        if len(template) < 2 or len(template) > 220:
            return None
        try:
            steps = tuple(CompiledStep.model_validate(s) for s in step_dicts)
        except Exception:
            return None
        scope_app = app_id.strip()[:120]
        etld = ("" if steps[0].action in _SELF_CONTAINED_START else extract_etld_scope(url))[:120]
        wf_id = f"cwf_{hashlib.sha256(f'{template}|{scope_app.lower()}|{etld}'.encode()).hexdigest()[:12]}"
        try:
            with self._lock:
                prev = self._workflows.get(wf_id)
                wf = CompiledWorkflow(
                    workflow_id=wf_id, template=template, param_name=param_name, app_scope=scope_app, etld_scope=etld,
                    steps=steps, verified_runs=(prev.verified_runs + 1) if prev is not None else 1,
                    replay_hits=prev.replay_hits if prev is not None else 0, consecutive_failures=0, quarantined=False, last_used_at=time.time(),
                )
                self._workflows[wf_id] = wf
                if len(self._workflows) > MAX_STORED_WORKFLOWS:
                    self._workflows.pop(min(self._workflows.values(), key=lambda w: w.last_used_at).workflow_id, None)
                self._save_locked()
                log_diag(f"workflow_compiled: steps={len(wf.steps)}")
                return wf
        except Exception:
            return None

    def match(self, utterance: str, *, app_id: str = "", url: str = "") -> tuple[CompiledWorkflow, dict[str, str]] | None:
        """Find an active (non-quarantined) compiled workflow matching ``utterance`` and scope."""
        if _sg.is_destructive_utterance(utterance)[0] or "[CO-WORK MODE:" in utterance or "[RETRY:" in utterance:
            return None
        norm_utt = normalize_utterance_key(utterance)
        if not norm_utt:
            return None
        active_etld = extract_etld_scope(url)
        active_app = app_id.strip().lower()
        with self._lock:
            candidates = [w for w in self._workflows.values() if not w.quarantined]
        # Prefer exact matches before parameterized templates, highest replay_hits first.
        candidates.sort(key=lambda w: (bool(w.param_name), -w.replay_hits, -w.verified_runs))
        for wf in candidates:
            if wf.etld_scope and wf.steps[0].action not in _SELF_CONTAINED_START and wf.etld_scope != active_etld:
                continue
            if wf.app_scope and wf.steps[0].action not in _SELF_CONTAINED_START and active_app and wf.app_scope.lower() != active_app:
                continue
            params = _match_template(wf.template, wf.param_name, norm_utt)
            if params is not None:
                return (wf, params)
        return None

    def record_replay_result(self, workflow_id: str, *, ok: bool) -> CompiledWorkflow | None:
        with self._lock:
            wf = self._workflows.get(workflow_id)
            if wf is None:
                return None
            if ok:
                updated = wf.model_copy(update={"replay_hits": wf.replay_hits + 1, "consecutive_failures": 0, "last_used_at": time.time()})
            else:
                fails = wf.consecutive_failures + 1
                updated = wf.model_copy(update={"consecutive_failures": fails, "quarantined": fails >= QUARANTINE_FAILURE_LIMIT, "last_used_at": time.time()})
            self._workflows[workflow_id] = updated
            self._save_locked()
            return updated

    def forget(self, phrase: str) -> int:
        norm = normalize_utterance_key(phrase)
        with self._lock:
            keys = [k for k, w in self._workflows.items() if norm and (norm in w.template or norm == w.workflow_id)]
            for k in keys:
                self._workflows.pop(k, None)
            if keys:
                self._save_locked()
            return len(keys)

    def clear(self) -> int:
        with self._lock:
            n = len(self._workflows)
            self._workflows.clear()
            self._save_locked()
            return n


__all__ = [
    "CompiledAction", "CompiledStep", "CompiledWorkflow", "WorkflowStore",
    "_fill_param", "_run_compiled_step", "attach_anchors_to_last_step",
    "default_workflow_store_path", "extract_etld_scope", "normalize_utterance_key",
    "record_visual_step_for_compiler", "replay_compiled_workflow",
]
