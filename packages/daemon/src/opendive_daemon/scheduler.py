"""Local cron and one-shot scheduled workflows with strict Code > Model safety.

Persists schedules atomically (``0600``) in ``~/.config/opendive/schedules.json``
(strictly isolated in tests via ``OPENDIVE_CACHE_DIR`` / ``OPENDIVE_TEST_MODE``).
Supports natural phrases:
- "in 10 minutes remind me to check the oven"
- "every day at 9am open Calendar"
- "every 30 minutes remind me to stretch"
- "list my schedules" / "clear all schedules"

Safety invariants:
- Unattended RED / destructive / shell-denied commands are HARD-BLOCKED at both
  registration and execution time.
- Blindfold is re-verified at fire time; screen actions are skipped when Blindfold is active.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from opendive_daemon.diag_log import log_diag
from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.events import DaemonState, ExecutionTier, TriggerSource
from opendive_router import safety_gate as _sg

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

ScheduleKind = Literal["once", "interval", "daily"]
ScheduleActionType = Literal["reminder", "command"]

MAX_SCHEDULES = 32
_MIN_INTERVAL_S = 10

_LIST_SCHED_RE = re.compile(
    r"(?i)^(?:list|show|what\s+are)\s+(?:my\s+|the\s+)?(?:active\s+)?(?:cron\s+|scheduled\s+)?(?:schedules?|timers?|reminders?|cron\s+jobs?)[.!?\s]*$"
)
_CLEAR_SCHED_RE = re.compile(
    r"(?i)^(?:clear|cancel|delete|remove)\s+(?:all\s+)?(?:my\s+|the\s+)?(?:schedules?|timers?|reminders?|cron\s+jobs?)[.!?\s]*$"
)
_IN_DURATION_RE = re.compile(
    r"(?i)^(?:please\s+)?in\s+(?P<amount>\d+)\s*(?P<unit>seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\s*,?\s*"
    r"(?:(?:remind\s+me(?:\s+to)?\s+(?P<rem>.+))|(?P<cmd>.+))$"
)
_EVERY_INTERVAL_RE = re.compile(
    r"(?i)^(?:please\s+)?every\s+(?P<amount>\d+)\s*(?P<unit>seconds?|secs?|minutes?|mins?|hours?|hrs?)\s*,?\s*"
    r"(?:(?:remind\s+me(?:\s+to)?\s+(?P<rem>.+))|(?P<cmd>.+))$"
)
_DAILY_AT_RE = re.compile(
    r"(?i)^(?:please\s+)?every\s+day\s+at\s+(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>am|pm)?\s*,?\s*"
    r"(?:(?:remind\s+me(?:\s+to)?\s+(?P<rem>.+))|(?P<cmd>.+))$"
)


class ScheduledTask(BaseModel):
    """Persisted local schedule entry (strictly non-destructive)."""

    model_config = ConfigDict(extra="forbid")

    schedule_id: str
    kind: ScheduleKind
    action_type: ScheduleActionType
    payload: str = Field(min_length=1, max_length=240)
    label: str = Field(min_length=1, max_length=180)
    next_run_epoch: float = Field(gt=0.0)
    interval_s: int | None = Field(default=None, ge=_MIN_INTERVAL_S)
    daily_hour: int | None = Field(default=None, ge=0, le=23)
    daily_minute: int | None = Field(default=None, ge=0, le=59)
    enabled: bool = True


def default_schedules_path() -> Path | None:
    """Resolve isolated schedules.json path (in-memory only during pytest unless OPENDIVE_CACHE_DIR set)."""
    env_cache = os.environ.get("OPENDIVE_CACHE_DIR", "").strip()
    if env_cache:
        return Path(env_cache).expanduser() / "schedules.json"
    if os.environ.get("OPENDIVE_TEST_MODE") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
        return None
    return Path.home() / ".config" / "opendive" / "schedules.json"


def _unit_seconds(unit: str) -> int:
    low = unit.strip().lower()
    if low.startswith("h"):
        return 3600
    if low.startswith("m"):
        return 60
    return 1


def _next_daily_epoch(hour: int, minute: int, *, now_epoch: float) -> float:
    now_dt = datetime.fromtimestamp(now_epoch)
    target = now_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now_dt:
        target += timedelta(days=1)
    return target.timestamp()


def validate_scheduled_payload(action_type: ScheduleActionType, payload: str) -> str | None:
    """Return an error reason if ``payload`` is unsafe for unattended execution, else None."""
    cleaned = " ".join((payload or "").strip().split())
    if not cleaned:
        return "empty_payload"
    if action_type == "command":
        if _sg.is_denied_shell_text(cleaned):
            return "blocked_shell_pattern"
        destructive, rule = _sg.is_destructive_utterance(cleaned)
        if destructive:
            return f"unattended_red_blocked:{rule}"
    return None


def parse_schedule_intent(
    text: str, *, now_epoch: float | None = None
) -> tuple[ScheduledTask | None, str | None]:
    """Parse a natural scheduling phrase into ``(ScheduledTask, rejection_reason)``."""
    raw = " ".join((text or "").strip().split())
    if not raw or len(raw) > 260:
        return (None, None)
    now = time.time() if now_epoch is None else now_epoch
    sid = f"sch_{uuid4().hex[:8]}"

    if (m := _IN_DURATION_RE.match(raw)) is not None:
        amt = int(m.group("amount"))
        secs = max(1, amt * _unit_seconds(m.group("unit")))
        rem, cmd = m.group("rem"), m.group("cmd")
        action_type: ScheduleActionType = "reminder" if rem else "command"
        payload = (rem or cmd or "").strip(" .!?")
        if (err := validate_scheduled_payload(action_type, payload)) is not None:
            return (None, err)
        return (ScheduledTask(schedule_id=sid, kind="once", action_type=action_type, payload=payload, label=f"In {amt} {m.group('unit')}: {payload[:80]}", next_run_epoch=now + secs), None)

    if (m := _EVERY_INTERVAL_RE.match(raw)) is not None:
        amt = int(m.group("amount"))
        secs = amt * _unit_seconds(m.group("unit"))
        if secs < _MIN_INTERVAL_S:
            return (None, f"interval_too_short_min_{_MIN_INTERVAL_S}s")
        rem, cmd = m.group("rem"), m.group("cmd")
        action_type = "reminder" if rem else "command"
        payload = (rem or cmd or "").strip(" .!?")
        if (err := validate_scheduled_payload(action_type, payload)) is not None:
            return (None, err)
        return (ScheduledTask(schedule_id=sid, kind="interval", action_type=action_type, payload=payload, label=f"Every {amt} {m.group('unit')}: {payload[:80]}", next_run_epoch=now + secs, interval_s=secs), None)

    if (m := _DAILY_AT_RE.match(raw)) is not None:
        hour, minute = int(m.group("hour")), int(m.group("minute") or 0)
        ampm = (m.group("ampm") or "").lower()
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return (None, "invalid_time")
        rem, cmd = m.group("rem"), m.group("cmd")
        action_type = "reminder" if rem else "command"
        payload = (rem or cmd or "").strip(" .!?")
        if (err := validate_scheduled_payload(action_type, payload)) is not None:
            return (None, err)
        return (ScheduledTask(schedule_id=sid, kind="daily", action_type=action_type, payload=payload, label=f"Daily {hour:02d}:{minute:02d}: {payload[:80]}", next_run_epoch=_next_daily_epoch(hour, minute, now_epoch=now), daily_hour=hour, daily_minute=minute), None)
    return (None, None)


class ScheduleStore:
    """Atomic 0600 JSON persistence for local ``ScheduledTask`` entries."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._items: dict[str, ScheduledTask] = {}
        self._load()

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        with contextlib.suppress(Exception):
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for entry in raw[:MAX_SCHEDULES]:
                    with contextlib.suppress(Exception):
                        task = ScheduledTask.model_validate(entry)
                        if validate_scheduled_payload(task.action_type, task.payload) is None:
                            self._items[task.schedule_id] = task

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        data = [item.model_dump(mode="json") for item in self._items.values()]
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o600)
        os.replace(tmp, self._path)

    def add(self, task: ScheduledTask) -> ScheduledTask:
        if (err := validate_scheduled_payload(task.action_type, task.payload)) is not None:
            raise ValueError(err)
        with self._lock:
            if len(self._items) >= MAX_SCHEDULES:
                oldest = next(iter(self._items))
                self._items.pop(oldest, None)
            self._items[task.schedule_id] = task
            self._save()
        return task

    def remove(self, schedule_id: str) -> bool:
        with self._lock:
            removed = self._items.pop(schedule_id, None) is not None
            if removed:
                self._save()
            return removed

    def clear(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
            self._save()
            return n

    def list_all(self) -> list[ScheduledTask]:
        with self._lock:
            return list(self._items.values())


class WorkflowScheduler:
    """Lightweight background loop firing due ``ScheduledTask`` entries safely."""

    def __init__(
        self,
        daemon: HeadlessDaemon,
        *,
        store: ScheduleStore | None = None,
        clock: Callable[[], float] = time.time,
        tick_s: float = 1.0,
    ) -> None:
        self._daemon = daemon
        self.store = store or ScheduleStore(default_schedules_path())
        self._clock = clock
        self._tick_s = max(0.05, float(tick_s))
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        if self.store.list_all():
            self.start()

    def start(self) -> None:
        if self._stop_evt.is_set():
            self._stop_evt.clear()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._loop, name="opendive-scheduler", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        self._thread = None

    def _is_blindfolded(self) -> bool:
        probe = ContextProbe(utterance="scheduled_task", trigger_source=TriggerSource.CLI)
        if self._daemon.adapter is not None:
            with contextlib.suppress(Exception):
                win = self._daemon.adapter.get_active_window()
                probe = ContextProbe(
                    utterance="scheduled_task",
                    trigger_source=TriggerSource.CLI,
                    os=win.os_name,
                    session_type=win.session_type,
                    active_app=win.app_name,
                    active_window_title=win.window_title,
                    active_url=win.url,
                )
        bf_cfg = _sg.blindfold_config_from_config(self._daemon.config, redactor_ready=False)
        return bool(_sg.check_blindfold(probe, bf_cfg).blocked)

    def tick_once(self) -> list[ScheduledTask]:
        """Evaluate all schedules once and execute any due entries."""
        now = self._clock()
        fired: list[ScheduledTask] = []
        for task in self.store.list_all():
            if not task.enabled or task.next_run_epoch > now:
                continue
            if task.kind == "once":
                self.store.remove(task.schedule_id)
            elif task.kind == "interval" and task.interval_s:
                self.store.add(task.model_copy(update={"next_run_epoch": now + task.interval_s}))
            elif task.kind == "daily" and task.daily_hour is not None and task.daily_minute is not None:
                nxt = _next_daily_epoch(task.daily_hour, task.daily_minute, now_epoch=now + 1.0)
                self.store.add(task.model_copy(update={"next_run_epoch": nxt}))
            self._fire_task(task)
            fired.append(task)
        return fired

    def _fire_task(self, task: ScheduledTask) -> None:
        if validate_scheduled_payload(task.action_type, task.payload) is not None:
            log_diag(f"schedule_blocked_unsafe: id={task.schedule_id}")
            return
        log_diag(f"schedule_fired: id={task.schedule_id} type={task.action_type} payload={task.payload!r}")
        if task.action_type == "reminder":
            msg = f"Reminder: {task.payload}"
            self._daemon._emit(ev.QaAnswerEvent(query=task.label, answer=msg, source="general", speaking_tts=bool(self._daemon.config.audio.talkback_enabled)))
            self._daemon._emit(ev.ActionResultEvent(action_id=task.schedule_id, status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=0.0, model_calls=0))
            return
        if self._is_blindfolded():
            log_diag(f"schedule_skipped_blindfold: id={task.schedule_id}")
            return
        if not self._daemon.dry_run:
            with contextlib.suppress(Exception):
                self._daemon.on_utterance(task.payload, TriggerSource.CLI)

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            with contextlib.suppress(Exception):
                self.tick_once()
            self._stop_evt.wait(timeout=self._tick_s)


def get_scheduler(daemon: HeadlessDaemon) -> WorkflowScheduler:
    """Lazily attach and return the daemon's ``WorkflowScheduler``."""
    sched = getattr(daemon, "_workflow_scheduler", None)
    if not isinstance(sched, WorkflowScheduler):
        sched = WorkflowScheduler(daemon)
        daemon._workflow_scheduler = sched  # type: ignore[attr-defined]
    return sched


def try_handle_schedule_command(
    daemon: HeadlessDaemon, text: str, *, stt_ms: float = 0.0
) -> DispatchOutcome | None:
    """Handle natural schedule create/list/clear phrases in < 1 ms at $0 LLM cost."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    sched = get_scheduler(daemon)

    if _CLEAR_SCHED_RE.match(cleaned):
        n = sched.store.clear()
        msg = f"Cleared {n} schedule(s)" if n else "No active schedules"
        if daemon.fsm.state == DaemonState.ARMED:
            daemon._emit(daemon.fsm.complete("schedules_cleared"))
        daemon._emit(ev.ActionResultEvent(action_id=f"sch-{uuid4().hex[:8]}", status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms), model_calls=0))
        return DispatchOutcome(status="executed", state=daemon.fsm.state, tier="scheduler", message=msg, total_ms=max(0.0, stt_ms))

    if _LIST_SCHED_RE.match(cleaned):
        items = sched.store.list_all()
        msg = "; ".join(f"{it.schedule_id}: {it.label}" for it in items) if items else "No active schedules"
        if daemon.fsm.state == DaemonState.ARMED:
            daemon._emit(daemon.fsm.complete("schedules_listed"))
        daemon._emit(ev.ActionResultEvent(action_id=f"sch-{uuid4().hex[:8]}", status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms), model_calls=0))
        return DispatchOutcome(status="executed", state=daemon.fsm.state, tier="scheduler", message=msg, total_ms=max(0.0, stt_ms))

    task, rejection = parse_schedule_intent(cleaned)
    if rejection is not None:
        msg = f"Schedule blocked for safety ({rejection}): destructive commands cannot run unattended"
        if daemon.fsm.state == DaemonState.ARMED:
            daemon._emit(daemon.fsm.complete("schedule_rejected"))
        daemon._emit(ev.ActionResultEvent(action_id=f"sch-{uuid4().hex[:8]}", status="rejected", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms), model_calls=0))
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, tier="scheduler", message=msg, total_ms=max(0.0, stt_ms))
    if task is None:
        return None
    sched.store.add(task)
    sched.start()
    msg = f"Scheduled ({task.schedule_id}): {task.label}"
    if daemon.fsm.state == DaemonState.ARMED:
        daemon._emit(daemon.fsm.complete("schedule_saved"))
    daemon._emit(ev.ActionResultEvent(action_id=task.schedule_id, status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms), model_calls=0))
    return DispatchOutcome(status="executed", state=daemon.fsm.state, tier="scheduler", message=msg, total_ms=max(0.0, stt_ms))


def register_schedules_subparser(subparsers: Any) -> None:
    """Register ``opendive schedules list|add|remove|clear`` CLI subcommands."""
    p = subparsers.add_parser("schedules", help="Manage local scheduled workflows and reminders.")
    sub = p.add_subparsers(dest="schedules_cmd", required=True)
    sub.add_parser("list", help="List all persisted schedules.")
    add_p = sub.add_parser("add", help="Add a schedule using natural text (e.g. 'every day at 9am open Calendar').")
    add_p.add_argument("phrase", help="Natural schedule phrase.")
    rm_p = sub.add_parser("remove", help="Remove a schedule by ID.")
    rm_p.add_argument("schedule_id", help="Schedule ID to remove.")
    sub.add_parser("clear", help="Clear all persisted schedules.")


def run_schedules_cli(args: argparse.Namespace) -> int:
    """Execute ``opendive schedules`` CLI actions."""
    store = ScheduleStore(default_schedules_path())
    cmd = str(getattr(args, "schedules_cmd", ""))
    if cmd == "list":
        print(json.dumps([t.model_dump(mode="json") for t in store.list_all()], indent=2))
        return 0
    if cmd == "add":
        task, err = parse_schedule_intent(str(args.phrase))
        if err or task is None:
            print(f"Schedule rejected: {err or 'could_not_parse'}")
            return 1
        store.add(task)
        print(json.dumps(task.model_dump(mode="json"), indent=2))
        return 0
    if cmd == "remove":
        return 0 if store.remove(str(args.schedule_id)) else 1
    if cmd == "clear":
        print(json.dumps({"cleared": store.clear()}))
        return 0
    return 1


__all__ = ["ScheduleStore", "ScheduledTask", "WorkflowScheduler", "default_schedules_path", "get_scheduler", "parse_schedule_intent", "register_schedules_subparser", "run_schedules_cli", "try_handle_schedule_command", "validate_scheduled_payload"]
