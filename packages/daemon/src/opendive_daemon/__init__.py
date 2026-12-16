"""OpenDive daemon and CLI package."""

from __future__ import annotations

from opendive_daemon.cli import (
    EXIT_ERROR,
    EXIT_ESCALATE_SYSTEM1,
    EXIT_OK,
    execute_plan,
    main,
    run_exec,
)
from opendive_daemon.doctor import (
    DoctorCheck,
    DoctorReport,
    recommend_profile,
    run_doctor,
)
from opendive_daemon.headless import (
    DispatchOutcome,
    HeadlessDaemon,
    PendingConfirmation,
)
from opendive_daemon.runner import AudioPipelineRunner, run_headless_loop, run_ws_server_loop
from opendive_daemon.telemetry import LatencyLogger, LatencyRecord, current_rss_mb
from opendive_daemon.ws_server import LoopbackWsServer, StdinEofWatcher, start_stdin_eof_watcher

__all__ = [
    "EXIT_ERROR",
    "EXIT_ESCALATE_SYSTEM1",
    "EXIT_OK",
    "AudioPipelineRunner",
    "DispatchOutcome",
    "DoctorCheck",
    "DoctorReport",
    "HeadlessDaemon",
    "LatencyLogger",
    "LatencyRecord",
    "LoopbackWsServer",
    "PendingConfirmation",
    "StdinEofWatcher",
    "current_rss_mb",
    "execute_plan",
    "main",
    "recommend_profile",
    "run_doctor",
    "run_exec",
    "run_headless_loop",
    "run_ws_server_loop",
    "start_stdin_eof_watcher",
]
