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
from opendive_daemon.headless import (
    DispatchOutcome,
    HeadlessDaemon,
    PendingConfirmation,
)
from opendive_daemon.runner import AudioPipelineRunner, run_headless_loop
from opendive_daemon.telemetry import LatencyLogger, LatencyRecord, current_rss_mb

__all__ = [
    "EXIT_ERROR",
    "EXIT_ESCALATE_SYSTEM1",
    "EXIT_OK",
    "AudioPipelineRunner",
    "DispatchOutcome",
    "HeadlessDaemon",
    "LatencyLogger",
    "LatencyRecord",
    "PendingConfirmation",
    "current_rss_mb",
    "execute_plan",
    "main",
    "run_exec",
    "run_headless_loop",
]
