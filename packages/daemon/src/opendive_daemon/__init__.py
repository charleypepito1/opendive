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

__all__ = [
    "EXIT_ERROR",
    "EXIT_ESCALATE_SYSTEM1",
    "EXIT_OK",
    "execute_plan",
    "main",
    "run_exec",
]
