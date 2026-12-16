"""OpenDive daemon and CLI package."""

from __future__ import annotations

from opendive_daemon.calibrate_clap import (
    ClapCalibrationReport,
    ClapCalibrationSamples,
    calibrate_clap_from_samples,
    run_calibrate_clap,
)
from opendive_daemon.calibrate_router import (
    RouterCalibrationReport,
    RouterCalibrationSample,
    run_calibrate_router,
    sweep_router_thresholds,
)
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
    "ClapCalibrationReport",
    "ClapCalibrationSamples",
    "DispatchOutcome",
    "DoctorCheck",
    "DoctorReport",
    "HeadlessDaemon",
    "LatencyLogger",
    "LatencyRecord",
    "LoopbackWsServer",
    "PendingConfirmation",
    "RouterCalibrationReport",
    "RouterCalibrationSample",
    "StdinEofWatcher",
    "calibrate_clap_from_samples",
    "current_rss_mb",
    "execute_plan",
    "main",
    "recommend_profile",
    "run_calibrate_clap",
    "run_calibrate_router",
    "run_doctor",
    "run_exec",
    "run_headless_loop",
    "run_ws_server_loop",
    "start_stdin_eof_watcher",
    "sweep_router_thresholds",
]
