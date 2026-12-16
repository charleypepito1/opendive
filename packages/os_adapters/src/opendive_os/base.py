"""Frozen cross-platform OS adapter protocol and shared datatypes for OpenDive."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, Protocol, runtime_checkable


class MediaCommand(StrEnum):
    PLAY = "play"
    PAUSE = "pause"
    TOGGLE = "toggle"
    NEXT = "next"
    PREVIOUS = "previous"
    STOP = "stop"


class VolumeCommand(StrEnum):
    MUTE = "mute"
    UNMUTE = "unmute"
    TOGGLE_MUTE = "toggle_mute"
    UP = "up"
    DOWN = "down"
    SET = "set"


class WindowCommand(StrEnum):
    FOCUS = "focus"
    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"
    TILE_LEFT = "tile_left"
    TILE_RIGHT = "tile_right"
    CLOSE = "close"


@dataclass(frozen=True, slots=True)
class AppEntry:
    """Discovered installed application or desktop launcher entry."""

    name: str
    path: str
    bundle_id: str | None = None
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ActiveWindowInfo:
    """Deterministic active window metadata for context probing & blindfold checks."""

    os_name: Literal["darwin", "windows", "linux"]
    session_type: str
    app_name: str = ""
    window_title: str = ""
    url: str | None = None


@dataclass(frozen=True, slots=True)
class AdapterResult:
    """Normalized execution result returned by every OSAdapter method."""

    ok: bool
    message: str
    code: str = "ok"
    data: dict[str, object] = field(default_factory=dict)


@runtime_checkable
class OSAdapter(Protocol):
    """Cross-platform deterministic desktop action protocol (Tier 0 / Tier 1 / Tier 1.5)."""

    @property
    def os_name(self) -> Literal["darwin", "windows", "linux"]: ...

    def detect_session_type(self) -> str: ...
    def get_active_window(self) -> ActiveWindowInfo: ...
    def list_installed_apps(self) -> list[AppEntry]: ...
    def open_app(self, app_name_or_path: str) -> AdapterResult: ...
    def focus_app(self, app_name: str) -> AdapterResult: ...
    def open_url(self, url: str) -> AdapterResult: ...
    def media_control(self, command: MediaCommand) -> AdapterResult: ...
    def volume_control(self, command: VolumeCommand, level: int | None = None) -> AdapterResult: ...
    def window_manage(self, command: WindowCommand, target: str | None = None) -> AdapterResult: ...
    def clipboard_read(self) -> AdapterResult: ...
    def clipboard_write(self, text: str) -> AdapterResult: ...
    def inject_text(self, text: str) -> AdapterResult: ...
