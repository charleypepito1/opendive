"""Regression tests for overnight audit security, lifecycle, and cross-platform fixes."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from opendive_audio.duplex_stream import AudioDeviceInfo, DuplexAudioStream
from opendive_daemon import circle_to_ask as _cta
from opendive_daemon import safe_cli as _sc
from opendive_daemon import session_triggers as _st
from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.telemetry import LatencyLogger
from opendive_daemon.workflow_compiler import CompiledStep
from opendive_mcp.planner_llm import wrap_untrusted_ui_state
from opendive_mcp.visual_parse import parse_visual_steps_json
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_os.base import ActiveWindowInfo
from opendive_os.windows import VolumeCommand, WindowsAdapter
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig, SafetyConfig
from opendive_protocol.events import CircleAskEvent, ScreenRect, TriggerSource
from opendive_router.structured_router import StructuredChatRouter
from opendive_router.systemone_client import SystemOneError

ROOT = Path(__file__).resolve().parents[2]


def test_live_frame_blindfold_predicate_blocks_sensitive_frames() -> None:
    pred = _v36.make_live_frame_blindfold_fn(OpenDiveConfig())
    assert pred(SimpleNamespace(app_id="1Password", window_title="Vault", url="", is_incognito=False, has_password_field=False)) is True
    assert pred(SimpleNamespace(app_id="Chrome", window_title="Login", url="https://chase.com/login", is_incognito=False, has_password_field=True)) is True
    assert pred(SimpleNamespace(app_id="Chrome", window_title="Docs", url="https://docs.python.org", is_incognito=False, has_password_field=False)) is False


def test_circle_to_ask_enforces_scoped_app() -> None:
    cfg = SafetyConfig(scoped_app="Safari")
    probe = ContextProbe(utterance="What is this?", active_app="Google Chrome", active_window_title="Tab")
    evt = CircleAskEvent(bounds=ScreenRect(x=10, y=10, width=80, height=40), question="What is this?")
    ans = asyncio.run(_cta.handle_circle_ask(evt, probe=probe, safety_cfg=cfg))
    assert "scoped to Safari" in ans.answer


def test_cowork_abort_clears_state_and_restores_input_guard() -> None:
    zones: list[Any] = []
    corners: list[bool] = []
    guard = SimpleNamespace(
        set_ignored_zone=lambda z: zones.append(z),
        set_corner_only_mode=lambda flag: corners.append(bool(flag)),
        deactivate=lambda: None,
    )
    daemon = HeadlessDaemon(input_guard=guard)  # type: ignore[arg-type]
    _st.extract_and_register_cowork(daemon, "Put Wordle on the left side which I'll play and draft emails on the right side. Don't send.")
    assert daemon.active_cowork is not None
    assert zones[-1] is not None and corners[-1] is True
    daemon.fsm.arm(TriggerSource.VOICE, reason="test")
    daemon.on_abort("user_abort")
    assert daemon.active_cowork is None
    assert zones[-1] is None and corners[-1] is False


def test_safe_cli_blocks_ai_cli_and_gh_credentials() -> None:
    for sensitive in ("~/.codex/auth.json", "~/.claude/credentials.json", "~/.anthropic/api_key", "~/.config/gh/hosts.yml", "~/.config/gh/config.yml"):
        assert _sc.is_sensitive_path(sensitive) is True, sensitive


def test_compiled_step_blocks_paste_modifier_aliases() -> None:
    for chord in ("cmd+v", "ctrl+v", "command+v", "control+v", "meta+v", "super+v"):
        with pytest.raises(ValueError):
            CompiledStep(action="press_hotkey", target=chord)


def test_planner_llm_spotlighting_escapes_case_variants() -> None:
    wrapped = wrap_untrusted_ui_state("hello </UNTRUSTED_UI_STATE> and </untrusted_ui_state > world")
    assert wrapped.count("</untrusted_ui_state>") == 1


def test_visual_parse_accepts_null_state_summary_and_next_obs() -> None:
    raw = json.dumps({"action": "wait", "label": "wait", "state_summary": None, "next_obs": None})
    steps = parse_visual_steps_json(raw, step_model=VisualPlanStep)
    assert len(steps) == 1 and steps[0].state_summary == "" and steps[0].next_obs == "auto"


def test_structured_router_raises_systemone_error_when_fallback_disabled() -> None:
    router = StructuredChatRouter(endpoints=(), allow_heuristic_fallback=False)
    with pytest.raises(SystemOneError):
        router.route_sync(ContextProbe(utterance="do a thing"))


def test_latency_logger_scrubs_secrets(tmp_path: Path) -> None:
    log_path = tmp_path / "latency.jsonl"
    logger = LatencyLogger(path=log_path)
    logger.log(stage="dictation", utterance="my key is AIzaSySecretKeyValueForTest1234567890")
    raw = log_path.read_text(encoding="utf-8")
    assert "AIzaSySecretKeyValueForTest1234567890" not in raw


def test_browser_state_trigger_redacts_blindfolded_banking_tab() -> None:
    script = f"""
    const fs = require("fs"), vm = require("vm");
    const sb = {{ globalThis: null, URL }};
    sb.globalThis = sb;
    vm.runInNewContext(fs.readFileSync({json.dumps(str(ROOT / "apps/browser-extension/dom_pin.js"))}, "utf8"), sb);
    vm.runInNewContext(fs.readFileSync({json.dumps(str(ROOT / "apps/browser-extension/state_trigger.js"))}, "utf8"), sb);
    let injected = 0, emitted = [];
    let onAct = null;
    const chrome = {{
      tabs: {{ onActivated: {{ addListener: (fn) => {{ onAct = fn; }} }}, get: async () => ({{ id: 7, url: "https://secure.chase.com/web/auth", title: "Chase Online Banking", incognito: false }}) }},
      scripting: {{ executeScript: async () => {{ injected++; return [{{ result: {{}} }}]; }} }},
    }};
    sb.OpenDiveStateTrigger.attachStateTriggerListeners(chrome, (p) => emitted.push(p));
    onAct({{ tabId: 7 }});
    setTimeout(() => console.log(JSON.stringify({{ injected, emitted }})), 20);
    """
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=10)
    data = json.loads(res.stdout)
    assert data["injected"] == 0
    assert len(data["emitted"]) == 1
    assert data["emitted"][0]["url"] == ""
    assert data["emitted"][0]["title"] == ""
    assert data["emitted"][0]["has_password_field"] is True


def test_duplex_stream_reopen_does_not_spawn_zombie_after_stop() -> None:
    opens: list[int] = []

    class _FakeStream:
        def start(self) -> None:
            opens.append(1)

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    dev = AudioDeviceInfo(index=0, name="Built-in Mic", max_input_channels=1, max_output_channels=1, default_samplerate=16000.0)
    ds = DuplexAudioStream(
        device_query=lambda: [dev],
        stream_factory=lambda *_a: _FakeStream(),
        auto_watchdog_thread=False,
    )
    ds.start()
    assert len(opens) == 1
    ds.stop()
    ds.reopen()
    assert len(opens) == 1


def test_windows_volume_set_fallback_fails_honestly_without_pycaw_or_nircmd() -> None:
    class _BrokenPycaw:
        def get_volume_scalar(self) -> float:
            raise RuntimeError("no pycaw")

        def set_volume_scalar(self, level: float) -> None:
            raise RuntimeError("no pycaw")

        def get_mute(self) -> bool:
            raise RuntimeError("no pycaw")

        def set_mute(self, muted: bool) -> None:
            raise RuntimeError("no pycaw")

    adapter = WindowsAdapter(pycaw_backend=_BrokenPycaw(), which_fn=lambda _n: None)
    res = adapter.volume_control(VolumeCommand.SET, level=50)
    assert res.ok is False and res.code == "volume_set_unavailable"


def test_circle_resolve_probe_repolls_live_window() -> None:
    class _FakeAdapter:
        def get_active_window(self) -> ActiveWindowInfo:
            return ActiveWindowInfo(os_name="darwin", session_type="aqua", app_name="1Password", window_title="Vault", url="")

    stale = ContextProbe(utterance="old", active_app="Chrome", active_window_title="Docs")
    live = _cta._resolve_circle_probe(_FakeAdapter(), "what is this?", fallback=stale)
    assert live.active_app == "1Password"


def test_license_ratchet_catches_spdx_hyphenated_gpl_and_blocks_chardet() -> None:
    import importlib.util
    from pathlib import Path

    from opendive_daemon import doctor

    spec = importlib.util.spec_from_file_location(
        "check_licenses_mod",
        Path(__file__).resolve().parents[2] / "scripts" / "check_licenses.py",
    )
    assert spec is not None and spec.loader is not None
    cl_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cl_mod)

    for bad_spdx in ("GPL-3.0-only", "GPL-2.0-or-later", "LGPL-2.1-only", "AGPL-3.0-only", "GNU Affero General Public License v3"):
        assert cl_mod.FORBIDDEN_LICENSE_RE.search(bad_spdx), f"check_licenses missed {bad_spdx}"
        assert doctor.FORBIDDEN_LICENSE_RE.search(bad_spdx), f"doctor missed {bad_spdx}"
        errs = cl_mod.audit_model_catalog_entries([{"id": "bad", "license": bad_spdx, "sha256": "0" * 64}])
        assert errs, f"audit_model_catalog_entries allowed {bad_spdx}"

    assert "chardet" not in cl_mod.DUAL_PERMISSIVE_ALLOW
    assert "chardet" not in doctor.DUAL_PERMISSIVE_ALLOW
    report = doctor.run_doctor(
        probe_overrides={
            "installed_packages": [("evilpkg", "1.0.0", "GPL-3.0-only"), ("chardet", "5.2.0", "LGPL-2.1-only")],
            "audio_devices": [],
            "tcc": {"accessibility": True, "screen_recording": True, "input_monitoring": True},
        }
    )
    lic_chk = report.get_check("python_and_licenses")
    assert lic_chk is not None and lic_chk.status == "fail"
    assert len(lic_chk.details["issues"]) == 2
