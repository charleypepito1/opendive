"""Phase 0 unit tests for Windows 11 & macOS non-clobbering input and Quartz event tagging.

All tests are strictly isolated: zero live desktop input, zero real HOME/config access.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from opendive_os.macos import MacOSAdapter
from opendive_os.macos_input import (
    CG_EVENT_SOURCE_STATE_PRIVATE,
    CG_EVENT_SOURCE_USER_DATA_FIELD,
    MAX_MACOS_UTF16_UNITS,
    OPENDIVE_EVENT_TAG,
    FocusedAXContext,
    chunk_macos_utf16,
    held_macos_modifier_keycodes,
    inject_text_macos,
    is_electron_process,
    make_macos_event_source,
    release_macos_modifiers,
)
from opendive_os.native_actions import (
    _click_point_macos,
    _make_macos_event_source,
    _press_hotkey_macos,
    _scroll_macos_tagged,
    parse_hotkey_combo,
    resolve_macos_hotkey,
)
from opendive_os.windows import WindowsAdapter
from opendive_os.windows_input import (
    _INPUT,
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    MAX_UTF16_CHUNK_UNITS,
    SECURITY_MANDATORY_HIGH_RID,
    SECURITY_MANDATORY_MEDIUM_RID,
    KeybdInputSpec,
    UipiCheckResult,
    UipiPermissionError,
    build_unicode_batches,
    build_unicode_keybd_events,
    check_foreground_uipi,
    chunk_utf16_text,
    compare_integrity_levels,
    release_all_modifiers,
    send_unicode_text_win32,
)

# ── Bug 4a: Windows 11 SendInput UTF-16 + Surrogates + Modifiers + UIPI ──────


def test_win32_input_struct_size_matches_platform_abi() -> None:
    expected = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
    assert ctypes.sizeof(_INPUT) == expected


def test_win32_quebec_french_bmp_accents_and_ligatures_encoded_with_tag() -> None:
    sample = "éèêëàâçœùûôîï«»"
    events = build_unicode_keybd_events(sample)
    assert len(events) == len(sample) * 2
    for idx, ch in enumerate(sample):
        down, up = events[idx * 2], events[idx * 2 + 1]
        assert down.w_vk == 0 and up.w_vk == 0
        assert down.w_scan == ord(ch) and up.w_scan == ord(ch)
        assert down.dw_flags == KEYEVENTF_UNICODE
        assert up.dw_flags == (KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)
        assert down.dw_extra_info == OPENDIVE_EVENT_TAG
        assert up.dw_extra_info == OPENDIVE_EVENT_TAG


def test_win32_supplementary_emoji_uses_exact_four_event_surrogate_order() -> None:
    emoji = "🚀"  # U+1F680 -> high 0xD83D, low 0xDE80
    events = build_unicode_keybd_events(emoji)
    assert len(events) == 4
    high, low = 0xD83D, 0xDE80
    assert [(e.w_vk, e.w_scan, e.dw_flags, e.dw_extra_info) for e in events] == [
        (0, high, KEYEVENTF_UNICODE, OPENDIVE_EVENT_TAG),
        (0, low, KEYEVENTF_UNICODE, OPENDIVE_EVENT_TAG),
        (0, high, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, OPENDIVE_EVENT_TAG),
        (0, low, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, OPENDIVE_EVENT_TAG),
    ]


def test_win32_chunking_respects_64_utf16_limit_and_never_splits_surrogates() -> None:
    # 63 BMP chars + 1 emoji (2 UTF-16 units) -> must split BEFORE emoji so chunk 1 has 63 units.
    text = ("a" * 63) + "🚀" + ("é" * 64) + "🔥"
    chunks = chunk_utf16_text(text, max_units=MAX_UTF16_CHUNK_UNITS)
    assert "".join(chunks) == text
    assert len(chunks[0]) == 63
    assert chunks[1].startswith("🚀")
    for chunk in chunks:
        utf16_units = len(chunk.encode("utf-16-le")) // 2
        assert utf16_units <= MAX_UTF16_CHUNK_UNITS

    batches = build_unicode_batches(text)
    assert len(batches) == len(chunks)
    # Every surrogate pair's 4 events stay intact inside the same batch.
    for batch in batches:
        assert all(ev.dw_extra_info == OPENDIVE_EVENT_TAG for ev in batch)
        assert len(batch) <= MAX_UTF16_CHUNK_UNITS * 2


def test_win32_release_all_modifiers_and_send_unicode_text_order() -> None:
    # Simulate LShift (0xA0), RCtrl (0xA3), and LWin (0x5B) held down.
    held_map = {0xA0: -32768, 0xA3: 0x8000, 0x5B: 0x8001}
    sent_batches: list[list[KeybdInputSpec]] = []

    def fake_send(batch: Sequence[KeybdInputSpec]) -> int:
        sent_batches.append(list(batch))
        return len(batch)

    ok = send_unicode_text_win32(
        "Ça 🚀",
        check_uipi_fn=lambda: UipiCheckResult(True, SECURITY_MANDATORY_MEDIUM_RID, SECURITY_MANDATORY_MEDIUM_RID),
        get_async_key_state_fn=lambda vk: held_map.get(vk, 0),
        send_events_fn=fake_send,
    )
    assert ok is True
    assert len(sent_batches) == 2
    # Batch 0 must release held modifiers BEFORE any text batch.
    assert [(e.w_vk, e.dw_flags, e.dw_extra_info) for e in sent_batches[0]] == [
        (0xA0, KEYEVENTF_KEYUP, OPENDIVE_EVENT_TAG),
        (0xA3, KEYEVENTF_KEYUP, OPENDIVE_EVENT_TAG),
        (0x5B, KEYEVENTF_KEYUP, OPENDIVE_EVENT_TAG),
    ]
    # Batch 1 contains "Ça " (3 BMP * 2 = 6 events) + "🚀" (4 events) = 10 events.
    assert len(sent_batches[1]) == 10

    # Generic fallback when only generic VK_MENU (0x12) is reported down.
    rel_batches: list[list[KeybdInputSpec]] = []
    released = release_all_modifiers(
        get_async_key_state=lambda vk: 0x8000 if vk == 0x12 else 0,
        send_events=lambda b: rel_batches.append(list(b)) or len(b),
    )
    assert released == [0x12]
    assert rel_batches[0][0].w_vk == 0x12 and rel_batches[0][0].dw_flags == KEYEVENTF_KEYUP


def test_win32_send_input_short_write_fails_cleanly() -> None:
    ok = send_unicode_text_win32(
        "hello",
        check_uipi_fn=lambda: UipiCheckResult(True, SECURITY_MANDATORY_MEDIUM_RID, SECURITY_MANDATORY_MEDIUM_RID),
        get_async_key_state_fn=lambda _vk: 0,
        send_events_fn=lambda batch: len(batch) - 1,
    )
    assert ok is False


def test_win32_uipi_precheck_blocks_elevated_target_and_surfaces_no_permission() -> None:
    blocked = compare_integrity_levels(SECURITY_MANDATORY_MEDIUM_RID, SECURITY_MANDATORY_HIGH_RID, target_pid=4242)
    assert not blocked.allowed and blocked.reason == "no_permission"
    assert compare_integrity_levels(SECURITY_MANDATORY_MEDIUM_RID, SECURITY_MANDATORY_MEDIUM_RID).allowed
    assert compare_integrity_levels(SECURITY_MANDATORY_HIGH_RID, SECURITY_MANDATORY_MEDIUM_RID).allowed

    sent_called = False

    def should_not_run(_batch: Sequence[KeybdInputSpec]) -> int:
        nonlocal sent_called
        sent_called = True
        return 0

    with pytest.raises(UipiPermissionError) as exc_info:
        send_unicode_text_win32(
            "secret",
            check_uipi_fn=lambda: check_foreground_uipi(
                get_fg_pid=lambda: 9999,
                get_il=lambda pid: SECURITY_MANDATORY_HIGH_RID if pid == 9999 else SECURITY_MANDATORY_MEDIUM_RID,
                current_pid=1000,
            ),
            get_async_key_state_fn=lambda _vk: 0,
            send_events_fn=should_not_run,
        )
    assert sent_called is False and exc_info.value.code == "no_permission" and exc_info.value.winerror == 5
    assert exc_info.value.target_il == SECURITY_MANDATORY_HIGH_RID

    class _UipiWin32:
        def send_unicode_text(self, _text: str) -> bool:
            raise exc_info.value

    res = WindowsAdapter(win32_backend=_UipiWin32()).inject_text("bonjour")  # type: ignore[arg-type]
    assert res.ok is False and res.code == "elevation_required"
    assert res.data["reason_code"] == "no_permission" and res.data["target_pid"] == 9999


# ── Bug 4b: macOS Non-Clobbering Tier 3A (AX) -> Tier 3B (CGEvent) ──────────


class _FakeMacAXBackend:
    def __init__(
        self, *, trusted: bool = True, role: str = "AXTextArea", subrole: str = "",
        initial_val: str | None = "Hello ", settable: bool = True, silent_noop: bool = False, set_ok: bool = True,
    ) -> None:
        self.trusted, self.role, self.subrole, self.value = trusted, role, subrole, initial_val
        self.settable, self.silent_noop, self.set_ok, self.released = settable, silent_noop, set_ok, 0
        self.set_calls: list[tuple[str, str]] = []

    def is_trusted(self) -> bool:
        return self.trusted

    def get_focused_context(self) -> FocusedAXContext | None:
        is_sec = self.role == "AXSecureTextField" or self.subrole == "AXSecureTextField"
        return FocusedAXContext(element="el-1", pid=501, role=self.role, subrole=self.subrole, is_secure=is_sec)

    def is_attribute_settable(self, element: Any, attr_name: str) -> bool:
        _ = (element, attr_name)
        return self.settable

    def get_string_attribute(self, element: Any, attr_name: str) -> str | None:
        _ = element
        return self.value if attr_name == "AXValue" else None

    def set_string_attribute(self, element: Any, attr_name: str, value: str) -> bool:
        _ = element
        self.set_calls.append((attr_name, value))
        if not self.set_ok:
            return False
        if not self.silent_noop:
            if attr_name == "AXValue":
                self.value = value
            elif self.value is not None:
                self.value = self.value + value
        return True

    def release_element(self, element: Any) -> None:
        _ = element
        self.released += 1


class _FakeMacCGBackend:
    def __init__(self, *, ok: bool = True, ax_target: _FakeMacAXBackend | None = None) -> None:
        self.ok, self.ax_target = ok, ax_target
        self.received_chunks: list[tuple[str, tuple[int, ...]]] = []

    def send_unicode_chunks(self, chunks: Sequence[tuple[str, tuple[int, ...]]], *, chunk_delay_s: float = 0.0025) -> bool:
        _ = chunk_delay_s
        self.received_chunks.extend(chunks)
        if self.ok and self.ax_target is not None and self.ax_target.value is not None:
            self.ax_target.value += "".join(ch for ch, _ in chunks)
        return self.ok


def test_macos_tier3a_ax_caret_replace_and_secure_redaction() -> None:
    ax = _FakeMacAXBackend(initial_val="Bonjour ")
    cg = _FakeMacCGBackend()
    res = inject_text_macos("Montréal", ax_backend=ax, cgevent_backend=cg, chunk_delay_s=0.0)
    assert res.ok is True
    assert res.data["tier"] == "3a_ax"
    assert res.data["attribute"] == "AXSelectedText"
    assert res.data["readback"] == "verified"
    assert res.data["value_redacted"] is False
    assert cg.received_chunks == []
    assert ax.released == 1

    # Replace mode uses AXValue.
    ax_rep = _FakeMacAXBackend(initial_val="old text")
    res_rep = inject_text_macos("new text", replace=True, ax_backend=ax_rep, cgevent_backend=cg, chunk_delay_s=0.0)
    assert res_rep.ok is True and res_rep.data["attribute"] == "AXValue" and ax_rep.value == "new text"

    # AXSecureTextField redacts text content and checks length only.
    secret = "hunter2-secret-pw"
    ax_sec = _FakeMacAXBackend(role="AXTextField", subrole="AXSecureTextField", initial_val="")
    res_sec = inject_text_macos(secret, ax_backend=ax_sec, cgevent_backend=cg, chunk_delay_s=0.0)
    assert res_sec.ok is True
    assert res_sec.data["value_redacted"] is True
    assert secret not in res_sec.message
    assert secret not in str(res_sec.data)


def test_macos_tier3a_silent_noop_and_non_settable_fallback_to_tier3b() -> None:
    # Safari WebView silent no-op: AX set returns True but AXValue unchanged -> falls back to Tier 3B.
    ax_noop = _FakeMacAXBackend(initial_val="base ", silent_noop=True)
    cg_fb = _FakeMacCGBackend(ax_target=ax_noop)
    payload = ("a" * 15) + "🚀" + "café"
    res = inject_text_macos(payload, ax_backend=ax_noop, cgevent_backend=cg_fb, chunk_delay_s=0.0)
    assert res.ok is True
    assert res.data["tier"] == "3b_cgevent"
    assert res.data["readback"] == "verified"
    assert "".join(s for s, _ in cg_fb.received_chunks) == payload
    assert all(len(units) <= MAX_MACOS_UTF16_UNITS for _, units in cg_fb.received_chunks)
    assert len(cg_fb.received_chunks[0][1]) == 15  # Did not split 🚀 surrogate pair across chunk boundary!
    assert cg_fb.received_chunks[1][0].startswith("🚀")

    # Untrusted AX fails cleanly with permission_denied without calling CGEvent.
    ax_untrusted = _FakeMacAXBackend(trusted=False)
    cg_unused = _FakeMacCGBackend()
    res_denied = inject_text_macos("hi", ax_backend=ax_untrusted, cgevent_backend=cg_unused)
    assert res_denied.ok is False and res_denied.code == "permission_denied"
    assert cg_unused.received_chunks == []


def test_macos_utf16_chunker_bounds_and_electron_detection(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        chunk_macos_utf16("hello", max_units=20)
    chunks = chunk_macos_utf16("é" * 15 + "🔥" * 3, max_units=16)
    assert all(len(units) <= 16 for _, units in chunks)
    assert "".join(s for s, _ in chunks) == "é" * 15 + "🔥" * 3

    assert is_electron_process("Visual Studio Code") is True
    assert is_electron_process("Slack") is True
    assert is_electron_process("Safari") is False
    fake_app = tmp_path / "Custom.app"
    (fake_app / "Contents" / "Frameworks" / "Electron Framework.framework").mkdir(parents=True)
    exe = fake_app / "Contents" / "MacOS" / "Custom"
    assert is_electron_process("Custom", str(exe)) is True

    # MacOSAdapter.inject_text must NEVER invoke runner/pbpaste/pbcopy.
    ran: list[list[str]] = []
    adapter = MacOSAdapter(
        runner=lambda argv: ran.append(argv),  # type: ignore[arg-type,return-value]
        text_injector=lambda txt: inject_text_macos(txt, ax_backend=_FakeMacAXBackend(), cgevent_backend=_FakeMacCGBackend(), chunk_delay_s=0.0),
    )
    assert adapter.inject_text("bonjour").ok is True
    assert ran == []


# ── Bug 5: macOS Tagged CGEventSource + Click + Scroll + press_hotkey ────────


class _FakeQuartzCG:
    def __init__(self, *, flags_state: int = 0) -> None:
        self.calls: list[tuple[object, ...]] = []
        self._next, self._flags = 100, flags_state

    def _alloc(self, entry: tuple[object, ...]) -> int:
        self._next += 1
        self.calls.append((*entry, self._next))
        return self._next

    def CGEventSourceCreate(self, state_id: int) -> int:
        return self._alloc(("CGEventSourceCreate", state_id))

    def CGEventSourceSetLocalEventsSuppressionInterval(self, src: int, interval: float) -> None:
        self.calls.append(("CGEventSourceSetLocalEventsSuppressionInterval", src, interval))

    def CGEventSourceSetUserData(self, src: int, data: int) -> None:
        self.calls.append(("CGEventSourceSetUserData", src, data))

    def CGEventSourceFlagsState(self, state_id: int) -> int:
        self.calls.append(("CGEventSourceFlagsState", state_id))
        return self._flags

    def CGEventCreateMouseEvent(self, src: int, ev_type: int, pt: Any, button: int) -> int:
        return self._alloc(("CGEventCreateMouseEvent", src, ev_type, (pt.x, pt.y), button))

    def CGEventCreateKeyboardEvent(self, src: int, keycode: int, key_down: bool) -> int:
        return self._alloc(("CGEventCreateKeyboardEvent", src, keycode, key_down))

    def CGEventCreateScrollWheelEvent2(self, src: int, units: int, count: int, w1: int, w2: int, w3: int) -> int:
        _ = (w2, w3)
        return self._alloc(("CGEventCreateScrollWheelEvent2", src, units, count, w1))

    def CGEventSetFlags(self, ev: int, flags: int) -> None:
        self.calls.append(("CGEventSetFlags", ev, flags))

    def CGEventSetIntegerValueField(self, ev: int, field: int, value: int) -> None:
        self.calls.append(("CGEventSetIntegerValueField", ev, field, value))

    def CGEventPost(self, tap: int, ev: int) -> None:
        self.calls.append(("CGEventPost", tap, ev))


class _FakeCF:
    def __init__(self) -> None:
        self.released: list[int] = []

    def CFRelease(self, ref: int) -> None:
        self.released.append(ref)


def test_macos_event_source_click_scroll_and_modifier_release_all_tagged() -> None:
    cg, cf = _FakeQuartzCG(flags_state=0x00100000 | 0x00020000), _FakeCF()
    src = _make_macos_event_source(cg)
    assert ("CGEventSourceCreate", CG_EVENT_SOURCE_STATE_PRIVATE, src) in cg.calls
    assert ("CGEventSourceSetLocalEventsSuppressionInterval", src, 0.0) in cg.calls
    assert ("CGEventSourceSetUserData", src, OPENDIVE_EVENT_TAG) in cg.calls
    assert set(release_macos_modifiers(src, cg=cg, cf=cf)) == {56, 60, 55, 54}
    assert held_macos_modifier_keycodes(0x00040000 | 0x00080000) == [59, 62, 58, 61]

    cg_click, cf_click = _FakeQuartzCG(), _FakeCF()
    assert _click_point_macos(320, 240, btn="left", count=2, cg=cg_click, cf=cf_click).ok is True
    src_click = next(c[2] for c in cg_click.calls if c[0] == "CGEventSourceCreate")
    mouse_ev_calls = [c for c in cg_click.calls if c[0] == "CGEventCreateMouseEvent"]
    assert len(mouse_ev_calls) == 5 and mouse_ev_calls[0][2] == 5 and all(c[1] == src_click for c in mouse_ev_calls)
    tag_stamps = [c for c in cg_click.calls if c[0] == "CGEventSetIntegerValueField" and c[2] == CG_EVENT_SOURCE_USER_DATA_FIELD]
    assert len(tag_stamps) == 5 and all(c[3] == OPENDIVE_EVENT_TAG for c in tag_stamps)
    assert src_click in cf_click.released

    cg_scr, cf_scr = _FakeQuartzCG(), _FakeCF()
    assert _scroll_macos_tagged("down", 360, x=100, y=200, cg=cg_scr, cf=cf_scr).ok is True
    src_scr = next(c[2] for c in cg_scr.calls if c[0] == "CGEventSourceCreate")
    assert any(c[0] == "CGEventCreateMouseEvent" and c[1] == src_scr and c[2] == 5 for c in cg_scr.calls)
    assert any(c[0] == "CGEventCreateScrollWheelEvent2" and c[1] == src_scr for c in cg_scr.calls)
    assert src_scr in cf_scr.released and make_macos_event_source(cg=cg_scr) > 0


def test_macos_hotkey_parsing_mapping_and_quartz_dispatch() -> None:
    assert parse_hotkey_combo("cmd+shift+t") == ["cmd", "shift", "t"]
    assert parse_hotkey_combo("ctrl++") == ["ctrl", "+"]
    assert parse_hotkey_combo("ctrl+-") == ["ctrl", "-"]
    assert parse_hotkey_combo("cmd-[") == ["cmd", "["]
    assert parse_hotkey_combo("-") == ["-"]

    expected_hotkeys = [
        ("cmd+c", (8, 0x00100000)), ("command+shift+z", (6, 0x00120000)),
        ("ctrl+alt+option+return", (36, 0x000C0000)), ("meta+[", (33, 0x00100000)),
        ("cmd+]", (30, 0x00100000)), ("cmd+-", (27, 0x00100000)), ("cmd+=", (24, 0x00100000)),
        ("cmd+/", (44, 0x00100000)), ("cmd+.", (47, 0x00100000)), ("cmd+,", (43, 0x00100000)),
        ("escape", (53, 0)), ("backspace", (51, 0)), ("f1", (122, 0)), ("f12", (111, 0)),
        ("cmd+unknownkey99", None),
    ]
    for combo, expected in expected_hotkeys:
        assert resolve_macos_hotkey(combo) == expected

    cg, cf = _FakeQuartzCG(), _FakeCF()
    res = _press_hotkey_macos("cmd+shift+t", cg=cg, cf=cf)
    assert res.ok is True and res.data == {"keycode": 17, "flags": 0x00120000}
    src = next(c[2] for c in cg.calls if c[0] == "CGEventSourceCreate")
    assert [(c[1], c[2], c[3]) for c in cg.calls if c[0] == "CGEventCreateKeyboardEvent"] == [(src, 17, True), (src, 17, False)]
    assert all(c[2] == 0x00120000 for c in cg.calls if c[0] == "CGEventSetFlags")
    assert src in cf.released
    assert _press_hotkey_macos("cmd+notakey", cg=cg, cf=cf).code == "unknown_key"


def test_tagged_macos_event_never_triggers_mouse_guard_self_abort() -> None:
    from opendive_mcp.mouse_guard import MouseEventSample, PhysicalOverrideGuard

    aborts: list[str] = []
    guard = PhysicalOverrideGuard(on_abort=aborts.append, mouse_override_px=20)
    guard.activate(anchor=(100.0, 100.0))
    # Synthetic click moved far away (500, 500) carrying OPENDIVE_EVENT_TAG -> must NOT self-abort!
    fired = guard.handle_mouse_event(
        MouseEventSample(x=500.0, y=500.0, timestamp_ms=10.0, event_source_user_data=OPENDIVE_EVENT_TAG)
    )
    assert fired is False
    assert aborts == []
    assert guard.ignored_synthetic_count == 1
