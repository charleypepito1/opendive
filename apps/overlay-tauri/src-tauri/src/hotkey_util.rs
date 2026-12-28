//! Helper utilities for hotkey keycode parsing and OpenDive config directory resolution.

use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use tauri::{AppHandle, Emitter, Runtime};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

use crate::panel_macos::{set_overlay_panel_clickthrough, HUD_PILL_LABEL, OVERLAY_CANVAS_LABEL};

/// Tauri event emitted to `overlay-canvas` on Ctrl+Shift+D (primary) / Ctrl+Option+D (backup).
pub const CIRCLE_ASK_EVENT: &str = "circle-ask-trigger";

const CIRCLE_TRIGGER_DEBOUNCE_MS: u64 = 250;
pub(crate) const ESC_SOURCE_HUD: u8 = 1 << 0;
pub(crate) const ESC_SOURCE_CIRCLE: u8 = 1 << 1;

static START_EPOCH: OnceLock<Instant> = OnceLock::new();
static LAST_CIRCLE_TRIGGER_MS: AtomicU64 = AtomicU64::new(0);
static CIRCLE_HOTKEY_PRESSED_MS: AtomicU64 = AtomicU64::new(0);
static ESC_ACTIVE_MASK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static ESC_SYNC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn monotonic_ms() -> u64 {
    let start = START_EPOCH.get_or_init(Instant::now);
    start.elapsed().as_millis().min(u64::MAX as u128) as u64 + 1
}

pub(crate) fn should_accept_circle_trigger_ms(now_ms: u64, prev_ms: u64) -> bool {
    prev_ms == 0 || now_ms.saturating_sub(prev_ms) >= CIRCLE_TRIGGER_DEBOUNCE_MS
}

pub(crate) fn should_accept_circle_hold_ms(now_ms: u64, pressed_ms: u64) -> bool {
    pressed_ms == 0 || now_ms.saturating_sub(pressed_ms) as u128 >= crate::HOTKEY_STALE_MS
}

fn claim_circle_hold_slot() -> bool {
    let (now, prev) = (monotonic_ms(), CIRCLE_HOTKEY_PRESSED_MS.load(Ordering::SeqCst));
    if !should_accept_circle_hold_ms(now, prev) { return false; }
    CIRCLE_HOTKEY_PRESSED_MS.compare_exchange(prev, now, Ordering::SeqCst, Ordering::SeqCst).is_ok()
}
fn release_circle_hold_slot() { CIRCLE_HOTKEY_PRESSED_MS.store(0, Ordering::SeqCst); }

fn claim_circle_trigger_slot() -> bool {
    let now = monotonic_ms();
    let prev = LAST_CIRCLE_TRIGGER_MS.load(Ordering::SeqCst);
    if !should_accept_circle_trigger_ms(now, prev) {
        return false;
    }
    LAST_CIRCLE_TRIGGER_MS
        .compare_exchange(prev, now, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
}

fn overlay_diag_log(msg: &str, truncate: bool) {
    eprintln!("[opendive-overlay] {}", msg);
    let Some(cfg) = resolve_config_toml_path() else { return; };
    let Some(dir) = cfg.parent() else { return; };
    let _ = std::fs::create_dir_all(dir);
    let mut opts = OpenOptions::new();
    opts.create(true).write(true);
    if truncate { opts.truncate(true); } else { opts.append(true); }
    if let Ok(mut f) = opts.open(dir.join("overlay.log")) {
        let _ = writeln!(f, "{}", msg);
    }
}

/// Refcounted, serialized global Escape hook shared by HUD cards and Circle-to-Ask.
pub(crate) fn set_global_escape_source<R: Runtime>(app: &AppHandle<R>, source_bit: u8, active: bool) {
    if active {
        ESC_ACTIVE_MASK.fetch_or(source_bit, Ordering::SeqCst);
    } else {
        ESC_ACTIVE_MASK.fetch_and(!source_bit, Ordering::SeqCst);
    }
    let handle = app.clone();
    std::thread::spawn(move || {
        // Serialize registrations so rapid HUD->Circle transitions never race or strand Escape.
        let _guard = ESC_SYNC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let want = ESC_ACTIVE_MASK.load(Ordering::SeqCst) != 0;
        let (esc, gs) = (Shortcut::new(None, Code::Escape), handle.global_shortcut());
        if want && !gs.is_registered(esc) {
            let _ = gs.on_shortcut(esc, |h, _sc, ev| {
                if matches!(ev.state, ShortcutState::Pressed) {
                    if (ESC_ACTIVE_MASK.load(Ordering::SeqCst) & ESC_SOURCE_CIRCLE) != 0 {
                        overlay_diag_log("circle-ask escape pressed -> restoring clickthrough", false);
                        let _ = set_overlay_panel_clickthrough(h, true);
                    }
                    let _ = h.emit_to(HUD_PILL_LABEL, crate::HUD_ESCAPE_EVENT, ());
                    let _ = h.emit_to(OVERLAY_CANVAS_LABEL, crate::HUD_ESCAPE_EVENT, ());
                }
            });
        } else if !want && gs.is_registered(esc) {
            let _ = gs.unregister(esc);
        }
    });
}

fn sync_circle_escape_shortcut<R: Runtime>(app: &AppHandle<R>, active: bool) {
    set_global_escape_source(app, ESC_SOURCE_CIRCLE, active);
}

pub(crate) fn set_overlay_canvas_clickthrough<R: Runtime>(app: &AppHandle<R>, ignore: bool) -> Result<(), String> {
    overlay_diag_log(&format!("overlay clickthrough -> {}", ignore), false);
    set_overlay_panel_clickthrough(app, ignore)?;
    sync_circle_escape_shortcut(app, !ignore);
    Ok(())
}

pub(crate) fn trigger_circle_ask_from<R: Runtime>(app: &AppHandle<R>, source: &str) {
    if !claim_circle_trigger_slot() {
        overlay_diag_log(&format!("circle-ask duplicate ignored ({})", source), false);
        return;
    }
    overlay_diag_log(&format!("circle-ask triggered ({})", source), false);
    if let Err(err) = set_overlay_canvas_clickthrough(app, false) {
        overlay_diag_log(&format!("circle-ask clickthrough disable error: {}", err), false);
    }
    if let Err(err) = app.emit_to(OVERLAY_CANVAS_LABEL, CIRCLE_ASK_EVENT, ()) {
        overlay_diag_log(&format!("circle-ask emit_to error: {}", err), false);
    }
}

pub(crate) fn trigger_circle_ask<R: Runtime>(app: &AppHandle<R>) {
    trigger_circle_ask_from(app, "tray_or_direct");
}

pub(crate) fn is_circle_ask_macos_key_event(keycode: i64, flags: u64, autorepeat: i64) -> bool {
    const KVK_ANSI_D: i64 = 2;
    const FLAG_SHIFT: u64 = 0x0002_0000;
    const FLAG_CONTROL: u64 = 0x0004_0000;
    const FLAG_OPTION: u64 = 0x0008_0000;
    const FLAG_COMMAND: u64 = 0x0010_0000;
    const MOD_MASK: u64 = FLAG_SHIFT | FLAG_CONTROL | FLAG_OPTION | FLAG_COMMAND;

    if keycode != KVK_ANSI_D || autorepeat != 0 {
        return false;
    }
    let mods = flags & MOD_MASK;
    mods == (FLAG_CONTROL | FLAG_SHIFT) || mods == (FLAG_CONTROL | FLAG_OPTION)
}

#[cfg(target_os = "macos")]
mod macos_circle_tap {
    use std::ffi::c_void;
    use std::ptr;
    use std::time::Duration;

    use tauri::AppHandle;

    use super::{is_circle_ask_macos_key_event, overlay_diag_log, trigger_circle_ask_from};

    const K_CG_SESSION_EVENT_TAP: u32 = 1;
    const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
    const K_CG_EVENT_TAP_OPTION_DEFAULT: u32 = 0;
    const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 1;
    const K_CG_EVENT_KEY_DOWN: u32 = 10;
    const K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;
    const K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT: u32 = 0xFFFF_FFFF;
    const K_CG_KEYBOARD_EVENT_AUTOREPEAT: u32 = 8;
    const K_CG_KEYBOARD_EVENT_KEYCODE: u32 = 9;

    type CGEventTapProxy = *mut c_void;
    type CGEventRef = *mut c_void;
    type CFMachPortRef = *mut c_void;
    type CFRunLoopSourceRef = *mut c_void;
    type CFRunLoopRef = *mut c_void;
    type CFStringRef = *const c_void;
    type CGEventTapCallBack = unsafe extern "C" fn(
        proxy: CGEventTapProxy,
        ev_type: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef;

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrusted() -> bool;
    }
    #[link(name = "Carbon", kind = "framework")]
    extern "C" {
        fn IsSecureEventInputEnabled() -> bool;
    }
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGPreflightListenEventAccess() -> bool;
        fn CGEventTapCreate(
            tap: u32,
            place: u32,
            options: u32,
            events_of_interest: u64,
            callback: CGEventTapCallBack,
            user_info: *mut c_void,
        ) -> CFMachPortRef;
        fn CGEventTapEnable(tap: CFMachPortRef, enable: bool);
        fn CGEventGetFlags(event: CGEventRef) -> u64;
        fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFRunLoopCommonModes: CFStringRef;
        fn CFMachPortCreateRunLoopSource(
            allocator: *const c_void,
            port: CFMachPortRef,
            order: isize,
        ) -> CFRunLoopSourceRef;
        fn CFRunLoopGetCurrent() -> CFRunLoopRef;
        fn CFRunLoopAddSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFStringRef);
        fn CFRunLoopRun();
        fn CFRelease(cf: *const c_void);
    }

    struct TapContext {
        app: AppHandle,
        tap_port: CFMachPortRef,
        swallow: bool,
    }

    unsafe extern "C" fn circle_tap_callback(
        _proxy: CGEventTapProxy,
        ev_type: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef {
        if user_info.is_null() {
            return event;
        }
        let ctx = &*(user_info as *const TapContext);
        if ev_type == K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT || ev_type == K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT {
            if !ctx.tap_port.is_null() {
                CGEventTapEnable(ctx.tap_port, true);
            }
            return event;
        }
        if ev_type != K_CG_EVENT_KEY_DOWN || event.is_null() {
            return event;
        }
        let keycode = CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE);
        let autorepeat = CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_AUTOREPEAT);
        let flags = CGEventGetFlags(event);
        if is_circle_ask_macos_key_event(keycode, flags, autorepeat) {
            let app = ctx.app.clone();
            let src = if ctx.swallow { "macos_cgeventtap_active" } else { "macos_cgeventtap_listen" };
            std::thread::spawn(move || trigger_circle_ask_from(&app, src));
            if ctx.swallow {
                return ptr::null_mut();
            }
        }
        event
    }

    pub(super) fn spawn_option_d_tap(app: &AppHandle) {
        let handle = app.clone();
        std::thread::spawn(move || {
            let (ax, input_mon, sec_in) = unsafe {
                (AXIsProcessTrusted(), CGPreflightListenEventAccess(), IsSecureEventInputEnabled())
            };
            overlay_diag_log(
                &format!("macos hotkey diag: ax_trusted={} input_monitoring={} secure_input={}", ax, input_mon, sec_in),
                false,
            );
            let mask = 1u64 << K_CG_EVENT_KEY_DOWN;
            let mut logged_denied = false;
            loop {
                let ctx_box = Box::new(TapContext { app: handle.clone(), tap_port: ptr::null_mut(), swallow: true });
                let ctx_ptr = Box::into_raw(ctx_box);
                let mut port = unsafe {
                    CGEventTapCreate(
                        K_CG_SESSION_EVENT_TAP,
                        K_CG_HEAD_INSERT_EVENT_TAP,
                        K_CG_EVENT_TAP_OPTION_DEFAULT,
                        mask,
                        circle_tap_callback,
                        ctx_ptr as *mut c_void,
                    )
                };
                if port.is_null() {
                    unsafe { (*ctx_ptr).swallow = false; }
                    port = unsafe {
                        CGEventTapCreate(
                            K_CG_SESSION_EVENT_TAP,
                            K_CG_HEAD_INSERT_EVENT_TAP,
                            K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                            mask,
                            circle_tap_callback,
                            ctx_ptr as *mut c_void,
                        )
                    };
                }
                if port.is_null() {
                    unsafe { drop(Box::from_raw(ctx_ptr)); }
                    if !logged_denied {
                        overlay_diag_log(
                            "circle-ask macos CGEventTap unavailable (grant Accessibility or Input Monitoring; Ctrl+Option+D / Ctrl+Shift+D Carbon chords active)",
                            false,
                        );
                        logged_denied = true;
                    }
                    std::thread::sleep(Duration::from_secs(5));
                    continue;
                }
                unsafe {
                    (*ctx_ptr).tap_port = port;
                    let mode = if (*ctx_ptr).swallow { "active (swallows key)" } else { "listen_only" };
                    overlay_diag_log(&format!("circle-ask macos CGEventTap attached: {} for Ctrl+Shift+D / Ctrl+Option+D", mode), false);
                    let source = CFMachPortCreateRunLoopSource(ptr::null(), port, 0);
                    if !source.is_null() {
                        let rl = CFRunLoopGetCurrent();
                        CFRunLoopAddSource(rl, source, kCFRunLoopCommonModes);
                        CGEventTapEnable(port, true);
                        CFRunLoopRun();
                        CFRelease(source as *const c_void);
                    }
                    CFRelease(port as *const c_void);
                    drop(Box::from_raw(ctx_ptr));
                }
                std::thread::sleep(Duration::from_secs(2));
            }
        });
    }
}

pub(crate) fn register_circle_ask_hotkey(app: &AppHandle) -> Result<(), String> {
    // Ctrl+Shift+D is the primary cross-platform Circle-to-Ask shortcut: Carbon-native on macOS 15+/26
    // (immune to Option-only letter blocks and Secure Event Input) with zero browser/OS conflicts.
    let primary = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyD);
    let primary_res = app.global_shortcut().on_shortcut(primary, |handle, _sc, ev| {
        match ev.state {
            ShortcutState::Pressed => {
                if claim_circle_hold_slot() {
                    trigger_circle_ask_from(handle, "carbon_ctrl_shift_d");
                }
            }
            ShortcutState::Released => {
                release_circle_hold_slot();
            }
        }
    });
    let secondary = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::ALT), Code::KeyD);
    let secondary_res = app.global_shortcut().on_shortcut(secondary, |handle, _sc, ev| {
        match ev.state {
            ShortcutState::Pressed => {
                if claim_circle_hold_slot() {
                    trigger_circle_ask_from(handle, "carbon_ctrl_option_d");
                }
            }
            ShortcutState::Released => {
                release_circle_hold_slot();
            }
        }
    });

    let summary = format!(
        "circle-ask hotkeys: Ctrl+Shift+D={} Ctrl+Option+D={}",
        if primary_res.is_ok() { "ok" } else { "err" },
        if secondary_res.is_ok() { "ok" } else { "err" },
    );
    overlay_diag_log(&summary, true);

    #[cfg(target_os = "macos")]
    macos_circle_tap::spawn_option_d_tap(app);

    if primary_res.is_ok() || secondary_res.is_ok() {
        Ok(())
    } else {
        let msg = format!(
            "circle-ask hotkey conflict (Ctrl+Shift+D: {:?}; Ctrl+Option+D: {:?})",
            primary_res.err(),
            secondary_res.err()
        );
        overlay_diag_log(&msg, false);
        Err(msg)
    }
}

pub(crate) fn resolve_config_toml_path() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("OPENDIVE_CONFIG") {
        if !explicit.trim().is_empty() { return Some(PathBuf::from(explicit.trim())); }
    }
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() { return Some(PathBuf::from(xdg.trim()).join("opendive").join("config.toml")); }
    }
    env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))
        .map(|home| PathBuf::from(home).join(".config").join("opendive").join("config.toml"))
}

pub(crate) fn parse_key_code(token: &str) -> Option<Code> {
    match token {
        "space" => Some(Code::Space), "tab" => Some(Code::Tab), "enter" | "return" => Some(Code::Enter),
        "escape" | "esc" => Some(Code::Escape), "backspace" => Some(Code::Backspace),
        "backquote" | "grave" | "`" => Some(Code::Backquote),
        "a" => Some(Code::KeyA), "b" => Some(Code::KeyB), "c" => Some(Code::KeyC), "d" => Some(Code::KeyD),
        "e" => Some(Code::KeyE), "f" => Some(Code::KeyF), "g" => Some(Code::KeyG), "h" => Some(Code::KeyH),
        "i" => Some(Code::KeyI), "j" => Some(Code::KeyJ), "k" => Some(Code::KeyK), "l" => Some(Code::KeyL),
        "m" => Some(Code::KeyM), "n" => Some(Code::KeyN), "o" => Some(Code::KeyO), "p" => Some(Code::KeyP),
        "q" => Some(Code::KeyQ), "r" => Some(Code::KeyR), "s" => Some(Code::KeyS), "t" => Some(Code::KeyT),
        "u" => Some(Code::KeyU), "v" => Some(Code::KeyV), "w" => Some(Code::KeyW), "x" => Some(Code::KeyX),
        "y" => Some(Code::KeyY), "z" => Some(Code::KeyZ),
        "0" => Some(Code::Digit0), "1" => Some(Code::Digit1), "2" => Some(Code::Digit2), "3" => Some(Code::Digit3),
        "4" => Some(Code::Digit4), "5" => Some(Code::Digit5), "6" => Some(Code::Digit6), "7" => Some(Code::Digit7),
        "8" => Some(Code::Digit8), "9" => Some(Code::Digit9),
        "f1" => Some(Code::F1), "f2" => Some(Code::F2), "f3" => Some(Code::F3), "f4" => Some(Code::F4),
        "f5" => Some(Code::F5), "f6" => Some(Code::F6), "f7" => Some(Code::F7), "f8" => Some(Code::F8),
        "f9" => Some(Code::F9), "f10" => Some(Code::F10), "f11" => Some(Code::F11), "f12" => Some(Code::F12),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circle_ask_macos_key_matcher_accepts_option_d_and_rejects_noise() {
        const SHIFT: u64 = 0x0002_0000;
        const CTRL: u64 = 0x0004_0000;
        const OPT: u64 = 0x0008_0000;
        const CMD: u64 = 0x0010_0000;
        const CAPS_AND_FN: u64 = 0x0081_0000;

        assert!(is_circle_ask_macos_key_event(2, CTRL | SHIFT, 0));
        assert!(is_circle_ask_macos_key_event(2, CTRL | SHIFT | CAPS_AND_FN, 0));
        assert!(is_circle_ask_macos_key_event(2, CTRL | OPT, 0));
        assert!(!is_circle_ask_macos_key_event(2, OPT, 0));
        assert!(!is_circle_ask_macos_key_event(2, CTRL | SHIFT, 1));
        assert!(!is_circle_ask_macos_key_event(2, 0, 0));
        assert!(!is_circle_ask_macos_key_event(2, CMD | OPT, 0));
        assert!(!is_circle_ask_macos_key_event(2, SHIFT | OPT, 0));
        assert!(!is_circle_ask_macos_key_event(0, CTRL | SHIFT, 0));
    }

    #[test]
    fn circle_trigger_debounce_and_stale_hold_recovery() {
        assert!(should_accept_circle_trigger_ms(100, 0));
        assert!(!should_accept_circle_trigger_ms(150, 100));
        assert!(!should_accept_circle_trigger_ms(349, 100));
        assert!(should_accept_circle_trigger_ms(350, 100));
        assert!(should_accept_circle_hold_ms(100, 0));
        assert!(!should_accept_circle_hold_ms(1000, 100));
        assert!(should_accept_circle_hold_ms(15_100, 100));
    }
}
