//! Helper utilities for hotkey keycode parsing and OpenDive config directory resolution.

use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;

use tauri::{AppHandle, Emitter, Runtime};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

use crate::panel_macos::{set_overlay_panel_clickthrough, HUD_PILL_LABEL, OVERLAY_CANVAS_LABEL};

/// Tauri event emitted to `overlay-canvas` on Option+D (macOS) / Alt+D (Windows/Linux).
pub const CIRCLE_ASK_EVENT: &str = "circle-ask-trigger";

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

fn sync_circle_escape_shortcut<R: Runtime>(app: &AppHandle<R>, active: bool) {
    let handle = app.clone();
    std::thread::spawn(move || {
        let (esc, gs) = (Shortcut::new(None, Code::Escape), handle.global_shortcut());
        if active && !gs.is_registered(esc) {
            let _ = gs.on_shortcut(esc, |h, _sc, ev| {
                if matches!(ev.state, ShortcutState::Pressed) {
                    overlay_diag_log("circle-ask escape pressed -> restoring clickthrough", false);
                    let _ = set_overlay_panel_clickthrough(h, true);
                    let _ = h.emit_to(HUD_PILL_LABEL, crate::HUD_ESCAPE_EVENT, ());
                    let _ = h.emit_to(OVERLAY_CANVAS_LABEL, crate::HUD_ESCAPE_EVENT, ());
                }
            });
        } else if !active && gs.is_registered(esc) {
            let _ = gs.unregister(esc);
        }
    });
}

pub(crate) fn set_overlay_canvas_clickthrough<R: Runtime>(app: &AppHandle<R>, ignore: bool) -> Result<(), String> {
    overlay_diag_log(&format!("overlay clickthrough -> {}", ignore), false);
    set_overlay_panel_clickthrough(app, ignore)?;
    sync_circle_escape_shortcut(app, !ignore);
    Ok(())
}

pub(crate) fn trigger_circle_ask<R: Runtime>(app: &AppHandle<R>) {
    overlay_diag_log("circle-ask triggered", false);
    if let Err(err) = set_overlay_canvas_clickthrough(app, false) {
        overlay_diag_log(&format!("circle-ask clickthrough disable error: {}", err), false);
    }
    if let Err(err) = app.emit_to(OVERLAY_CANVAS_LABEL, CIRCLE_ASK_EVENT, ()) {
        overlay_diag_log(&format!("circle-ask emit_to error: {}", err), false);
    }
}

pub(crate) fn register_circle_ask_hotkey(app: &AppHandle) -> Result<(), String> {
    let primary = Shortcut::new(Some(Modifiers::ALT), Code::KeyD);
    let primary_res = app.global_shortcut().on_shortcut(primary, |handle, _sc, ev| {
        if matches!(ev.state, ShortcutState::Pressed) {
            trigger_circle_ask(handle);
        }
    });
    // Also bind Ctrl+Option+D (macOS) / Ctrl+Alt+D as a diacritic-safe secondary chord.
    let secondary = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::ALT), Code::KeyD);
    let secondary_res = app.global_shortcut().on_shortcut(secondary, |handle, _sc, ev| {
        if matches!(ev.state, ShortcutState::Pressed) {
            trigger_circle_ask(handle);
        }
    });
    match (primary_res, secondary_res) {
        (Ok(()), Ok(())) => {
            overlay_diag_log("circle-ask hotkeys registered: Option+D and Ctrl+Option+D (Alt+D / Ctrl+Alt+D)", true);
            Ok(())
        }
        (Ok(()), Err(sec_err)) => {
            overlay_diag_log(&format!("circle-ask hotkey registered: Option+D/Alt+D (secondary skipped: {})", sec_err), true);
            Ok(())
        }
        (Err(prim_err), Ok(())) => {
            overlay_diag_log(&format!("circle-ask primary Option+D/Alt+D conflict ({}); Ctrl+Option+D/Ctrl+Alt+D active", prim_err), true);
            Ok(())
        }
        (Err(prim_err), Err(sec_err)) => {
            let msg = format!("circle-ask hotkey conflict (primary: {}; secondary: {})", prim_err, sec_err);
            overlay_diag_log(&msg, true);
            Err(msg)
        }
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
