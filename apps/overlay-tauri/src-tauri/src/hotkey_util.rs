//! Helper utilities for hotkey keycode parsing and OpenDive config directory resolution.

use std::env;
use std::path::PathBuf;

use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

use crate::panel_macos::OVERLAY_CANVAS_LABEL;

/// Tauri event emitted to `overlay-canvas` on Option+D (macOS) / Alt+D (Windows/Linux).
pub const CIRCLE_ASK_EVENT: &str = "circle-ask-trigger";

pub(crate) fn set_overlay_canvas_clickthrough(app: &AppHandle, ignore: bool) -> Result<(), String> {
    if let Some(canvas) = app.get_webview_window(OVERLAY_CANVAS_LABEL) {
        #[cfg(target_os = "windows")]
        if !ignore { let _ = crate::panel_win::set_overlay_canvas_visible_win(app, true); }
        canvas.set_ignore_cursor_events(ignore).map_err(|e| format!("overlay clickthrough failed: {}", e))?;
    }
    let _ = crate::set_global_escape_dismiss(app, !ignore);
    Ok(())
}

pub(crate) fn register_circle_ask_hotkey(app: &AppHandle) -> Result<(), String> {
    let sc = Shortcut::new(Some(Modifiers::ALT), Code::KeyD);
    app.global_shortcut()
        .on_shortcut(sc, |handle, _sc, ev| {
            if matches!(ev.state, ShortcutState::Pressed) {
                let _ = set_overlay_canvas_clickthrough(handle, false);
                let _ = handle.emit_to(OVERLAY_CANVAS_LABEL, CIRCLE_ASK_EVENT, ());
            }
        })
        .map_err(|e| format!("circle-ask hotkey conflict: {}", e))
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
