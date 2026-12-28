//! Windows 10/11 focus-free floating HUD (`WS_EX_NOACTIVATE`) & DWM capture exclusion.
//!
//! Ensures `Ctrl+Space` voice activation NEVER steals foreground focus from Chrome,
//! games, or native apps, and calls `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`
//! so OpenDive's HUD pill and highlight rings never appear inside screenshots.

#![cfg_attr(not(target_os = "windows"), allow(dead_code, unused_imports))]

use std::sync::atomic::{AtomicIsize, Ordering};

use tauri::{AppHandle, Emitter, Manager, Runtime};

use crate::panel_macos::{
    HUD_FOCUS_CHANGED_EVENT, HUD_PILL_LABEL, HUD_RESIGN_KEY_EVENT, OVERLAY_CANVAS_LABEL,
};

static PREV_FOREGROUND_HWND: AtomicIsize = AtomicIsize::new(0);

/// Record the previous external foreground HWND before focusing `hud-pill`,
/// ignoring null handles and OpenDive's own overlay windows.
pub fn remember_prev_hwnd(prev: isize, hud_hwnd: isize, canvas_hwnd: isize) -> bool {
    if prev == 0 || prev == hud_hwnd || prev == canvas_hwnd {
        return false;
    }
    PREV_FOREGROUND_HWND.store(prev, Ordering::SeqCst);
    true
}

/// Atomically consume and clear the previously recorded foreground HWND.
pub fn take_prev_hwnd() -> isize {
    PREV_FOREGROUND_HWND.swap(0, Ordering::SeqCst)
}

#[cfg(target_os = "windows")]
mod win32 {
    use std::ffi::c_void;

    pub const GWL_EXSTYLE: i32 = -20;
    pub const WS_EX_TOPMOST: isize = 0x0000_0008;
    pub const WS_EX_TOOLWINDOW: isize = 0x0000_0080;
    pub const WS_EX_NOACTIVATE: isize = 0x0800_0000;
    pub const SW_SHOWNOACTIVATE: i32 = 4;
    pub const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;
    pub const HWND_TOPMOST: isize = -1;
    pub const SWP_NOSIZE: u32 = 0x0001;
    pub const SWP_NOMOVE: u32 = 0x0002;
    pub const SWP_NOACTIVATE: u32 = 0x0010;
    pub const SWP_FRAMECHANGED: u32 = 0x0020;
    pub const SWP_SHOWWINDOW: u32 = 0x0040;

    #[link(name = "user32")]
    extern "system" {
        pub fn GetWindowLongPtrW(hwnd: *mut c_void, index: i32) -> isize;
        pub fn SetWindowLongPtrW(hwnd: *mut c_void, index: i32, new_long: isize) -> isize;
        pub fn SetWindowPos(
            hwnd: *mut c_void,
            hwnd_insert_after: *mut c_void,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            flags: u32,
        ) -> i32;
        pub fn ShowWindow(hwnd: *mut c_void, cmd_show: i32) -> i32;
        pub fn SetWindowDisplayAffinity(hwnd: *mut c_void, affinity: u32) -> i32;
        pub fn GetForegroundWindow() -> *mut c_void;
        pub fn SetForegroundWindow(hwnd: *mut c_void) -> i32;
        pub fn IsWindow(hwnd: *mut c_void) -> i32;
    }

    pub unsafe fn apply_noactivate_style(hwnd: *mut c_void, noactivate: bool) {
        let cur = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let next = if noactivate {
            cur | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST
        } else {
            (cur | WS_EX_TOOLWINDOW | WS_EX_TOPMOST) & !WS_EX_NOACTIVATE
        };
        if next != cur {
            let _ = SetWindowLongPtrW(hwnd, GWL_EXSTYLE, next);
            let _ = SetWindowPos(
                hwnd,
                HWND_TOPMOST as *mut c_void,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            );
        }
    }

    pub unsafe fn exclude_from_capture(hwnd: *mut c_void) {
        let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
    }

    pub unsafe fn show_without_focus(hwnd: *mut c_void) {
        apply_noactivate_style(hwnd, true);
        let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        let _ = SetWindowPos(
            hwnd,
            HWND_TOPMOST as *mut c_void,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
        );
    }
}

/// Apply `WS_EX_NOACTIVATE` and `WDA_EXCLUDEFROMCAPTURE` to both overlay windows on Windows.
/// Keeps both `hud-pill` and empty `overlay-canvas` hidden on startup to prevent Win11 MPO flicker.
#[cfg(target_os = "windows")]
pub fn configure_windows_overlay<R: Runtime>(app: &AppHandle<R>) -> Result<(), String> {
    let exclude = std::env::var("OPENDIVE_CAPTURE_HUD").ok().as_deref() != Some("1");
    for label in [OVERLAY_CANVAS_LABEL, HUD_PILL_LABEL] {
        if let Some(win) = app.get_webview_window(label) {
            if let Ok(hwnd) = win.hwnd() {
                unsafe {
                    win32::apply_noactivate_style(hwnd.0 as *mut std::ffi::c_void, true);
                    if exclude {
                        win32::exclude_from_capture(hwnd.0 as *mut std::ffi::c_void);
                    }
                }
            }
            let _ = win.hide();
        }
    }
    Ok(())
}

/// Show or hide the click-through `overlay-canvas` on Windows (hidden when empty to prevent GPU flicker).
#[cfg(target_os = "windows")]
pub fn set_overlay_canvas_visible_win<R: Runtime>(app: &AppHandle<R>, visible: bool) -> Result<(), String> {
    let Some(win) = app.get_webview_window(OVERLAY_CANVAS_LABEL) else { return Ok(()); };
    if visible {
        let _ = win.set_ignore_cursor_events(true);
        if let Ok(hwnd) = win.hwnd() {
            unsafe { win32::show_without_focus(hwnd.0 as *mut std::ffi::c_void); }
        } else {
            let _ = win.show();
        }
    } else {
        let _ = win.hide();
    }
    Ok(())
}

/// Toggle interactive (Circle-to-Ask) vs click-through/hidden state on Windows `overlay-canvas`.
#[cfg(target_os = "windows")]
pub fn set_overlay_canvas_interactive_win<R: Runtime>(app: &AppHandle<R>, interactive: bool) -> Result<(), String> {
    let Some(win) = app.get_webview_window(OVERLAY_CANVAS_LABEL) else { return Ok(()); };
    if interactive {
        if let Ok(hwnd) = win.hwnd() {
            unsafe { win32::apply_noactivate_style(hwnd.0 as *mut std::ffi::c_void, false); }
        }
        win.set_ignore_cursor_events(false).map_err(|e| e.to_string())?;
        let _ = win.show();
        let _ = win.set_focus();
    } else {
        win.set_ignore_cursor_events(true).map_err(|e| e.to_string())?;
        if let Ok(hwnd) = win.hwnd() {
            unsafe { win32::apply_noactivate_style(hwnd.0 as *mut std::ffi::c_void, true); }
        }
        let _ = win.hide();
    }
    Ok(())
}

/// Show `hud-pill` on Windows without stealing focus unless `make_key` is explicitly requested.
#[cfg(target_os = "windows")]
pub fn show_hud_panel_win<R: Runtime>(app: &AppHandle<R>, make_key: bool) -> Result<(), String> {
    let window = app
        .get_webview_window(HUD_PILL_LABEL)
        .ok_or_else(|| format!("missing window '{}'", HUD_PILL_LABEL))?;
    let hud_raw = window.hwnd().ok().map(|h| h.0 as isize).unwrap_or(0);
    let canvas_raw = app
        .get_webview_window(OVERLAY_CANVAS_LABEL)
        .and_then(|w| w.hwnd().ok())
        .map(|h| h.0 as isize)
        .unwrap_or(0);
    if make_key {
        let prev = unsafe { win32::GetForegroundWindow() as isize };
        let _ = remember_prev_hwnd(prev, hud_raw, canvas_raw);
    }
    let _ = window.unminimize();
    if let Ok(hwnd) = window.hwnd() {
        unsafe {
            if make_key {
                win32::apply_noactivate_style(hwnd.0 as *mut std::ffi::c_void, false);
            } else {
                win32::show_without_focus(hwnd.0 as *mut std::ffi::c_void);
                return Ok(());
            }
        }
    }
    window.show().map_err(|err| err.to_string())?;
    if make_key {
        window.set_focus().map_err(|err| err.to_string())?;
        let _ = app.emit_to(HUD_PILL_LABEL, HUD_FOCUS_CHANGED_EVENT, true);
    }
    Ok(())
}

/// Toggle explicit focus on `hud-pill` on Windows, restoring `WS_EX_NOACTIVATE` and
/// returning foreground focus to the previous non-OpenDive window on resign.
#[cfg(target_os = "windows")]
pub fn set_hud_panel_focus_win<R: Runtime>(app: &AppHandle<R>, focused: bool) -> Result<(), String> {
    let window = app
        .get_webview_window(HUD_PILL_LABEL)
        .ok_or_else(|| format!("missing window '{}'", HUD_PILL_LABEL))?;
    if focused {
        show_hud_panel_win(app, true)
    } else {
        if let Ok(hwnd) = window.hwnd() {
            unsafe {
                win32::apply_noactivate_style(hwnd.0 as *mut std::ffi::c_void, true);
            }
        }
        let prev = take_prev_hwnd();
        if prev != 0 {
            let prev_ptr = prev as *mut std::ffi::c_void;
            unsafe {
                if win32::IsWindow(prev_ptr) != 0 {
                    let _ = win32::SetForegroundWindow(prev_ptr);
                }
            }
        }
        let _ = app.emit_to(HUD_PILL_LABEL, HUD_RESIGN_KEY_EVENT, ());
        let _ = app.emit_to(HUD_PILL_LABEL, HUD_FOCUS_CHANGED_EVENT, false);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remember_and_take_prev_hwnd_filters_self_and_null() {
        let _ = take_prev_hwnd();
        let hud = 0x1001_isize;
        let canvas = 0x1002_isize;
        let chrome = 0x2005_isize;

        assert!(!remember_prev_hwnd(0, hud, canvas));
        assert!(!remember_prev_hwnd(hud, hud, canvas));
        assert!(!remember_prev_hwnd(canvas, hud, canvas));
        assert_eq!(take_prev_hwnd(), 0);

        assert!(remember_prev_hwnd(chrome, hud, canvas));
        // Re-focusing when HUD or canvas is already active must not clobber the saved window.
        assert!(!remember_prev_hwnd(hud, hud, canvas));
        assert!(!remember_prev_hwnd(canvas, hud, canvas));
        assert!(!remember_prev_hwnd(0, hud, canvas));

        assert_eq!(take_prev_hwnd(), chrome);
        // Consuming resets the slot to 0.
        assert_eq!(take_prev_hwnd(), 0);
    }
}
