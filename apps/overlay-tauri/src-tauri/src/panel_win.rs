//! Windows 10/11 focus-free floating HUD (`WS_EX_NOACTIVATE`) & DWM capture exclusion.
//!
//! Ensures `Ctrl+Space` voice activation NEVER steals foreground focus from Chrome,
//! games, or native apps, and calls `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`
//! so OpenDive's HUD pill and highlight rings never appear inside screenshots.

#![cfg_attr(not(target_os = "windows"), allow(dead_code, unused_imports))]

use tauri::{AppHandle, Emitter, Manager, Runtime};

use crate::panel_macos::{
    HUD_FOCUS_CHANGED_EVENT, HUD_PILL_LABEL, HUD_RESIGN_KEY_EVENT, OVERLAY_CANVAS_LABEL,
};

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

/// Show `hud-pill` on Windows without stealing focus unless `make_key` is explicitly requested.
#[cfg(target_os = "windows")]
pub fn show_hud_panel_win<R: Runtime>(app: &AppHandle<R>, make_key: bool) -> Result<(), String> {
    let window = app
        .get_webview_window(HUD_PILL_LABEL)
        .ok_or_else(|| format!("missing window '{}'", HUD_PILL_LABEL))?;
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

/// Toggle explicit focus on `hud-pill` on Windows, restoring `WS_EX_NOACTIVATE` on resign.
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
        let _ = app.emit_to(HUD_PILL_LABEL, HUD_RESIGN_KEY_EVENT, ());
        let _ = app.emit_to(HUD_PILL_LABEL, HUD_FOCUS_CHANGED_EVENT, false);
        Ok(())
    }
}
