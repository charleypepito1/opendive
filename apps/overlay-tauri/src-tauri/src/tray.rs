//! System tray icon & menu for OpenDive.
//!
//! Provides quick access to show/hide the HUD pill, abort active tasks, toggle
//! launch-at-login (`tauri-plugin-autostart`), and cleanly quit OpenDive while
//! closing the daemon stdin pipe for zero-orphan teardown.

use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, Runtime};
use tauri_plugin_autostart::ManagerExt as AutostartManagerExt;

use crate::panel_macos::{hide_hud_panel, show_hud_panel, HUD_PILL_LABEL};
use crate::sidecar::SidecarState;

pub const TRAY_ID: &str = "opendive-tray";

const MENU_SHOW_HUD: &str = "show-hud";
const MENU_CIRCLE_ASK: &str = "circle-ask";
const MENU_HIDE_HUD: &str = "hide-hud";
const MENU_ABORT_TASK: &str = "abort-task";
const MENU_OPEN_SETUP: &str = "open-setup";
const MENU_CHECK_UPDATES: &str = "check-updates";
#[cfg(target_os = "macos")]
const MENU_GRANT_PERMS: &str = "grant-macos-perms";
const MENU_TOGGLE_AUTOSTART: &str = "toggle-autostart";
const MENU_QUIT: &str = "quit";

/// Build and attach the OpenDive system tray menu.
pub fn setup_tray<R: Runtime>(app: &AppHandle<R>) -> tauri::Result<()> {
    let show_item = MenuItem::with_id(app, MENU_SHOW_HUD, "Type a Command", true, None::<&str>)?;
    let circle_label = "Circle-to-Ask (Ctrl+Shift+D)";
    let circle_item = MenuItem::with_id(app, MENU_CIRCLE_ASK, circle_label, true, None::<&str>)?;
    let hide_item = MenuItem::with_id(app, MENU_HIDE_HUD, "Hide HUD", true, None::<&str>)?;
    let abort_item = MenuItem::with_id(
        app,
        MENU_ABORT_TASK,
        "Abort Active Task",
        true,
        None::<&str>,
    )?;
    let setup_item = MenuItem::with_id(
        app,
        MENU_OPEN_SETUP,
        "Setup & Doctor…",
        true,
        None::<&str>,
    )?;
    let updates_item = MenuItem::with_id(
        app,
        MENU_CHECK_UPDATES,
        "Check for Updates…",
        true,
        None::<&str>,
    )?;
    #[cfg(target_os = "macos")]
    let perms_item = MenuItem::with_id(
        app,
        MENU_GRANT_PERMS,
        "Grant macOS Permissions…",
        true,
        None::<&str>,
    )?;
    let autostart_item = MenuItem::with_id(
        app,
        MENU_TOGGLE_AUTOSTART,
        "Toggle Launch at Login",
        true,
        None::<&str>,
    )?;
    let separator = PredefinedMenuItem::separator(app)?;
    let quit_item = MenuItem::with_id(app, MENU_QUIT, "Quit OpenDive", true, None::<&str>)?;

    #[cfg(target_os = "macos")]
    let menu = Menu::with_items(
        app,
        &[
            &show_item,
            &circle_item,
            &hide_item,
            &abort_item,
            &setup_item,
            &updates_item,
            &perms_item,
            &autostart_item,
            &separator,
            &quit_item,
        ],
    )?;
    #[cfg(not(target_os = "macos"))]
    let menu = Menu::with_items(
        app,
        &[
            &show_item,
            &circle_item,
            &hide_item,
            &abort_item,
            &setup_item,
            &updates_item,
            &autostart_item,
            &separator,
            &quit_item,
        ],
    )?;

    let tooltip = format!("OpenDive - {} (voice) · Click (type)", crate::GLOBAL_HOTKEY_LABEL);
    let mut builder = TrayIconBuilder::with_id(TRAY_ID)
        .tooltip(&tooltip)
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app_handle, event| handle_menu_event(app_handle, event.id.as_ref()))
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let handle = tray.app_handle();
                let _ = show_hud_panel(handle, true);
                let _ = handle.emit_to(HUD_PILL_LABEL, "tray-show-hud", ());
            }
        });

    if let Some(icon) = app.default_window_icon() {
        builder = builder.icon(icon.clone());
    }

    builder.build(app)?;
    Ok(())
}

fn handle_menu_event<R: Runtime>(app: &AppHandle<R>, id: &str) {
    match id {
        MENU_SHOW_HUD => {
            let _ = show_hud_panel(app, true);
            let _ = app.emit_to(HUD_PILL_LABEL, "tray-show-hud", ());
        }
        MENU_CIRCLE_ASK => {
            crate::hotkey_util::trigger_circle_ask(app);
        }
        MENU_HIDE_HUD => {
            let _ = app.emit_to(HUD_PILL_LABEL, "tray-hide-hud", ());
            let _ = hide_hud_panel(app);
        }
        MENU_ABORT_TASK => {
            let _ = app.emit_to(HUD_PILL_LABEL, "tray-abort", ());
        }
        MENU_OPEN_SETUP => {
            let _ = crate::setup::open_setup_window(app);
        }
        MENU_CHECK_UPDATES => {
            crate::updater::check_updates_and_notify(app);
        }
        #[cfg(target_os = "macos")]
        MENU_GRANT_PERMS => {
            crate::panel_macos::request_macos_permissions(true);
        }
        MENU_TOGGLE_AUTOSTART => {
            let autostart = app.autolaunch();
            if autostart.is_enabled().unwrap_or(false) {
                let _ = autostart.disable();
            } else {
                let _ = autostart.enable();
            }
        }
        MENU_QUIT => {
            teardown_tray(app);
            if let Some(rpc) = app.try_state::<crate::native_rpc_win::NativeRpcState>() {
                rpc.shutdown();
            }
            if let Some(sidecar) = app.try_state::<SidecarState>() {
                sidecar.shutdown();
            }
            app.exit(0);
        }
        _ => {}
    }
}

/// Explicitly hide and destroy the OS system tray icon so Windows never leaves ghost duplicates.
pub fn teardown_tray<R: Runtime>(app: &AppHandle<R>) {
    if let Some(tray) = app.remove_tray_by_id(TRAY_ID) {
        let _ = tray.set_visible(false);
    }
}

/// Process-lifetime guard preventing duplicate live OpenDive tray instances on Windows.
pub struct SingleInstanceGuard {
    #[cfg(target_os = "windows")]
    handle: *mut std::ffi::c_void,
}

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
extern "system" {
    fn CreateMutexW(
        attrs: *const std::ffi::c_void,
        initial_owner: i32,
        name: *const u16,
    ) -> *mut std::ffi::c_void;
    fn GetLastError() -> u32;
    fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
}

#[cfg(target_os = "windows")]
impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                CloseHandle(self.handle);
            }
        }
    }
}

pub const ERROR_ACCESS_DENIED: u32 = 5;
pub const ERROR_ALREADY_EXISTS: u32 = 183;

/// Return `false` when `CreateMutexW` reports another instance owns the mutex
/// (`ERROR_ALREADY_EXISTS`, or `ERROR_ACCESS_DENIED` on an elevated owner).
pub fn classify_mutex_result(is_null: bool, last_error: u32) -> bool {
    if last_error == ERROR_ALREADY_EXISTS {
        return false;
    }
    !(is_null && last_error == ERROR_ACCESS_DENIED)
}

/// Acquire a per-user Windows named mutex; returns `None` when another live instance already owns it.
pub fn acquire_single_instance() -> Option<SingleInstanceGuard> {
    #[cfg(target_os = "windows")]
    {
        let wide: Vec<u16> = "Local\\OpenDiveOverlaySingleInstance"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        unsafe {
            let handle = CreateMutexW(std::ptr::null(), 0, wide.as_ptr());
            let last_error = GetLastError();
            if !classify_mutex_result(handle.is_null(), last_error) {
                if !handle.is_null() {
                    CloseHandle(handle);
                }
                return None;
            }
            return Some(SingleInstanceGuard { handle });
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        Some(SingleInstanceGuard {})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_mutex_result_rejects_access_denied_and_already_exists() {
        assert!(!classify_mutex_result(true, ERROR_ACCESS_DENIED));
        assert!(!classify_mutex_result(false, ERROR_ALREADY_EXISTS));
        assert!(!classify_mutex_result(true, ERROR_ALREADY_EXISTS));
        assert!(classify_mutex_result(false, 0));
        assert!(classify_mutex_result(true, 0));
    }
}
