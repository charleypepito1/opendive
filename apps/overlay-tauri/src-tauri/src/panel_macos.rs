//! macOS 26 Fullscreen Spaces panel integration via `tauri-nspanel` v2.1.
//!
//! Converts both `overlay-canvas` and `hud-pill` into `NonactivatingPanel`s
//! (`NSWindowStyleMaskNonactivatingPanel`) at `Status` window level
//! (`NSStatusWindowLevel` = 25) with collection behavior
//! `CanJoinAllSpaces | FullScreenAuxiliary | Stationary` so the overlay floats
//! over native macOS fullscreen apps without activating OpenDive or switching
//! Spaces. A native panel delegate listens for `windowResignKeyNotification`
//! on `hud-pill` and emits `"hud-resign-key"` to keep frontend focus state in
//! sync (since `tauri-nspanel` bypasses Tauri's default `onFocusChanged`).
//!
//! Non-macOS targets compile cleanly against standard Tauri window stubs.

use tauri::{AppHandle, Runtime};

/// Label of the full-monitor click-through overlay canvas window.
pub const OVERLAY_CANVAS_LABEL: &str = "overlay-canvas";

/// Label of the compact interactive floating HUD pill window.
pub const HUD_PILL_LABEL: &str = "hud-pill";

/// Tauri event emitted when `hud-pill` receives macOS `windowResignKeyNotification`.
pub const HUD_RESIGN_KEY_EVENT: &str = "hud-resign-key";

/// Tauri event emitted with boolean focus payload when `hud-pill` key status changes.
pub const HUD_FOCUS_CHANGED_EVENT: &str = "hud-focus-changed";

/// AppKit `NSWindowStyleMaskNonactivatingPanel` bit (`1 << 7`).
pub const NS_WINDOW_STYLE_MASK_NONACTIVATING_PANEL: usize = 1 << 7;

/// AppKit `NSStatusWindowLevel` value (`25`).
pub const NS_STATUS_WINDOW_LEVEL: i32 = 25;

#[cfg(target_os = "macos")]
mod macos {
    use super::{
        HUD_FOCUS_CHANGED_EVENT, HUD_PILL_LABEL, HUD_RESIGN_KEY_EVENT, OVERLAY_CANVAS_LABEL,
    };
    use tauri::{AppHandle, Emitter, Manager, Runtime};
    use tauri_nspanel::{
        tauri_panel, CollectionBehavior, ManagerExt, PanelLevel, StyleMask, WebviewWindowExt,
    };

    tauri_panel! {
        panel!(OverlayCanvasPanel {
            config: {
                can_become_key_window: false,
                is_floating_panel: true
            }
        })

        panel!(HudPillPanel {
            config: {
                can_become_key_window: true,
                is_floating_panel: true
            }
        })

        panel_event!(HudPillPanelEventHandler {
            window_did_resign_key(notification: &NSNotification) -> (),
            window_did_become_key(notification: &NSNotification) -> ()
        })
    }

    pub(super) fn overlay_collection_behavior() -> CollectionBehavior {
        // SPEC §3.6: CanJoinAllSpaces | FullScreenAuxiliary | Stationary | IgnoresCycle.
        CollectionBehavior::new()
            .can_join_all_spaces()
            .full_screen_auxiliary()
            .stationary()
            .ignores_cycle()
    }

    pub(super) fn nonactivating_style_mask() -> StyleMask {
        // NSWindowStyleMaskNonactivatingPanel ensures clicks/focus never steal app activation.
        StyleMask::empty().nonactivating_panel()
    }

    pub fn configure_overlay_panels<R: Runtime>(app: &AppHandle<R>) -> Result<(), String> {
        let canvas_win = app
            .get_webview_window(OVERLAY_CANVAS_LABEL)
            .ok_or_else(|| format!("missing window '{}'", OVERLAY_CANVAS_LABEL))?;
        let canvas_panel = canvas_win
            .to_panel::<OverlayCanvasPanel<R>>()
            .map_err(|err| format!("failed to convert overlay-canvas to NonactivatingPanel: {:?}", err))?;

        canvas_panel
            .add_style_mask(nonactivating_style_mask().into())
            .map_err(|err| format!("failed to apply NonactivatingPanel mask to overlay-canvas: {}", err))?;
        canvas_panel.set_level(PanelLevel::Status.value());
        canvas_panel.set_collection_behavior(overlay_collection_behavior().into());
        canvas_panel.set_hides_on_deactivate(false);
        canvas_panel.set_ignores_mouse_events(true);
        canvas_panel.order_front_regardless();

        let hud_win = app
            .get_webview_window(HUD_PILL_LABEL)
            .ok_or_else(|| format!("missing window '{}'", HUD_PILL_LABEL))?;
        let hud_panel = hud_win
            .to_panel::<HudPillPanel<R>>()
            .map_err(|err| format!("failed to convert hud-pill to NonactivatingPanel: {:?}", err))?;

        hud_panel
            .add_style_mask(nonactivating_style_mask().into())
            .map_err(|err| format!("failed to apply NonactivatingPanel mask to hud-pill: {}", err))?;
        hud_panel.set_level(PanelLevel::Status.value());
        hud_panel.set_collection_behavior(overlay_collection_behavior().into());
        hud_panel.set_hides_on_deactivate(false);

        // Bind native NSPanel delegate listening to windowResignKeyNotification
        // so hud-pill reliably emits HudFocusChangedEvent(focused=false).
        let handler = HudPillPanelEventHandler::new();
        let resign_handle = app.clone();
        handler.window_did_resign_key(move |_notification| {
            let _ = resign_handle.emit_to(HUD_PILL_LABEL, HUD_RESIGN_KEY_EVENT, ());
            let _ = resign_handle.emit_to(HUD_PILL_LABEL, HUD_FOCUS_CHANGED_EVENT, false);
        });
        let become_handle = app.clone();
        handler.window_did_become_key(move |_notification| {
            let _ = become_handle.emit_to(HUD_PILL_LABEL, HUD_FOCUS_CHANGED_EVENT, true);
        });
        hud_panel.set_event_handler(Some(handler.as_ref()));
        hud_panel.order_front_regardless();

        Ok(())
    }

    pub fn show_hud_panel<R: Runtime>(app: &AppHandle<R>, make_key: bool) -> Result<(), String> {
        let panel = app.get_webview_panel(HUD_PILL_LABEL).map_err(|e| format!("hud-pill panel unavailable: {:?}", e))?;
        if make_key { panel.show_and_make_key(); } else { panel.order_front_regardless(); }
        Ok(())
    }

    pub fn hide_hud_panel<R: Runtime>(app: &AppHandle<R>) -> Result<(), String> {
        app.get_webview_panel(HUD_PILL_LABEL).map_err(|e| format!("hud-pill panel unavailable: {:?}", e))?.hide();
        Ok(())
    }

    pub fn set_hud_panel_focus<R: Runtime>(app: &AppHandle<R>, focused: bool) -> Result<(), String> {
        let panel = app.get_webview_panel(HUD_PILL_LABEL).map_err(|e| format!("hud-pill panel unavailable: {:?}", e))?;
        if focused {
            panel.show_and_make_key();
            let _ = app.emit_to(HUD_PILL_LABEL, HUD_FOCUS_CHANGED_EVENT, true);
        } else {
            panel.resign_key_window();
            let _ = app.emit_to(HUD_PILL_LABEL, HUD_RESIGN_KEY_EVENT, ());
            let _ = app.emit_to(HUD_PILL_LABEL, HUD_FOCUS_CHANGED_EVENT, false);
        }
        Ok(())
    }

    pub fn set_hud_panel_clickthrough<R: Runtime>(app: &AppHandle<R>, enabled: bool) -> Result<(), String> {
        let panel = app.get_webview_panel(HUD_PILL_LABEL).map_err(|e| format!("hud-pill panel unavailable: {:?}", e))?;
        panel.set_ignores_mouse_events(enabled);
        Ok(())
    }
}

#[cfg(not(target_os = "macos"))]
mod fallback {
    use super::HUD_PILL_LABEL;
    #[cfg(not(target_os = "windows"))]
    use super::{HUD_FOCUS_CHANGED_EVENT, HUD_RESIGN_KEY_EVENT};
    #[cfg(not(target_os = "windows"))]
    use tauri::Emitter;
    use tauri::{AppHandle, Manager, Runtime};

    pub fn configure_overlay_panels<R: Runtime>(app: &AppHandle<R>) -> Result<(), String> {
        #[cfg(target_os = "windows")]
        { return crate::panel_win::configure_windows_overlay(app); }
        #[cfg(not(target_os = "windows"))]
        { let _ = app; Ok(()) }
    }

    pub fn show_hud_panel<R: Runtime>(app: &AppHandle<R>, make_key: bool) -> Result<(), String> {
        #[cfg(target_os = "windows")]
        { return crate::panel_win::show_hud_panel_win(app, make_key); }
        #[cfg(not(target_os = "windows"))]
        {
            let window = app.get_webview_window(HUD_PILL_LABEL).ok_or_else(|| format!("missing window '{}'", HUD_PILL_LABEL))?;
            let _ = window.unminimize();
            window.show().map_err(|e| e.to_string())?;
            if make_key {
                window.set_focus().map_err(|e| e.to_string())?;
                let _ = app.emit_to(HUD_PILL_LABEL, HUD_FOCUS_CHANGED_EVENT, true);
            }
            Ok(())
        }
    }

    pub fn hide_hud_panel<R: Runtime>(app: &AppHandle<R>) -> Result<(), String> {
        let window = app.get_webview_window(HUD_PILL_LABEL).ok_or_else(|| format!("missing window '{}'", HUD_PILL_LABEL))?;
        window.hide().map_err(|e| e.to_string())
    }

    pub fn set_hud_panel_focus<R: Runtime>(app: &AppHandle<R>, focused: bool) -> Result<(), String> {
        #[cfg(target_os = "windows")]
        { return crate::panel_win::set_hud_panel_focus_win(app, focused); }
        #[cfg(not(target_os = "windows"))]
        {
            let window = app.get_webview_window(HUD_PILL_LABEL).ok_or_else(|| format!("missing window '{}'", HUD_PILL_LABEL))?;
            if focused {
                window.show().map_err(|e| e.to_string())?;
                window.set_focus().map_err(|e| e.to_string())?;
                let _ = app.emit_to(HUD_PILL_LABEL, HUD_FOCUS_CHANGED_EVENT, true);
            } else {
                let _ = app.emit_to(HUD_PILL_LABEL, HUD_RESIGN_KEY_EVENT, ());
                let _ = app.emit_to(HUD_PILL_LABEL, HUD_FOCUS_CHANGED_EVENT, false);
            }
            Ok(())
        }
    }

    pub fn set_hud_panel_clickthrough<R: Runtime>(app: &AppHandle<R>, enabled: bool) -> Result<(), String> {
        let window = app.get_webview_window(HUD_PILL_LABEL).ok_or_else(|| format!("missing window '{}'", HUD_PILL_LABEL))?;
        window.set_ignore_cursor_events(enabled).map_err(|e| e.to_string())
    }
}

/// Convert `overlay-canvas` and `hud-pill` into non-activating fullscreen panels on macOS.
pub fn configure_overlay_panels<R: Runtime>(app: &AppHandle<R>) -> Result<(), String> {
    #[cfg(target_os = "macos")] { macos::configure_overlay_panels(app) }
    #[cfg(not(target_os = "macos"))] { fallback::configure_overlay_panels(app) }
}

/// Show `hud-pill`, optionally making it key for inline typing without activating the app.
pub fn show_hud_panel<R: Runtime>(app: &AppHandle<R>, make_key: bool) -> Result<(), String> {
    #[cfg(target_os = "macos")] { macos::show_hud_panel(app, make_key) }
    #[cfg(not(target_os = "macos"))] { fallback::show_hud_panel(app, make_key) }
}

/// Hide `hud-pill`.
pub fn hide_hud_panel<R: Runtime>(app: &AppHandle<R>) -> Result<(), String> {
    #[cfg(target_os = "macos")] { macos::hide_hud_panel(app) }
    #[cfg(not(target_os = "macos"))] { fallback::hide_hud_panel(app) }
}

/// Explicitly focus or resign key status on `hud-pill`.
pub fn set_hud_panel_focus<R: Runtime>(app: &AppHandle<R>, focused: bool) -> Result<(), String> {
    #[cfg(target_os = "macos")] { macos::set_hud_panel_focus(app, focused) }
    #[cfg(not(target_os = "macos"))] { fallback::set_hud_panel_focus(app, focused) }
}

/// Toggle mouse click-through on `hud-pill` during `EXECUTING` so agent clicks pass right through.
pub fn set_hud_panel_clickthrough<R: Runtime>(app: &AppHandle<R>, enabled: bool) -> Result<(), String> {
    #[cfg(target_os = "macos")] { macos::set_hud_panel_clickthrough(app, enabled) }
    #[cfg(not(target_os = "macos"))] { fallback::set_hud_panel_clickthrough(app, enabled) }
}

/// Prompt macOS to register OpenDive in Accessibility, Screen Recording, and Input Monitoring.
pub fn request_macos_permissions(open_settings: bool) {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::c_void;
        use std::ptr;

        #[link(name = "ApplicationServices", kind = "framework")]
        extern "C" {
            static kAXTrustedCheckOptionPrompt: *const c_void;
            fn AXIsProcessTrusted() -> bool;
            fn AXIsProcessTrustedWithOptions(options: *const c_void) -> bool;
        }
        #[link(name = "CoreGraphics", kind = "framework")]
        extern "C" {
            fn CGPreflightScreenCaptureAccess() -> bool;
            fn CGRequestScreenCaptureAccess() -> bool;
            fn CGPreflightListenEventAccess() -> bool;
            fn CGRequestListenEventAccess() -> bool;
        }
        #[link(name = "CoreFoundation", kind = "framework")]
        extern "C" {
            static kCFBooleanTrue: *const c_void;
            static kCFTypeDictionaryKeyCallBacks: c_void;
            static kCFTypeDictionaryValueCallBacks: c_void;
            fn CFDictionaryCreate(
                allocator: *const c_void,
                keys: *const *const c_void,
                values: *const *const c_void,
                num_values: isize,
                key_cb: *const c_void,
                val_cb: *const c_void,
            ) -> *const c_void;
            fn CFRelease(cf: *const c_void);
        }

        unsafe {
            if !AXIsProcessTrusted() {
                let keys = [kAXTrustedCheckOptionPrompt];
                let values = [kCFBooleanTrue];
                let opts = CFDictionaryCreate(
                    ptr::null(),
                    keys.as_ptr(),
                    values.as_ptr(),
                    1,
                    &kCFTypeDictionaryKeyCallBacks as *const c_void,
                    &kCFTypeDictionaryValueCallBacks as *const c_void,
                );
                let _ = AXIsProcessTrustedWithOptions(opts);
                if !opts.is_null() {
                    CFRelease(opts);
                }
            }
            if !CGPreflightScreenCaptureAccess() {
                let _ = CGRequestScreenCaptureAccess();
            }
            if !CGPreflightListenEventAccess() {
                let _ = CGRequestListenEventAccess();
            }
        }
        if open_settings {
            let _ = std::process::Command::new("open")
                .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
                .spawn();
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = open_settings;
    }
}

/// 100% RAM-only macOS ScreenCaptureKit display capture via the bundled signed helper.
#[cfg(target_os = "macos")]
pub fn capture_display_macos_ram(max_dim: Option<u32>, jpeg_quality: Option<f32>) -> Result<crate::capture_win::WindowCaptureResponse, String> {
    use std::time::Instant;
    use crate::capture_win::{CaptureBounds, WindowCaptureResponse, DEFAULT_JPEG_QUALITY, DEFAULT_MAX_DIM};
    use crate::native_rpc_win::base64_encode;

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGPreflightScreenCaptureAccess() -> bool;
        fn CGMainDisplayID() -> u32;
        fn CGDisplayPixelsWide(display: u32) -> usize;
        fn CGDisplayPixelsHigh(display: u32) -> usize;
    }
    let t0 = Instant::now();
    let (has_access, w, h) = unsafe {
        let id = CGMainDisplayID();
        (CGPreflightScreenCaptureAccess(), CGDisplayPixelsWide(id) as i32, CGDisplayPixelsHigh(id) as i32)
    };
    if !has_access {
        return Ok(WindowCaptureResponse {
            ok: false, reason_code: Some("macos_screen_recording_permission_off".into()),
            error: Some("macos_screen_recording_permission_off".into()), dpi_scale: 1.0,
            elapsed_ms: t0.elapsed().as_millis() as u64, ..Default::default()
        });
    }
    let helper = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("opendive-macos-capture")))
        .filter(|p| p.is_file());
    let Some(helper_path) = helper else {
        return Ok(WindowCaptureResponse {
            ok: false, reason_code: Some("ram_only_required".into()),
            error: Some("opendive-macos-capture helper missing from app bundle".into()), dpi_scale: 1.0,
            elapsed_ms: t0.elapsed().as_millis() as u64, ..Default::default()
        });
    };
    let dim_arg = max_dim.unwrap_or(DEFAULT_MAX_DIM).clamp(256, 2048).to_string();
    let qual_arg = format!("{:.2}", jpeg_quality.unwrap_or(DEFAULT_JPEG_QUALITY).clamp(0.2, 1.0));
    let out = std::process::Command::new(&helper_path).args([&dim_arg, &qual_arg]).output()
        .map_err(|e| format!("macos_ram_capture_spawn_failed: {e}"))?;
    if !out.status.success() || out.stdout.is_empty() {
        let err_msg = String::from_utf8_lossy(&out.stderr).trim().to_string();
        if err_msg.contains("macos_screen_recording_permission_off") {
            return Ok(WindowCaptureResponse {
                ok: false, reason_code: Some("macos_screen_recording_permission_off".into()),
                error: Some(err_msg), dpi_scale: 1.0, elapsed_ms: t0.elapsed().as_millis() as u64, ..Default::default()
            });
        }
        return Err(if err_msg.is_empty() { "macos_ram_capture_failed".into() } else { err_msg });
    }
    Ok(WindowCaptureResponse {
        ok: true, jpeg_b64: Some(base64_encode(&out.stdout)), width: w.max(1) as u32, height: h.max(1) as u32,
        bounds: Some(CaptureBounds { x: 0, y: 0, width: w.max(1), height: h.max(1) }), dpi_scale: 1.0,
        backend: "macos_sck_ram".to_string(), hdr_tone_mapped: false,
        elapsed_ms: t0.elapsed().as_millis() as u64, reason_code: None, error: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_appkit_spec() {
        assert_eq!(NS_WINDOW_STYLE_MASK_NONACTIVATING_PANEL, 1 << 7);
        assert_eq!(NS_STATUS_WINDOW_LEVEL, 25);
        assert_eq!(HUD_RESIGN_KEY_EVENT, "hud-resign-key");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_panel_flags_match_fullscreen_spaces_invariants() {
        use tauri_nspanel::objc2_app_kit::{NSWindowCollectionBehavior, NSWindowStyleMask};

        let behavior: NSWindowCollectionBehavior = macos::overlay_collection_behavior().into();
        let expected = NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle;
        assert_eq!(behavior, expected);

        let mask: NSWindowStyleMask = macos::nonactivating_style_mask().into();
        assert!(mask.contains(NSWindowStyleMask::NonactivatingPanel));
    }
}
