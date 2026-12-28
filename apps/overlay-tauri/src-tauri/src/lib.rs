//! OpenDive Two-Window Tauri v2 Shell.
//!
//! Coordinates:
//! - Window 1 (`overlay-canvas`): full-monitor transparent borderless overlay
//!   with `set_ignore_cursor_events(true)` enforced whenever idle (temporarily interactive during Circle-to-Ask).
//! - Window 2 (`hud-pill`): compact top-center interactive floating HUD pill.
//! - macOS 26 Fullscreen Spaces via `tauri-nspanel` v2.1 (`panel_macos.rs`).
//! - Zero-orphan Python daemon sidecar with open stdin pipe (`sidecar.rs`).
//! - Configurable OS-aware global hotkey (`Option+Space` on macOS, `Win+Alt+Space` on
//!   Windows, `Ctrl+Space` on Linux by default via `[overlay].global_hotkey`; `Cmd+D`/`Ctrl+D`
//!   stays scoped strictly to `hud-pill` frontend focus and is NEVER registered globally).

pub mod capture_macos;
pub mod capture_win;
pub mod dxgi_diff_win;
mod hotkey_util;
pub mod hud_pos;
pub mod job_win;
pub mod mini_app;
pub mod native_rpc_win;
pub mod ocr_win;
pub mod panel_macos;
pub mod panel_win;
pub mod setup;
pub mod sidecar;
pub mod tray;
pub mod uia_win;
pub mod updater;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, RunEvent};
use tauri_plugin_autostart::MacosLauncher;
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

use crate::hotkey_util::{parse_key_code, resolve_config_toml_path};
use crate::native_rpc_win::NativeRpcState;
use crate::panel_macos::{
    configure_overlay_panels, show_hud_panel, HUD_PILL_LABEL, OVERLAY_CANVAS_LABEL,
};
use crate::sidecar::{DaemonSidecar, SidecarState};

/// OS-aware default global shortcut label avoiding macOS IME and Windows PowerToys/VS Code collisions.
#[cfg(target_os = "macos")]
pub const GLOBAL_HOTKEY_LABEL: &str = "Option+Space";
#[cfg(target_os = "windows")]
pub const GLOBAL_HOTKEY_LABEL: &str = "Win+Alt+Space";
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub const GLOBAL_HOTKEY_LABEL: &str = "Ctrl+Space";

/// Tauri event emitted to `hud-pill` when the user presses the configured global hotkey.
pub const GLOBAL_HOTKEY_EVENT: &str = "hotkey-ctrl-space";

/// Tauri event emitted to `hud-pill` when the user releases the configured global hotkey (tap vs PTT hold).
pub const GLOBAL_HOTKEY_RELEASE_EVENT: &str = "hotkey-ctrl-space-release";

/// Tauri event emitted to `hud-pill` when startup global hotkey registration collides with another app.
pub const GLOBAL_HOTKEY_CONFLICT_EVENT: &str = "hotkey-conflict";

/// Tauri event emitted to `hud-pill` when Escape is pressed while a HUD card or active state is visible.
pub const HUD_ESCAPE_EVENT: &str = "hud-escape";

const PTT_HOLD_THRESHOLD_MS: u128 = 250;
pub const HOTKEY_STALE_MS: u128 = 15_000;
const HUD_PILL_WIDTH: f64 = 160.0;
const HUD_PILL_HEIGHT: f64 = 28.0;

/// Managed state storing any startup global hotkey registration conflict payload.
#[derive(Default)]
pub struct HotkeyConflictState(pub Mutex<Option<serde_json::Value>>);

impl HotkeyConflictState {
    pub fn set(&self, payload: serde_json::Value) {
        if let Ok(mut guard) = self.0.lock() { *guard = Some(payload); }
    }
    pub fn get(&self) -> Option<serde_json::Value> {
        self.0.lock().ok().and_then(|g| g.clone())
    }
}

/// Tauri IPC commands scoped in a submodule so `#[tauri::command]`'s crate-root
/// macro exports never collide with `pub` re-exports in `lib.rs` (E0255).
pub mod commands {
    use tauri::{AppHandle, Emitter, Manager, State};

    use crate::native_rpc_win::{NativeRpcHandshake, NativeRpcState};
    use crate::panel_macos::{
        hide_hud_panel, set_hud_panel_clickthrough, set_hud_panel_focus, show_hud_panel,
        HUD_PILL_LABEL, OVERLAY_CANVAS_LABEL,
    };
    use crate::setup::{
        open_setup_window, run_mic_test, run_pc_scan, start_setup_install as spawn_setup_install,
        SetupInstallRequest, SETUP_WINDOW_LABEL,
    };
    use crate::sidecar::{SidecarState, WsHandshake};
    use crate::HotkeyConflictState;

    #[tauri::command]
    pub fn get_ws_handshake(state: State<'_, SidecarState>) -> Result<WsHandshake, String> {
        state.handshake()
    }

    /// Return the authenticated loopback HTTP RPC handshake for native Windows capture & UIA.
    #[tauri::command]
    pub fn get_native_rpc_handshake(
        state: State<'_, NativeRpcState>,
    ) -> Result<NativeRpcHandshake, String> {
        state.handshake()
    }

    /// Return structured startup hotkey conflict payload if `RegisterHotKey` failed on launch.
    #[tauri::command]
    pub fn get_hotkey_conflict(state: State<'_, HotkeyConflictState>) -> Option<serde_json::Value> {
        state.get()
    }

    /// Read the daemon's `0600` browser extension pairing token for Setup UI 1-click copy.
    #[tauri::command]
    pub fn get_browser_pairing_token() -> Result<serde_json::Value, String> {
        let dir = crate::resolve_browser_token_dir()
            .ok_or_else(|| "unable to resolve OpenDive config directory".to_string())?;
        let primary = dir.join("browser_bridge_token");
        let path = if primary.is_file() { primary } else { dir.join("browser_bridge.token") };
        let token = std::fs::read_to_string(&path)
            .map_err(|err| format!("browser pairing token unavailable at {}: {}", path.display(), err))?
            .trim()
            .to_string();
        if token.is_empty() {
            return Err(format!("browser pairing token file is empty: {}", path.display()));
        }
        Ok(serde_json::json!({
            "token": token,
            "extension_id": "ceokckepdjjfebjegdeeiiellnejnnid",
            "ws_url": "ws://127.0.0.1:18766/browser",
        }))
    }

    #[tauri::command]
    pub fn show_hud_pill(app: AppHandle) -> Result<(), String> { show_hud_panel(&app, false) }
    #[tauri::command]
    pub fn hide_hud_pill(app: AppHandle) -> Result<(), String> { hide_hud_panel(&app) }
    #[tauri::command]
    pub fn trigger_circle_ask(app: AppHandle) { crate::hotkey_util::trigger_circle_ask_from(&app, "hud"); }
    #[tauri::command]
    pub fn set_hud_focus(app: AppHandle, focused: bool) -> Result<(), String> { set_hud_panel_focus(&app, focused) }
    #[tauri::command]
    pub fn set_hud_clickthrough(app: AppHandle, enabled: bool) -> Result<(), String> { set_hud_panel_clickthrough(&app, enabled) }
    #[tauri::command]
    pub fn resize_hud_pill(app: AppHandle, width: f64, height: f64) -> Result<(), String> { crate::position_hud_pill(&app, width, height) }
    #[tauri::command]
    pub fn set_hud_anchor(app: AppHandle, anchor: String, x: Option<f64>, y: Option<f64>) -> Result<serde_json::Value, String> {
        crate::hud_pos::set_hud_anchor(&app, anchor, x, y)
    }

    #[tauri::command]
    pub fn set_escape_dismiss(app: AppHandle, active: bool) -> Result<(), String> { crate::set_global_escape_dismiss(&app, active) }
    #[tauri::command]
    pub fn set_overlay_visible(app: AppHandle, visible: bool) -> Result<(), String> {
        #[cfg(target_os = "windows")] { return crate::panel_win::set_overlay_canvas_visible_win(&app, visible); }
        #[cfg(not(target_os = "windows"))] { let _ = (app, visible); Ok(()) }
    }
    #[tauri::command] pub fn set_overlay_clickthrough(app: AppHandle, ignore: bool) -> Result<(), String> { crate::hotkey_util::set_overlay_canvas_clickthrough(&app, ignore) }
    #[tauri::command] pub async fn scan_pc_setup(cache_dir: Option<String>) -> Result<serde_json::Value, String> { tauri::async_runtime::spawn_blocking(move || run_pc_scan(cache_dir)).await.map_err(|err| format!("pc scan task failed: {}", err))? }
    #[tauri::command] pub async fn test_microphone(input_device: Option<String>) -> Result<serde_json::Value, String> { tauri::async_runtime::spawn_blocking(move || run_mic_test(input_device)).await.map_err(|err| format!("mic test task failed: {}", err))? }
    #[tauri::command] pub fn start_setup_install(app: AppHandle, request: SetupInstallRequest) -> Result<(), String> { spawn_setup_install(app, request) }
    #[tauri::command] pub fn open_setup_wizard(app: AppHandle) -> Result<(), String> { open_setup_window(&app) }
    #[tauri::command] pub fn open_setup_link(target: String) -> Result<(), String> { crate::setup::open_setup_link(&target) }
    #[tauri::command] pub async fn get_writing_style() -> Result<serde_json::Value, String> { tauri::async_runtime::spawn_blocking(crate::setup::get_writing_style).await.map_err(|e| format!("style load failed: {}", e))? }
    #[tauri::command] pub async fn train_writing_style(payload: serde_json::Value) -> Result<serde_json::Value, String> { tauri::async_runtime::spawn_blocking(move || crate::setup::train_writing_style(payload)).await.map_err(|e| format!("style train failed: {}", e))? }
    #[tauri::command] pub fn open_mini_app(app: AppHandle, app_id: String, title: String, html: String, width: f64, height: f64) -> Result<String, String> { crate::mini_app::open_sandboxed_mini_app(&app, &app_id, &title, &html, width, height) }
    #[tauri::command] pub async fn check_for_updates() -> Result<crate::updater::UpdateCheckResult, String> { tauri::async_runtime::spawn_blocking(crate::updater::check_for_updates_sync).await.map_err(|e| format!("update check failed: {}", e))? }
    #[tauri::command] pub async fn download_verified_update(url: String, expected_sha256: String) -> Result<String, String> { tauri::async_runtime::spawn_blocking(move || crate::updater::download_verified_update_sync(&url, &expected_sha256).map(|p| p.to_string_lossy().to_string())).await.map_err(|e| format!("update download failed: {}", e))? }

    /// Restart the daemon sidecar with newly installed models/config, close Setup, and show HUD.
    /// Fails honestly without closing Setup or emitting `sidecar-restarted` if sidecar restart fails.
    #[tauri::command]
    pub async fn finish_setup_and_launch(app: AppHandle) -> Result<(), String> {
        let restart_app = app.clone();
        let restart_res = tauri::async_runtime::spawn_blocking(move || {
            let native_rpc = restart_app.try_state::<NativeRpcState>().and_then(|r| r.handshake().ok());
            let rpc_creds = native_rpc.as_ref().map(|h| (h.base_url.as_str(), h.token.as_str()));
            restart_app.state::<SidecarState>().restart_with_env(rpc_creds)
        })
        .await
        .map_err(|err| format!("failed to join sidecar restart task: {}", err))?;

        if let Err(err) = restart_res {
            eprintln!("[opendive-overlay] sidecar restart failed: {}", err);
            return Err(format!("OpenDive daemon failed to restart: {}", err));
        }

        let _ = app.emit_to(HUD_PILL_LABEL, "sidecar-restarted", ());
        let _ = app.emit_to(OVERLAY_CANVAS_LABEL, "sidecar-restarted", ());
        if let Some(win) = app.get_webview_window(SETUP_WINDOW_LABEL) { let _ = win.close(); }
        let _ = show_hud_panel(&app, true);
        let _ = app.emit_to(HUD_PILL_LABEL, "tray-show-hud", ());
        Ok(())
    }
}

pub(crate) fn position_hud_pill(app: &AppHandle, width: f64, height: f64) -> Result<(), String> {
    crate::hud_pos::position_hud_pill(app, width, height).map(|_| ())
}

fn configure_window_geometry(app: &AppHandle) -> Result<(), String> {
    let canvas = app.get_webview_window(OVERLAY_CANVAS_LABEL)
        .ok_or_else(|| format!("missing window '{}'", OVERLAY_CANVAS_LABEL))?;
    // Keep overlay-canvas click-through on startup (only disabled during active Circle-to-Ask).
    canvas.set_ignore_cursor_events(true)
        .map_err(|err| format!("failed to lock overlay-canvas click-through: {}", err))?;
    if let Ok(Some(monitor)) = app.primary_monitor() {
        let (size, pos) = (*monitor.size(), *monitor.position());
        let _ = canvas.set_position(PhysicalPosition::new(pos.x, pos.y));
        let _ = canvas.set_size(PhysicalSize::new(size.width, size.height));
    }
    position_hud_pill(app, HUD_PILL_WIDTH, HUD_PILL_HEIGHT)
}

pub(crate) fn resolve_browser_token_dir() -> Option<PathBuf> {
    if let Ok(cache) = env::var("OPENDIVE_CACHE_DIR") {
        if !cache.trim().is_empty() { return Some(PathBuf::from(cache.trim())); }
    }
    let cfg_dir = env::var("XDG_CONFIG_HOME").ok().filter(|v| !v.trim().is_empty())
        .map(|v| PathBuf::from(v.trim()).join("opendive"))
        .or_else(|| env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")).map(|h| PathBuf::from(h).join(".config").join("opendive")))?;
    if let Ok(raw) = fs::read_to_string(cfg_dir.join(".env")) {
        for line in raw.lines() {
            if let Some(val) = line.trim().strip_prefix("OPENDIVE_CACHE_DIR=") {
                let cleaned = val.trim().trim_matches(|c| c == '"' || c == '\'');
                if !cleaned.is_empty() { return Some(PathBuf::from(cleaned)); }
            }
        }
    }
    Some(cfg_dir)
}

fn default_global_shortcut() -> Shortcut {
    #[cfg(target_os = "macos")]
    { Shortcut::new(Some(Modifiers::ALT), Code::Space) }
    #[cfg(target_os = "windows")]
    { Shortcut::new(Some(Modifiers::SUPER | Modifiers::ALT), Code::Space) }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    { Shortcut::new(Some(Modifiers::CONTROL), Code::Space) }
}

pub fn extract_overlay_global_hotkey(toml_text: &str) -> Option<String> {
    let mut in_overlay = false;
    for raw_line in toml_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        if line.starts_with('[') {
            if let Some(end) = line.find(']') { in_overlay = line[1..end].trim() == "overlay"; }
            continue;
        }
        if !in_overlay { continue; }
        let Some((key, raw_val)) = line.split_once('=') else { continue; };
        if key.trim() != "global_hotkey" { continue; }
        let val = raw_val.trim();
        let quote = val.chars().next()?;
        if quote == '"' || quote == '\'' {
            let rest = &val[1..];
            let parsed = rest[..rest.find(quote)?].trim();
            if !parsed.is_empty() { return Some(parsed.to_string()); }
        }
    }
    None
}

/// Parse a hotkey label like `"Option+Space"`, `"Win+Alt+Space"`, or `"Ctrl+Shift+K"`.
pub fn parse_global_hotkey(raw: &str) -> Option<Shortcut> {
    let mut mods = Modifiers::empty();
    let mut key_code: Option<Code> = None;
    for part in raw.split('+') {
        let token = part.trim().to_ascii_lowercase();
        if token.is_empty() { return None; }
        match token.as_str() {
            "ctrl" | "control" => mods |= Modifiers::CONTROL,
            "alt" | "option" | "opt" => mods |= Modifiers::ALT,
            "shift" => mods |= Modifiers::SHIFT,
            "cmd" | "command" | "meta" | "super" | "win" => mods |= Modifiers::SUPER,
            other => { if key_code.is_some() { return None; } key_code = Some(parse_key_code(other)?); }
        }
    }
    if mods.is_empty() { return None; }
    key_code.map(|code| Shortcut::new(Some(mods), code))
}

fn resolve_global_hotkey() -> (String, Shortcut) {
    if let Some(cfg_path) = resolve_config_toml_path() {
        if let Ok(text) = fs::read_to_string(&cfg_path) {
            if let Some(configured) = extract_overlay_global_hotkey(&text) {
                if let Some(shortcut) = parse_global_hotkey(&configured) {
                    return (configured, shortcut);
                }
                eprintln!(
                    "[opendive-overlay] invalid [overlay].global_hotkey '{}'; falling back to {}",
                    configured, GLOBAL_HOTKEY_LABEL
                );
            }
        }
    }
    (GLOBAL_HOTKEY_LABEL.to_string(), default_global_shortcut())
}

/// Return `true` when no press is latched or a missed `Released` event has gone stale.
pub fn should_accept_hotkey_press(prev_elapsed_ms: Option<u128>) -> bool { prev_elapsed_ms.map_or(true, |ms| ms >= HOTKEY_STALE_MS) }

fn register_global_hotkey(app: &AppHandle) -> Result<(), (String, String)> {
    let (hotkey_label, shortcut) = resolve_global_hotkey();
    let pressed_at: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
    app.global_shortcut()
        .on_shortcut(shortcut, move |app_handle, _shortcut, event| {
            match event.state {
                ShortcutState::Pressed => {
                    if let Ok(mut guard) = pressed_at.lock() {
                        if should_accept_hotkey_press(guard.map(|t| t.elapsed().as_millis())) {
                            *guard = Some(Instant::now());
                            let _ = show_hud_panel(app_handle, false);
                            let _ = app_handle.emit_to(HUD_PILL_LABEL, GLOBAL_HOTKEY_EVENT, "pressed");
                        }
                    }
                }
                ShortcutState::Released => {
                    let held_ms = pressed_at.lock().ok()
                        .and_then(|mut g| g.take())
                        .map(|t| t.elapsed().as_millis())
                        .unwrap_or(0);
                    let kind = if held_ms >= PTT_HOLD_THRESHOLD_MS { "ptt_release" } else { "tap" };
                    let _ = app_handle.emit_to(HUD_PILL_LABEL, GLOBAL_HOTKEY_RELEASE_EVENT, kind);
                }
            }
        })
        .map_err(|err| (hotkey_label.clone(), format!("failed to register global {} shortcut: {}", hotkey_label, err)))
}

pub(crate) fn set_global_escape_dismiss(app: &AppHandle, active: bool) -> Result<(), String> {
    crate::hotkey_util::set_global_escape_source(app, crate::hotkey_util::ESC_SOURCE_HUD, active);
    Ok(())
}

fn init_daemon_sidecar(app: &AppHandle) {
    let state = app.state::<SidecarState>();
    if matches!(env::var("OPENDIVE_SKIP_SIDECAR").ok().as_deref(), Some("1") | Some("true")) {
        state.set_error("sidecar skipped via OPENDIVE_SKIP_SIDECAR=1".to_string());
        return;
    }
    let native_rpc = app.try_state::<NativeRpcState>().and_then(|rpc| rpc.handshake().ok());
    let rpc_creds = native_rpc.as_ref().map(|h| (h.base_url.as_str(), h.token.as_str()));
    match DaemonSidecar::spawn_with_env(rpc_creds) {
        Ok(sidecar) => state.set_sidecar(sidecar),
        Err(err) => {
            eprintln!("[opendive-overlay] sidecar startup warning: {}", err);
            state.set_error(err);
        }
    }
}

/// Build and run the two-window Tauri v2 application.
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let Some(_instance_guard) = tray::acquire_single_instance() else {
        eprintln!("[opendive-overlay] another OpenDive instance is already running; exiting.");
        return;
    };
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut builder = tauri::Builder::default()
        .manage(SidecarState::default())
        .manage(NativeRpcState::default())
        .manage(HotkeyConflictState::default())
        .manage(hud_pos::HudAnchorState::default())
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .plugin(tauri_plugin_autostart::init(MacosLauncher::LaunchAgent, Some(vec![])));

    #[cfg(target_os = "macos")]
    { builder = builder.plugin(tauri_nspanel::init()); }

    let app = builder
        .invoke_handler(tauri::generate_handler![
            commands::get_ws_handshake, commands::get_native_rpc_handshake, commands::get_hotkey_conflict,
            commands::get_browser_pairing_token, commands::show_hud_pill, commands::hide_hud_pill,
            commands::trigger_circle_ask, commands::set_hud_focus, commands::set_hud_clickthrough, commands::resize_hud_pill, commands::set_hud_anchor, commands::set_escape_dismiss, commands::set_overlay_visible, commands::set_overlay_clickthrough,
            commands::scan_pc_setup, commands::test_microphone, commands::start_setup_install,
            commands::open_setup_wizard, commands::open_setup_link, commands::finish_setup_and_launch, commands::get_writing_style, commands::train_writing_style,
            commands::open_mini_app, commands::check_for_updates, commands::download_verified_update
        ])
        .setup(|app| {
            let handle = app.handle();
            native_rpc_win::init_native_rpc_server(handle);
            init_daemon_sidecar(handle);
            configure_window_geometry(handle).map_err(std::io::Error::other)?;
            configure_overlay_panels(handle).map_err(std::io::Error::other)?;
            tray::setup_tray(handle)?;
            crate::panel_macos::request_macos_permissions(false);
            if let Err((hotkey, err)) = register_global_hotkey(handle) {
                let fb = if cfg!(target_os = "macos") { "Option+Space" } else if cfg!(target_os = "windows") { "Win+Alt+Space" } else { "Ctrl+Space" };
                let payload = serde_json::json!({"hotkey": hotkey, "error": err, "fallback": fb});
                eprintln!("[opendive-overlay] global shortcut conflict warning: {}", payload);
                handle.state::<HotkeyConflictState>().set(payload.clone());
                let _ = handle.emit_to(HUD_PILL_LABEL, GLOBAL_HOTKEY_CONFLICT_EVENT, payload);
            }
            if let Err(err) = crate::hotkey_util::register_circle_ask_hotkey(handle) { eprintln!("[opendive-overlay] circle-ask Ctrl+Shift+D/Ctrl+Option+D warning: {}", err); }
            let first_run_handle = handle.clone();
            std::thread::spawn(move || {
                if setup::needs_first_run_setup() {
                    let main_handle = first_run_handle.clone();
                    let _ = first_run_handle.run_on_main_thread(move || { let _ = setup::open_setup_window(&main_handle); });
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building OpenDive Tauri shell");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::ExitRequested { .. } | RunEvent::Exit) {
            let _ = set_global_escape_dismiss(app_handle, false);
            hud_pos::stop_follow_cursor_loop(app_handle);
            tray::teardown_tray(app_handle);
            crate::capture_macos::shutdown_helper();
            if let Some(rpc) = app_handle.try_state::<NativeRpcState>() { rpc.shutdown(); }
            if let Some(sidecar) = app_handle.try_state::<SidecarState>() { sidecar.shutdown(); }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hotkey_toml_extraction_and_parsing() {
        assert_eq!(extract_overlay_global_hotkey("[overlay]\nglobal_hotkey = \"Option+Space\"\n").as_deref(), Some("Option+Space"));
        assert!(parse_global_hotkey("Option+Space").is_some() && parse_global_hotkey("Space").is_none());
        let win_sc = parse_global_hotkey("Win+Alt+Space").expect("Win+Alt+Space should parse");
        assert_eq!(win_sc, Shortcut::new(Some(Modifiers::SUPER | Modifiers::ALT), Code::Space));
    }
    #[test]
    fn hotkey_press_recovers_after_stale_release() {
        assert!(should_accept_hotkey_press(None) && !should_accept_hotkey_press(Some(100)));
        assert!(!should_accept_hotkey_press(Some(HOTKEY_STALE_MS - 1)) && should_accept_hotkey_press(Some(16_000)));
    }
}
