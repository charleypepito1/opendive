//! Dynamic First-Run PC Scanner & Guided Setup Window for OpenDive.
//!
//! Launches `setup.html` in a standard native window (without modifying
//! `tauri.conf.json`'s two-window overlay contract) and streams hardware scan
//! and SHA256-verified model download progress from `opendive setup`.

use std::collections::HashMap;
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::thread;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, Runtime, WebviewUrl, WebviewWindowBuilder};

use crate::sidecar::resolve_daemon_bin;

/// Window label for the dynamic Setup & Model Installer window.
pub const SETUP_WINDOW_LABEL: &str = "setup-wizard";

/// Tauri event emitted to `setup-wizard` for every NDJSON progress event.
pub const SETUP_PROGRESS_EVENT: &str = "setup-event";

/// Request payload sent from `setup.html` when the user clicks Install.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupInstallRequest {
    pub profile: String,
    pub moonshine: String,
    pub input_device: Option<String>,
    #[serde(default)]
    pub allow_bluetooth_hfp: bool,
    pub provider_mode: Option<String>,
    #[serde(default)]
    pub frontier_cap_usd: f64,
    pub cache_dir: Option<String>,
    #[serde(default)]
    pub install_ocu: bool,
    #[serde(default)]
    pub voice_engine: Option<String>,
    #[serde(default)]
    pub include_moonshine: bool,
    #[serde(default)]
    pub visual_redactor_enabled: bool,
    #[serde(default)]
    pub relax_blindfold: bool,
    #[serde(default)]
    pub visual_redactor_dir: Option<String>,
    #[serde(default)]
    pub secrets: HashMap<String, String>,
}

fn configure_hidden_command(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = cmd;
    }
}

/// Open (or focus if already open) the guided Setup & Model Installer window.
pub fn open_setup_window<R: Runtime>(app: &AppHandle<R>) -> Result<(), String> {
    if let Some(win) = app.get_webview_window(SETUP_WINDOW_LABEL) {
        let _ = win.unminimize();
        win.show().map_err(|err| err.to_string())?;
        win.set_focus().map_err(|err| err.to_string())?;
        return Ok(());
    }

    WebviewWindowBuilder::new(
        app,
        SETUP_WINDOW_LABEL,
        WebviewUrl::App("setup.html".into()),
    )
    .title("OpenDive Setup")
    .inner_size(780.0, 700.0)
    .min_inner_size(640.0, 560.0)
    .center()
    .resizable(true)
    .decorations(true)
    .build()
    .map_err(|err| format!("failed to open setup window: {}", err))?;

    Ok(())
}

/// Fast startup check deciding whether to auto-open Setup on first run.
pub fn needs_first_run_setup() -> bool {
    if matches!(
        env::var("OPENDIVE_SKIP_SETUP").ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE")
    ) {
        return false;
    }
    let bin = resolve_daemon_bin();
    let mut cmd = Command::new(&bin);
    cmd.args(["setup", "--needs-setup"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    configure_hidden_command(&mut cmd);

    let Ok(output) = cmd.output() else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    serde_json::from_slice::<serde_json::Value>(&output.stdout)
        .ok()
        .and_then(|v| v.get("needs_setup").and_then(|b| b.as_bool()))
        .unwrap_or(false)
}

/// Execute `opendive setup --scan` and return the parsed JSON PC hardware/model report.
pub fn run_pc_scan(cache_dir: Option<String>) -> Result<serde_json::Value, String> {
    let bin = resolve_daemon_bin();
    let mut cmd = Command::new(&bin);
    cmd.args(["setup", "--scan"]);
    if let Some(ref dir) = cache_dir {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            cmd.args(["--cache-dir", trimmed]);
        }
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_hidden_command(&mut cmd);

    let output = cmd
        .output()
        .map_err(|err| format!("failed to run '{}' setup --scan: {}", bin, err))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("setup scan failed: {}", stderr.trim()));
    }
    serde_json::from_slice::<serde_json::Value>(&output.stdout)
        .map_err(|err| format!("invalid JSON from setup scan: {}", err))
}

/// Record a 3-second mic sample, measure level, and play it back so the user can hear themselves.
pub fn run_mic_test(input_device: Option<String>) -> Result<serde_json::Value, String> {
    let bin = resolve_daemon_bin();
    let mut cmd = Command::new(&bin);
    cmd.args(["setup", "--test-mic", "--duration", "3.0"]);
    if let Some(ref mic) = input_device {
        let trimmed = mic.trim();
        if !trimmed.is_empty() {
            cmd.args(["--input-device", trimmed]);
        }
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_hidden_command(&mut cmd);

    let output = cmd
        .output()
        .map_err(|err| format!("failed to run mic test: {}", err))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("mic test failed: {}", stderr.trim()));
    }
    serde_json::from_slice::<serde_json::Value>(&output.stdout)
        .map_err(|err| format!("invalid JSON from mic test: {}", err))
}

static INSTALL_IN_PROGRESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct InstallRunGuard;
impl Drop for InstallRunGuard {
    fn drop(&mut self) {
        INSTALL_IN_PROGRESS.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Spawn `opendive setup --install` in a background thread and stream NDJSON events to `setup-wizard`.
pub fn start_setup_install<R: Runtime>(
    app: AppHandle<R>,
    req: SetupInstallRequest,
) -> Result<(), String> {
    if INSTALL_IN_PROGRESS.swap(true, std::sync::atomic::Ordering::SeqCst) {
        return Err("Setup installation is already running.".to_string());
    }
    let bin = resolve_daemon_bin();
    let spawn_res = thread::Builder::new()
        .name("opendive-setup-install".to_string())
        .spawn(move || {
            let _install_guard = InstallRunGuard;
            let mut cmd = Command::new(&bin);
            cmd.args([
                "setup",
                "--install",
                "--profile",
                &req.profile,
                "--moonshine",
                &req.moonshine,
                "--secrets-stdin",
            ]);
            if let Some(ref mic) = req.input_device {
                let trimmed = mic.trim();
                if !trimmed.is_empty() {
                    cmd.args(["--input-device", trimmed]);
                }
            }
            if req.allow_bluetooth_hfp {
                cmd.arg("--allow-bluetooth-hfp");
            }
            if let Some(ref mode) = req.provider_mode {
                let trimmed = mode.trim();
                if !trimmed.is_empty() {
                    cmd.args(["--provider-mode", trimmed]);
                }
            }
            if req.frontier_cap_usd > 0.0 {
                cmd.args(["--frontier-cap", &format!("{:.2}", req.frontier_cap_usd)]);
            }
            if let Some(ref dir) = req.cache_dir {
                let trimmed = dir.trim();
                if !trimmed.is_empty() {
                    cmd.args(["--cache-dir", trimmed]);
                }
            }
            if req.install_ocu {
                cmd.arg("--install-ocu");
            }
            if let Some(ref engine) = req.voice_engine {
                let trimmed = engine.trim();
                if !trimmed.is_empty() {
                    cmd.args(["--voice-engine", trimmed]);
                }
            }
            if req.include_moonshine {
                cmd.arg("--include-moonshine");
            }
            if req.visual_redactor_enabled {
                cmd.arg("--visual-redactor");
            }
            if req.relax_blindfold {
                cmd.arg("--relax-blindfold");
            }
            if let Some(ref dir) = req.visual_redactor_dir { let t = dir.trim(); if !t.is_empty() { cmd.args(["--visual-redactor-dir", t]); } }
            cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
            configure_hidden_command(&mut cmd);

            let mut child = match cmd.spawn() {
                Ok(child) => child,
                Err(err) => {
                    let _ = app.emit_to(SETUP_WINDOW_LABEL, SETUP_PROGRESS_EVENT, serde_json::json!({"type": "error", "message": format!("failed to launch installer: {}", err)}));
                    return;
                }
            };

            if let Some(mut stdin) = child.stdin.take() {
                if let Ok(payload) = serde_json::to_string(&req.secrets) {
                    let _ = stdin.write_all(payload.as_bytes());
                }
            }

            let stderr_handle = child.stderr.take().map(|stderr| {
                thread::spawn(move || {
                    let mut tail: Vec<String> = Vec::new();
                    for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                        let t = line.trim().to_string();
                        if !t.is_empty() {
                            if tail.len() >= 6 {
                                tail.remove(0);
                            }
                            tail.push(t);
                        }
                    }
                    tail.join(" | ")
                })
            });

            let mut saw_terminal = false;
            if let Some(stdout) = child.stdout.take() {
                let reader = BufReader::new(stdout);
                for line in reader.lines().map_while(Result::ok) {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                        if matches!(
                            val.get("type").and_then(|t| t.as_str()),
                            Some("done") | Some("error")
                        ) {
                            saw_terminal = true;
                        }
                        let _ = app.emit_to(SETUP_WINDOW_LABEL, SETUP_PROGRESS_EVENT, val);
                    }
                }
            }

            let status = child.wait();
            let stderr_tail = stderr_handle.and_then(|h| h.join().ok()).unwrap_or_default();
            if !saw_terminal {
                let msg = match status {
                    Ok(s) if s.success() => return,
                    Ok(s) if !stderr_tail.is_empty() => format!("installer exited with status {}: {}", s, stderr_tail),
                    Ok(s) => format!("installer exited with status {}", s),
                    Err(err) => format!("failed waiting for installer: {}", err),
                };
                let _ = app.emit_to(
                    SETUP_WINDOW_LABEL,
                    SETUP_PROGRESS_EVENT,
                    serde_json::json!({"type": "error", "message": msg}),
                );
            }
        });
    if let Err(err) = spawn_res {
        INSTALL_IN_PROGRESS.store(false, std::sync::atomic::Ordering::SeqCst);
        return Err(format!("failed spawning setup thread: {}", err));
    }
    Ok(())
}

/// Resolve strictly allowlisted external Setup documentation/billing URLs.
pub fn resolve_setup_link(target: &str) -> Option<&'static str> {
    match target.trim() {
        "gemini_credits" => Some("https://aistudio.google.com"),
        "gemini_benefits" => Some("https://developers.google.com/program/my-benefits"),
        "gemini_apikey" => Some("https://aistudio.google.com/apikey"),
        _ => None,
    }
}

/// Locate the bundled `apps/browser-extension` folder relative to the executable or working directory.
fn resolve_browser_extension_dir() -> Option<std::path::PathBuf> {
    let mut roots: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(repo) = env::var("OPENDIVE_REPO_ROOT") {
        let p = std::path::PathBuf::from(repo.trim());
        if !p.as_os_str().is_empty() { roots.push(p); }
    }
    if let Ok(cwd) = env::current_dir() { roots.push(cwd); }
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors().take(6) {
            roots.push(anc.to_path_buf());
            for rel in ["browser-extension", "Resources/browser-extension", "lib/OpenDive/browser-extension", "lib/opendive/browser-extension", "share/opendive/browser-extension"] {
                let bundled = anc.join(rel);
                if bundled.is_dir() { return Some(bundled); }
            }
        }
    }
    if let Ok(home) = env::var("HOME").or_else(|_| env::var("USERPROFILE")) {
        roots.push(std::path::PathBuf::from(home).join("opendive"));
    }
    for root in roots {
        let cand = root.join("apps").join("browser-extension");
        if cand.is_dir() { return Some(cand); }
    }
    None
}

/// Open a strictly allowlisted Setup link or bundled folder in the user's browser / file manager.
pub fn open_setup_link(target: &str) -> Result<(), String> {
    if target.trim() == "browser_extension_folder" {
        let dir = resolve_browser_extension_dir()
            .ok_or_else(|| "Could not find apps/browser-extension folder on disk.".to_string())?;
        #[cfg(target_os = "macos")]
        let mut cmd = { let mut c = Command::new("open"); c.arg(&dir); c };
        #[cfg(target_os = "windows")]
        let mut cmd = { let mut c = Command::new("explorer"); c.arg(&dir); c };
        #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
        let mut cmd = { let mut c = Command::new("xdg-open"); c.arg(&dir); c };
        cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null())
            .spawn().map_err(|err| format!("failed to open folder: {}", err))?;
        return Ok(());
    }
    let url = resolve_setup_link(target)
        .ok_or_else(|| format!("unsupported setup link target: {}", target))?;
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg(url);
        c
    };
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = Command::new("cmd");
        c.args(["/C", "start", "", url]);
        configure_hidden_command(&mut c);
        c
    };
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|err| format!("failed to open browser: {}", err))?;
    Ok(())
}

/// Read the current user's local `writing_style.toml` snapshot as JSON via `opendive style --json`.
pub fn get_writing_style() -> Result<serde_json::Value, String> {
    let bin = resolve_daemon_bin();
    let mut cmd = Command::new(&bin);
    cmd.args(["style", "--json"]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    configure_hidden_command(&mut cmd);
    let output = cmd.output().map_err(|err| format!("failed to read writing style: {}", err))?;
    if !output.status.success() {
        return Err(format!("writing style load failed: {}", String::from_utf8_lossy(&output.stderr).trim()));
    }
    serde_json::from_slice::<serde_json::Value>(&output.stdout)
        .map_err(|err| format!("invalid JSON from writing style: {}", err))
}

/// Analyze up to 15 pasted messages locally and save per-user `writing_style.toml` via stdin JSON.
pub fn train_writing_style(payload: serde_json::Value) -> Result<serde_json::Value, String> {
    let bin = resolve_daemon_bin();
    let mut cmd = Command::new(&bin);
    cmd.args(["style", "--train-json-stdin"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    configure_hidden_command(&mut cmd);
    let mut child = cmd.spawn().map_err(|err| format!("failed to launch style trainer: {}", err))?;
    if let Some(mut stdin) = child.stdin.take() {
        let encoded = serde_json::to_vec(&payload).map_err(|err| format!("encode style payload failed: {}", err))?;
        let _ = stdin.write_all(&encoded);
    }
    let output = child.wait_with_output().map_err(|err| format!("style trainer failed: {}", err))?;
    if !output.status.success() {
        return Err(format!("style training failed: {}", String::from_utf8_lossy(&output.stderr).trim()));
    }
    serde_json::from_slice::<serde_json::Value>(&output.stdout)
        .map_err(|err| format!("invalid JSON from style trainer: {}", err))
}

#[cfg(test)]
mod tests {
    use super::resolve_setup_link;

    #[test]
    fn setup_link_allowlist_only_permits_known_google_targets() {
        assert_eq!(resolve_setup_link("gemini_credits"), Some("https://aistudio.google.com"));
        assert_eq!(resolve_setup_link("gemini_apikey"), Some("https://aistudio.google.com/apikey"));
        assert_eq!(resolve_setup_link("gemini_benefits"), Some("https://developers.google.com/program/my-benefits"));
        assert_eq!(resolve_setup_link("https://evil.example"), None);
        assert_eq!(resolve_setup_link(""), None);
    }
}
