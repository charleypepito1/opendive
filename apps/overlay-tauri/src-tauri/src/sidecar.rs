//! Zero-orphan Python daemon sidecar manager.
//!
//! Spawns `opendive run --ws --port 0` with piped `stdin` and `stdout`, reads
//! the single-line JSON WebSocket handshake, and keeps `ChildStdin` open inside
//! managed Tauri state for the lifetime of the shell. The instant Tauri exits
//! or crashes, the OS closes the write end of the pipe, triggering the Python
//! daemon's `StdinEofWatcher` to tear down audio + MCP children in `< 500 ms`.

use std::env;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::job_win::{configure_command_process_group, ProcessJobGuard};

/// Default daemon executable name (override via `OPENDIVE_DAEMON_BIN`).
pub const DEFAULT_DAEMON_BIN: &str = "opendive";

/// Environment variable overriding the daemon executable path.
pub const DAEMON_BIN_ENV: &str = "OPENDIVE_DAEMON_BIN";

/// Environment variable passing the authenticated native RPC base URL to the daemon.
pub const NATIVE_RPC_URL_ENV: &str = "OPENDIVE_NATIVE_RPC_URL";

/// Environment variable passing the authenticated native RPC bearer token to the daemon.
pub const NATIVE_RPC_TOKEN_ENV: &str = "OPENDIVE_NATIVE_RPC_TOKEN";

/// Environment variable passing the compiled Apple Speech helper path to the daemon on macOS.
pub const APPLE_SPEECH_BIN_ENV: &str = "OPENDIVE_APPLE_SPEECH_BIN";

/// Maximum graceful wait after closing stdin before force-killing the sidecar.
pub const SHUTDOWN_GRACE_MS: u64 = 500;

/// Strict loopback WebSocket bootstrap handshake emitted on stdout line 1.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WsHandshake {
    pub ws_url: String,
    pub host: String,
    pub port: u16,
    pub token: String,
    pub protocol_version: String,
}

impl WsHandshake {
    /// Enforce strict loopback-only host and v1.0 protocol invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.host != "127.0.0.1" {
            return Err(format!(
                "refusing non-loopback daemon host '{}'; expected '127.0.0.1'",
                self.host
            ));
        }
        if self.port == 0 {
            return Err("daemon handshake reported ephemeral port 0".to_string());
        }
        let expected_url = format!("ws://127.0.0.1:{}/events", self.port);
        if self.ws_url != expected_url {
            return Err(format!(
                "unexpected ws_url '{}'; expected '{}'",
                self.ws_url, expected_url
            ));
        }
        if self.token.trim().is_empty() {
            return Err("daemon handshake token must not be empty".to_string());
        }
        if self.protocol_version != "1.0" {
            return Err(format!(
                "unsupported daemon protocol_version '{}'; expected '1.0'",
                self.protocol_version
            ));
        }
        Ok(())
    }
}

/// Owns the running Python daemon child process and its live `ChildStdin` pipe.
pub struct DaemonSidecar {
    handshake: WsHandshake,
    stdin_pipe: Mutex<Option<ChildStdin>>,
    child: Mutex<Option<Child>>,
    job_guard: Mutex<Option<ProcessJobGuard>>,
}

fn find_venv_daemon_under(root: &Path) -> Option<PathBuf> {
    let candidates: [&str; 2] = if cfg!(target_os = "windows") {
        [".venv\\Scripts\\opendive.exe", "opendive.exe"]
    } else {
        [".venv/bin/opendive", "opendive"]
    };
    for ancestor in root.ancestors() {
        for rel in candidates {
            let cand = ancestor.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Resolve the `opendive` daemon CLI executable (`OPENDIVE_DAEMON_BIN`, local `.venv`, or `"opendive"`).
pub fn resolve_daemon_bin() -> String {
    if let Ok(value) = env::var(DAEMON_BIN_ENV) {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            if let Some(found) = find_venv_daemon_under(parent) {
                return found.to_string_lossy().into_owned();
            }
        }
    }
    if let Ok(cwd) = env::current_dir() {
        if let Some(found) = find_venv_daemon_under(&cwd) {
            return found.to_string_lossy().into_owned();
        }
    }
    if let Some(home) = env::var_os("USERPROFILE").or_else(|| env::var_os("HOME")) {
        let repo_root = PathBuf::from(home).join("opendive");
        if let Some(found) = find_venv_daemon_under(&repo_root) {
            return found.to_string_lossy().into_owned();
        }
    }
    DEFAULT_DAEMON_BIN.to_string()
}

/// Locate the compiled macOS `opendive-apple-speech` helper binary.
#[cfg(target_os = "macos")]
pub fn resolve_apple_speech_bin() -> Option<PathBuf> {
    if let Ok(v) = env::var(APPLE_SPEECH_BIN_ENV) {
        let p = PathBuf::from(v.trim());
        if !v.trim().is_empty() && p.is_file() { return Some(p); }
    }
    let rels = ["target/apple-speech/opendive-apple-speech", "apps/overlay-tauri/src-tauri/target/apple-speech/opendive-apple-speech"];
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(dir) = env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        for cand in [dir.join("opendive-apple-speech"), dir.join("../Resources/opendive-apple-speech")] {
            if cand.is_file() { return Some(cand); }
        }
        roots.push(dir);
    }
    if let Ok(cwd) = env::current_dir() { roots.push(cwd); }
    if let Some(h) = env::var_os("HOME") { roots.push(PathBuf::from(h).join("opendive")); }
    roots.iter().flat_map(|r| r.ancestors()).find_map(|a| rels.iter().map(|r| a.join(r)).find(|p| p.is_file()))
}

impl DaemonSidecar {
    /// Spawn `opendive run --ws --port 0` and parse the startup `WsHandshake`.
    pub fn spawn() -> Result<Self, String> {
        Self::spawn_with_env(None)
    }

    /// Spawn `opendive run --ws --port 0`, optionally forwarding native RPC credentials.
    pub fn spawn_with_env(native_rpc: Option<(&str, &str)>) -> Result<Self, String> {
        let bin = resolve_daemon_bin();

        let mut cmd = Command::new(&bin);
        cmd.args(["run", "--ws", "--port", "0"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());

        if let Some((url, token)) = native_rpc {
            if !url.trim().is_empty() && !token.trim().is_empty() {
                cmd.env(NATIVE_RPC_URL_ENV, url.trim())
                    .env(NATIVE_RPC_TOKEN_ENV, token.trim());
            }
        }

        if let Ok(cfg) = env::var("OPENDIVE_CONFIG") {
            let trimmed = cfg.trim();
            if !trimmed.is_empty() {
                cmd.args(["--config", trimmed]);
            }
        }
        if let Ok(macros) = env::var("OPENDIVE_MACROS") {
            let trimmed = macros.trim();
            if !trimmed.is_empty() {
                cmd.args(["--macros", trimmed]);
            }
        }

        #[cfg(target_os = "macos")]
        {
            let existing = env::var("PATH").unwrap_or_default();
            let mut extra = vec![
                "/opt/homebrew/bin".to_string(),
                "/usr/local/bin".to_string(),
            ];
            if let Some(home) = env::var_os("HOME") {
                let h = PathBuf::from(home);
                extra.push(h.join(".local/bin").to_string_lossy().into_owned());
                extra.push(h.join(".npm-global/bin").to_string_lossy().into_owned());
            }
            let merged = if existing.is_empty() {
                extra.join(":")
            } else {
                format!("{}:{}", extra.join(":"), existing)
            };
            cmd.env("PATH", merged);
            if let Some(speech_bin) = resolve_apple_speech_bin() {
                cmd.env(APPLE_SPEECH_BIN_ENV, speech_bin);
            }
        }

        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        if env_flag_enabled("OPENDIVE_NO_AUDIO") {
            cmd.arg("--no-audio");
        }
        if env_flag_enabled("OPENDIVE_DRY_RUN") {
            cmd.arg("--dry-run");
        }

        configure_command_process_group(&mut cmd);

        let mut child = cmd
            .spawn()
            .map_err(|err| format!("failed to spawn OpenDive daemon '{}': {}", bin, err))?;
        let job_guard = ProcessJobGuard::attach(&child);

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "daemon child stdin pipe unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "daemon child stdout pipe unavailable".to_string())?;

        let mut reader = BufReader::new(stdout);
        let handshake = match read_handshake_line(&mut reader) {
            Ok(hs) => hs,
            Err(err) => {
                drop(stdin);
                job_guard.kill_tree();
                let _ = child.kill();
                let _ = child.wait();
                return Err(err);
            }
        };

        // Drain any subsequent stdout lines so the daemon never hits SIGPIPE.
        thread::Builder::new()
            .name("opendive-sidecar-stdout".to_string())
            .spawn(move || {
                let mut sink = String::new();
                while let Ok(bytes) = reader.read_line(&mut sink) {
                    if bytes == 0 {
                        break;
                    }
                    sink.clear();
                }
            })
            .ok();

        Ok(Self {
            handshake,
            stdin_pipe: Mutex::new(Some(stdin)),
            child: Mutex::new(Some(child)),
            job_guard: Mutex::new(Some(job_guard)),
        })
    }

    /// Return the validated loopback WebSocket handshake for the UI.
    pub fn handshake(&self) -> WsHandshake {
        self.handshake.clone()
    }

    /// Close stdin first so `StdinEofWatcher` triggers clean teardown, waiting
    /// up to `SHUTDOWN_GRACE_MS` (500 ms) before force-killing the child.
    pub fn shutdown(&self) {
        if let Ok(mut stdin_guard) = self.stdin_pipe.lock() {
            drop(stdin_guard.take());
        }

        let Ok(mut child_guard) = self.child.lock() else {
            return;
        };
        let Some(mut child) = child_guard.take() else {
            return;
        };

        let deadline = Instant::now() + Duration::from_millis(SHUTDOWN_GRACE_MS);
        let mut exited_cleanly = false;
        while Instant::now() < deadline {
            match child.try_wait() {
                Ok(Some(_)) => {
                    exited_cleanly = true;
                    break;
                }
                Ok(None) => thread::sleep(Duration::from_millis(20)),
                Err(_) => break,
            }
        }

        if let Ok(mut guard_slot) = self.job_guard.lock() {
            if let Some(guard) = guard_slot.take() {
                if !exited_cleanly {
                    guard.kill_tree();
                }
                drop(guard);
            }
        }

        if !exited_cleanly {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for DaemonSidecar {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Managed Tauri state holding the optional running daemon sidecar.
#[derive(Default)]
pub struct SidecarState {
    inner: Mutex<Option<DaemonSidecar>>,
    startup_error: Mutex<Option<String>>,
}

impl SidecarState {
    /// Store a successfully spawned `DaemonSidecar` in managed state.
    pub fn set_sidecar(&self, sidecar: DaemonSidecar) {
        if let Ok(mut guard) = self.inner.lock() {
            *guard = Some(sidecar);
        }
        if let Ok(mut err_guard) = self.startup_error.lock() {
            *err_guard = None;
        }
    }

    /// Record a non-fatal startup error (e.g., when running UI in mock mode).
    pub fn set_error(&self, message: String) {
        if let Ok(mut err_guard) = self.startup_error.lock() {
            *err_guard = Some(message);
        }
    }

    /// Retrieve the validated WebSocket handshake for `get_ws_handshake`.
    pub fn handshake(&self) -> Result<WsHandshake, String> {
        if let Ok(guard) = self.inner.lock() {
            if let Some(sidecar) = guard.as_ref() {
                return Ok(sidecar.handshake());
            }
        }
        if let Ok(err_guard) = self.startup_error.lock() {
            if let Some(message) = err_guard.as_ref() {
                return Err(message.clone());
            }
        }
        Err("OpenDive daemon sidecar is not running".to_string())
    }

    /// Gracefully tear down the sidecar via stdin EOF before application exit.
    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(sidecar) = guard.take() {
                sidecar.shutdown();
            }
        }
    }

    /// Shut down the current sidecar and spawn a fresh one (e.g. after Setup finishes).
    pub fn restart(&self) -> Result<WsHandshake, String> {
        self.restart_with_env(None)
    }

    /// Shut down the current sidecar and spawn a fresh one with optional native RPC credentials.
    pub fn restart_with_env(&self, native_rpc: Option<(&str, &str)>) -> Result<WsHandshake, String> {
        self.shutdown();
        match DaemonSidecar::spawn_with_env(native_rpc) {
            Ok(sidecar) => {
                let hs = sidecar.handshake();
                self.set_sidecar(sidecar);
                Ok(hs)
            }
            Err(err) => {
                self.set_error(err.clone());
                Err(err)
            }
        }
    }
}

fn read_handshake_line<R: BufRead>(reader: &mut R) -> Result<WsHandshake, String> {
    let mut line = String::new();
    loop {
        line.clear();
        let bytes = reader
            .read_line(&mut line)
            .map_err(|err| format!("failed reading daemon handshake line: {}", err))?;
        if bytes == 0 {
            return Err("daemon exited before emitting WsHandshake JSON".to_string());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let handshake: WsHandshake = serde_json::from_str(trimmed)
            .map_err(|err| format!("invalid WsHandshake JSON '{}': {}", trimmed, err))?;
        handshake.validate()?;
        return Ok(handshake);
    }
}

fn env_flag_enabled(key: &str) -> bool {
    matches!(
        env::var(key).ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE") | Some("yes")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn ws_handshake_validation_and_reader() {
        let raw = "\n{\"ws_url\":\"ws://127.0.0.1:45678/events\",\"host\":\"127.0.0.1\",\"port\":45678,\"token\":\"tok123\",\"protocol_version\":\"1.0\"}\n";
        let hs = read_handshake_line(&mut Cursor::new(raw.as_bytes())).expect("valid handshake");
        assert_eq!(hs.port, 45678);
        assert_eq!(NATIVE_RPC_URL_ENV, "OPENDIVE_NATIVE_RPC_URL");
        assert_eq!(NATIVE_RPC_TOKEN_ENV, "OPENDIVE_NATIVE_RPC_TOKEN");

        let mut bad = hs.clone();
        bad.host = "0.0.0.0".into();
        assert!(bad.validate().is_err());
    }
}
