//! Authenticated Loopback HTTP/1.1 RPC Server (`127.0.0.1:0`) for Native Capture & UIA.
//!
//! Enforces strict loopback `127.0.0.1:0`, per-launch 256-bit CSPRNG bearer token
//! (`BCryptGenRandom` on Windows / `/dev/urandom` on Unix) checked via constant-time `ct_eq`,
//! `401 Unauthorized` on missing/invalid bearer, and `403 Forbidden` on non-loopback `Host`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

use crate::capture_win::{capture_window, WindowCaptureRequest};
use crate::ocr_win::{ocr_screen, OcrRequest};
use crate::uia_win::{act_window_uia, snapshot_window_uia, UiaActRequest, UiaSnapshotRequest};

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 1024 * 1024;
const SOCKET_TIMEOUT_MS: u64 = 3000;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeRpcHandshake {
    pub base_url: String,
    pub host: String,
    pub port: u16,
    pub token: String,
    pub protocol_version: String,
}

/// Pure-Rust RFC 4648 Base64 encoder (zero extra crate dependencies).
pub fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let (b0, b1, b2) = (chunk[0] as u32, *chunk.get(1).unwrap_or(&0) as u32, *chunk.get(2).unwrap_or(&0) as u32);
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((triple >> 6) & 0x3F) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(triple & 0x3F) as usize] as char } else { '=' });
    }
    out
}

/// Constant-time byte-slice comparison (prevents bearer-token timing side channels).
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff = if a.len() == b.len() { 0u8 } else { 1u8 };
    for i in 0..max_len {
        diff |= *a.get(i).unwrap_or(&0) ^ *b.get(i).unwrap_or(&0);
    }
    diff == 0
}

/// Reject any `Host` header that is not strictly loopback for this listener.
pub fn is_loopback_host(host_header: &str, bound_port: u16) -> bool {
    let h = host_header.trim().to_ascii_lowercase();
    h == format!("127.0.0.1:{bound_port}") || h == format!("localhost:{bound_port}") || h == "127.0.0.1" || h == "localhost"
}

fn generate_bearer_token() -> Result<String, String> {
    let mut raw = [0u8; 32];
    #[cfg(target_os = "windows")]
    {
        use windows::Win32::Security::Cryptography::{BCryptGenRandom, BCRYPT_USE_SYSTEM_PREFERRED_RNG};
        unsafe { BCryptGenRandom(None, &mut raw, BCRYPT_USE_SYSTEM_PREFERRED_RNG) }
            .ok().map_err(|e| format!("BCryptGenRandom failed: {e}"))?;
    }
    #[cfg(not(target_os = "windows"))]
    {
        std::fs::File::open("/dev/urandom").map_err(|e| format!("open /dev/urandom: {e}"))?
            .read_exact(&mut raw).map_err(|e| format!("read /dev/urandom: {e}"))?;
    }
    let mut hex = String::with_capacity(64);
    for b in raw { use std::fmt::Write as _; let _ = write!(&mut hex, "{b:02x}"); }
    Ok(hex)
}

pub struct NativeRpcServer { handshake: NativeRpcHandshake, stop: Arc<AtomicBool> }

impl NativeRpcServer {
    pub fn start() -> Result<Self, String> {
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind loopback RPC: {e}"))?;
        let port = listener.local_addr().map_err(|e| format!("local_addr: {e}"))?.port();
        let token = generate_bearer_token()?;
        let handshake = NativeRpcHandshake {
            base_url: format!("http://127.0.0.1:{port}"), host: "127.0.0.1".into(),
            port, token: token.clone(), protocol_version: "1.0".into(),
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        thread::Builder::new().name("opendive-native-rpc".into())
            .spawn(move || accept_loop(listener, port, token, stop_bg))
            .map_err(|e| format!("spawn native RPC thread: {e}"))?;
        Ok(Self { handshake, stop })
    }

    pub fn handshake(&self) -> NativeRpcHandshake { self.handshake.clone() }

    pub fn shutdown(&self) {
        if !self.stop.swap(true, Ordering::SeqCst) { let _ = TcpStream::connect(("127.0.0.1", self.handshake.port)); }
    }
}

impl Drop for NativeRpcServer { fn drop(&mut self) { self.shutdown(); } }

#[derive(Default)]
pub struct NativeRpcState { inner: Mutex<Option<NativeRpcServer>>, startup_error: Mutex<Option<String>> }

impl NativeRpcState {
    pub fn set_server(&self, server: NativeRpcServer) {
        if let Ok(mut g) = self.inner.lock() { *g = Some(server); }
        if let Ok(mut e) = self.startup_error.lock() { *e = None; }
    }
    pub fn set_error(&self, err: String) { if let Ok(mut e) = self.startup_error.lock() { *e = Some(err); } }
    pub fn handshake(&self) -> Result<NativeRpcHandshake, String> {
        if let Ok(g) = self.inner.lock() { if let Some(srv) = g.as_ref() { return Ok(srv.handshake()); } }
        if let Ok(e) = self.startup_error.lock() { if let Some(msg) = e.as_ref() { return Err(msg.clone()); } }
        Err("OpenDive native RPC server is not running".to_string())
    }
    pub fn shutdown(&self) { if let Ok(mut g) = self.inner.lock() { if let Some(srv) = g.take() { srv.shutdown(); } } }
}

pub fn init_native_rpc_server(app: &AppHandle) {
    let state = app.state::<NativeRpcState>();
    match NativeRpcServer::start() {
        Ok(srv) => state.set_server(srv),
        Err(err) => { eprintln!("[opendive-overlay] native RPC startup warning: {err}"); state.set_error(err); }
    }
}

fn accept_loop(listener: TcpListener, port: u16, token: String, stop: Arc<AtomicBool>) {
    for incoming in listener.incoming() {
        if stop.load(Ordering::SeqCst) { break; }
        if let Ok(stream) = incoming {
            let tok = token.clone();
            thread::spawn(move || handle_connection(stream, port, &tok));
        }
    }
}

fn handle_connection(mut stream: TcpStream, port: u16, expected_token: &str) {
    let timeout = Some(Duration::from_millis(SOCKET_TIMEOUT_MS));
    let _ = stream.set_read_timeout(timeout);
    let _ = stream.set_write_timeout(timeout);
    let mut reader = BufReader::new(match stream.try_clone() { Ok(s) => s, Err(_) => return });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 { return; }
    let mut parts = req_line.split_whitespace();
    let (method, path) = match (parts.next(), parts.next()) {
        (Some(m), Some(p)) => (m.to_string(), p.split('?').next().unwrap_or(p).to_string()),
        _ => { write_json(&mut stream, 400, "Bad Request", r#"{"ok":false,"error":"malformed request"}"#); return; }
    };

    let (mut host_opt, mut auth_opt, mut content_len, mut total_hdr) = (None::<String>, None::<String>, 0usize, req_line.len());
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).unwrap_or(0);
        if n == 0 || line == "\r\n" || line == "\n" { break; }
        total_hdr += n;
        if total_hdr > MAX_HEADER_BYTES {
            write_json(&mut stream, 431, "Request Header Fields Too Large", r#"{"ok":false,"error":"headers too large"}"#);
            return;
        }
        if let Some((k, v)) = line.split_once(':') {
            match k.trim().to_ascii_lowercase().as_str() {
                "host" => {
                    if host_opt.is_some() {
                        write_json(&mut stream, 403, "Forbidden", r#"{"ok":false,"reason_code":"forbidden_host","error":"duplicate Host"}"#);
                        return;
                    }
                    host_opt = Some(v.trim().to_string());
                }
                "authorization" => auth_opt = Some(v.trim().to_string()),
                "content-length" => content_len = v.trim().parse().unwrap_or(usize::MAX),
                _ => {}
            }
        }
    }

    if !host_opt.as_deref().is_some_and(|h| is_loopback_host(h, port)) {
        write_json(&mut stream, 403, "Forbidden", r#"{"ok":false,"reason_code":"forbidden_host","error":"non-loopback Host"}"#);
        return;
    }
    let bearer_ok = auth_opt.as_deref().and_then(|a| a.strip_prefix("Bearer "))
        .is_some_and(|tok| ct_eq(tok.as_bytes(), expected_token.as_bytes()));
    if !bearer_ok {
        write_json(&mut stream, 401, "Unauthorized", r#"{"ok":false,"reason_code":"unauthorized","error":"invalid bearer token"}"#);
        return;
    }
    if content_len > MAX_BODY_BYTES {
        write_json(&mut stream, 413, "Payload Too Large", r#"{"ok":false,"error":"body exceeds 1 MiB"}"#);
        return;
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        write_json(&mut stream, 400, "Bad Request", r#"{"ok":false,"error":"incomplete body"}"#);
        return;
    }
    let (status, reason, payload) = route_request(&method, &path, &body);
    write_json(&mut stream, status, reason, &payload);
}

fn route_request(method: &str, path: &str, body: &[u8]) -> (u16, &'static str, String) {
    match (method, path) {
        ("GET", "/health") => (200, "OK", serde_json::json!({
            "ok": true, "os": std::env::consts::OS, "capture_supported": cfg!(target_os = "windows"),
            "uia_supported": cfg!(target_os = "windows"), "ocr_supported": cfg!(target_os = "windows"),
            "protocol_version": "1.0",
        }).to_string()),
        ("POST", "/capture") => {
            let req: WindowCaptureRequest = if body.is_empty() { WindowCaptureRequest::default() }
            else { match serde_json::from_slice(body) {
                Ok(r) => r, Err(e) => return (400, "Bad Request", serde_json::json!({"ok": false, "error": e.to_string()}).to_string()),
            }};
            match capture_window(&req) {
                Ok(res) => (200, "OK", serde_json::to_string(&res).unwrap_or_default()),
                Err(err) if err == "windows_capture_unsupported_on_this_os" => (
                    501, "Not Implemented", serde_json::json!({"ok": false, "reason_code": "unsupported_os", "error": err}).to_string(),
                ),
                Err(err) => (500, "Internal Server Error", serde_json::json!({"ok": false, "error": err}).to_string()),
            }
        }
        ("POST", "/ocr") => {
            let req: OcrRequest = if body.is_empty() { OcrRequest::default() }
            else { match serde_json::from_slice(body) {
                Ok(r) => r, Err(e) => return (400, "Bad Request", serde_json::json!({"ok": false, "error": e.to_string()}).to_string()),
            }};
            let res = ocr_screen(&req);
            let (code, text) = status_for_reason(res.ok, res.reason_code.as_deref());
            (code, text, serde_json::to_string(&res).unwrap_or_default())
        }
        ("POST", "/uia/snapshot") => {
            let req: UiaSnapshotRequest = if body.is_empty() { UiaSnapshotRequest::default() }
            else { match serde_json::from_slice(body) {
                Ok(r) => r, Err(e) => return (400, "Bad Request", serde_json::json!({"ok": false, "error": e.to_string()}).to_string()),
            }};
            let res = snapshot_window_uia(req);
            let (code, text) = status_for_reason(res.ok, res.reason_code.as_deref());
            (code, text, serde_json::to_string(&res).unwrap_or_default())
        }
        ("POST", "/uia/act") => {
            let req: UiaActRequest = match serde_json::from_slice(body) {
                Ok(r) => r, Err(e) => return (400, "Bad Request", serde_json::json!({"ok": false, "error": e.to_string()}).to_string()),
            };
            let res = act_window_uia(req);
            let (code, text) = status_for_reason(res.ok, res.reason_code.as_deref());
            (code, text, serde_json::to_string(&res).unwrap_or_default())
        }
        _ => (404, "Not Found", r#"{"ok":false,"error":"route not found"}"#.to_string()),
    }
}

fn status_for_reason(ok: bool, reason: Option<&str>) -> (u16, &'static str) {
    if ok { return (200, "OK"); }
    match reason {
        Some("no_permission" | "blindfold_blocked" | "PERM_DENIED") => (403, "Forbidden"),
        Some("unsupported_os") => (501, "Not Implemented"),
        Some("invalid_selector" | "unsupported_action") => (400, "Bad Request"),
        _ => (500, "Internal Server Error"),
    }
}

fn write_json(stream: &mut TcpStream, status: u16, reason: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}
