//! Persistent 100% RAM-only macOS ScreenCaptureKit helper worker.
//!
//! Keeps one warm `LSBackgroundOnly` `opendive-macos-capture --serve` child alive
//! for the lifetime of `OpenDive.app` so capturing frames never spawns repeated OS
//! processes or Dock icons and drops per-frame capture latency by ~4-6x.

#[cfg(target_os = "macos")]
mod macos {
    use std::io::{Read, Write};
    use std::path::Path;
    use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    use crate::capture_win::{
        CaptureBounds, WindowCaptureResponse, DEFAULT_JPEG_QUALITY, DEFAULT_MAX_DIM,
    };
    use crate::native_rpc_win::base64_encode;

    const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

    struct CaptureWorker {
        child: Child,
        stdin: ChildStdin,
        stdout: ChildStdout,
    }

    impl CaptureWorker {
        fn spawn(helper_path: &Path) -> Result<Self, String> {
            let mut child = Command::new(helper_path)
                .arg("--serve")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("macos_ram_capture_spawn_failed: {e}"))?;
            let stdin = child.stdin.take().ok_or("macos_ram_capture_stdin_unavailable")?;
            let stdout = child.stdout.take().ok_or("macos_ram_capture_stdout_unavailable")?;
            Ok(Self { child, stdin, stdout })
        }

        fn request(&mut self, dim: u32, qual: f32) -> Result<Result<Vec<u8>, String>, String> {
            self.request_raw(&format!("{dim} {qual:.2}\n"))
        }

        fn request_raw(&mut self, line: &str) -> Result<Result<Vec<u8>, String>, String> {
            self.stdin
                .write_all(line.as_bytes())
                .and_then(|_| self.stdin.flush())
                .map_err(|e| format!("macos_ram_helper_write_failed: {e}"))?;
            let mut hdr = [0u8; 5];
            self.stdout
                .read_exact(&mut hdr)
                .map_err(|e| format!("macos_ram_helper_read_hdr_failed: {e}"))?;
            let status = hdr[0];
            let len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
            if len > MAX_FRAME_BYTES {
                return Err(format!("macos_ram_helper_frame_too_large: {len}"));
            }
            let mut buf = vec![0u8; len];
            if len > 0 {
                self.stdout
                    .read_exact(&mut buf)
                    .map_err(|e| format!("macos_ram_helper_read_body_failed: {e}"))?;
            }
            if status == 1 && !buf.is_empty() {
                Ok(Ok(buf))
            } else {
                let err_msg = String::from_utf8_lossy(&buf).trim().to_string();
                Ok(Err(if err_msg.is_empty() {
                    "macos_ram_helper_failed".into()
                } else {
                    err_msg
                }))
            }
        }

        fn shutdown(mut self) {
            drop(self.stdin);
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    static WORKER: OnceLock<Mutex<Option<CaptureWorker>>> = OnceLock::new();
    static OCR_WORKER: OnceLock<Mutex<Option<CaptureWorker>>> = OnceLock::new();

    fn worker_lock() -> &'static Mutex<Option<CaptureWorker>> { WORKER.get_or_init(|| Mutex::new(None)) }
    fn ocr_lock() -> &'static Mutex<Option<CaptureWorker>> { OCR_WORKER.get_or_init(|| Mutex::new(None)) }

    pub fn shutdown_helper() {
        for lock in [worker_lock(), ocr_lock()] {
            if let Ok(mut guard) = lock.lock() {
                if let Some(w) = guard.take() { w.shutdown(); }
            }
        }
    }

    pub fn request_ocr_json(helper_path: &Path, max_words: usize) -> Result<Vec<u8>, String> {
        let mut guard = ocr_lock().lock().map_err(|_| "macos_ocr_lock_poisoned".to_string())?;
        let req_line = format!("{max_words}\n");
        for attempt in 0..2 {
            if guard.is_none() { *guard = Some(CaptureWorker::spawn(helper_path)?); }
            if let Some(w) = guard.as_mut() {
                match w.request_raw(&req_line) {
                    Ok(Ok(data)) => return Ok(data),
                    Ok(Err(err)) => return Err(err),
                    Err(io_err) => {
                        if let Some(dead) = guard.take() { dead.shutdown(); }
                        if attempt == 1 { return Err(io_err); }
                    }
                }
            }
        }
        Err("macos_ram_ocr_failed".into())
    }

    fn request_jpeg(helper_path: &Path, dim: u32, qual: f32) -> Result<Vec<u8>, String> {
        let mut guard = worker_lock().lock().map_err(|_| "macos_capture_lock_poisoned".to_string())?;
        for attempt in 0..2 {
            if guard.is_none() {
                *guard = Some(CaptureWorker::spawn(helper_path)?);
            }
            if let Some(worker) = guard.as_mut() {
                match worker.request(dim, qual) {
                    Ok(Ok(jpeg)) => return Ok(jpeg),
                    Ok(Err(err_msg)) => return Err(err_msg),
                    Err(io_err) => {
                        if let Some(dead) = guard.take() {
                            dead.shutdown();
                        }
                        if attempt == 1 {
                            return Err(io_err);
                        }
                    }
                }
            }
        }
        Err("macos_ram_capture_failed".into())
    }

    pub fn capture_display_macos_ram(
        max_dim: Option<u32>,
        jpeg_quality: Option<f32>,
    ) -> Result<WindowCaptureResponse, String> {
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
            (
                CGPreflightScreenCaptureAccess(),
                CGDisplayPixelsWide(id) as i32,
                CGDisplayPixelsHigh(id) as i32,
            )
        };
        if !has_access {
            return Ok(WindowCaptureResponse {
                ok: false,
                reason_code: Some("macos_screen_recording_permission_off".into()),
                error: Some("macos_screen_recording_permission_off".into()),
                dpi_scale: 1.0,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                ..Default::default()
            });
        }
        let helper = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("opendive-macos-capture")))
            .filter(|p| p.is_file());
        let Some(helper_path) = helper else {
            return Ok(WindowCaptureResponse {
                ok: false,
                reason_code: Some("ram_only_required".into()),
                error: Some("opendive-macos-capture helper missing from app bundle".into()),
                dpi_scale: 1.0,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                ..Default::default()
            });
        };
        let dim = max_dim.unwrap_or(DEFAULT_MAX_DIM).clamp(256, 2048);
        let qual = jpeg_quality.unwrap_or(DEFAULT_JPEG_QUALITY).clamp(0.2, 1.0);
        match request_jpeg(&helper_path, dim, qual) {
            Ok(jpeg) => Ok(WindowCaptureResponse {
                ok: true,
                jpeg_b64: Some(base64_encode(&jpeg)),
                width: w.max(1) as u32,
                height: h.max(1) as u32,
                bounds: Some(CaptureBounds { x: 0, y: 0, width: w.max(1), height: h.max(1) }),
                dpi_scale: 1.0,
                backend: "macos_sck_ram".to_string(),
                hdr_tone_mapped: false,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                reason_code: None,
                error: None,
            }),
            Err(err_msg) if err_msg.contains("macos_screen_recording_permission_off") => Ok(WindowCaptureResponse {
                ok: false,
                reason_code: Some("macos_screen_recording_permission_off".into()),
                error: Some(err_msg),
                dpi_scale: 1.0,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                ..Default::default()
            }),
            Err(err_msg) => Err(err_msg),
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos::{capture_display_macos_ram, request_ocr_json, shutdown_helper};

#[cfg(not(target_os = "macos"))]
pub fn shutdown_helper() {}
