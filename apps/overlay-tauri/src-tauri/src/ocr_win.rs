//! Zero-VRAM OS-Native OCR (`Windows.Media.Ocr` WinRT + macOS Apple Vision RAM helper)
//! + Pure-Rust Spatial Line Clustering (zero temporary files on disk).

use serde::{Deserialize, Serialize};
use crate::capture_win::CaptureBounds;

pub const DEFAULT_OCR_MAX_WORDS: usize = 600;
pub const MAX_OCR_WORDS_CAP: usize = 2000;
pub const DEFAULT_Y_TOLERANCE_PX: f64 = 4.0;
pub const MIN_HORIZONTAL_SPLIT_GAP_PX: f64 = 48.0;
pub const HORIZONTAL_SPLIT_HEIGHT_FACTOR: f64 = 2.8;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OcrWord { pub text: String, pub x: f64, pub y: f64, pub width: f64, pub height: f64, pub line_idx: usize }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OcrLine { pub text: String, pub x: f64, pub y: f64, pub width: f64, pub height: f64 }
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OcrRequest {
    #[serde(default)] pub hwnd: Option<u64>, #[serde(default)] pub crop_rect: Option<[i32; 4]>, #[serde(default)] pub max_words: Option<usize>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrResponse {
    pub ok: bool, pub width: u32, pub height: u32, pub bounds: Option<CaptureBounds>, pub dpi_scale: f64,
    pub backend: String, pub words: Vec<OcrWord>, pub lines: Vec<OcrLine>, pub elapsed_ms: u64,
    #[serde(default)] pub reason_code: Option<String>, pub error: Option<String>,
}

fn word_cy(w: &OcrWord) -> f64 { w.y + w.height * 0.5 }

/// Re-cluster OCR words by Y-centroid (`<= y_tolerance_px`), sort left-to-right,
/// split wide horizontal gaps (`> max(48.0, avg_h * 2.8)`), assign `line_idx`, and union boxes.
pub fn cluster_words_into_lines(mut words: Vec<OcrWord>, y_tolerance_px: f64) -> (Vec<OcrWord>, Vec<OcrLine>) {
    words.retain(|w| !w.text.trim().is_empty());
    if words.is_empty() { return (Vec::new(), Vec::new()); }
    for w in &mut words { w.text = w.text.trim().to_string(); }
    words.sort_by(|a, b| word_cy(a).total_cmp(&word_cy(b)).then_with(|| a.x.total_cmp(&b.x)));

    let tol = y_tolerance_px.max(0.0);
    let mut rows: Vec<(f64, Vec<OcrWord>)> = Vec::new();
    for w in words {
        let cy = word_cy(&w);
        if let Some((row_cy, row_words)) = rows.last_mut() {
            if (cy - *row_cy).abs() <= tol {
                let n = row_words.len() as f64;
                *row_cy = (*row_cy * n + cy) / (n + 1.0);
                row_words.push(w);
                continue;
            }
        }
        rows.push((cy, vec![w]));
    }

    let (mut out_words, mut out_lines): (Vec<OcrWord>, Vec<OcrLine>) = (Vec::new(), Vec::new());
    for (_row_cy, mut row) in rows {
        row.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
        let avg_h = row.iter().map(|w| w.height.max(0.0)).sum::<f64>() / (row.len() as f64);
        let split_gap = MIN_HORIZONTAL_SPLIT_GAP_PX.max(avg_h * HORIZONTAL_SPLIT_HEIGHT_FACTOR);
        let mut segments: Vec<Vec<OcrWord>> = Vec::new();
        for w in row {
            let split = segments.last().and_then(|s| s.last()).is_some_and(|p| w.x - (p.x + p.width.max(0.0)) > split_gap);
            if split || segments.is_empty() { segments.push(vec![w]); }
            else if let Some(seg) = segments.last_mut() { seg.push(w); }
        }
        for mut seg in segments {
            let line_idx = out_lines.len();
            let (mut min_x, mut min_y, mut max_x, mut max_y) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut parts: Vec<String> = Vec::with_capacity(seg.len());
            for w in &mut seg {
                w.line_idx = line_idx;
                min_x = min_x.min(w.x); min_y = min_y.min(w.y);
                max_x = max_x.max(w.x + w.width.max(0.0)); max_y = max_y.max(w.y + w.height.max(0.0));
                parts.push(w.text.clone());
            }
            out_lines.push(OcrLine {
                text: parts.join(" "), x: min_x, y: min_y,
                width: (max_x - min_x).max(0.0), height: (max_y - min_y).max(0.0),
            });
            out_words.extend(seg);
        }
    }
    (out_words, out_lines)
}

fn ocr_err(backend: &str, reason: &str, msg: String, elapsed_ms: u64) -> OcrResponse {
    OcrResponse {
        ok: false, width: 0, height: 0, bounds: None, dpi_scale: 1.0,
        backend: backend.to_string(), words: Vec::new(), lines: Vec::new(),
        elapsed_ms, reason_code: Some(reason.into()), error: Some(msg),
    }
}

#[cfg(target_os = "windows")]
pub fn ocr_screen(req: &OcrRequest) -> OcrResponse { win_impl::ocr_screen_impl(req) }
#[cfg(target_os = "macos")]
pub fn ocr_screen(req: &OcrRequest) -> OcrResponse { mac_impl::ocr_screen_impl(req) }
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
pub fn ocr_screen(_req: &OcrRequest) -> OcrResponse { ocr_err("unsupported", "unsupported_os", "windows_ocr_unsupported_on_this_os".into(), 0) }

#[cfg(target_os = "macos")]
mod mac_impl {
    use std::time::Instant;
    use serde::Deserialize;
    use crate::capture_win::CaptureBounds;
    use super::{cluster_words_into_lines, ocr_err, OcrRequest, OcrResponse, OcrWord, DEFAULT_OCR_MAX_WORDS, DEFAULT_Y_TOLERANCE_PX, MAX_OCR_WORDS_CAP};

    const BACKEND: &str = "macos_vision_ram";
    #[derive(Deserialize)] struct RawMacWord { text: String, x: f64, y: f64, width: f64, height: f64 }
    #[derive(Deserialize)] struct RawMacOcr { width: u32, height: u32, words: Vec<RawMacWord> }

    pub fn ocr_screen_impl(req: &OcrRequest) -> OcrResponse {
        let t0 = Instant::now();
        let ms = || t0.elapsed().as_millis() as u64;
        let helper = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("opendive-macos-ocr"))).filter(|p| p.is_file());
        let Some(helper_path) = helper else {
            return ocr_err(BACKEND, "ocr_helper_missing", "opendive-macos-ocr helper missing from app bundle".into(), ms());
        };
        let max_words = req.max_words.unwrap_or(DEFAULT_OCR_MAX_WORDS).clamp(1, MAX_OCR_WORDS_CAP);
        let out = match std::process::Command::new(&helper_path).arg(max_words.to_string()).output() {
            Ok(o) => o,
            Err(e) => return ocr_err(BACKEND, "ocr_failed", format!("macos_ram_ocr_spawn_failed: {e}"), ms()),
        };
        if !out.status.success() || out.stdout.is_empty() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let reason = if err.contains("macos_screen_recording_permission_off") { "macos_screen_recording_permission_off" } else { "ocr_failed" };
            return ocr_err(BACKEND, reason, if err.is_empty() { "macos_ram_ocr_failed".into() } else { err }, ms());
        }
        let parsed: RawMacOcr = match serde_json::from_slice(&out.stdout) {
            Ok(p) => p,
            Err(e) => return ocr_err(BACKEND, "ocr_failed", format!("macos_ram_ocr_json_invalid: {e}"), ms()),
        };
        let mut raw_words: Vec<OcrWord> = parsed.words.into_iter().map(|w| OcrWord { text: w.text, x: w.x, y: w.y, width: w.width, height: w.height, line_idx: 0 }).collect();
        if let Some([cx, cy, cw, ch]) = req.crop_rect.filter(|r| r[2] > 0 && r[3] > 0) {
            let (x0, y0, x1, y1) = (cx as f64, cy as f64, (cx + cw) as f64, (cy + ch) as f64);
            raw_words.retain(|w| { let (mx, my) = (w.x + w.width * 0.5, w.y + w.height * 0.5); mx >= x0 && mx <= x1 && my >= y0 && my <= y1 });
        }
        let (words, lines) = cluster_words_into_lines(raw_words, DEFAULT_Y_TOLERANCE_PX);
        let (w, h) = (parsed.width.max(1), parsed.height.max(1));
        OcrResponse {
            ok: true, width: w, height: h, bounds: Some(CaptureBounds { x: 0, y: 0, width: w as i32, height: h as i32 }),
            dpi_scale: 1.0, backend: BACKEND.to_string(), words, lines, elapsed_ms: ms(), reason_code: None, error: None,
        }
    }
}

#[cfg(target_os = "windows")]
mod win_impl {
    use std::time::Instant;
    use windows::core::HSTRING;
    use windows::Globalization::Language;
    use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
    use windows::Media::Ocr::OcrEngine;
    use windows::Storage::Streams::DataWriter;
    use windows::Win32::Foundation::RPC_E_CHANGED_MODE;
    use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_MULTITHREADED};
    use super::{cluster_words_into_lines, ocr_err, OcrRequest, OcrResponse, OcrWord, DEFAULT_OCR_MAX_WORDS, DEFAULT_Y_TOLERANCE_PX, MAX_OCR_WORDS_CAP};

    const BACKEND: &str = "windows_media_ocr";
    struct ComScope(bool);
    impl ComScope {
        fn enter_mta() -> Result<Self, String> {
            let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            if hr.is_ok() { Ok(Self(true)) } else if hr == RPC_E_CHANGED_MODE { Ok(Self(false)) }
            else { Err(format!("CoInitializeEx failed: 0x{:08x}", hr.0 as u32)) }
        }
    }
    impl Drop for ComScope { fn drop(&mut self) { if self.0 { unsafe { CoUninitialize() }; } } }

    pub fn ocr_screen_impl(req: &OcrRequest) -> OcrResponse {
        let t0 = Instant::now();
        let ms = || t0.elapsed().as_millis() as u64;
        let _com = match ComScope::enter_mta() {
            Ok(c) => c,
            Err(e) => return ocr_err(BACKEND, "com_init_failed", e, ms()),
        };
        let (bgra, w, h, bounds, dpi_scale) = match crate::capture_win::capture_region_bgra(req.hwnd, req.crop_rect) {
            Ok(cap) => cap,
            Err(msg) => return ocr_err(BACKEND, if msg.starts_with("PERM_DENIED:") { "PERM_DENIED" } else { "capture_failed" }, msg, ms()),
        };
        let run = || -> windows::core::Result<Vec<OcrWord>> {
            let writer = DataWriter::new()?;
            writer.WriteBytes(&bgra)?;
            let buf = writer.DetachBuffer()?;
            let bitmap = SoftwareBitmap::CreateCopyFromBuffer(&buf, BitmapPixelFormat::Bgra8, w as i32, h as i32)?;
            let engine = OcrEngine::TryCreateFromUserProfileLanguages().or_else(|_| {
                let lang = Language::CreateLanguage(&HSTRING::from("en-US"))?;
                OcrEngine::TryCreateFromLanguage(&lang)
            })?;
            let result = engine.RecognizeAsync(&bitmap)?.join()?;
            let max_words = req.max_words.unwrap_or(DEFAULT_OCR_MAX_WORDS).clamp(1, MAX_OCR_WORDS_CAP);
            let sx = if w > 0 { (bounds.width.max(1) as f64) / (w as f64) } else { 1.0 };
            let sy = if h > 0 { (bounds.height.max(1) as f64) / (h as f64) } else { 1.0 };
            let mut raw_words: Vec<OcrWord> = Vec::new();
            'outer: for line in result.Lines()? {
                for word in line.Words()? {
                    if raw_words.len() >= max_words { break 'outer; }
                    let text = word.Text()?.to_string();
                    if text.trim().is_empty() { continue; }
                    let rect = word.BoundingRect()?;
                    raw_words.push(OcrWord {
                        text, x: (bounds.x as f64) + (rect.X as f64) * sx, y: (bounds.y as f64) + (rect.Y as f64) * sy,
                        width: (rect.Width as f64) * sx, height: (rect.Height as f64) * sy, line_idx: 0,
                    });
                }
            }
            Ok(raw_words)
        };
        let raw_words = match run() {
            Ok(ws) => ws,
            Err(e) => return ocr_err(BACKEND, "ocr_failed", format!("Windows.Media.Ocr failed: {e}"), ms()),
        };
        let (words, lines) = cluster_words_into_lines(raw_words, DEFAULT_Y_TOLERANCE_PX * dpi_scale.max(1.0));
        OcrResponse {
            ok: true, width: w, height: h, bounds: Some(bounds), dpi_scale, backend: BACKEND.to_string(),
            words, lines, elapsed_ms: ms(), reason_code: None, error: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn mk(text: &str, x: f64, y: f64, width: f64, height: f64) -> OcrWord {
        OcrWord { text: text.to_string(), x, y, width, height, line_idx: 0 }
    }

    #[test]
    fn clusters_empty_and_whitespace_input() {
        let (ws, ls) = cluster_words_into_lines(vec![mk("   ", 0.0, 0.0, 10.0, 10.0)], 4.0);
        assert!(ws.is_empty() && ls.is_empty());
        let (ws2, ls2) = cluster_words_into_lines(Vec::new(), 4.0);
        assert!(ws2.is_empty() && ls2.is_empty());
    }

    #[test]
    fn clusters_same_row_with_y_jitter_and_orders_rows_vertically() {
        let input = vec![
            mk("World", 165.0, 203.0, 50.0, 20.0), mk("Header", 100.0, 40.0, 60.0, 22.0),
            mk("Hello", 100.0, 200.0, 55.0, 20.0), mk("Title", 168.0, 42.0, 42.0, 22.0),
        ];
        let (words, lines) = cluster_words_into_lines(input, 4.0);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].text, "Header Title");
        assert!((lines[0].x - 100.0).abs() < 1e-6 && (lines[0].width - 110.0).abs() < 1e-6);
        assert_eq!(lines[1].text, "Hello World");
        assert!((lines[1].y - 200.0).abs() < 1e-6 && (lines[1].height - 23.0).abs() < 1e-6);
        assert_eq!(words.iter().map(|w| w.line_idx).collect::<Vec<_>>(), vec![0, 0, 1, 1]);
    }

    #[test]
    fn splits_side_by_side_buttons_across_large_horizontal_gap() {
        let input = vec![
            mk("Anyway", 300.0, 400.0, 60.0, 18.0), mk("Cancel", 100.0, 401.0, 52.0, 18.0),
            mk("Launch", 230.0, 399.0, 62.0, 18.0),
        ];
        let (words, lines) = cluster_words_into_lines(input, 4.0);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].text, "Cancel");
        assert_eq!(lines[1].text, "Launch Anyway");
        assert_eq!(words.iter().map(|w| (w.text.as_str(), w.line_idx)).collect::<Vec<_>>(), vec![("Cancel", 0), ("Launch", 1), ("Anyway", 1)]);
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn non_windows_ocr_returns_unsupported_os() {
        let res = ocr_screen(&OcrRequest::default());
        assert!(!res.ok);
        #[cfg(target_os = "macos")]
        { assert_eq!(res.backend, "macos_vision_ram"); assert_eq!(res.reason_code.as_deref(), Some("ocr_helper_missing")); }
        #[cfg(not(target_os = "macos"))]
        { assert_eq!(res.reason_code.as_deref(), Some("unsupported_os")); assert_eq!(res.error.as_deref(), Some("windows_ocr_unsupported_on_this_os")); }
    }
}
