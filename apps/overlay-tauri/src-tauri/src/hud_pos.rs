//! Multi-anchor, custom `(x, y)`, and smooth follow-cursor positioning for `hud-pill`.

use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tauri::{AppHandle, LogicalPosition, LogicalSize, Manager};

use crate::hotkey_util::resolve_config_toml_path;
use crate::panel_macos::HUD_PILL_LABEL;

const EDGE_MARGIN: f64 = 16.0;
const WIN_BOTTOM_MARGIN: f64 = 56.0;
const MAC_BOTTOM_MARGIN: f64 = 24.0;
const FOLLOW_OFFSET_X: f64 = 22.0;
const FOLLOW_OFFSET_Y: f64 = 20.0;
const FOLLOW_LERP: f64 = 0.28;
const FOLLOW_INTERVAL_MS: u64 = 33;

#[derive(Debug, Clone)]
pub struct HudAnchorPref {
    pub anchor: String,
    pub custom_x: Option<f64>,
    pub custom_y: Option<f64>,
    pub last_w: f64,
    pub last_h: f64,
}

impl Default for HudAnchorPref {
    fn default() -> Self {
        Self {
            anchor: "auto".to_string(),
            custom_x: None,
            custom_y: None,
            last_w: 160.0,
            last_h: 28.0,
        }
    }
}

pub struct HudAnchorState {
    pub pref: Mutex<HudAnchorPref>,
    pub follow_running: Arc<AtomicBool>,
}

impl Default for HudAnchorState {
    fn default() -> Self {
        Self {
            pref: Mutex::new(load_initial_anchor_pref()),
            follow_running: Arc::new(AtomicBool::new(false)),
        }
    }
}

pub fn parse_overlay_prefs_toml(toml_text: &str) -> (String, Option<f64>, Option<f64>) {
    let (mut in_prefs, mut anchor, mut x, mut y) = (false, "auto".to_string(), None, None);
    for raw in toml_text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_prefs = line == "[overlay.prefs]";
            continue;
        }
        if !in_prefs {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue; };
        let key = k.trim();
        let val = v.trim();
        match key {
            "hud_anchor" => {
                let cleaned = val.trim_matches(|c| c == '"' || c == '\'').trim();
                if !cleaned.is_empty() {
                    anchor = cleaned.to_string();
                }
            }
            "hud_x" => {
                if let Ok(n) = val.parse::<f64>() {
                    if n.is_finite() { x = Some(n); }
                }
            }
            "hud_y" => {
                if let Ok(n) = val.parse::<f64>() {
                    if n.is_finite() { y = Some(n); }
                }
            }
            _ => {}
        }
    }
    (anchor, x, y)
}

fn load_initial_anchor_pref() -> HudAnchorPref {
    let mut pref = HudAnchorPref::default();
    if let Some(path) = resolve_config_toml_path() {
        if let Ok(text) = fs::read_to_string(path) {
            let (anchor, cx, cy) = parse_overlay_prefs_toml(&text);
            pref.anchor = anchor;
            pref.custom_x = cx;
            pref.custom_y = cy;
        }
    }
    pref
}

#[cfg(target_os = "macos")]
pub fn get_os_cursor_logical() -> Option<(f64, f64)> {
    #[repr(C)]
    struct CGPoint { x: f64, y: f64 }
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventCreate(source: *const std::ffi::c_void) -> *const std::ffi::c_void;
        fn CGEventGetLocation(event: *const std::ffi::c_void) -> CGPoint;
        fn CFRelease(cf: *const std::ffi::c_void);
    }
    unsafe {
        let ev = CGEventCreate(std::ptr::null());
        if ev.is_null() {
            return None;
        }
        let pt = CGEventGetLocation(ev);
        CFRelease(ev);
        if pt.x.is_finite() && pt.y.is_finite() { Some((pt.x, pt.y)) } else { None }
    }
}

#[cfg(target_os = "windows")]
pub fn get_os_cursor_logical() -> Option<(f64, f64)> {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::Graphics::Gdi::{MonitorFromPoint, MONITOR_DEFAULTTONEAREST};
    use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
    use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;

    unsafe {
        let mut pt = POINT::default();
        if GetCursorPos(&mut pt).is_err() {
            return None;
        }
        let mut scale = 1.0_f64;
        let hmon = MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST);
        if !hmon.is_invalid() {
            let (mut dpi_x, mut dpi_y) = (96_u32, 96_u32);
            if GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y).is_ok() && dpi_x >= 96 {
                scale = (dpi_x as f64) / 96.0;
            }
        }
        Some(((pt.x as f64) / scale, (pt.y as f64) / scale))
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub fn get_os_cursor_logical() -> Option<(f64, f64)> {
    None
}

/// Compute offset logical `(x, y, dock)` beside the live cursor without clipping monitor edges.
#[allow(clippy::too_many_arguments)]
pub fn compute_follow_origin(
    mon_x: f64, mon_y: f64, mon_w: f64, mon_h: f64,
    w: f64, h: f64, cur_x: f64, cur_y: f64, is_macos: bool,
) -> (f64, f64, &'static str) {
    let bottom_pad = if is_macos { MAC_BOTTOM_MARGIN } else { WIN_BOTTOM_MARGIN };
    let min_x = mon_x + EDGE_MARGIN;
    let max_x = (mon_x + mon_w - w - EDGE_MARGIN).max(min_x);
    let min_y = if is_macos { mon_y + 8.0 } else { mon_y + EDGE_MARGIN };
    let max_y = (mon_y + mon_h - h - bottom_pad).max(min_y);

    let prefer_right = cur_x + FOLLOW_OFFSET_X + w <= mon_x + mon_w - EDGE_MARGIN;
    let raw_x = if prefer_right { cur_x + FOLLOW_OFFSET_X } else { cur_x - w - FOLLOW_OFFSET_X };
    let lower_half = cur_y > mon_y + mon_h * 0.62;
    let raw_y = if lower_half { cur_y - h - FOLLOW_OFFSET_Y } else { cur_y + FOLLOW_OFFSET_Y };
    (raw_x.clamp(min_x, max_x), raw_y.clamp(min_y, max_y), if lower_half { "bottom" } else { "top" })
}

/// Compute clamped logical `(x, y, dock)` inside the target monitor work area.
#[allow(clippy::too_many_arguments)]
pub fn compute_hud_origin(
    mon_x: f64, mon_y: f64, mon_w: f64, mon_h: f64,
    w: f64, h: f64, anchor: &str, custom_x: Option<f64>, custom_y: Option<f64>, is_macos: bool,
) -> (f64, f64, &'static str) {
    let bottom_pad = if is_macos { MAC_BOTTOM_MARGIN } else { WIN_BOTTOM_MARGIN };
    let min_x = mon_x + EDGE_MARGIN;
    let max_x = (mon_x + mon_w - w - EDGE_MARGIN).max(min_x);
    let min_y = if is_macos { mon_y } else { mon_y + EDGE_MARGIN };
    let max_y = (mon_y + mon_h - h - bottom_pad).max(min_y);
    let center_x = (mon_x + (mon_w - w) / 2.0).clamp(mon_x, (mon_x + mon_w - w).max(mon_x));

    match anchor {
        "top_left" => (min_x, min_y, "top"),
        "top_center" => (center_x, min_y, "top"),
        "top_right" => (max_x, min_y, "top"),
        "bottom_left" => (min_x, max_y, "bottom"),
        "bottom_center" => (center_x, max_y, "bottom"),
        "bottom_right" => (max_x, max_y, "bottom"),
        "follow_cursor" => {
            if let (Some(cx), Some(cy)) = (custom_x, custom_y) {
                return compute_follow_origin(mon_x, mon_y, mon_w, mon_h, w, h, cx, cy, is_macos);
            }
            if is_macos { (center_x, mon_y, "top") } else { (center_x, max_y, "bottom") }
        }
        "custom" => {
            if let (Some(cx), Some(cy)) = (custom_x, custom_y) {
                let lower_half = cy > mon_y + mon_h * 0.55;
                let lx = (cx - w / 2.0).clamp(min_x, max_x);
                let raw_y = if lower_half { cy - h + 18.0 } else { cy - 18.0 };
                return (lx, raw_y.clamp(min_y, max_y), if lower_half { "bottom" } else { "top" });
            }
            if is_macos { (center_x, mon_y, "top") } else { (center_x, max_y, "bottom") }
        }
        _ => if is_macos { (center_x, mon_y, "top") } else { (center_x, max_y, "bottom") },
    }
}

fn pick_monitor_rect(app: &AppHandle, point_x: Option<f64>, point_y: Option<f64>) -> Option<(f64, f64, f64, f64)> {
    if let (Some(cx), Some(cy)) = (point_x, point_y) {
        if let Ok(monitors) = app.available_monitors() {
            for mon in monitors {
                let (pos, size, scale) = (*mon.position(), *mon.size(), mon.scale_factor().max(1.0));
                let (mx, my, mw, mh) = (pos.x as f64 / scale, pos.y as f64 / scale, size.width as f64 / scale, size.height as f64 / scale);
                if cx >= mx && cx <= mx + mw && cy >= my && cy <= my + mh {
                    return Some((mx, my, mw, mh));
                }
            }
        }
    }
    let mon = app.primary_monitor().ok()??;
    let (pos, size, scale) = (*mon.position(), *mon.size(), mon.scale_factor().max(1.0));
    Some((pos.x as f64 / scale, pos.y as f64 / scale, size.width as f64 / scale, size.height as f64 / scale))
}

fn ensure_follow_cursor_loop(app: &AppHandle) {
    let Some(st) = app.try_state::<HudAnchorState>() else { return; };
    if st.follow_running.swap(true, Ordering::SeqCst) {
        return;
    }
    let flag = Arc::clone(&st.follow_running);
    let handle = app.clone();
    std::thread::spawn(move || {
        let mut smooth: Option<(f64, f64)> = None;
        while flag.load(Ordering::SeqCst) {
            let (is_follow, w, h) = handle.try_state::<HudAnchorState>()
                .and_then(|s| s.pref.lock().ok().map(|g| (g.anchor == "follow_cursor", g.last_w, g.last_h)))
                .unwrap_or((false, 160.0, 28.0));
            if !is_follow {
                break;
            }
            // Hold expanded cards steady so users can click Dismiss/Approve/type without chasing them.
            if h <= 90.0 {
                if let Some((cx, cy)) = get_os_cursor_logical() {
                    if let Some((mx, my, mw, mh)) = pick_monitor_rect(&handle, Some(cx), Some(cy)) {
                        let (tx, ty, _) = compute_follow_origin(mx, my, mw, mh, w, h, cx, cy, cfg!(target_os = "macos"));
                        let (nx, ny) = match smooth {
                            Some((sx, sy)) => (sx + (tx - sx) * FOLLOW_LERP, sy + (ty - sy) * FOLLOW_LERP),
                            None => (tx, ty),
                        };
                        let moved = smooth.map(|(sx, sy)| (nx - sx).abs() > 0.4 || (ny - sy).abs() > 0.4).unwrap_or(true);
                        smooth = Some((nx, ny));
                        if moved {
                            if let Some(hud) = handle.get_webview_window(HUD_PILL_LABEL) {
                                let _ = hud.set_position(LogicalPosition::new(nx, ny));
                            }
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(FOLLOW_INTERVAL_MS));
        }
        flag.store(false, Ordering::SeqCst);
    });
}

pub fn position_hud_pill(app: &AppHandle, width: f64, height: f64) -> Result<serde_json::Value, String> {
    let hud = app.get_webview_window(HUD_PILL_LABEL).ok_or_else(|| format!("missing window '{}'", HUD_PILL_LABEL))?;
    let (clamped_w, clamped_h) = (width.clamp(32.0, 620.0), height.clamp(24.0, 440.0));
    let (anchor, mut cx, mut cy) = if let Some(st) = app.try_state::<HudAnchorState>() {
        if let Ok(mut g) = st.pref.lock() {
            g.last_w = clamped_w;
            g.last_h = clamped_h;
            (g.anchor.clone(), g.custom_x, g.custom_y)
        } else {
            ("auto".to_string(), None, None)
        }
    } else {
        ("auto".to_string(), None, None)
    };
    if anchor == "follow_cursor" {
        if let Some((px, py)) = get_os_cursor_logical() {
            cx = Some(px);
            cy = Some(py);
        }
        ensure_follow_cursor_loop(app);
    }
    let _ = hud.set_size(LogicalSize::new(clamped_w, clamped_h));
    if let Some((mx, my, mw, mh)) = pick_monitor_rect(app, cx, cy) {
        let is_macos = cfg!(target_os = "macos");
        let (lx, ly, dock) = compute_hud_origin(mx, my, mw, mh, clamped_w, clamped_h, &anchor, cx, cy, is_macos);
        let _ = hud.set_position(LogicalPosition::new(lx, ly));
        return Ok(serde_json::json!({ "x": lx, "y": ly, "dock": dock, "anchor": anchor }));
    }
    Ok(serde_json::json!({ "x": 0.0, "y": 0.0, "dock": if cfg!(target_os = "macos") { "top" } else { "bottom" }, "anchor": anchor }))
}

pub fn set_hud_anchor(app: &AppHandle, anchor: String, x: Option<f64>, y: Option<f64>) -> Result<serde_json::Value, String> {
    let (w, h) = if let Some(st) = app.try_state::<HudAnchorState>() {
        if anchor != "follow_cursor" {
            st.follow_running.store(false, Ordering::SeqCst);
        }
        if let Ok(mut g) = st.pref.lock() {
            g.anchor = anchor;
            g.custom_x = x.filter(|v| v.is_finite());
            g.custom_y = y.filter(|v| v.is_finite());
            (g.last_w, g.last_h)
        } else {
            (160.0, 28.0)
        }
    } else {
        (160.0, 28.0)
    };
    position_hud_pill(app, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_anchor_clamps_and_flips_dock_in_lower_half() {
        let (x_top, y_top, dock_top) = compute_hud_origin(0.0, 0.0, 1440.0, 900.0, 540.0, 280.0, "custom", Some(1400.0), Some(120.0), true);
        assert_eq!(dock_top, "top");
        assert!(x_top + 540.0 <= 1440.0 && y_top >= 0.0);

        let (x_bot, y_bot, dock_bot) = compute_hud_origin(0.0, 0.0, 1440.0, 900.0, 540.0, 280.0, "custom", Some(700.0), Some(820.0), false);
        assert_eq!(dock_bot, "bottom");
        assert!(x_bot >= 16.0 && y_bot + 280.0 <= 900.0 - WIN_BOTTOM_MARGIN + 0.1);
    }

    #[test]
    fn follow_cursor_offsets_beside_pointer_and_flips_at_edges() {
        let (x1, y1, d1) = compute_follow_origin(0.0, 0.0, 1440.0, 900.0, 36.0, 36.0, 400.0, 300.0, true);
        assert_eq!((x1, y1, d1), (422.0, 320.0, "top"));
        let (x2, y2, d2) = compute_follow_origin(0.0, 0.0, 1440.0, 900.0, 36.0, 36.0, 1420.0, 860.0, false);
        assert_eq!(d2, "bottom");
        assert!(x2 < 1420.0 && y2 < 860.0);
    }

    #[test]
    fn parses_overlay_prefs_toml_block() {
        let raw = "[overlay]\nglobal_hotkey = \"Option+Space\"\n\n[overlay.prefs]\nhud_anchor = \"follow_cursor\"\nhud_x = 640.5\nhud_y = 320.0\n";
        let (a, x, y) = parse_overlay_prefs_toml(raw);
        assert_eq!(a, "follow_cursor");
        assert_eq!(x, Some(640.5));
        assert_eq!(y, Some(320.0));
    }
}
