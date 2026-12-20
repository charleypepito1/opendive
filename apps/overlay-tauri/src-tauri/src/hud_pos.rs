//! Multi-anchor, custom `(x, y)`, and smooth follow-cursor positioning for `hud-pill`.

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tauri::{AppHandle, LogicalSize, Manager, PhysicalPosition};

use crate::hotkey_util::resolve_config_toml_path;
use crate::panel_macos::HUD_PILL_LABEL;

const EDGE_MARGIN: f64 = 16.0;
const WIN_BOTTOM_MARGIN: f64 = 56.0;
const MAC_BOTTOM_MARGIN: f64 = 24.0;
const FOLLOW_OFFSET_X: f64 = 22.0;
const FOLLOW_OFFSET_Y: f64 = 20.0;
const FOLLOW_LERP: f64 = 0.28;
const FOLLOW_INTERVAL_MS: u64 = 33;

/// Monitor bounds in physical pixels plus DPI scale factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicalMonitor {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub scale: f64,
}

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
        Self { anchor: "auto".to_string(), custom_x: None, custom_y: None, last_w: 160.0, last_h: 28.0 }
    }
}

pub struct HudAnchorState {
    pub pref: Mutex<HudAnchorPref>,
    /// Monotonic generation counter: even = stopped, odd = active follow-cursor thread generation.
    pub follow_gen: Arc<AtomicU64>,
}

impl Default for HudAnchorState {
    fn default() -> Self {
        Self { pref: Mutex::new(load_initial_anchor_pref()), follow_gen: Arc::new(AtomicU64::new(0)) }
    }
}

/// Claim a new active (odd) generation if no follow-cursor thread is currently running.
pub fn start_follow_gen(gen: &AtomicU64) -> Option<u64> {
    let mut cur = gen.load(Ordering::SeqCst);
    loop {
        if cur % 2 == 1 { return None; }
        match gen.compare_exchange(cur, cur + 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return Some(cur + 1),
            Err(actual) => cur = actual,
        }
    }
}

/// Advance the generation counter to a strictly higher stopped (even) value.
pub fn stop_follow_gen(gen: &AtomicU64) -> u64 {
    let mut cur = gen.load(Ordering::SeqCst);
    loop {
        let next = if cur % 2 == 1 { cur + 1 } else { cur + 2 };
        match gen.compare_exchange(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return next,
            Err(actual) => cur = actual,
        }
    }
}

/// Signal any active follow-cursor thread to exit immediately (called on anchor change and app exit).
pub fn stop_follow_cursor_loop(app: &AppHandle) {
    if let Some(st) = app.try_state::<HudAnchorState>() { let _ = stop_follow_gen(&st.follow_gen); }
}

pub fn parse_overlay_prefs_toml(toml_text: &str) -> (String, Option<f64>, Option<f64>) {
    let (mut in_prefs, mut anchor, mut x, mut y) = (false, "auto".to_string(), None, None);
    for raw in toml_text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        if line.starts_with('[') && line.ends_with(']') { in_prefs = line == "[overlay.prefs]"; continue; }
        if !in_prefs { continue; }
        let Some((k, v)) = line.split_once('=') else { continue; };
        let (key, val) = (k.trim(), v.trim());
        match key {
            "hud_anchor" => {
                let cleaned = val.trim_matches(|c| c == '"' || c == '\'').trim();
                if !cleaned.is_empty() { anchor = cleaned.to_string(); }
            }
            "hud_x" => { if let Ok(n) = val.parse::<f64>() { if n.is_finite() { x = Some(n); } } }
            "hud_y" => { if let Ok(n) = val.parse::<f64>() { if n.is_finite() { y = Some(n); } } }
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
            pref.anchor = anchor; pref.custom_x = cx; pref.custom_y = cy;
        }
    }
    pref
}

#[cfg(target_os = "macos")]
fn get_os_cursor_macos_logical() -> Option<(f64, f64)> {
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
        if ev.is_null() { return None; }
        let pt = CGEventGetLocation(ev);
        CFRelease(ev);
        if pt.x.is_finite() && pt.y.is_finite() { Some((pt.x, pt.y)) } else { None }
    }
}

#[cfg(target_os = "windows")]
fn get_os_cursor_desktop() -> Option<(f64, f64)> {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;
    unsafe {
        let mut pt = POINT::default();
        GetCursorPos(&mut pt).ok().map(|()| (pt.x as f64, pt.y as f64))
    }
}

#[cfg(target_os = "macos")]
fn get_os_cursor_desktop() -> Option<(f64, f64)> { get_os_cursor_macos_logical() }

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn get_os_cursor_desktop() -> Option<(f64, f64)> { None }

/// Hit-test a desktop point using logical coords on macOS and physical virtual-desktop coords on Windows.
pub fn select_monitor_for_platform(monitors: &[PhysicalMonitor], pt: Option<(f64, f64)>, is_macos: bool) -> Option<PhysicalMonitor> {
    if is_macos { select_monitor_logical(monitors, pt) } else { select_monitor_physical(monitors, pt) }
}

/// Hit-test a physical cursor point against monitors in physical pixel coordinates.
pub fn select_monitor_physical(monitors: &[PhysicalMonitor], pt: Option<(f64, f64)>) -> Option<PhysicalMonitor> {
    if let Some((px, py)) = pt {
        if let Some(&m) = monitors.iter().find(|m| px >= m.x && px < m.x + m.width && py >= m.y && py < m.y + m.height) { return Some(m); }
        if let Some(&m) = monitors.iter().find(|m| px >= m.x && px <= m.x + m.width && py >= m.y && py <= m.y + m.height) { return Some(m); }
    }
    monitors.first().copied()
}

/// Hit-test a logical point against monitors converted by each monitor's scale factor.
pub fn select_monitor_logical(monitors: &[PhysicalMonitor], pt: Option<(f64, f64)>) -> Option<PhysicalMonitor> {
    if let Some((lx, ly)) = pt {
        let contains = |m: &&PhysicalMonitor, closed: bool| {
            let s = m.scale.max(1.0);
            let (mx, my, mw, mh) = (m.x / s, m.y / s, m.width / s, m.height / s);
            if closed { lx >= mx && lx <= mx + mw && ly >= my && ly <= my + mh }
            else { lx >= mx && lx < mx + mw && ly >= my && ly < my + mh }
        };
        if let Some(&m) = monitors.iter().find(|m| contains(m, false)) { return Some(m); }
        if let Some(&m) = monitors.iter().find(|m| contains(m, true)) { return Some(m); }
    }
    monitors.first().copied()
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

/// Compute physical HUD origin `(phys_x, phys_y, out_x, out_y, dock)` on `mon`
/// using logical desktop coords on macOS and physical virtual-desktop coords on Windows.
#[allow(clippy::too_many_arguments)]
pub fn compute_hud_physical_origin(
    mon: PhysicalMonitor, w_log: f64, h_log: f64, anchor: &str,
    cursor_pt: Option<(f64, f64)>, custom_pt: Option<(f64, f64)>, is_macos: bool,
) -> (i32, i32, f64, f64, &'static str) {
    let scale = mon.scale.max(1.0);
    let (mon_w_log, mon_h_log) = (mon.width / scale, mon.height / scale);
    let to_local = |(x, y): (f64, f64)| {
        if is_macos { (x - mon.x / scale, y - mon.y / scale) } else { ((x - mon.x) / scale, (y - mon.y) / scale) }
    };
    let local_pt = match anchor {
        "follow_cursor" => cursor_pt.map(to_local),
        "custom" => custom_pt.map(to_local),
        _ => None,
    };
    let (local_lx, local_ly, dock) = compute_hud_origin(
        0.0, 0.0, mon_w_log, mon_h_log, w_log, h_log, anchor,
        local_pt.map(|p| p.0), local_pt.map(|p| p.1), is_macos,
    );
    let phys_x = (mon.x + local_lx * scale).round() as i32;
    let phys_y = (mon.y + local_ly * scale).round() as i32;
    let (out_x, out_y) = if is_macos { (mon.x / scale + local_lx, mon.y / scale + local_ly) } else { (mon.x + local_lx * scale, mon.y + local_ly * scale) };
    (phys_x, phys_y, out_x, out_y, dock)
}

fn collect_physical_monitors(app: &AppHandle) -> Vec<PhysicalMonitor> {
    let to_mon = |mon: tauri::Monitor| {
        let (pos, size, scale) = (*mon.position(), *mon.size(), mon.scale_factor().max(1.0));
        PhysicalMonitor { x: pos.x as f64, y: pos.y as f64, width: size.width as f64, height: size.height as f64, scale }
    };
    let mut out: Vec<PhysicalMonitor> = app.available_monitors().map(|v| v.into_iter().map(to_mon).collect()).unwrap_or_default();
    if out.is_empty() {
        if let Ok(Some(mon)) = app.primary_monitor() { out.push(to_mon(mon)); }
    }
    out
}

fn ensure_follow_cursor_loop(app: &AppHandle) {
    let Some(st) = app.try_state::<HudAnchorState>() else { return; };
    let Some(my_gen) = start_follow_gen(&st.follow_gen) else { return; };
    let gen = Arc::clone(&st.follow_gen);
    let handle = app.clone();
    std::thread::spawn(move || {
        let mut smooth: Option<(f64, f64)> = None;
        while gen.load(Ordering::SeqCst) == my_gen {
            let (is_follow, w, h) = handle.try_state::<HudAnchorState>()
                .and_then(|s| s.pref.lock().ok().map(|g| (g.anchor == "follow_cursor", g.last_w, g.last_h)))
                .unwrap_or((false, 160.0, 28.0));
            if !is_follow { break; }
            // Hold expanded cards steady so users can click Dismiss/Approve/type without chasing them.
            if h <= 90.0 {
                let monitors = collect_physical_monitors(&handle);
                if let Some((cx, cy)) = get_os_cursor_desktop() {
                    if let Some(mon) = select_monitor_for_platform(&monitors, Some((cx, cy)), cfg!(target_os = "macos")) {
                        let (tx_i, ty_i, _, _, _) = compute_hud_physical_origin(
                            mon, w, h, "follow_cursor", Some((cx, cy)), None, cfg!(target_os = "macos"),
                        );
                        let (tx, ty) = (tx_i as f64, ty_i as f64);
                        let (nx, ny) = match smooth {
                            Some((sx, sy)) => (sx + (tx - sx) * FOLLOW_LERP, sy + (ty - sy) * FOLLOW_LERP),
                            None => (tx, ty),
                        };
                        let moved = smooth.map(|(sx, sy)| (nx - sx).abs() > 0.4 || (ny - sy).abs() > 0.4).unwrap_or(true);
                        smooth = Some((nx, ny));
                        if moved {
                            let (main_handle, main_gen) = (handle.clone(), Arc::clone(&gen));
                            let (px, py) = (nx.round() as i32, ny.round() as i32);
                            let _ = handle.run_on_main_thread(move || {
                                if main_gen.load(Ordering::SeqCst) != my_gen { return; }
                                if let Some(hud) = main_handle.get_webview_window(HUD_PILL_LABEL) {
                                    let _ = hud.set_position(PhysicalPosition::new(px, py));
                                }
                            });
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(FOLLOW_INTERVAL_MS));
        }
        let _ = gen.compare_exchange(my_gen, my_gen + 1, Ordering::SeqCst, Ordering::SeqCst);
    });
}

pub fn position_hud_pill(app: &AppHandle, width: f64, height: f64) -> Result<serde_json::Value, String> {
    let hud = app.get_webview_window(HUD_PILL_LABEL).ok_or_else(|| format!("missing window '{}'", HUD_PILL_LABEL))?;
    let (clamped_w, clamped_h) = (width.clamp(32.0, 620.0), height.clamp(24.0, 440.0));
    let (anchor, cx, cy) = app.try_state::<HudAnchorState>()
        .and_then(|st| st.pref.lock().ok().map(|mut g| { g.last_w = clamped_w; g.last_h = clamped_h; (g.anchor.clone(), g.custom_x, g.custom_y) }))
        .unwrap_or_else(|| ("auto".to_string(), None, None));
    let monitors = collect_physical_monitors(app);
    let cursor_pt = if anchor == "follow_cursor" {
        ensure_follow_cursor_loop(app);
        get_os_cursor_desktop()
    } else { None };
    let custom_pt = cx.zip(cy);
    let _ = hud.set_size(LogicalSize::new(clamped_w, clamped_h));
    let chosen = match anchor.as_str() {
        "follow_cursor" => select_monitor_for_platform(&monitors, cursor_pt, cfg!(target_os = "macos")),
        "custom" => select_monitor_for_platform(&monitors, custom_pt, cfg!(target_os = "macos")),
        _ => monitors.first().copied(),
    };
    if let Some(mon) = chosen {
        let (phys_x, phys_y, lx, ly, dock) = compute_hud_physical_origin(
            mon, clamped_w, clamped_h, &anchor, cursor_pt, custom_pt, cfg!(target_os = "macos"),
        );
        let _ = hud.set_position(PhysicalPosition::new(phys_x, phys_y));
        return Ok(serde_json::json!({ "x": lx, "y": ly, "dock": dock, "anchor": anchor }));
    }
    Ok(serde_json::json!({ "x": 0.0, "y": 0.0, "dock": if cfg!(target_os = "macos") { "top" } else { "bottom" }, "anchor": anchor }))
}

pub fn set_hud_anchor(app: &AppHandle, anchor: String, x: Option<f64>, y: Option<f64>) -> Result<serde_json::Value, String> {
    let (w, h) = if let Some(st) = app.try_state::<HudAnchorState>() {
        if anchor != "follow_cursor" { let _ = stop_follow_gen(&st.follow_gen); }
        if let Ok(mut g) = st.pref.lock() {
            g.anchor = anchor; g.custom_x = x.filter(|v| v.is_finite()); g.custom_y = y.filter(|v| v.is_finite());
            (g.last_w, g.last_h)
        } else { (160.0, 28.0) }
    } else { (160.0, 28.0) };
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
    fn mixed_dpi_dual_monitor_selects_monitor_2_in_physical_pixels() {
        let mon1 = PhysicalMonitor { x: 0.0, y: 0.0, width: 1920.0, height: 1080.0, scale: 1.0 };
        let mon2 = PhysicalMonitor { x: 1920.0, y: 0.0, width: 2560.0, height: 1440.0, scale: 1.5 };
        let picked = select_monitor_for_platform(&[mon1, mon2], Some((2200.0, 300.0)), false).expect("monitor 2");
        assert_eq!(picked, mon2);
        let (phys_x, phys_y, _, _, dock) = compute_hud_physical_origin(picked, 160.0, 28.0, "follow_cursor", Some((2200.0, 300.0)), None, false);
        assert_eq!(dock, "top");
        assert!((1920..4480).contains(&phys_x) && (0..1440).contains(&phys_y));
        // Windows custom anchor uses physical virtual-desktop coords without dividing mon2.x by mon2.scale.
        assert_eq!(select_monitor_for_platform(&[mon1, mon2], Some((1500.0, 300.0)), false), Some(mon1));
        let (cx_p, cy_p, _, _, _) = compute_hud_physical_origin(mon2, 160.0, 28.0, "custom", None, Some((2200.0, 300.0)), false);
        assert_eq!(cx_p, 2080);
        assert!((0..1440).contains(&cy_p));
    }

    #[test]
    fn macos_retina_plus_1x_external_selects_monitor_2_in_logical_coords() {
        let retina = PhysicalMonitor { x: 0.0, y: 0.0, width: 2880.0, height: 1800.0, scale: 2.0 };
        let ext_1x = PhysicalMonitor { x: 1440.0, y: 0.0, width: 1920.0, height: 1080.0, scale: 1.0 };
        let picked = select_monitor_for_platform(&[retina, ext_1x], Some((1500.0, 300.0)), true).expect("external monitor");
        assert_eq!(picked, ext_1x);
        let (phys_x, phys_y, lx, ly, dock) = compute_hud_physical_origin(picked, 160.0, 28.0, "follow_cursor", Some((1500.0, 300.0)), None, true);
        assert_eq!((phys_x, phys_y, lx, ly, dock), (1522, 320, 1522.0, 320.0, "top"));
    }

    #[test]
    fn follow_gen_rapid_toggle_cancels_prior_generation_without_duplicates() {
        let gen = AtomicU64::new(0);
        let g1 = start_follow_gen(&gen).expect("first start");
        assert_eq!(g1, 1);
        assert_eq!(start_follow_gen(&gen), None);
        assert_eq!(stop_follow_gen(&gen), 2);
        let g2 = start_follow_gen(&gen).expect("rapid re-start");
        assert_eq!(g2, 3);
        assert_ne!(gen.load(Ordering::SeqCst), g1);
        assert_eq!(stop_follow_gen(&gen), 4);
    }

    #[test]
    fn parses_overlay_prefs_toml_block() {
        let raw = "[overlay]\nglobal_hotkey = \"Option+Space\"\n\n[overlay.prefs]\nhud_anchor = \"follow_cursor\"\nhud_x = 640.5\nhud_y = 320.0\n";
        assert_eq!(parse_overlay_prefs_toml(raw), ("follow_cursor".to_string(), Some(640.5), Some(320.0)));
    }
}
