//! Multi-anchor and custom `(x, y)` positioning for `hud-pill` across macOS and Windows.

use std::fs;
use std::sync::Mutex;

use tauri::{AppHandle, LogicalPosition, LogicalSize, Manager};

use crate::hotkey_util::resolve_config_toml_path;
use crate::panel_macos::HUD_PILL_LABEL;

const EDGE_MARGIN: f64 = 16.0;
const WIN_BOTTOM_MARGIN: f64 = 56.0;
const MAC_BOTTOM_MARGIN: f64 = 24.0;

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

pub struct HudAnchorState(pub Mutex<HudAnchorPref>);

impl Default for HudAnchorState {
    fn default() -> Self {
        Self(Mutex::new(load_initial_anchor_pref()))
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
        "custom" => {
            if let (Some(cx), Some(cy)) = (custom_x, custom_y) {
                let lower_half = cy > mon_y + mon_h * 0.55;
                let lx = (cx - w / 2.0).clamp(min_x, max_x);
                let raw_y = if lower_half { cy - h + 18.0 } else { cy - 18.0 };
                let ly = raw_y.clamp(min_y, max_y);
                return (lx, ly, if lower_half { "bottom" } else { "top" });
            }
            if is_macos { (center_x, mon_y, "top") } else { (center_x, max_y, "bottom") }
        }
        _ => {
            if is_macos { (center_x, mon_y, "top") } else { (center_x, max_y, "bottom") }
        }
    }
}

fn pick_monitor_rect(app: &AppHandle, custom_x: Option<f64>, custom_y: Option<f64>) -> Option<(f64, f64, f64, f64)> {
    if let (Some(cx), Some(cy)) = (custom_x, custom_y) {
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

pub fn position_hud_pill(app: &AppHandle, width: f64, height: f64) -> Result<serde_json::Value, String> {
    let hud = app.get_webview_window(HUD_PILL_LABEL).ok_or_else(|| format!("missing window '{}'", HUD_PILL_LABEL))?;
    let (clamped_w, clamped_h) = (width.clamp(140.0, 620.0), height.clamp(24.0, 420.0));
    let (anchor, cx, cy) = if let Some(st) = app.try_state::<HudAnchorState>() {
        if let Ok(mut g) = st.0.lock() {
            g.last_w = clamped_w;
            g.last_h = clamped_h;
            (g.anchor.clone(), g.custom_x, g.custom_y)
        } else {
            ("auto".to_string(), None, None)
        }
    } else {
        ("auto".to_string(), None, None)
    };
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
        if let Ok(mut g) = st.0.lock() {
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
        assert!(x_top + 540.0 <= 1440.0);
        assert!(y_top >= 0.0);

        let (x_bot, y_bot, dock_bot) = compute_hud_origin(0.0, 0.0, 1440.0, 900.0, 540.0, 280.0, "custom", Some(700.0), Some(820.0), false);
        assert_eq!(dock_bot, "bottom");
        assert!(x_bot >= 16.0 && y_bot + 280.0 <= 900.0 - WIN_BOTTOM_MARGIN + 0.1);
    }

    #[test]
    fn parses_overlay_prefs_toml_block() {
        let raw = "[overlay]\nglobal_hotkey = \"Option+Space\"\n\n[overlay.prefs]\nhud_anchor = \"custom\"\nhud_x = 640.5\nhud_y = 320.0\n";
        let (a, x, y) = parse_overlay_prefs_toml(raw);
        assert_eq!(a, "custom");
        assert_eq!(x, Some(640.5));
        assert_eq!(y, Some(320.0));
    }
}
