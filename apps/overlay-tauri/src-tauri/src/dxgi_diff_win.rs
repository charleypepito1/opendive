//! RAM-only BGRA differencing. All coordinates on the wire are physical screen pixels.
use crate::capture_win::CaptureBounds;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

const TILE: usize = 32;
const DIRTY_L1: f32 = 0.015;
const WINDOW: Duration = Duration::from_millis(400);
const MEDIA_INTERVAL: Duration = Duration::from_millis(2000);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DirtyRect { pub x: i32, pub y: i32, pub width: i32, pub height: i32 }

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TileDiffRequest {
    pub hwnd: Option<u64>,
    pub reset: Option<bool>,
    pub stencil_point: Option<[i32; 2]>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TileDiffResponse {
    pub ok: bool,
    pub width: u32,
    pub height: u32,
    pub bounds: Option<CaptureBounds>,
    pub dirty_rects: Vec<DirtyRect>,
    pub dirty_tile_count: usize,
    pub dynamic_media_tiles: usize,
    pub max_tile_l1: f32,
    pub quiescent: bool,
    pub suppressed_media_only: bool,
    pub stencil_l1_drift: Option<f32>,
    pub elapsed_ms: u64,
    pub backend: String,
    pub reason_code: Option<String>,
    pub error: Option<String>,
}

#[inline]
fn luma(bgra: &[u8], i: usize) -> u32 {
    let p = &bgra[i * 4..][..4];
    (29 * p[0] as u32 + 150 * p[1] as u32 + 77 * p[2] as u32 + 128) >> 8
}

#[derive(Default, Clone, Copy)]
struct Signature { mean: f32, block_hash: [u8; 16] }

impl Signature {
    fn l1(self, prev: Self) -> f32 {
        // Against solid black or white the mean alone gives the exact distance.
        if self.mean == 0.0 || prev.mean == 0.0 || self.mean == 1.0 || prev.mean == 1.0 {
            return (self.mean - prev.mean).abs();
        }
        let sum: u32 = self.block_hash.iter().zip(prev.block_hash).map(|(a, b)| a.abs_diff(b) as u32).sum();
        sum as f32 / (16.0 * 255.0)
    }
}

/// A 4x4 spatial fingerprint of block averages. Scale the 8x8 sample lattice
/// to each tile's actual extent so a narrow right/bottom edge is never skipped.
fn compute_tile_grid(bgra: &[u8], width: usize, height: usize) -> impl Iterator<Item = Signature> + '_ {
    let cols = width.div_ceil(TILE);
    (0..cols * height.div_ceil(TILE)).map(move |i| {
        let (x, y) = (i % cols * TILE, i / cols * TILE);
        let (w, h) = ((width - x).min(TILE), (height - y).min(TILE));
        let mut sum = 0;
        let block_hash = std::array::from_fn(|block| {
            let (bx, by) = (block % 4 * 4, block / 4 * 4);
            let sample = |dx: usize, dy: usize| {
                luma(bgra, (y + (by + dy) * h / 16) * width + x + (bx + dx) * w / 16)
            };
            let avg = (sample(1, 1) + sample(1, 3) + sample(3, 1) + sample(3, 3) + 2) / 4;
            sum += avg;
            avg as u8
        });
        Signature { mean: sum as f32 / (16.0 * 255.0), block_hash }
    })
}

/// Clip to available pixels. A point outside the captured window cannot verify a click.
fn compute_stencil_l1_drift(prev: &[u8], curr: &[u8], b: &CaptureBounds, [px, py]: [i32; 2]) -> Option<f32> {
    let (x, y) = (px.saturating_sub(b.x), py.saturating_sub(b.y));
    if !(0..b.width).contains(&x) || !(0..b.height).contains(&y) { return None; }
    let (x, y, w, h) = (x as usize, y as usize, b.width as usize, b.height as usize);
    let (left, right) = (x.saturating_sub(32), (x + 32).min(w));
    let (top, bottom) = (y.saturating_sub(32), (y + 32).min(h));
    let mut sum = 0u32;
    for row in top..bottom {
        for i in row * w + left..row * w + right {
            sum += luma(prev, i).abs_diff(luma(curr, i));
        }
    }
    Some(sum as f32 / ((right - left) * (bottom - top) * 255) as f32)
}

#[derive(Default, Clone)]
struct Tile {
    signature: Signature,
    changes: [Option<Instant>; 4],
    last_emit: Option<Instant>,
    dirty: bool,
}

impl Tile {
    fn update(&mut self, next: Signature, baseline: bool, now: Instant, result: &mut TileDiffResponse) {
        let drift = if baseline { 0.0 } else { self.signature.l1(next) };
        self.signature = next;
        result.max_tile_l1 = result.max_tile_l1.max(drift);
        if drift > DIRTY_L1 {
            self.changes.rotate_left(1);
            self.changes[3] = Some(now);
        }
        // Four hits suffice to decide membership in the rolling [DYNAMIC_MEDIA] set.
        let media = self.changes[0].is_some_and(|t| now.duration_since(t) <= WINDOW);
        result.dynamic_media_tiles += usize::from(media);
        let throttled = media && self.last_emit.is_some_and(|t| now.duration_since(t) < MEDIA_INTERVAL);
        self.dirty = drift > DIRTY_L1 && !throttled;
        if self.dirty {
            result.dirty_tile_count += 1;
            self.last_emit = Some(now);
        }
    }
}

fn merge_dirty_tiles_to_rects(tiles: &mut [Tile], stack: &mut Vec<usize>, b: &CaptureBounds, out: &mut Vec<DirtyRect>) {
    let (w, h) = (b.width as usize, b.height as usize);
    let cols = w.div_ceil(TILE);
    for start in 0..tiles.len() {
        if !std::mem::take(&mut tiles[start].dirty) { continue; }
        stack.push(start);
        let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % cols * TILE, i / cols * TILE);
            (left, top) = (left.min(x), top.min(y));
            (right, bottom) = (right.max(x + TILE), bottom.max(y + TILE));
            let mut visit = |j: usize| {
                if std::mem::take(&mut tiles[j].dirty) { stack.push(j); }
            };
            if x > 0 { visit(i - 1); }
            if x + TILE < w { visit(i + 1); }
            if y > 0 { visit(i - cols); }
            if y + TILE < h { visit(i + cols); }
        }
        out.push(DirtyRect {
            x: b.x + left as i32, y: b.y + top as i32,
            width: (right.min(w) - left) as i32, height: (bottom.min(h) - top) as i32,
        });
    }
}

#[derive(Default)]
pub struct TileDiffEngine {
    hwnd: Option<u64>,
    previous: Vec<u8>,
    tiles: Vec<Tile>,
    stack: Vec<usize>,
    result: TileDiffResponse,
}

impl TileDiffEngine {
    /// Take ownership of the capture buffer. Reuse the grid, flood-fill stack and output
    /// storage on every like-sized frame. Only the RPC boundary needs an owned response.
    pub fn update(&mut self, req: &TileDiffRequest, bgra: Vec<u8>, bounds: CaptureBounds, now: Instant) -> &TileDiffResponse {
        let (w, h) = (bounds.width as usize, bounds.height as usize);
        let r = &mut self.result;
        if bounds.width <= 0 || bounds.height <= 0 || w.checked_mul(h).and_then(|n| n.checked_mul(4)) != Some(bgra.len())
            || bounds.x.checked_add(bounds.width - 1).is_none() || bounds.y.checked_add(bounds.height - 1).is_none() {
            *r = failure("capture_failed", "invalid BGRA geometry".into());
            return r;
        }
        let baseline = req.reset == Some(true) || self.hwnd != req.hwnd || r.bounds.as_ref() != Some(&bounds);
        r.dirty_rects.clear();
        if baseline {
            let n = w.div_ceil(TILE) * h.div_ceil(TILE);
            self.tiles.clear();
            self.tiles.resize(n, Tile::default());
            self.stack.reserve(n);
            r.dirty_rects.reserve(n.div_ceil(2));
            self.hwnd = req.hwnd;
        }
        r.ok = true;
        r.reason_code = None;
        r.error = None;
        r.width = w as u32;
        r.height = h as u32;
        r.max_tile_l1 = 0.0;
        r.dirty_tile_count = 0;
        r.dynamic_media_tiles = 0;
        for (tile, next) in self.tiles.iter_mut().zip(compute_tile_grid(&bgra, w, h)) {
            tile.update(next, baseline, now, r);
        }
        r.quiescent = r.max_tile_l1 <= DIRTY_L1;
        r.suppressed_media_only = !r.quiescent && r.dirty_tile_count == 0;
        if r.dirty_tile_count > 0 {
            merge_dirty_tiles_to_rects(&mut self.tiles, &mut self.stack, &bounds, &mut r.dirty_rects);
        }
        r.stencil_l1_drift = req.stencil_point.filter(|_| !baseline)
            .and_then(|p| compute_stencil_l1_drift(&self.previous, &bgra, &bounds, p));
        self.previous = bgra;
        r.bounds = Some(bounds);
        r
    }
}

fn failure(code: &str, error: String) -> TileDiffResponse {
    TileDiffResponse { reason_code: Some(code.into()), error: Some(error), ..Default::default() }
}

#[cfg(target_os = "windows")]
pub fn diff_screen(req: &TileDiffRequest) -> TileDiffResponse {
    use std::sync::{Mutex, OnceLock};
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    static ENGINE: OnceLock<Mutex<TileDiffEngine>> = OnceLock::new();
    let start = Instant::now();
    // Serialize capture as well as comparison, so concurrent RPCs cannot reorder frames.
    let Ok(mut engine) = ENGINE.get_or_init(Default::default).lock() else {
        return failure("capture_failed", "diff state unavailable".into());
    };
    let mut req = req.clone();
    if req.hwnd.unwrap_or_default() == 0 {
        req.hwnd = Some(unsafe { GetForegroundWindow() }.0 as usize as u64);
    }
    let mut res = match crate::capture_win::capture_region_bgra(req.hwnd, None) {
        Ok((pixels, w, h, bounds, _)) if (w as i32, h as i32) == (bounds.width, bounds.height) =>
            engine.update(&req, pixels, bounds, Instant::now()).clone(),
        Ok(_) => failure("capture_failed", "capture size differs from screen bounds".into()),
        Err(msg) => failure(if msg.starts_with("PERM_DENIED:") { "PERM_DENIED" } else { "capture_failed" }, msg),
    };
    if !res.ok { *engine = TileDiffEngine::default(); }
    res.backend = "windows_tile_diff".into();
    res.elapsed_ms = start.elapsed().as_millis() as u64;
    res
}

#[cfg(not(target_os = "windows"))]
pub fn diff_screen(_req: &TileDiffRequest) -> TileDiffResponse {
    let mut res = failure("unsupported_os", "windows_diff_unsupported_on_this_os".into());
    res.backend = "unsupported".into();
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scene {
        engine: TileDiffEngine,
        req: TileDiffRequest,
        start: Instant,
    }

    impl Scene {
        fn new() -> Self {
            let mut s = Self { engine: TileDiffEngine::default(), req: TileDiffRequest::default(), start: Instant::now() };
            s.step(0, &[]);
            s
        }

        fn step(&mut self, ms: u64, lit: &[usize]) -> &TileDiffResponse {
            let bounds = CaptureBounds { x: -64, y: 17, width: 99, height: 73 };
            let mut pixels = vec![0; 99 * 73 * 4];
            for &tile in lit {
                let (x, y) = (tile % 4 * TILE, tile / 4 * TILE);
                for row in y..(y + TILE).min(73) {
                    pixels[(row * 99 + x) * 4..(row * 99 + (x + TILE).min(99)) * 4].fill(255);
                }
            }
            self.engine.update(&self.req, pixels, bounds, self.start + Duration::from_millis(ms))
        }
    }

    #[test]
    fn low_contrast_threshold_and_equal_mean_motion() {
        let sig = |v| compute_tile_grid(&[v; 4096], 32, 32).next().unwrap();
        assert!(sig(3).l1(sig(0)) <= DIRTY_L1 && sig(4).l1(sig(0)) > DIRTY_L1);
        let half = |v| compute_tile_grid(&[vec![v; 2048], vec![255-v; 2048]].concat(), 32, 32).next().unwrap();
        assert_eq!(half(0).l1(half(255)), 1.0);
    }

    #[test]
    fn static_frames_are_quiescent() {
        let mut s = Scene::new();
        s.step(1, &[1, 5]);
        let r = s.step(2, &[1, 5]);
        assert!(r.ok && r.quiescent && r.dirty_rects.is_empty() && !r.suppressed_media_only);
        assert_eq!((r.max_tile_l1, r.dirty_tile_count), (0.0, 0));
    }

    #[test]
    fn popup_merges_in_screen_space() {
        let mut s = Scene::new();
        let r = s.step(1, &[1, 2, 5, 6]);
        assert!(!r.quiescent && r.dirty_tile_count == 4 && r.max_tile_l1 == 1.0);
        assert_eq!(r.dirty_rects, [DirtyRect { x: -32, y: 17, width: 64, height: 64 }]);
    }

    #[test]
    fn diagonals_and_row_wrap_are_separate_and_edges_clipped() {
        let mut s = Scene::new();
        assert_eq!(s.step(1, &[3, 4, 9]).dirty_rects, [
            DirtyRect { x: 32, y: 17, width: 3, height: 32 },
            DirtyRect { x: -64, y: 49, width: 32, height: 32 },
            DirtyRect { x: -32, y: 81, width: 32, height: 9 },
        ]);
    }

    #[test]
    fn video_promotes_on_fourth_hit_and_refreshes_every_two_seconds() {
        let mut s = Scene::new();
        for i in 1..=244 {
            let r = s.step(i * 1000 / 60, if i % 2 == 1 { &[0, 1] } else { &[] });
            let emit = i <= 3 || i == 123 || i == 243;
            assert!(!r.quiescent);
            assert_eq!(r.dynamic_media_tiles, if i >= 4 { 2 } else { 0 });
            assert_eq!(r.suppressed_media_only, !emit);
            assert_eq!(r.dirty_tile_count, if emit { 2 } else { 0 });
            assert_eq!(r.dirty_rects.is_empty(), !emit);
        }
        let r = s.step(4500, &[0]);
        assert_eq!((r.dynamic_media_tiles, r.dirty_tile_count), (0, 1));
    }

    #[test]
    fn mixed_video_and_dialog_emits_only_dialog() {
        let mut s = Scene::new();
        s.step(16, &[0]); s.step(33, &[]); s.step(50, &[0]);
        let r = s.step(66, &[5, 6]);
        assert!(!r.suppressed_media_only && r.dynamic_media_tiles == 1);
        assert_eq!(r.dirty_rects, [DirtyRect { x: -32, y: 49, width: 64, height: 32 }]);
    }

    #[test]
    fn stencil_tracks_shift_and_clips_at_window_edges() {
        let mut s = Scene::new();
        s.req.stencil_point = Some([-32, 49]);
        s.step(1, &[0]);
        assert_eq!(s.step(2, &[0]).stencil_l1_drift, Some(0.0));
        assert_eq!(s.step(3, &[1]).stencil_l1_drift, Some(0.5));
        s.req.stencil_point = Some([-64, 17]);
        assert_eq!(s.step(4, &[0]).stencil_l1_drift, Some(1.0));
        s.req.stencil_point = Some([i32::MAX, 17]);
        assert_eq!(s.step(5, &[]).stencil_l1_drift, None);
    }

    #[test]
    fn reset_and_window_switch_drop_all_history() {
        let mut s = Scene::new();
        s.req.stencil_point = Some([-32, 49]);
        s.step(1, &[0]); s.step(2, &[]); s.step(3, &[0]);
        assert!(s.step(4, &[]).suppressed_media_only);
        s.req.reset = Some(true);
        let r = s.step(5, &[0]);
        assert!(r.quiescent && r.dynamic_media_tiles == 0 && r.stencil_l1_drift.is_none());
        s.req.reset = None;
        assert_eq!(s.step(6, &[]).dirty_tile_count, 1);
        s.req.hwnd = Some(77);
        assert!(s.step(7, &[0]).quiescent);
    }
}
