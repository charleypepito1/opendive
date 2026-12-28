//! Verified in-app auto-updater using GitHub Releases `latest.json` + FIPS 180-4 SHA-256.
//!
//! Security invariants:
//! - Only HTTPS URLs on `github.com/charleypepito1/opendive` or `objects.githubusercontent.com`
//!   are allowed.
//! - Downloaded installers are strictly verified against the SHA-256 digest declared in
//!   `latest.json` before returning success; mismatched files are deleted immediately.
//! - Pure-Rust SHA-256 avoids extra crate bloat and keeps builds 100% Apache-2.0 clean.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Runtime};

use crate::panel_macos::HUD_PILL_LABEL;

pub const LATEST_MANIFEST_URL: &str =
    "https://github.com/charleypepito1/opendive/releases/latest/download/latest.json";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

const ALLOWED_URL_PREFIXES: &[&str] = &[
    "https://github.com/charleypepito1/opendive/",
    "https://objects.githubusercontent.com/",
    "https://release-assets.githubusercontent.com/",
];

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PlatformAsset {
    pub url: String,
    #[serde(default)]
    pub dmg_url: Option<String>,
    pub sha256: String,
    #[serde(default)]
    pub dmg_sha256: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReleaseManifest {
    pub version: String,
    #[serde(default)]
    pub tag: String,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub pub_date: String,
    pub platforms: std::collections::HashMap<String, PlatformAsset>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateCheckResult {
    pub current_version: String,
    pub latest_version: String,
    pub update_available: bool,
    pub download_url: Option<String>,
    pub expected_sha256: Option<String>,
    pub notes: String,
}

pub fn current_platform_key() -> &'static str {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    { "darwin-aarch64" }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    { "windows-x86_64" }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    { "linux-x86_64" }
    #[cfg(not(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64")
    )))]
    { "unknown" }
}

pub fn is_allowed_release_url(url: &str) -> bool {
    let trimmed = url.trim();
    ALLOWED_URL_PREFIXES.iter().any(|prefix| trimmed.starts_with(prefix))
}

pub fn parse_semver(raw: &str) -> Option<(u64, u64, u64)> {
    let core = raw.trim().trim_start_matches('v').split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() { return None; }
    Some((major, minor, patch))
}

pub fn is_newer_version(current: &str, latest: &str) -> bool {
    match (parse_semver(current), parse_semver(latest)) {
        (Some(cur), Some(lat)) => lat > cur,
        _ => false,
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 returning lowercase 64-char hex digest.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 { msg.push(0); }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4*i], chunk[4*i+1], chunk[4*i+2], chunk[4*i+3]]);
        }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut hex = String::with_capacity(64);
    for word in h { hex.push_str(&format!("{:08x}", word)); }
    hex
}

pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<bool, String> {
    let expected = expected_hex.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err("expected SHA-256 digest is missing or malformed".to_string());
    }
    let bytes = fs::read(path).map_err(|e| format!("failed to read downloaded file: {}", e))?;
    Ok(sha256_hex(&bytes) == expected)
}

pub fn evaluate_manifest(manifest: &ReleaseManifest, current: &str, platform: &str) -> UpdateCheckResult {
    let asset = manifest.platforms.get(platform);
    let (dl_url, sha) = match asset {
        Some(a) if platform == "darwin-aarch64" && a.dmg_url.as_deref().is_some_and(|u| !u.is_empty()) && a.dmg_sha256.as_deref().is_some_and(|s| s.len() == 64) => {
            (a.dmg_url.clone(), a.dmg_sha256.clone())
        }
        Some(a) => (Some(a.url.clone()), Some(a.sha256.clone())),
        None => (None, None),
    };
    let safe_url = dl_url.filter(|u| is_allowed_release_url(u));
    let safe_sha = sha.filter(|s| s.trim().len() == 64);
    let update_available = is_newer_version(current, &manifest.version) && safe_url.is_some() && safe_sha.is_some();
    UpdateCheckResult {
        current_version: current.to_string(),
        latest_version: manifest.version.clone(),
        update_available,
        download_url: safe_url,
        expected_sha256: safe_sha,
        notes: manifest.notes.clone(),
    }
}

fn fetch_https_bytes(url: &str, dest: Option<&Path>) -> Result<Vec<u8>, String> {
    if !is_allowed_release_url(url) {
        return Err(format!("blocked non-allowlisted update URL: {}", url));
    }
    #[cfg(not(target_os = "windows"))]
    {
        let mut cmd = Command::new("curl");
        cmd.args(["-fsSL", "--proto", "=https", "--tlsv1.2", "--max-time", "20"]);
        if let Some(p) = dest { cmd.arg("-o").arg(p); }
        let out = cmd.arg(url).output().map_err(|e| format!("curl failed: {}", e))?;
        if !out.status.success() {
            return Err(format!("update fetch failed (exit {:?})", out.status.code()));
        }
        Ok(out.stdout)
    }
    #[cfg(target_os = "windows")]
    {
        let mut cmd = Command::new("curl.exe");
        cmd.args(["-fsSL", "--proto", "=https", "--tlsv1.2", "--max-time", "20"]);
        if let Some(p) = dest { cmd.arg("-o").arg(p); }
        let out = cmd.arg(url).output().map_err(|e| format!("curl.exe failed: {}", e))?;
        if !out.status.success() {
            return Err(format!("update fetch failed (exit {:?})", out.status.code()));
        }
        Ok(out.stdout)
    }
}

pub fn check_for_updates_sync() -> Result<UpdateCheckResult, String> {
    let raw = fetch_https_bytes(LATEST_MANIFEST_URL, None)?;
    let manifest: ReleaseManifest =
        serde_json::from_slice(&raw).map_err(|e| format!("invalid latest.json: {}", e))?;
    Ok(evaluate_manifest(&manifest, CURRENT_VERSION, current_platform_key()))
}

pub fn download_verified_update_sync(url: &str, expected_sha256: &str) -> Result<PathBuf, String> {
    if !is_allowed_release_url(url) {
        return Err("blocked non-allowlisted update download URL".to_string());
    }
    let dir = std::env::temp_dir().join("opendive-updates");
    fs::create_dir_all(&dir).map_err(|e| format!("failed to create update dir: {}", e))?;
    let name = url.rsplit('/').next().filter(|n| !n.is_empty() && !n.contains("..")).unwrap_or("OpenDive-update.bin");
    let dest = dir.join(name);
    fetch_https_bytes(url, Some(&dest))?;
    match verify_file_sha256(&dest, expected_sha256) {
        Ok(true) => Ok(dest),
        Ok(false) => {
            let _ = fs::remove_file(&dest);
            Err("SHA-256 verification failed; deleted unverified download".to_string())
        }
        Err(err) => {
            let _ = fs::remove_file(&dest);
            Err(err)
        }
    }
}

pub fn check_updates_and_notify<R: Runtime>(app: &AppHandle<R>) {
    let handle = app.clone();
    std::thread::spawn(move || {
        if let Ok(res) = check_for_updates_sync() {
            let _ = handle.emit_to(HUD_PILL_LABEL, "update-status", &res);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vector() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn semver_and_url_allowlist_checks() {
        assert!(is_newer_version("1.1.1", "1.1.2"));
        assert!(is_newer_version("v1.1.1", "v1.2.0"));
        assert!(!is_newer_version("1.1.2", "1.1.2"));
        assert!(!is_newer_version("1.2.0", "1.1.9"));
        assert!(is_allowed_release_url(LATEST_MANIFEST_URL));
        assert!(!is_allowed_release_url("http://github.com/charleypepito1/opendive/releases/latest"));
        assert!(!is_allowed_release_url("https://evil.example.com/OpenDive.dmg"));
    }

    #[test]
    fn manifest_evaluation_requires_sha256_and_allowlisted_url() {
        let valid_sha = "a".repeat(64);
        let raw = serde_json::json!({
            "version": "1.1.2",
            "tag": "v1.1.2",
            "notes": "Beat Benson wave",
            "platforms": {
                "darwin-aarch64": {
                    "url": "https://github.com/charleypepito1/opendive/releases/download/v1.1.2/OpenDive-macos-arm64.app.tar.gz",
                    "dmg_url": "https://github.com/charleypepito1/opendive/releases/download/v1.1.2/OpenDive-macos-arm64.dmg",
                    "sha256": valid_sha,
                    "dmg_sha256": valid_sha
                }
            }
        });
        let manifest: ReleaseManifest = serde_json::from_value(raw).unwrap();
        let res = evaluate_manifest(&manifest, "1.1.1", "darwin-aarch64");
        assert!(res.update_available);
        assert!(res.download_url.unwrap().ends_with(".dmg"));
    }
}
