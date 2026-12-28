//! Sandboxed Mini App WebView launcher (strict CSP, zero network, zero Tauri IPC).
//!
//! Mini app windows use labels prefixed with `mini-app-` which are intentionally
//! excluded from Tauri IPC capability grants, enforce a zero-network CSP, and block
//! all external navigation via `on_navigation`.

use std::fs;
use std::path::PathBuf;

use tauri::{AppHandle, Manager, Runtime, WebviewUrl, WebviewWindowBuilder};

const MINI_APP_DIR: &str = "opendive-mini-apps";
const FORBIDDEN_MARKERS: &[&str] = &[
    "__tauri__",
    "__tauri_internals__",
    "http://",
    "https://",
    "ws://",
    "wss://",
    "<iframe",
    "<object",
    "<embed",
    "xmlhttprequest",
    "document.cookie",
    "window.open(",
];

pub fn sanitize_app_id(raw: &str) -> Result<String, String> {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(40)
        .collect();
    if cleaned.is_empty() {
        return Err("mini app_id cannot be empty".to_string());
    }
    if cleaned.starts_with("mini-app-") {
        Ok(cleaned)
    } else {
        Ok(format!("mini-app-{}", cleaned))
    }
}

pub fn validate_sandboxed_html(html: &str) -> Result<(), String> {
    if html.trim().is_empty() {
        return Err("mini app HTML cannot be empty".to_string());
    }
    if html.len() > 200_000 {
        return Err("mini app HTML exceeds 200 KB sandbox limit".to_string());
    }
    let low = html.to_ascii_lowercase();
    if !low.contains("content-security-policy") || !low.contains("connect-src 'none'") {
        return Err("mini app HTML missing strict zero-network CSP".to_string());
    }
    for marker in FORBIDDEN_MARKERS {
        if low.contains(marker) {
            return Err(format!("mini app HTML contains forbidden pattern '{}'", marker));
        }
    }
    Ok(())
}

fn write_sandboxed_html_file(label: &str, html: &str) -> Result<PathBuf, String> {
    let dir = std::env::temp_dir().join(MINI_APP_DIR);
    fs::create_dir_all(&dir).map_err(|e| format!("failed to create mini-app dir: {}", e))?;
    let path = dir.join(format!("{}.html", label));
    fs::write(&path, html.as_bytes()).map_err(|e| format!("failed to write mini-app html: {}", e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
    }
    Ok(path)
}

pub fn open_sandboxed_mini_app<R: Runtime>(
    app: &AppHandle<R>,
    app_id: &str,
    title: &str,
    html: &str,
    width: f64,
    height: f64,
) -> Result<String, String> {
    let label = sanitize_app_id(app_id)?;
    validate_sandboxed_html(html)?;
    let path = write_sandboxed_html_file(&label, html)?;
    if let Some(existing) = app.get_webview_window(&label) {
        let _ = existing.close();
    }
    let safe_title = if title.trim().is_empty() { "OpenDive Mini App" } else { title.trim() };
    let w = width.clamp(240.0, 960.0);
    let h = height.clamp(180.0, 900.0);
    let file_url = format!("file://{}", path.to_string_lossy().replace('\\', "/"));
    let parsed_url = tauri::Url::parse(&file_url)
        .map_err(|e| format!("invalid mini-app file URL: {}", e))?;
    let allowed_url = parsed_url.clone();

    WebviewWindowBuilder::new(app, &label, WebviewUrl::External(parsed_url))
        .title(safe_title)
        .inner_size(w, h)
        .resizable(true)
        .always_on_top(true)
        .on_navigation(move |nav_url| nav_url.as_str() == allowed_url.as_str() || nav_url.as_str() == "about:blank")
        .build()
        .map_err(|e| format!("failed to open sandboxed mini app: {}", e))?;
    Ok(label)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_app_id_enforces_prefix() {
        assert_eq!(sanitize_app_id("pomodoro").unwrap(), "mini-app-pomodoro");
        assert_eq!(sanitize_app_id("mini-app-tip").unwrap(), "mini-app-tip");
        assert!(sanitize_app_id("!!!").is_err());
    }

    #[test]
    fn validate_sandboxed_html_rejects_network_and_ipc() {
        let ok = "<!doctype html><html><head><meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; connect-src 'none';\"></head><body>Hi</body></html>";
        assert!(validate_sandboxed_html(ok).is_ok());
        assert!(validate_sandboxed_html("<html><body>no csp</body></html>").is_err());
        let bad_ipc = format!("{}{}", ok, "<script>window.__TAURI__.invoke('x')</script>");
        assert!(validate_sandboxed_html(&bad_ipc).is_err());
        let bad_net = format!("{}{}", ok, "<script>fetch('https://x.test')</script>");
        assert!(validate_sandboxed_html(&bad_net).is_err());
    }
}
