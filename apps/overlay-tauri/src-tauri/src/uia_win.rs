//! Native Windows 11 Background `IUIAutomation` Worker (Dedicated MTA COM Thread).
//!
//! Runs all UIA COM calls on a single dedicated `COINIT_MULTITHREADED` thread (isolated from
//! Tauri's STA UI thread), sets 1500 ms `IUIAutomation2` transaction/connection timeouts,
//! pre-checks UIPI process token integrity levels before mutations (`no_permission`), fetches
//! window trees in one round-trip via `IUIAutomationCacheRequest` + `TreeScope_Descendants`,
//! and blocks masked password fields (`IsPassword == TRUE`) with `blindfold_blocked`.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UiaNode {
    pub id: String,
    pub name: String,
    pub automation_id: String,
    pub control_type: i32,
    pub bounds: [i32; 4],
    pub is_enabled: bool,
    pub is_password: bool,
    pub supports_value: bool,
    pub supports_invoke: bool,
    pub supports_legacy_value: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UiaSnapshotRequest {
    #[serde(default)] pub hwnd: Option<u64>,
    #[serde(default)] pub max_nodes: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiaSnapshotResponse {
    pub ok: bool,
    pub hwnd: u64,
    pub nodes: Vec<UiaNode>,
    pub truncated: bool,
    pub elapsed_ms: u64,
    pub reason_code: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiaActRequest {
    #[serde(default)] pub hwnd: Option<u64>,
    pub action: String,
    #[serde(default)] pub automation_id: Option<String>,
    #[serde(default)] pub name: Option<String>,
    #[serde(default)] pub control_type: Option<i32>,
    #[serde(default)] pub value: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiaActResponse {
    pub ok: bool,
    pub action: String,
    pub pattern_used: Option<String>,
    pub readback_value: Option<String>,
    pub readback_verified: bool,
    pub reason_code: Option<String>,
    pub error: Option<String>,
    pub elapsed_ms: u64,
}

#[cfg(target_os = "windows")]
pub fn snapshot_window_uia(req: UiaSnapshotRequest) -> UiaSnapshotResponse { win_impl::dispatch_snapshot(req) }

#[cfg(target_os = "windows")]
pub fn act_window_uia(req: UiaActRequest) -> UiaActResponse { win_impl::dispatch_act(req) }

#[cfg(not(target_os = "windows"))]
pub fn snapshot_window_uia(req: UiaSnapshotRequest) -> UiaSnapshotResponse {
    UiaSnapshotResponse {
        ok: false, hwnd: req.hwnd.unwrap_or(0), nodes: Vec::new(), truncated: false, elapsed_ms: 0,
        reason_code: Some("unsupported_os".into()), error: Some("windows_uia_unsupported_on_this_os".into()),
    }
}

#[cfg(not(target_os = "windows"))]
pub fn act_window_uia(req: UiaActRequest) -> UiaActResponse {
    UiaActResponse {
        ok: false, action: req.action, pattern_used: None, readback_value: None, readback_verified: false,
        reason_code: Some("unsupported_os".into()), error: Some("windows_uia_unsupported_on_this_os".into()),
        elapsed_ms: 0,
    }
}

#[cfg(target_os = "windows")]
mod win_impl {
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::sync::{mpsc, OnceLock};
    use std::thread;
    use std::time::{Duration, Instant};

    use windows::core::{Interface, BSTR, HSTRING};
    use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND};
    use windows::Win32::Security::{
        GetSidSubAuthority, GetSidSubAuthorityCount, GetTokenInformation, TokenIntegrityLevel,
        TOKEN_MANDATORY_LABEL, TOKEN_QUERY,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
    };
    use windows::Win32::System::Threading::{
        GetCurrentProcess, OpenProcess, OpenProcessToken, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::System::Variant::VARIANT;
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, IUIAutomation2, IUIAutomationCacheRequest,
        IUIAutomationCondition, IUIAutomationElement, IUIAutomationInvokePattern,
        IUIAutomationLegacyIAccessiblePattern, IUIAutomationValuePattern, TreeScope,
        TreeScope_Descendants, TreeScope_Element, UIA_AutomationIdPropertyId,
        UIA_BoundingRectanglePropertyId, UIA_ControlTypePropertyId, UIA_InvokePatternId,
        UIA_IsEnabledPropertyId, UIA_IsInvokePatternAvailablePropertyId,
        UIA_IsLegacyIAccessiblePatternAvailablePropertyId, UIA_IsPasswordPropertyId,
        UIA_IsValuePatternAvailablePropertyId, UIA_LegacyIAccessiblePatternId, UIA_NamePropertyId,
        UIA_PROPERTY_ID, UIA_ValuePatternId,
    };
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId, IsWindow};

    use super::{UiaActRequest, UiaActResponse, UiaNode, UiaSnapshotRequest, UiaSnapshotResponse};

    const UIA_TIMEOUT_MS: u32 = 1500;
    const JOB_WAIT_TIMEOUT_MS: u64 = 2500;
    const DEFAULT_MAX_NODES: usize = 150;
    const MAX_ALLOWED_NODES: usize = 512;

    enum UiaJob {
        Snapshot(UiaSnapshotRequest, mpsc::Sender<UiaSnapshotResponse>),
        Act(UiaActRequest, mpsc::Sender<UiaActResponse>),
    }

    static MTA_TX: OnceLock<Result<mpsc::Sender<UiaJob>, String>> = OnceLock::new();

    struct HandleGuard(HANDLE);
    impl Drop for HandleGuard {
        fn drop(&mut self) { if !self.0.is_invalid() { let _ = unsafe { CloseHandle(self.0) }; } }
    }

    fn worker_tx() -> Result<&'static mpsc::Sender<UiaJob>, String> {
        MTA_TX.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<UiaJob>();
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);
            thread::Builder::new().name("opendive-uia-mta".into())
                .spawn(move || mta_worker_loop(rx, ready_tx))
                .map_err(|e| format!("spawn UIA MTA thread: {e}"))?;
            ready_rx.recv_timeout(Duration::from_millis(JOB_WAIT_TIMEOUT_MS))
                .map_err(|_| "UIA MTA worker init timeout".to_string())??;
            Ok(tx)
        }).as_ref().map_err(Clone::clone)
    }

    fn mta_worker_loop(rx: mpsc::Receiver<UiaJob>, ready_tx: mpsc::SyncSender<Result<(), String>>) {
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        if hr.is_err() { let _ = ready_tx.send(Err(format!("CoInitializeEx MTA failed: 0x{:08x}", hr.0 as u32))); return; }
        let uia: IUIAutomation = match unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER) } {
            Ok(u) => u,
            Err(e) => { let _ = ready_tx.send(Err(format!("CUIAutomation: {e}"))); unsafe { CoUninitialize() }; return; }
        };
        if let Ok(uia2) = uia.cast::<IUIAutomation2>() {
            unsafe { let _ = uia2.SetTransactionTimeout(UIA_TIMEOUT_MS); let _ = uia2.SetConnectionTimeout(UIA_TIMEOUT_MS); }
        }
        let _ = ready_tx.send(Ok(()));
        while let Ok(job) = rx.recv() {
            match job {
                UiaJob::Snapshot(req, reply) => { let _ = reply.send(run_snapshot(&uia, &req)); }
                UiaJob::Act(req, reply) => { let _ = reply.send(run_act(&uia, &req)); }
            }
        }
        unsafe { CoUninitialize() };
    }

    pub fn dispatch_snapshot(req: UiaSnapshotRequest) -> UiaSnapshotResponse {
        let hwnd = req.hwnd.unwrap_or(0);
        let tx = match worker_tx() { Ok(t) => t, Err(e) => return snapshot_err(hwnd, "uia_init_failed", e, 0) };
        let (reply_tx, reply_rx) = mpsc::channel();
        if tx.send(UiaJob::Snapshot(req, reply_tx)).is_err() { return snapshot_err(hwnd, "uia_worker_dead", "UIA MTA worker unavailable".into(), 0); }
        reply_rx.recv_timeout(Duration::from_millis(JOB_WAIT_TIMEOUT_MS))
            .unwrap_or_else(|_| snapshot_err(hwnd, "uia_timeout", "UIA snapshot timed out".into(), JOB_WAIT_TIMEOUT_MS))
    }

    pub fn dispatch_act(req: UiaActRequest) -> UiaActResponse {
        let action = req.action.clone();
        let tx = match worker_tx() { Ok(t) => t, Err(e) => return act_err(action, "uia_init_failed", e, 0) };
        let (reply_tx, reply_rx) = mpsc::channel();
        if tx.send(UiaJob::Act(req, reply_tx)).is_err() { return act_err(action, "uia_worker_dead", "UIA MTA worker unavailable".into(), 0); }
        reply_rx.recv_timeout(Duration::from_millis(JOB_WAIT_TIMEOUT_MS))
            .unwrap_or_else(|_| act_err(action, "uia_timeout", "UIA action timed out".into(), JOB_WAIT_TIMEOUT_MS))
    }

    fn resolve_hwnd(explicit: Option<u64>) -> Result<HWND, String> {
        let hwnd = match explicit { Some(raw) if raw != 0 => HWND(raw as usize as *mut c_void), _ => unsafe { GetForegroundWindow() } };
        if hwnd.0.is_null() || !unsafe { IsWindow(Some(hwnd)).as_bool() } { return Err("no valid target HWND".into()); }
        Ok(hwnd)
    }

    fn query_process_integrity_level(proc_handle: HANDLE) -> Result<u32, String> {
        unsafe {
            let mut tok = HANDLE::default();
            OpenProcessToken(proc_handle, TOKEN_QUERY, &mut tok).map_err(|e| e.to_string())?;
            let _tok_guard = HandleGuard(tok);
            let mut needed = 0u32;
            let _ = GetTokenInformation(tok, TokenIntegrityLevel, None, 0, &mut needed);
            if needed == 0 { return Err("GetTokenInformation returned zero size".into()); }
            let mut buf = vec![0u8; needed as usize];
            GetTokenInformation(tok, TokenIntegrityLevel, Some(buf.as_mut_ptr().cast()), needed, &mut needed)
                .map_err(|e| e.to_string())?;
            let sid = (*(buf.as_ptr() as *const TOKEN_MANDATORY_LABEL)).Label.Sid;
            let count_ptr = GetSidSubAuthorityCount(sid);
            if count_ptr.is_null() || *count_ptr == 0 { return Err("empty integrity SID".into()); }
            let rid_ptr = GetSidSubAuthority(sid, (*count_ptr as u32) - 1);
            if rid_ptr.is_null() { return Err("missing integrity sub-authority".into()); }
            Ok(*rid_ptr)
        }
    }

    fn check_uipi_access(hwnd: HWND) -> Result<(), (String, String)> {
        let mut target_pid = 0u32;
        unsafe { GetWindowThreadProcessId(hwnd, Some(&mut target_pid)) };
        if target_pid == 0 { return Err(("invalid_target".into(), "unable to resolve target PID".into())); }
        let caller_il = query_process_integrity_level(unsafe { GetCurrentProcess() }).unwrap_or(0x2000);
        let target_proc = match unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, target_pid) } {
            Ok(h) => HandleGuard(h),
            Err(_) => return Err(("no_permission".into(), format!("UIPI E_ACCESSDENIED opening PID {target_pid}"))),
        };
        let target_il = match query_process_integrity_level(target_proc.0) {
            Ok(il) => il,
            Err(_) => return Err(("no_permission".into(), format!("UIPI E_ACCESSDENIED querying IL for PID {target_pid}"))),
        };
        if target_il > caller_il {
            return Err(("no_permission".into(), format!("UIPI E_ACCESSDENIED: target IL 0x{target_il:x} > caller IL 0x{caller_il:x}")));
        }
        Ok(())
    }

    fn cached_bool(el: &IUIAutomationElement, prop: UIA_PROPERTY_ID) -> bool {
        unsafe { el.GetCachedPropertyValue(prop).ok().and_then(|v| bool::try_from(&v).ok()).unwrap_or(false) }
    }

    fn build_snapshot_cache(uia: &IUIAutomation) -> Result<IUIAutomationCacheRequest, String> {
        unsafe {
            let req = uia.CreateCacheRequest().map_err(|e| e.to_string())?;
            for prop in [
                UIA_NamePropertyId, UIA_AutomationIdPropertyId, UIA_ControlTypePropertyId,
                UIA_BoundingRectanglePropertyId, UIA_IsEnabledPropertyId, UIA_IsPasswordPropertyId,
                UIA_IsValuePatternAvailablePropertyId, UIA_IsInvokePatternAvailablePropertyId,
                UIA_IsLegacyIAccessiblePatternAvailablePropertyId,
            ] { req.AddProperty(prop).map_err(|e| e.to_string())?; }
            req.SetTreeScope(TreeScope(TreeScope_Element.0 | TreeScope_Descendants.0)).map_err(|e| e.to_string())?;
            Ok(req)
        }
    }

    fn run_snapshot(uia: &IUIAutomation, req: &UiaSnapshotRequest) -> UiaSnapshotResponse {
        let t0 = Instant::now();
        let hwnd = match resolve_hwnd(req.hwnd) {
            Ok(h) => h, Err(e) => return snapshot_err(req.hwnd.unwrap_or(0), "invalid_target", e, 0),
        };
        let hwnd_raw = hwnd.0 as usize as u64;
        let max_nodes = req.max_nodes.unwrap_or(DEFAULT_MAX_NODES).clamp(1, MAX_ALLOWED_NODES);
        let cache_req = match build_snapshot_cache(uia) {
            Ok(c) => c, Err(e) => return snapshot_err(hwnd_raw, "uia_cache_error", e, t0.elapsed().as_millis() as u64),
        };
        let root = match unsafe { uia.ElementFromHandleBuildCache(hwnd, &cache_req) } {
            Ok(el) => el, Err(e) => return snapshot_err(hwnd_raw, "uia_snapshot_failed", e.to_string(), t0.elapsed().as_millis() as u64),
        };
        let (mut nodes, mut queue, mut truncated) = (Vec::new(), VecDeque::from([root]), false);
        while let Some(el) = queue.pop_front() {
            if nodes.len() >= max_nodes { truncated = true; break; }
            unsafe {
                let is_password = el.CachedIsPassword().map(|b| b.as_bool()).unwrap_or(false);
                let name = if is_password { String::new() } else { el.CachedName().map(|b| b.to_string()).unwrap_or_default() };
                let rect = el.CachedBoundingRectangle().unwrap_or_default();
                nodes.push(UiaNode {
                    id: format!("uia-{}", nodes.len()), name,
                    automation_id: el.CachedAutomationId().map(|b| b.to_string()).unwrap_or_default(),
                    control_type: el.CachedControlType().map(|c| c.0 as i32).unwrap_or(0),
                    bounds: [rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top],
                    is_enabled: el.CachedIsEnabled().map(|b| b.as_bool()).unwrap_or(false), is_password,
                    supports_value: cached_bool(&el, UIA_IsValuePatternAvailablePropertyId),
                    supports_invoke: cached_bool(&el, UIA_IsInvokePatternAvailablePropertyId),
                    supports_legacy_value: cached_bool(&el, UIA_IsLegacyIAccessiblePatternAvailablePropertyId),
                });
                if let Ok(children) = el.GetCachedChildren() {
                    for i in 0..children.Length().unwrap_or(0) {
                        if let Ok(child) = children.GetElement(i) { queue.push_back(child); }
                    }
                }
            }
        }
        UiaSnapshotResponse {
            ok: true, hwnd: hwnd_raw, nodes, truncated, elapsed_ms: t0.elapsed().as_millis() as u64,
            reason_code: None, error: None,
        }
    }

    fn build_target_condition(uia: &IUIAutomation, req: &UiaActRequest) -> Result<IUIAutomationCondition, String> {
        let mut conds: Vec<IUIAutomationCondition> = Vec::new();
        unsafe {
            if let Some(aid) = req.automation_id.as_deref().filter(|s| !s.is_empty()) {
                conds.push(uia.CreatePropertyCondition(UIA_AutomationIdPropertyId, &VARIANT::from(aid)).map_err(|e| e.to_string())?);
            }
            if let Some(name) = req.name.as_deref().filter(|s| !s.is_empty()) {
                conds.push(uia.CreatePropertyCondition(UIA_NamePropertyId, &VARIANT::from(name)).map_err(|e| e.to_string())?);
            }
            if let Some(ct) = req.control_type {
                conds.push(uia.CreatePropertyCondition(UIA_ControlTypePropertyId, &VARIANT::from(ct)).map_err(|e| e.to_string())?);
            }
            let mut iter = conds.into_iter();
            let mut acc = iter.next().ok_or("at least one selector (automation_id, name, control_type) is required")?;
            for next in iter { acc = uia.CreateAndCondition(&acc, &next).map_err(|e| e.to_string())?; }
            Ok(acc)
        }
    }

    fn run_act(uia: &IUIAutomation, req: &UiaActRequest) -> UiaActResponse {
        let t0 = Instant::now();
        let ms = || t0.elapsed().as_millis() as u64;
        let hwnd = match resolve_hwnd(req.hwnd) { Ok(h) => h, Err(e) => return act_err(req.action.clone(), "invalid_target", e, 0) };
        if let Err((code, msg)) = check_uipi_access(hwnd) { return act_err(req.action.clone(), &code, msg, ms()); }
        let cond = match build_target_condition(uia, req) { Ok(c) => c, Err(e) => return act_err(req.action.clone(), "invalid_selector", e, ms()) };
        let target = unsafe {
            let Ok(root) = uia.ElementFromHandle(hwnd) else { return act_err(req.action.clone(), "target_not_found", "ElementFromHandle failed".into(), ms()); };
            match root.FindFirst(TreeScope_Descendants, &cond) {
                Ok(el) => el, Err(_) => return act_err(req.action.clone(), "target_not_found", "no matching UIA element".into(), ms()),
            }
        };
        if unsafe { target.CurrentIsPassword().map(|b| b.as_bool()).unwrap_or(false) } {
            return act_err(req.action.clone(), "blindfold_blocked", "refusing UIA action on masked password field".into(), ms());
        }
        if !unsafe { target.CurrentIsEnabled().map(|b| b.as_bool()).unwrap_or(false) } {
            return act_err(req.action.clone(), "element_disabled", "target UIA element is disabled".into(), ms());
        }
        match req.action.as_str() {
            "invoke" => unsafe {
                match target.GetCurrentPattern(UIA_InvokePatternId).and_then(|p| p.cast::<IUIAutomationInvokePattern>()).and_then(|inv| inv.Invoke()) {
                    Ok(()) => UiaActResponse { ok: true, action: req.action.clone(), pattern_used: Some("InvokePattern".into()), readback_value: None, readback_verified: true, reason_code: None, error: None, elapsed_ms: ms() },
                    Err(e) => act_err(req.action.clone(), "pattern_failed", format!("InvokePattern: {e}"), ms()),
                }
            },
            "set_value" => {
                let val_str = req.value.as_deref().unwrap_or("");
                let bstr = BSTR::from(val_str);
                unsafe {
                    if let Ok(vp) = target.GetCurrentPattern(UIA_ValuePatternId).and_then(|p| p.cast::<IUIAutomationValuePattern>()) {
                        if !vp.CurrentIsReadOnly().map(|b| b.as_bool()).unwrap_or(true) && vp.SetValue(&bstr).is_ok() {
                            let rb = vp.CurrentValue().ok().map(|b| b.to_string());
                            let verified = rb.as_deref() == Some(val_str);
                            return UiaActResponse { ok: true, action: req.action.clone(), pattern_used: Some("ValuePattern".into()), readback_value: rb, readback_verified: verified, reason_code: None, error: None, elapsed_ms: ms() };
                        }
                    }
                    if let Ok(lp) = target.GetCurrentPattern(UIA_LegacyIAccessiblePatternId).and_then(|p| p.cast::<IUIAutomationLegacyIAccessiblePattern>()) {
                        if lp.SetValue(&HSTRING::from(val_str)).is_ok() {
                            let rb = lp.CurrentValue().ok().map(|b| b.to_string());
                            let verified = rb.as_deref() == Some(val_str);
                            return UiaActResponse { ok: true, action: req.action.clone(), pattern_used: Some("LegacyIAccessiblePattern".into()), readback_value: rb, readback_verified: verified, reason_code: None, error: None, elapsed_ms: ms() };
                        }
                    }
                }
                act_err(req.action.clone(), "pattern_unavailable", "neither ValuePattern nor LegacyIAccessiblePattern succeeded".into(), ms())
            }
            other => act_err(other.into(), "unsupported_action", format!("unsupported UIA action '{other}'"), ms()),
        }
    }

    fn snapshot_err(hwnd: u64, code: &str, error: String, elapsed_ms: u64) -> UiaSnapshotResponse {
        UiaSnapshotResponse { ok: false, hwnd, nodes: Vec::new(), truncated: false, elapsed_ms, reason_code: Some(code.into()), error: Some(error) }
    }

    fn act_err(action: String, code: &str, error: String, elapsed_ms: u64) -> UiaActResponse {
        UiaActResponse { ok: false, action, pattern_used: None, readback_value: None, readback_verified: false, reason_code: Some(code.into()), error: Some(error), elapsed_ms }
    }
}
