//! Native Windows 11 Window Capture: PerMonitorV2 DPI + UIPI Token Gate + WGC (150 ms timeout)
//! + Best-Effort Borderless + BT.2390/Reinhard HDR Tone-Mapping + In-Memory WIC JPEG + `PrintWindow`/`BitBlt`.

use serde::{Deserialize, Serialize};

pub const DEFAULT_MAX_DIM: u32 = 1024;
pub const DEFAULT_JPEG_QUALITY: f32 = 0.74;
pub const WGC_FRAME_TIMEOUT_MS: u64 = 150;

/// Exact window content bounds in physical screen pixels (`DWMWA_EXTENDED_FRAME_BOUNDS`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CaptureBounds { pub x: i32, pub y: i32, pub width: i32, pub height: i32 }

/// Request payload for `POST /capture` on the native loopback RPC server.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WindowCaptureRequest {
    #[serde(default)] pub hwnd: Option<u64>,
    #[serde(default)] pub max_dim: Option<u32>,
    #[serde(default)] pub jpeg_quality: Option<f32>,
}

/// Response payload returned by `capture_window`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WindowCaptureResponse {
    pub ok: bool,
    pub jpeg_b64: Option<String>,
    pub width: u32, pub height: u32,
    pub bounds: Option<CaptureBounds>,
    pub dpi_scale: f64,
    pub backend: String,
    pub hdr_tone_mapped: bool, pub elapsed_ms: u64,
    #[serde(default)] pub reason_code: Option<String>,
    pub error: Option<String>,
}

/// Decode IEEE-754 binary16 (`f16`) bits into `f32` (for scRGB `R16G16B16A16Float` surfaces).
pub fn f16_to_f32(bits: u16) -> f32 {
    let (sign, exp, frac) = (((bits >> 15) & 1) as u32, ((bits >> 10) & 0x1F) as i32, (bits & 0x03FF) as u32);
    let f_bits = if exp == 0 {
        if frac == 0 { sign << 31 } else {
            let (mut m, mut e) = (frac, -14i32);
            while (m & 0x0400) == 0 { m <<= 1; e -= 1; }
            (sign << 31) | (((e + 127) as u32) << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 { (sign << 31) | (0xFF << 23) | (frac << 13) }
    else { (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13) };
    f32::from_bits(f_bits)
}

#[inline]
fn linear_to_srgb_u8(linear: f32) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    let srgb = if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Luminance-preserving ITU-R BT.2390 knee + Reinhard shoulder HDR->SDR tone-mapper (returns `[R, G, B]`).
pub fn tone_map_hdr_bt2390_reinhard(r: f32, g: f32, b: f32) -> [u8; 3] {
    const KNEE_START: f32 = 0.80;
    const HEADROOM: f32 = 1.0 - KNEE_START;
    let clean = |v: f32| if v.is_nan() { 0.0 } else if v.is_infinite() { if v.is_sign_positive() { 100.0 } else { 0.0 } } else { v.max(0.0) };
    let (rl, gl, bl) = (clean(r), clean(g), clean(b));
    let lum = 0.2126 * rl + 0.7152 * gl + 0.0722 * bl;
    if lum <= 1e-6 { return [0, 0, 0]; }
    let mapped_lum = if lum <= KNEE_START { lum } else {
        let excess = lum - KNEE_START;
        KNEE_START + HEADROOM * (excess / (excess + HEADROOM))
    };
    let scale = mapped_lum / lum;
    [linear_to_srgb_u8(rl * scale), linear_to_srgb_u8(gl * scale), linear_to_srgb_u8(bl * scale)]
}

/// Return `true` when target window integrity level exceeds caller integrity level (UIPI blocked).
pub fn is_uipi_blocked(caller_il: u32, target_il: u32) -> bool { target_il > caller_il }

#[cfg(target_os = "windows")]
pub fn capture_window(req: &WindowCaptureRequest) -> Result<WindowCaptureResponse, String> { win_impl::capture_window_impl(req) }

#[cfg(target_os = "windows")]
pub(crate) fn capture_region_bgra(
    hwnd: Option<u64>, crop_rect: Option<[i32; 4]>,
) -> Result<(Vec<u8>, u32, u32, CaptureBounds, f64), String> { win_impl::capture_region_bgra_impl(hwnd, crop_rect) }

#[cfg(not(target_os = "windows"))]
pub fn capture_window(_req: &WindowCaptureRequest) -> Result<WindowCaptureResponse, String> {
    // The legacy macOS helper stages a display JPEG on disk. Refuse that backend.
    #[cfg(target_os = "macos")]
    { Ok(WindowCaptureResponse { reason_code: Some("ram_only_required".into()), ..Default::default() }) }
    #[cfg(not(target_os = "macos"))]
    { Err("windows_capture_unsupported_on_this_os".to_string()) }
}

#[cfg(target_os = "windows")]
mod win_impl {
    use std::{ffi::c_void, mem::size_of, ptr::{null, null_mut}, sync::{mpsc, OnceLock}, time::{Duration, Instant}};
    use windows::core::{factory, IInspectable, Interface, Ref, HSTRING, PWSTR};
    use windows::Foundation::{Metadata::ApiInformation, TypedEventHandler};
    use windows::Graphics::Capture::{Direct3D11CaptureFramePool, GraphicsCaptureItem};
    use windows::Graphics::DirectX::{Direct3D11::IDirect3DDevice, DirectXPixelFormat};
    use windows::Win32::Foundation::{CloseHandle, HANDLE, HGLOBAL, HMODULE, HWND, RECT, RPC_E_CHANGED_MODE};
    use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0};
    use windows::Win32::Graphics::Direct3D11::{
        D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Resource, ID3D11Texture2D, D3D11_CPU_ACCESS_READ,
        D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_READ, D3D11_SDK_VERSION,
        D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
    };
    use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
    use windows::Win32::Graphics::Dxgi::{Common::DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, IDXGIDevice, IDXGIOutput6};
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, GetWindowDC, ReleaseDC,
        SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, HGDIOBJ, SRCCOPY,
    };
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, GUID_ContainerFormatJpeg, GUID_WICPixelFormat24bppBGR, GUID_WICPixelFormat32bppBGRA,
        IWICBitmapFrameEncode, IWICBitmapSource, IWICImagingFactory, WICBitmapEncoderNoCache, WICBitmapInterpolationModeFant,
    };
    use windows::Win32::Security::{
        GetSidSubAuthority, GetSidSubAuthorityCount, GetTokenInformation, TokenIntegrityLevel, TOKEN_MANDATORY_LABEL, TOKEN_QUERY,
    };
    use windows::Win32::Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS};
    use windows::Win32::System::Com::StructuredStorage::{CreateStreamOnHGlobal, IPropertyBag2, PROPBAG2};
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
        STATFLAG_NONAME, STATSTG, STREAM_SEEK_SET,
    };
    use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcess, OpenProcessToken, PROCESS_QUERY_LIMITED_INFORMATION};
    use windows::Win32::System::Variant::{VARIANT, VT_R4};
    use windows::Win32::System::WinRT::Direct3D11::{CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess};
    use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
    use windows::Win32::UI::HiDpi::{GetDpiForWindow, SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2};
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowRect, GetWindowThreadProcessId, IsWindow};
    use super::{
        f16_to_f32, is_uipi_blocked, tone_map_hdr_bt2390_reinhard, CaptureBounds, WindowCaptureRequest,
        WindowCaptureResponse, DEFAULT_JPEG_QUALITY, DEFAULT_MAX_DIM, WGC_FRAME_TIMEOUT_MS,
    };
    use crate::native_rpc_win::base64_encode;

    const PW_RENDERFULLCONTENT: PRINT_WINDOW_FLAGS = PRINT_WINDOW_FLAGS(0x0000_0002);
    static DPI_AWARENESS_ONCE: OnceLock<()> = OnceLock::new();
    fn ensure_per_monitor_v2_dpi() { DPI_AWARENESS_ONCE.get_or_init(|| { let _ = unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) }; }); }
    struct HandleGuard(HANDLE);
    impl Drop for HandleGuard { fn drop(&mut self) { if !self.0.is_invalid() { let _ = unsafe { CloseHandle(self.0) }; } } }
    struct ComScope(bool);
    impl ComScope {
        fn enter_mta() -> Result<Self, String> {
            let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            if hr.is_ok() { Ok(Self(true)) } else if hr == RPC_E_CHANGED_MODE { Ok(Self(false)) }
            else { Err(format!("CoInitializeEx failed: 0x{:08x}", hr.0 as u32)) }
        }
    }
    impl Drop for ComScope { fn drop(&mut self) { if self.0 { unsafe { CoUninitialize() }; } } }

    fn query_process_integrity_level(proc_handle: HANDLE) -> Result<u32, String> {
        unsafe {
            let mut tok = HANDLE::default();
            OpenProcessToken(proc_handle, TOKEN_QUERY, &mut tok).map_err(|e| e.to_string())?;
            let _tok_guard = HandleGuard(tok);
            let mut needed = 0u32;
            let _ = GetTokenInformation(tok, TokenIntegrityLevel, None, 0, &mut needed);
            if needed == 0 { return Err("GetTokenInformation returned zero size".into()); }
            let mut buf = vec![0u8; needed as usize];
            GetTokenInformation(tok, TokenIntegrityLevel, Some(buf.as_mut_ptr().cast()), needed, &mut needed).map_err(|e| e.to_string())?;
            let sid = (*(buf.as_ptr() as *const TOKEN_MANDATORY_LABEL)).Label.Sid;
            let cnt = GetSidSubAuthorityCount(sid);
            if cnt.is_null() || *cnt == 0 { return Err("empty integrity SID".into()); }
            let rid = GetSidSubAuthority(sid, (*cnt as u32) - 1);
            if rid.is_null() { return Err("missing integrity sub-authority".into()); }
            Ok(*rid)
        }
    }

    fn check_uipi_capture_access(hwnd: HWND) -> Result<(), String> {
        let mut target_pid = 0u32;
        unsafe { GetWindowThreadProcessId(hwnd, Some(&mut target_pid)) };
        if target_pid == 0 { return Err("unknown target process".into()); }
        let caller_il = query_process_integrity_level(unsafe { GetCurrentProcess() })?;
        let target_proc = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, target_pid) }
            .map(HandleGuard).map_err(|_| format!("UIPI access denied opening PID {target_pid}"))?;
        let target_il = query_process_integrity_level(target_proc.0)
            .map_err(|_| format!("UIPI access denied querying token IL for PID {target_pid}"))?;
        if is_uipi_blocked(caller_il, target_il) {
            return Err(format!("elevated target window (IL 0x{target_il:x} > caller IL 0x{caller_il:x})"));
        }
        Ok(())
    }

    fn resolve_target_hwnd(explicit: Option<u64>) -> Result<HWND, String> {
        let hwnd = match explicit { Some(raw) if raw != 0 => HWND(raw as usize as *mut c_void), _ => unsafe { GetForegroundWindow() } };
        if hwnd.0.is_null() || !unsafe { IsWindow(Some(hwnd)).as_bool() } { return Err("no valid target HWND found".to_string()); }
        Ok(hwnd)
    }
    fn window_bounds_and_dpi(hwnd: HWND) -> Result<(CaptureBounds, f64), String> {
        let mut rect = RECT::default();
        let dwm_ok = unsafe { DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, (&mut rect as *mut RECT).cast(), size_of::<RECT>() as u32).is_ok() };
        if !dwm_ok { unsafe { GetWindowRect(hwnd, &mut rect) }.map_err(|e| format!("GetWindowRect: {e}"))?; }
        let dpi = unsafe { GetDpiForWindow(hwnd) };
        let dpi_scale = if dpi > 0 { (dpi as f64) / 96.0 } else { 1.0 };
        Ok((CaptureBounds { x: rect.left, y: rect.top, width: (rect.right - rect.left).max(1), height: (rect.bottom - rect.top).max(1) }, dpi_scale))
    }
    fn detect_hdr_output(dxgi_device: &IDXGIDevice) -> bool {
        unsafe {
            let Ok(adapter) = dxgi_device.GetAdapter() else { return false };
            let Ok(output) = adapter.EnumOutputs(0) else { return false };
            let Ok(output6) = output.cast::<IDXGIOutput6>() else { return false };
            output6.GetDesc1().map(|d| d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020).unwrap_or(false)
        }
    }

    fn capture_wgc_bgra(hwnd: HWND) -> Result<(Vec<u8>, u32, u32, bool), String> {
        let (mut device_opt, mut ctx_opt): (Option<ID3D11Device>, Option<ID3D11DeviceContext>) = (None, None);
        unsafe {
            D3D11CreateDevice(
                None, D3D_DRIVER_TYPE_HARDWARE, HMODULE::default(), D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&[D3D_FEATURE_LEVEL_11_0]), D3D11_SDK_VERSION, Some(&mut device_opt), None, Some(&mut ctx_opt),
            ).map_err(|e| format!("D3D11CreateDevice: {e}"))?;
        }
        let (device, context) = (device_opt.ok_or("D3D11 device missing")?, ctx_opt.ok_or("D3D11 context missing")?);
        let dxgi_device: IDXGIDevice = device.cast().map_err(|e| e.to_string())?;
        let hdr_active = detect_hdr_output(&dxgi_device);
        let pixel_fmt = if hdr_active { DirectXPixelFormat::R16G16B16A16Float } else { DirectXPixelFormat::B8G8R8A8UIntNormalized };
        let d3d_winrt: IDirect3DDevice = unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi_device) }
            .map_err(|e| format!("CreateDirect3D11DeviceFromDXGIDevice: {e}"))?.cast().map_err(|e| e.to_string())?;
        let interop = factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>().map_err(|e| format!("IGraphicsCaptureItemInterop: {e}"))?;
        let item: GraphicsCaptureItem = unsafe { interop.CreateForWindow(hwnd) }.map_err(|e| format!("CreateForWindow: {e}"))?;
        let size = item.Size().map_err(|e| e.to_string())?;
        if size.Width <= 0 || size.Height <= 0 { return Err("WGC item has zero size".into()); }
        let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(&d3d_winrt, pixel_fmt, 1, size).map_err(|e| format!("CreateFreeThreaded: {e}"))?;
        let session = pool.CreateCaptureSession(&item).map_err(|e| format!("CreateCaptureSession: {e}"))?;
        if ApiInformation::IsPropertyPresent(&HSTRING::from("Windows.Graphics.Capture.GraphicsCaptureSession"), &HSTRING::from("IsBorderRequired")).unwrap_or(false) {
            let _ = session.SetIsBorderRequired(false);
        }
        let (tx, rx) = mpsc::sync_channel::<()>(1);
        let token = pool.FrameArrived(&TypedEventHandler::<Direct3D11CaptureFramePool, IInspectable>::new(
            move |_s: Ref<'_, Direct3D11CaptureFramePool>, _a: Ref<'_, IInspectable>| { let _ = tx.try_send(()); Ok(()) },
        )).map_err(|e| format!("FrameArrived: {e}"))?;
        session.StartCapture().map_err(|e| format!("StartCapture: {e}"))?;
        let frame_res = rx.recv_timeout(Duration::from_millis(WGC_FRAME_TIMEOUT_MS))
            .map_err(|_| "WGC frame timeout".to_string())
            .and_then(|()| pool.TryGetNextFrame().map_err(|e| format!("TryGetNextFrame: {e}")));
        let _ = pool.RemoveFrameArrived(token); let _ = session.Close(); let _ = pool.Close();
        let frame = frame_res?;
        let access: IDirect3DDxgiInterfaceAccess = frame.Surface().map_err(|e| e.to_string())?.cast().map_err(|e| e.to_string())?;
        let tex: ID3D11Texture2D = unsafe { access.GetInterface() }.map_err(|e| e.to_string())?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { tex.GetDesc(&mut desc) };
        let (w, h) = (desc.Width, desc.Height);
        desc.Usage = D3D11_USAGE_STAGING; desc.BindFlags = 0; desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32; desc.MiscFlags = 0;
        let mut staging_opt: Option<ID3D11Texture2D> = None;
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut staging_opt)) }.map_err(|e| format!("CreateTexture2D: {e}"))?;
        let (src_res, dst_res): (ID3D11Resource, ID3D11Resource) = (tex.cast().map_err(|e| e.to_string())?, staging_opt.ok_or("staging missing")?.cast().map_err(|e| e.to_string())?);
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
        unsafe {
            context.CopyResource(&dst_res, &src_res);
            context.Map(&dst_res, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).map_err(|e| format!("Map: {e}"))?;
            let (pitch, src_ptr) = (mapped.RowPitch as usize, mapped.pData as *const u8);
            if hdr_active {
                for y in 0..(h as usize) {
                    let row = src_ptr.add(y * pitch) as *const u16;
                    for x in 0..(w as usize) {
                        let (base, out) = (x * 4, (y * (w as usize) + x) * 4);
                        let [r, g, b] = tone_map_hdr_bt2390_reinhard(f16_to_f32(*row.add(base)), f16_to_f32(*row.add(base + 1)), f16_to_f32(*row.add(base + 2)));
                        bgra[out] = b; bgra[out + 1] = g; bgra[out + 2] = r; bgra[out + 3] = 255;
                    }
                }
            } else {
                let row_bytes = (w as usize) * 4;
                for y in 0..(h as usize) { bgra[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(std::slice::from_raw_parts(src_ptr.add(y * pitch), row_bytes)); }
            }
            context.Unmap(&dst_res, 0);
        }
        let _ = frame.Close();
        Ok((bgra, w, h, hdr_active))
    }

    fn capture_dc_bgra(hwnd_opt: Option<HWND>, sx: i32, sy: i32, w: u32, h: u32, try_print: bool) -> Result<Vec<u8>, String> {
        unsafe {
            let src_dc = match hwnd_opt { Some(hw) => GetWindowDC(Some(hw)), None => GetDC(None) };
            if src_dc.is_invalid() { return Err("GetDC failed".into()); }
            let mem_dc = CreateCompatibleDC(Some(src_dc));
            if mem_dc.is_invalid() { let _ = ReleaseDC(hwnd_opt, src_dc); return Err("CreateCompatibleDC failed".into()); }
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32, biWidth: w as i32,
                    biHeight: -(h as i32), biPlanes: 1, biBitCount: 32, biCompression: BI_RGB.0, ..Default::default()
                }, ..Default::default()
            };
            let mut bits_ptr: *mut c_void = null_mut();
            let hbmp = match CreateDIBSection(Some(mem_dc), &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0) {
                Ok(b) if !bits_ptr.is_null() => b,
                _ => { let _ = DeleteDC(mem_dc); let _ = ReleaseDC(hwnd_opt, src_dc); return Err("CreateDIBSection failed".into()); }
            };
            let prev = SelectObject(mem_dc, HGDIOBJ(hbmp.0));
            let ok = if let (true, Some(hw)) = (try_print, hwnd_opt) {
                PrintWindow(hw, mem_dc, PW_RENDERFULLCONTENT).as_bool()
                    || BitBlt(mem_dc, 0, 0, w as i32, h as i32, Some(src_dc), 0, 0, SRCCOPY).is_ok()
            } else {
                BitBlt(mem_dc, 0, 0, w as i32, h as i32, Some(src_dc), sx, sy, SRCCOPY).is_ok()
            };
            let pixels = if ok { std::slice::from_raw_parts(bits_ptr as *const u8, (w as usize) * (h as usize) * 4).to_vec() } else { Vec::new() };
            let _ = SelectObject(mem_dc, prev); let _ = DeleteObject(HGDIOBJ(hbmp.0));
            let _ = DeleteDC(mem_dc); let _ = ReleaseDC(hwnd_opt, src_dc);
            if !ok { return Err("BitBlt capture failed".into()); }
            Ok(pixels)
        }
    }

    fn encode_bgra_to_wic_jpeg(bgra: &[u8], w: u32, h: u32, max_dim: u32, quality: f32) -> Result<(Vec<u8>, u32, u32), String> {
        let _com = ComScope::enter_mta()?;
        let max_edge = max_dim.clamp(64, 4096);
        let (out_w, out_h) = if w.max(h) > max_edge {
            let s = (max_edge as f64) / (w.max(h) as f64);
            (((w as f64) * s).round().max(1.0) as u32, ((h as f64) * s).round().max(1.0) as u32)
        } else { (w, h) };
        unsafe {
            let factory: IWICImagingFactory = CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).map_err(|e| e.to_string())?;
            let bitmap = factory.CreateBitmapFromMemory(w, h, &GUID_WICPixelFormat32bppBGRA, w * 4, bgra).map_err(|e| e.to_string())?;
            let source: IWICBitmapSource = if out_w != w || out_h != h {
                let scaler = factory.CreateBitmapScaler().map_err(|e| e.to_string())?;
                scaler.Initialize(&bitmap, out_w, out_h, WICBitmapInterpolationModeFant).map_err(|e| e.to_string())?;
                scaler.cast().map_err(|e| e.to_string())?
            } else { bitmap.cast().map_err(|e| e.to_string())? };
            let stream = CreateStreamOnHGlobal(HGLOBAL::default(), true).map_err(|e| e.to_string())?;
            let encoder = factory.CreateEncoder(&GUID_ContainerFormatJpeg, null()).map_err(|e| e.to_string())?;
            encoder.Initialize(&stream, WICBitmapEncoderNoCache).map_err(|e| e.to_string())?;
            let (mut frame_opt, mut props_opt): (Option<IWICBitmapFrameEncode>, Option<IPropertyBag2>) = (None, None);
            encoder.CreateNewFrame(&mut frame_opt, &mut props_opt).map_err(|e| e.to_string())?;
            let frame = frame_opt.ok_or("WIC frame encoder missing")?;
            if let Some(ref props) = props_opt {
                let mut name_w: Vec<u16> = "ImageQuality\0".encode_utf16().collect();
                let prop = PROPBAG2 { dwType: 1, vt: VT_R4, pstrName: PWSTR(name_w.as_mut_ptr()), ..Default::default() };
                let _ = props.Write(1, &prop, &VARIANT::from(quality.clamp(0.10, 1.0)));
            }
            frame.Initialize(props_opt.as_ref()).map_err(|e| e.to_string())?;
            frame.SetSize(out_w, out_h).map_err(|e| e.to_string())?;
            let mut pix_fmt = GUID_WICPixelFormat24bppBGR;
            frame.SetPixelFormat(&mut pix_fmt).map_err(|e| e.to_string())?;
            frame.WriteSource(&source, null()).map_err(|e| e.to_string())?;
            frame.Commit().map_err(|e| e.to_string())?;
            encoder.Commit().map_err(|e| e.to_string())?;
            let mut stat = STATSTG::default();
            stream.Stat(&mut stat, STATFLAG_NONAME).map_err(|e| e.to_string())?;
            let mut jpeg = vec![0u8; stat.cbSize as usize];
            stream.Seek(0, STREAM_SEEK_SET, None).map_err(|e| e.to_string())?;
            let mut read = 0u32;
            stream.Read(jpeg.as_mut_ptr().cast(), jpeg.len() as u32, Some(&mut read)).ok().map_err(|e| e.to_string())?;
            jpeg.truncate(read as usize);
            Ok((jpeg, out_w, out_h))
        }
    }

    pub fn capture_region_bgra_impl(
        explicit_hwnd: Option<u64>, crop_rect: Option<[i32; 4]>,
    ) -> Result<(Vec<u8>, u32, u32, CaptureBounds, f64), String> {
        ensure_per_monitor_v2_dpi();
        let hwnd = resolve_target_hwnd(explicit_hwnd)?;
        check_uipi_capture_access(hwnd).map_err(|msg| format!("PERM_DENIED: {msg}"))?;
        let (bounds, dpi_scale) = window_bounds_and_dpi(hwnd)?;
        if let Some([x, y, w, h]) = crop_rect {
            let fits = |p: i32, n: i32, start: i32, len: i32| n > 0 && p >= start && i64::from(p) + i64::from(n) <= i64::from(start) + i64::from(len);
            if !fits(x, w, bounds.x, bounds.width) || !fits(y, h, bounds.y, bounds.height) {
                return Err("PERM_DENIED: crop outside target window".into());
            }
            let buf = capture_dc_bgra(None, x, y, w as u32, h as u32, false)?;
            return Ok((buf, w as u32, h as u32, CaptureBounds { x, y, width: w, height: h }, dpi_scale));
        }
        let (bw, bh) = (bounds.width.max(1) as u32, bounds.height.max(1) as u32);
        let (bgra, rw, rh) = capture_dc_bgra(None, bounds.x, bounds.y, bw, bh, false)
            .map(|buf| (buf, bw, bh))
            .or_else(|_| match capture_wgc_bgra(hwnd) {
                Ok((buf, w, h, _)) => Ok((buf, w, h)),
                Err(_) => capture_dc_bgra(Some(hwnd), 0, 0, bw, bh, true).map(|buf| (buf, bw, bh)),
            })?;
        Ok((bgra, rw, rh, bounds, dpi_scale))
    }

    pub fn capture_window_impl(req: &WindowCaptureRequest) -> Result<WindowCaptureResponse, String> {
        let t0 = Instant::now();
        ensure_per_monitor_v2_dpi();
        let hwnd = resolve_target_hwnd(req.hwnd)?;
        if let Err(msg) = check_uipi_capture_access(hwnd) {
            return Ok(WindowCaptureResponse {
                backend: "uipi_blocked".into(), dpi_scale: 1.0, elapsed_ms: t0.elapsed().as_millis() as u64,
                reason_code: Some("PERM_DENIED".into()), error: Some(format!("PERM_DENIED: {msg}")),
                ..Default::default()
            });
        }
        let (bounds, dpi_scale) = window_bounds_and_dpi(hwnd)?;
        let (bw, bh) = (bounds.width.max(1) as u32, bounds.height.max(1) as u32);
        let prefer_wgc = std::env::var("OPENDIVE_WIN_CAPTURE_BACKEND").ok().as_deref() == Some("wgc");
        // Passive desktop BitBlt is ~2ms, zero-flicker, and omits OpenDive's own HUD via WDA_EXCLUDEFROMCAPTURE.
        let (bgra, raw_w, raw_h, backend, hdr_tone_mapped) = if !prefer_wgc {
            capture_dc_bgra(None, bounds.x, bounds.y, bw, bh, false)
                .map(|buf| (buf, bw, bh, "desktop_bitblt".to_string(), false))
        } else { Err(String::new()) }.or_else(|_| match capture_wgc_bgra(hwnd) {
            Ok((buf, w, h, hdr)) => Ok((buf, w, h, "wgc".to_string(), hdr)),
            Err(_) => capture_dc_bgra(Some(hwnd), 0, 0, bw, bh, true).map(|buf| (buf, bw, bh, "print_window".to_string(), false)),
        })?;
        let (jpeg, out_w, out_h) = encode_bgra_to_wic_jpeg(
            &bgra, raw_w, raw_h, req.max_dim.unwrap_or(DEFAULT_MAX_DIM), req.jpeg_quality.unwrap_or(DEFAULT_JPEG_QUALITY),
        )?;
        Ok(WindowCaptureResponse {
            ok: true, jpeg_b64: Some(base64_encode(&jpeg)), width: out_w, height: out_h,
            bounds: Some(bounds), dpi_scale, backend, hdr_tone_mapped,
            elapsed_ms: t0.elapsed().as_millis() as u64, reason_code: None, error: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uipi_precedes_crop_on_all_build_hosts() {
        let region = include_str!("capture_win.rs").split_once("pub fn capture_region_bgra_impl(").unwrap().1;
        let (before_crop, _) = region.split_once("= crop_rect {").unwrap();
        assert!(before_crop.contains("check_uipi_capture_access(hwnd).map_err("));
    }

    #[test]
    fn capture_constants_and_f16_decoding() {
        assert_eq!(WGC_FRAME_TIMEOUT_MS, 150);
        assert_eq!(DEFAULT_MAX_DIM, 1024);
        assert!((DEFAULT_JPEG_QUALITY - 0.74).abs() < 1e-6);
        assert_eq!([0x0000, 0x3C00, 0x3800, 0xBC00].map(f16_to_f32), [0.0, 1.0, 0.5, -1.0]);
        assert!(f16_to_f32(0x0001) > 0.0 && f16_to_f32(0x0001) < 1e-6);
        assert!(f16_to_f32(0x7C00).is_infinite());
    }

    #[test]
    fn hdr_bt2390_reinhard_and_uipi_helper() {
        let sdr = tone_map_hdr_bt2390_reinhard(0.5, 0.5, 0.5);
        assert_eq!(sdr[0], sdr[1]);
        assert_eq!(sdr[1], sdr[2]);
        assert!((186..=190).contains(&sdr[0]));
        let hdr_mid = tone_map_hdr_bt2390_reinhard(2.0, 1.0, 0.5);
        let hdr_peak = tone_map_hdr_bt2390_reinhard(12.0, 6.0, 3.0);
        assert!(hdr_mid[0] > hdr_mid[1] && hdr_mid[1] > hdr_mid[2]);
        assert!(hdr_peak[0] >= hdr_mid[0] && hdr_peak[0] > 200);
        assert_eq!(tone_map_hdr_bt2390_reinhard(0.0, 0.0, 0.0), [0, 0, 0]);
        assert_eq!(tone_map_hdr_bt2390_reinhard(-5.0, f32::NAN, -0.1), [0, 0, 0]);
        assert_eq!(tone_map_hdr_bt2390_reinhard(f32::INFINITY, f32::INFINITY, f32::INFINITY)[0], 255);
        assert!(!is_uipi_blocked(0x2000, 0x2000));
        assert!(!is_uipi_blocked(0x3000, 0x2000));
        assert!(is_uipi_blocked(0x2000, 0x3000));
        assert!(is_uipi_blocked(0x2000, 0x4000));
    }
}
