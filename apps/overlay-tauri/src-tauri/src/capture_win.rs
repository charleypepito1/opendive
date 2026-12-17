//! Native Windows 11 Window Capture: WGC + Best-Effort Borderless + HDR Tone-Mapping
//! + In-Memory WIC Q80 JPEG Encoder + `PrintWindow`/`BitBlt` Fallback (zero temp files).

use serde::{Deserialize, Serialize};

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
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowCaptureResponse {
    pub ok: bool,
    pub jpeg_b64: Option<String>,
    pub width: u32,
    pub height: u32,
    pub bounds: Option<CaptureBounds>,
    pub dpi_scale: f64,
    pub backend: String,
    pub hdr_tone_mapped: bool,
    pub elapsed_ms: u64,
    pub error: Option<String>,
}

/// Capture the target (or foreground) window into an in-memory Q80 JPEG.
#[cfg(target_os = "windows")]
pub fn capture_window(req: &WindowCaptureRequest) -> Result<WindowCaptureResponse, String> {
    win_impl::capture_window_impl(req)
}

/// Non-Windows dispatch: uses macOS app-owned capture on Darwin, unsupported stub on Linux.
#[cfg(not(target_os = "windows"))]
pub fn capture_window(_req: &WindowCaptureRequest) -> Result<WindowCaptureResponse, String> {
    #[cfg(target_os = "macos")]
    {
        return crate::panel_macos::capture_display_macos();
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err("windows_capture_unsupported_on_this_os".to_string())
    }
}

#[cfg(target_os = "windows")]
mod win_impl {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr::{null, null_mut};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use windows::core::{factory, IInspectable, Interface, Ref, HSTRING, PWSTR};
    use windows::Foundation::Metadata::ApiInformation;
    use windows::Foundation::TypedEventHandler;
    use windows::Graphics::Capture::{Direct3D11CaptureFramePool, GraphicsCaptureItem};
    use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
    use windows::Graphics::DirectX::DirectXPixelFormat;
    use windows::Win32::Foundation::{HGLOBAL, HMODULE, HWND, RECT, RPC_E_CHANGED_MODE};
    use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0};
    use windows::Win32::Graphics::Direct3D11::{
        D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Resource, ID3D11Texture2D,
        D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE,
        D3D11_MAP_READ, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
    };
    use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    use windows::Win32::Graphics::Dxgi::{IDXGIDevice, IDXGIOutput6};
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetWindowDC,
        ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, HGDIOBJ, SRCCOPY,
    };
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, GUID_ContainerFormatJpeg, GUID_WICPixelFormat24bppBGR,
        GUID_WICPixelFormat32bppBGRA, IWICBitmapFrameEncode, IWICBitmapSource, IWICImagingFactory,
        WICBitmapEncoderNoCache, WICBitmapInterpolationModeFant,
    };
    use windows::Win32::Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS};
    use windows::Win32::System::Com::StructuredStorage::{CreateStreamOnHGlobal, IPropertyBag2, PROPBAG2};
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_MULTITHREADED, STATFLAG_NONAME, STATSTG, STREAM_SEEK_SET,
    };
    use windows::Win32::System::Variant::{VARIANT, VT_R4};
    use windows::Win32::System::WinRT::Direct3D11::{
        CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
    };
    use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
    use windows::Win32::UI::HiDpi::GetDpiForWindow;
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowRect, IsWindow};

    use super::{CaptureBounds, WindowCaptureRequest, WindowCaptureResponse};
    use crate::native_rpc_win::base64_encode;

    const DEFAULT_MAX_DIM: u32 = 1280;
    const DEFAULT_JPEG_QUALITY: f32 = 0.80;
    const WGC_FRAME_TIMEOUT_MS: u64 = 1200;
    const PW_RENDERFULLCONTENT: PRINT_WINDOW_FLAGS = PRINT_WINDOW_FLAGS(0x0000_0002);

    struct ComScope(bool);
    impl ComScope {
        fn enter_mta() -> Result<Self, String> {
            let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            if hr.is_ok() { Ok(Self(true)) } else if hr == RPC_E_CHANGED_MODE { Ok(Self(false)) }
            else { Err(format!("CoInitializeEx failed: 0x{:08x}", hr.0 as u32)) }
        }
    }
    impl Drop for ComScope { fn drop(&mut self) { if self.0 { unsafe { CoUninitialize() }; } } }

    fn resolve_target_hwnd(explicit: Option<u64>) -> Result<HWND, String> {
        let hwnd = match explicit {
            Some(raw) if raw != 0 => HWND(raw as usize as *mut c_void),
            _ => unsafe { GetForegroundWindow() },
        };
        if hwnd.0.is_null() || !unsafe { IsWindow(Some(hwnd)).as_bool() } {
            return Err("no valid target HWND found".to_string());
        }
        Ok(hwnd)
    }

    fn window_bounds_and_dpi(hwnd: HWND) -> Result<(CaptureBounds, f64), String> {
        let mut rect = RECT::default();
        let dwm_ok = unsafe {
            DwmGetWindowAttribute(
                hwnd, DWMWA_EXTENDED_FRAME_BOUNDS,
                (&mut rect as *mut RECT).cast(), size_of::<RECT>() as u32,
            ).is_ok()
        };
        if !dwm_ok {
            unsafe { GetWindowRect(hwnd, &mut rect) }.map_err(|e| format!("GetWindowRect: {e}"))?;
        }
        let dpi = unsafe { GetDpiForWindow(hwnd) };
        let dpi_scale = if dpi > 0 { (dpi as f64) / 96.0 } else { 1.0 };
        Ok((CaptureBounds {
            x: rect.left, y: rect.top,
            width: (rect.right - rect.left).max(1), height: (rect.bottom - rect.top).max(1),
        }, dpi_scale))
    }

    fn detect_hdr_output(dxgi_device: &IDXGIDevice) -> bool {
        unsafe {
            let Ok(adapter) = dxgi_device.GetAdapter() else { return false };
            let Ok(output) = adapter.EnumOutputs(0) else { return false };
            let Ok(output6) = output.cast::<IDXGIOutput6>() else { return false };
            output6.GetDesc1()
                .map(|d| d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)
                .unwrap_or(false)
        }
    }

    fn f16_to_f32(bits: u16) -> f32 {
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

    fn tone_map_hdr_channel(linear: f32) -> u8 {
        let c = linear.max(0.0);
        ((c / (1.0 + c)).powf(1.0 / 2.2).clamp(0.0, 1.0) * 255.0).round() as u8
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
        let interop = factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()
            .map_err(|e| format!("IGraphicsCaptureItemInterop: {e}"))?;
        let item: GraphicsCaptureItem = unsafe { interop.CreateForWindow(hwnd) }.map_err(|e| format!("CreateForWindow: {e}"))?;
        let size = item.Size().map_err(|e| e.to_string())?;
        if size.Width <= 0 || size.Height <= 0 { return Err("WGC item has zero size".into()); }

        let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(&d3d_winrt, pixel_fmt, 1, size)
            .map_err(|e| format!("CreateFreeThreaded: {e}"))?;
        let session = pool.CreateCaptureSession(&item).map_err(|e| format!("CreateCaptureSession: {e}"))?;
        // Best-effort borderless capture: guarded so Windows 10 never crashes with E_NOINTERFACE.
        if ApiInformation::IsPropertyPresent(
            &HSTRING::from("Windows.Graphics.Capture.GraphicsCaptureSession"),
            &HSTRING::from("IsBorderRequired"),
        ).unwrap_or(false) { let _ = session.SetIsBorderRequired(false); }

        let (tx, rx) = mpsc::sync_channel::<()>(1);
        let token = pool.FrameArrived(&TypedEventHandler::<Direct3D11CaptureFramePool, IInspectable>::new(
            move |_s: Ref<'_, Direct3D11CaptureFramePool>, _a: Ref<'_, IInspectable>| { let _ = tx.try_send(()); Ok(()) },
        )).map_err(|e| format!("FrameArrived: {e}"))?;
        session.StartCapture().map_err(|e| format!("StartCapture: {e}"))?;
        let frame_res = rx.recv_timeout(Duration::from_millis(WGC_FRAME_TIMEOUT_MS))
            .map_err(|_| "WGC frame timeout".to_string())
            .and_then(|()| pool.TryGetNextFrame().map_err(|e| format!("TryGetNextFrame: {e}")));
        let _ = pool.RemoveFrameArrived(token);
        let _ = session.Close();
        let _ = pool.Close();

        let frame = frame_res?;
        let access: IDirect3DDxgiInterfaceAccess = frame.Surface().map_err(|e| e.to_string())?.cast().map_err(|e| e.to_string())?;
        let tex: ID3D11Texture2D = unsafe { access.GetInterface() }.map_err(|e| e.to_string())?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { tex.GetDesc(&mut desc) };
        let (w, h) = (desc.Width, desc.Height);
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
        desc.MiscFlags = 0;

        let mut staging_opt: Option<ID3D11Texture2D> = None;
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut staging_opt)) }.map_err(|e| format!("CreateTexture2D: {e}"))?;
        let src_res: ID3D11Resource = tex.cast().map_err(|e| e.to_string())?;
        let dst_res: ID3D11Resource = staging_opt.ok_or("staging missing")?.cast().map_err(|e| e.to_string())?;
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
                        bgra[out] = tone_map_hdr_channel(f16_to_f32(*row.add(base + 2)));
                        bgra[out + 1] = tone_map_hdr_channel(f16_to_f32(*row.add(base + 1)));
                        bgra[out + 2] = tone_map_hdr_channel(f16_to_f32(*row.add(base)));
                        bgra[out + 3] = 255;
                    }
                }
            } else {
                let row_bytes = (w as usize) * 4;
                for y in 0..(h as usize) {
                    bgra[y * row_bytes..(y + 1) * row_bytes]
                        .copy_from_slice(std::slice::from_raw_parts(src_ptr.add(y * pitch), row_bytes));
                }
            }
            context.Unmap(&dst_res, 0);
        }
        let _ = frame.Close();
        Ok((bgra, w, h, hdr_active))
    }

    fn capture_print_window_bgra(hwnd: HWND, w: u32, h: u32) -> Result<Vec<u8>, String> {
        unsafe {
            let src_dc = GetWindowDC(Some(hwnd));
            if src_dc.is_invalid() { return Err("GetWindowDC failed".into()); }
            let mem_dc = CreateCompatibleDC(Some(src_dc));
            if mem_dc.is_invalid() { let _ = ReleaseDC(Some(hwnd), src_dc); return Err("CreateCompatibleDC failed".into()); }
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32, biWidth: w as i32,
                    biHeight: -(h as i32), biPlanes: 1, biBitCount: 32, biCompression: BI_RGB.0, ..Default::default()
                }, ..Default::default()
            };
            let mut bits_ptr: *mut c_void = null_mut();
            let hbmp = match CreateDIBSection(Some(mem_dc), &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0) {
                Ok(b) if !bits_ptr.is_null() => b,
                _ => { let _ = DeleteDC(mem_dc); let _ = ReleaseDC(Some(hwnd), src_dc); return Err("CreateDIBSection failed".into()); }
            };
            let prev = SelectObject(mem_dc, HGDIOBJ(hbmp.0));
            if !PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT).as_bool() {
                let _ = BitBlt(mem_dc, 0, 0, w as i32, h as i32, Some(src_dc), 0, 0, SRCCOPY);
            }
            let pixels = std::slice::from_raw_parts(bits_ptr as *const u8, (w as usize) * (h as usize) * 4).to_vec();
            let _ = SelectObject(mem_dc, prev);
            let _ = DeleteObject(HGDIOBJ(hbmp.0));
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(Some(hwnd), src_dc);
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
            frame.WriteSource(&source, None).map_err(|e| e.to_string())?;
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

    pub fn capture_window_impl(req: &WindowCaptureRequest) -> Result<WindowCaptureResponse, String> {
        let t0 = Instant::now();
        let hwnd = resolve_target_hwnd(req.hwnd)?;
        let (bounds, dpi_scale) = window_bounds_and_dpi(hwnd)?;
        let (bgra, raw_w, raw_h, backend, hdr_tone_mapped) = match capture_wgc_bgra(hwnd) {
            Ok((buf, w, h, hdr)) => (buf, w, h, "wgc".to_string(), hdr),
            Err(_) => {
                let (w, h) = (bounds.width.max(1) as u32, bounds.height.max(1) as u32);
                (capture_print_window_bgra(hwnd, w, h)?, w, h, "print_window".to_string(), false)
            }
        };
        let (jpeg, out_w, out_h) = encode_bgra_to_wic_jpeg(
            &bgra, raw_w, raw_h, req.max_dim.unwrap_or(DEFAULT_MAX_DIM), req.jpeg_quality.unwrap_or(DEFAULT_JPEG_QUALITY),
        )?;
        Ok(WindowCaptureResponse {
            ok: true, jpeg_b64: Some(base64_encode(&jpeg)), width: out_w, height: out_h,
            bounds: Some(bounds), dpi_scale, backend, hdr_tone_mapped,
            elapsed_ms: t0.elapsed().as_millis() as u64, error: None,
        })
    }
}
