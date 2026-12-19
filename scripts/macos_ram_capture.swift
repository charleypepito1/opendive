// OpenDive macOS 100% RAM-only ScreenCaptureKit screenshot helper.
// Captures the primary display into an in-memory CGImage, encodes JPEG in RAM,
// and writes raw JPEG bytes to stdout (zero temporary files on disk).

import CoreGraphics
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

@main
struct OpenDiveMacCapture {
    static func main() async {
        let args = CommandLine.arguments
        let maxDim = args.count > 1 ? max(256, Int(args[1]) ?? 1280) : 1280
        let quality = args.count > 2 ? min(1.0, max(0.2, Double(args[2]) ?? 0.74)) : 0.74

        if !CGPreflightScreenCaptureAccess() {
            fputs("macos_screen_recording_permission_off\n", stderr)
            exit(2)
        }
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            guard let display = content.displays.first else {
                fputs("macos_no_display\n", stderr)
                exit(3)
            }
            let filter = SCContentFilter(display: display, excludingWindows: [])
            let cfg = SCStreamConfiguration()
            let srcW = max(1, display.width)
            let srcH = max(1, display.height)
            let longest = max(srcW, srcH)
            let scale = longest > maxDim ? Double(maxDim) / Double(longest) : 1.0
            cfg.width = max(1, Int((Double(srcW) * scale).rounded()))
            cfg.height = max(1, Int((Double(srcH) * scale).rounded()))
            cfg.showsCursor = false

            let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg)
            let data = NSMutableData()
            guard let dest = CGImageDestinationCreateWithData(data as CFMutableData, UTType.jpeg.identifier as CFString, 1, nil) else {
                fputs("macos_jpeg_dest_failed\n", stderr)
                exit(4)
            }
            let props: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
            CGImageDestinationAddImage(dest, image, props as CFDictionary)
            guard CGImageDestinationFinalize(dest) else {
                fputs("macos_jpeg_encode_failed\n", stderr)
                exit(5)
            }
            FileHandle.standardOutput.write(data as Data)
        } catch {
            fputs("macos_sck_failed: \(error.localizedDescription)\n", stderr)
            exit(6)
        }
    }
}
