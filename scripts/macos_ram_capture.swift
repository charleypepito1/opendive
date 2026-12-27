// OpenDive macOS 100% RAM-only ScreenCaptureKit screenshot helper.
// Captures the primary display into an in-memory CGImage, encodes JPEG in RAM,
// and writes raw JPEG bytes to stdout (zero temporary files on disk).
// Supports one-shot mode (`<maxDim> <quality>`) and persistent `--serve` mode
// (reads `<maxDim> <quality>\n` on stdin, writes `<u8 status><u32 be len><payload>` on stdout,
// exits cleanly on stdin EOF so zero orphan processes or repeated Dock spawns occur).

import CoreGraphics
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

private struct CachedDisplay {
    let filter: SCContentFilter
    let width: Int
    let height: Int
    let excludedOverlay: Bool
}

private func isOpenDiveApp(_ app: SCRunningApplication, parentPid: pid_t) -> Bool {
    if parentPid > 1 && app.processID == parentPid { return true }
    let bid = app.bundleIdentifier.lowercased()
    let name = app.applicationName.lowercased()
    return bid.contains("opendive") || name.contains("opendive")
}

private func buildSelfExcludingFilter(display: SCDisplay, content: SCShareableContent) -> (SCContentFilter, Bool) {
    let parentPid = getppid()
    var excludedByPid: [pid_t: SCRunningApplication] = [:]
    for app in content.applications where isOpenDiveApp(app, parentPid: parentPid) {
        excludedByPid[app.processID] = app
    }
    var excludedWins: [SCWindow] = []
    for win in content.windows {
        let titleLow = (win.title ?? "").lowercased()
        let ownerMatch = win.owningApplication.map { isOpenDiveApp($0, parentPid: parentPid) } ?? false
        if ownerMatch || titleLow.contains("opendive") {
            excludedWins.append(win)
            if let owner = win.owningApplication {
                excludedByPid[owner.processID] = owner
            }
        }
    }
    if !excludedByPid.isEmpty {
        return (SCContentFilter(display: display, excludingApplications: Array(excludedByPid.values), exceptingWindows: []), true)
    }
    if !excludedWins.isEmpty {
        return (SCContentFilter(display: display, excludingWindows: excludedWins), true)
    }
    return (SCContentFilter(display: display, excludingWindows: []), false)
}

private enum CaptureErr: Error {
    case permissionOff
    case noDisplay
    case encodeFailed(String)
    case sckFailed(String)

    var wireMessage: String {
        switch self {
        case .permissionOff: return "macos_screen_recording_permission_off"
        case .noDisplay: return "macos_no_display"
        case .encodeFailed(let m): return m
        case .sckFailed(let m): return "macos_sck_failed: \(m)"
        }
    }

    var exitCode: Int32 {
        switch self {
        case .permissionOff: return 2
        case .noDisplay: return 3
        case .encodeFailed: return 4
        case .sckFailed: return 6
        }
    }
}

private func loadPrimaryDisplay() async throws -> CachedDisplay {
    do {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        guard let display = content.displays.first else { throw CaptureErr.noDisplay }
        let (filter, excludedOverlay) = buildSelfExcludingFilter(display: display, content: content)
        return CachedDisplay(
            filter: filter,
            width: max(1, display.width),
            height: max(1, display.height),
            excludedOverlay: excludedOverlay
        )
    } catch let err as CaptureErr {
        throw err
    } catch {
        throw CaptureErr.sckFailed(error.localizedDescription)
    }
}

private func captureJpeg(display: CachedDisplay, maxDim: Int, quality: Double) async throws -> Data {
    let cfg = SCStreamConfiguration()
    let longest = max(display.width, display.height)
    let scale = longest > maxDim ? Double(maxDim) / Double(longest) : 1.0
    cfg.width = max(1, Int((Double(display.width) * scale).rounded()))
    cfg.height = max(1, Int((Double(display.height) * scale).rounded()))
    cfg.showsCursor = false

    let image: CGImage
    do {
        image = try await SCScreenshotManager.captureImage(contentFilter: display.filter, configuration: cfg)
    } catch {
        throw CaptureErr.sckFailed(error.localizedDescription)
    }

    let data = NSMutableData()
    guard let dest = CGImageDestinationCreateWithData(data as CFMutableData, UTType.jpeg.identifier as CFString, 1, nil) else {
        throw CaptureErr.encodeFailed("macos_jpeg_dest_failed")
    }
    let props: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
    CGImageDestinationAddImage(dest, image, props as CFDictionary)
    guard CGImageDestinationFinalize(dest) else {
        throw CaptureErr.encodeFailed("macos_jpeg_encode_failed")
    }
    return data as Data
}

private func writeFrame(status: UInt8, payload: Data) {
    var header = Data(capacity: 5)
    header.append(status)
    var lenBE = UInt32(payload.count).bigEndian
    withUnsafeBytes(of: &lenBE) { header.append(contentsOf: $0) }
    FileHandle.standardOutput.write(header)
    if !payload.isEmpty {
        FileHandle.standardOutput.write(payload)
    }
}

private func parseArgs(_ parts: [Substring]) -> (Int, Double) {
    let maxDim = parts.count > 0 ? max(256, min(2048, Int(parts[0]) ?? 1280)) : 1280
    let quality = parts.count > 1 ? min(1.0, max(0.2, Double(parts[1]) ?? 0.74)) : 0.74
    return (maxDim, quality)
}

@main
struct OpenDiveMacCapture {
    static func main() async {
        let args = CommandLine.arguments
        if args.count > 1 && args[1] == "--serve" {
            await runServeLoop()
            return
        }
        let maxDim = args.count > 1 ? max(256, min(2048, Int(args[1]) ?? 1280)) : 1280
        let quality = args.count > 2 ? min(1.0, max(0.2, Double(args[2]) ?? 0.74)) : 0.74
        if !CGPreflightScreenCaptureAccess() {
            fputs("macos_screen_recording_permission_off\n", stderr)
            exit(2)
        }
        do {
            let display = try await loadPrimaryDisplay()
            let jpeg = try await captureJpeg(display: display, maxDim: maxDim, quality: quality)
            FileHandle.standardOutput.write(jpeg)
        } catch let err as CaptureErr {
            fputs("\(err.wireMessage)\n", stderr)
            exit(err.exitCode)
        } catch {
            fputs("macos_sck_failed: \(error.localizedDescription)\n", stderr)
            exit(6)
        }
    }

    static func runServeLoop() async {
        var cached: CachedDisplay? = nil
        while let line = readLine(strippingNewline: true) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed == "quit" { break }
            if !CGPreflightScreenCaptureAccess() {
                cached = nil
                writeFrame(status: 0, payload: Data("macos_screen_recording_permission_off".utf8))
                continue
            }
            let (maxDim, quality) = parseArgs(trimmed.split(separator: " "))
            do {
                let disp: CachedDisplay
                if let existing = cached, existing.excludedOverlay {
                    disp = existing
                } else {
                    disp = try await loadPrimaryDisplay()
                    cached = disp
                }
                do {
                    let jpeg = try await captureJpeg(display: disp, maxDim: maxDim, quality: quality)
                    writeFrame(status: 1, payload: jpeg)
                } catch {
                    // Display topology may have changed; refresh filter once and retry.
                    let refreshed = try await loadPrimaryDisplay()
                    cached = refreshed
                    let jpeg = try await captureJpeg(display: refreshed, maxDim: maxDim, quality: quality)
                    writeFrame(status: 1, payload: jpeg)
                }
            } catch let err as CaptureErr {
                cached = nil
                writeFrame(status: 0, payload: Data(err.wireMessage.utf8))
            } catch {
                cached = nil
                writeFrame(status: 0, payload: Data("macos_sck_failed: \(error.localizedDescription)".utf8))
            }
        }
    }
}
