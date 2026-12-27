// OpenDive macOS 100% RAM-only ScreenCaptureKit + Apple Vision OCR helper.
// Supports one-shot (`<maxWords>`) and persistent `--serve` (stdin `<maxWords>\n`,
// stdout `<u8 status><u32 be len><payload>`, clean exit on stdin EOF).

import CoreGraphics
import Foundation
import ScreenCaptureKit
import Vision

private struct WordBox: Encodable { let text: String; let x, y, width, height: Double }
private struct OcrPayload: Encodable { let width, height: Int; let words: [WordBox] }
private struct CachedDisplay { let filter: SCContentFilter; let width, height: Int; let excludedOverlay: Bool }

private func isOpenDiveApp(_ app: SCRunningApplication, parentPid: pid_t) -> Bool {
    if parentPid > 1 && app.processID == parentPid { return true }
    return app.bundleIdentifier.lowercased().contains("opendive") || app.applicationName.lowercased().contains("opendive")
}

private func buildSelfExcludingFilter(_ d: SCDisplay, _ content: SCShareableContent) -> (SCContentFilter, Bool) {
    let ppid = getppid()
    var apps: [pid_t: SCRunningApplication] = [:]
    for app in content.applications where isOpenDiveApp(app, parentPid: ppid) { apps[app.processID] = app }
    var wins: [SCWindow] = []
    for win in content.windows {
        let match = (win.owningApplication.map { isOpenDiveApp($0, parentPid: ppid) } ?? false) || (win.title ?? "").lowercased().contains("opendive")
        if match { wins.append(win); if let owner = win.owningApplication { apps[owner.processID] = owner } }
    }
    if !apps.isEmpty { return (SCContentFilter(display: d, excludingApplications: Array(apps.values), exceptingWindows: []), true) }
    if !wins.isEmpty { return (SCContentFilter(display: d, excludingWindows: wins), true) }
    return (SCContentFilter(display: d, excludingWindows: []), false)
}

private func wordRanges(in text: String) -> [Range<String.Index>] {
    var ranges: [Range<String.Index>] = []
    var idx = text.startIndex
    while idx < text.endIndex {
        while idx < text.endIndex && text[idx].isWhitespace { idx = text.index(after: idx) }
        let start = idx
        while idx < text.endIndex && !text[idx].isWhitespace { idx = text.index(after: idx) }
        if start < idx { ranges.append(start..<idx) }
    }
    return ranges
}

private func toTopLeftWord(_ text: String, _ box: CGRect, _ dw: Double, _ dh: Double) -> WordBox {
    WordBox(text: text, x: max(0.0, Double(box.minX) * dw), y: max(0.0, (1.0 - Double(box.maxY)) * dh),
            width: max(0.0, Double(box.width) * dw), height: max(0.0, Double(box.height) * dh))
}

private func loadDisplay() async throws -> CachedDisplay {
    let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
    guard let d = content.displays.first else { throw NSError(domain: "od", code: 3, userInfo: [NSLocalizedDescriptionKey: "macos_no_display"]) }
    let (filter, excludedOverlay) = buildSelfExcludingFilter(d, content)
    return CachedDisplay(filter: filter, width: max(1, d.width), height: max(1, d.height), excludedOverlay: excludedOverlay)
}

private func runOcr(_ disp: CachedDisplay, maxWords: Int) async throws -> Data {
    let cfg = SCStreamConfiguration()
    cfg.width = disp.width; cfg.height = disp.height; cfg.showsCursor = false
    let image = try await SCScreenshotManager.captureImage(contentFilter: disp.filter, configuration: cfg)
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .fast; req.usesLanguageCorrection = false
    try VNImageRequestHandler(cgImage: image, options: [:]).perform([req])
    let (dw, dh) = (Double(disp.width), Double(disp.height))
    var words: [WordBox] = []
    for obs in req.results ?? [] where words.count < maxWords {
        guard let cand = obs.topCandidates(1).first else { continue }
        for r in wordRanges(in: cand.string) where words.count < maxWords {
            let rect = (try? cand.boundingBox(for: r))?.boundingBox ?? obs.boundingBox
            words.append(toTopLeftWord(String(cand.string[r]), rect, dw, dh))
        }
    }
    return try JSONEncoder().encode(OcrPayload(width: disp.width, height: disp.height, words: words))
}

private func writeFrame(_ status: UInt8, _ payload: Data) {
    var hdr = Data(capacity: 5); hdr.append(status)
    var lenBE = UInt32(payload.count).bigEndian
    withUnsafeBytes(of: &lenBE) { hdr.append(contentsOf: $0) }
    FileHandle.standardOutput.write(hdr)
    if !payload.isEmpty { FileHandle.standardOutput.write(payload) }
}

@main
struct OpenDiveMacOcr {
    static func main() async {
        let args = CommandLine.arguments
        if args.count > 1 && args[1] == "--serve" { await serve(); return }
        let maxWords = args.count > 1 ? min(2000, max(1, Int(args[1]) ?? 600)) : 600
        if !CGPreflightScreenCaptureAccess() { fputs("macos_screen_recording_permission_off\n", stderr); exit(2) }
        do { FileHandle.standardOutput.write(try await runOcr(try await loadDisplay(), maxWords: maxWords)) }
        catch { fputs("macos_vision_ocr_failed: \(error.localizedDescription)\n", stderr); exit(6) }
    }

    static func serve() async {
        var cached: CachedDisplay? = nil
        while let line = readLine(strippingNewline: true) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed == "quit" { break }
            if !CGPreflightScreenCaptureAccess() { cached = nil; writeFrame(0, Data("macos_screen_recording_permission_off".utf8)); continue }
            let maxWords = min(2000, max(1, Int(trimmed) ?? 600))
            do {
                let d = try await (cached != nil && cached!.excludedOverlay ? cached! : loadDisplay()); cached = d
                do { writeFrame(1, try await runOcr(d, maxWords: maxWords)) }
                catch { let r = try await loadDisplay(); cached = r; writeFrame(1, try await runOcr(r, maxWords: maxWords)) }
            } catch { cached = nil; writeFrame(0, Data("macos_vision_ocr_failed: \(error.localizedDescription)".utf8)) }
        }
    }
}
