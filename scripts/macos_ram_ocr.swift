// OpenDive macOS 100% RAM-only ScreenCaptureKit + Apple Vision OCR helper.
// Captures the primary display into an in-memory CGImage, runs VNRecognizeTextRequest
// strictly in RAM (zero temporary files on disk), and writes top-left logical JSON to stdout.

import CoreGraphics
import Foundation
import ScreenCaptureKit
import Vision

private struct WordBox: Encodable {
    let text: String
    let x: Double
    let y: Double
    let width: Double
    let height: Double
}

private struct OcrPayload: Encodable {
    let width: Int
    let height: Int
    let words: [WordBox]
}

private func wordRanges(in text: String) -> [Range<String.Index>] {
    var ranges: [Range<String.Index>] = []
    var idx = text.startIndex
    while idx < text.endIndex {
        while idx < text.endIndex && text[idx].isWhitespace {
            idx = text.index(after: idx)
        }
        let start = idx
        while idx < text.endIndex && !text[idx].isWhitespace {
            idx = text.index(after: idx)
        }
        if start < idx {
            ranges.append(start..<idx)
        }
    }
    return ranges
}

private func toTopLeftWord(text: String, box: CGRect, displayW: Double, displayH: Double) -> WordBox {
    WordBox(
        text: text,
        x: max(0.0, Double(box.minX) * displayW),
        y: max(0.0, (1.0 - Double(box.maxY)) * displayH),
        width: max(0.0, Double(box.width) * displayW),
        height: max(0.0, Double(box.height) * displayH)
    )
}

@main
struct OpenDiveMacOcr {
    static func main() async {
        let args = CommandLine.arguments
        let maxWords = args.count > 1 ? min(2000, max(1, Int(args[1]) ?? 600)) : 600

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
            let displayW = max(1, display.width)
            let displayH = max(1, display.height)
            let filter = SCContentFilter(display: display, excludingWindows: [])
            let cfg = SCStreamConfiguration()
            cfg.width = displayW
            cfg.height = displayH
            cfg.showsCursor = false

            let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg)
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .fast
            request.usesLanguageCorrection = false

            let handler = VNImageRequestHandler(cgImage: image, options: [:])
            try handler.perform([request])

            let dw = Double(displayW)
            let dh = Double(displayH)
            var words: [WordBox] = []
            for obs in request.results ?? [] {
                if words.count >= maxWords { break }
                guard let candidate = obs.topCandidates(1).first else { continue }
                let fullText = candidate.string
                let ranges = wordRanges(in: fullText)
                if ranges.isEmpty { continue }
                for range in ranges {
                    if words.count >= maxWords { break }
                    let token = String(fullText[range])
                    let rect = (try? candidate.boundingBox(for: range))?.boundingBox ?? obs.boundingBox
                    words.append(toTopLeftWord(text: token, box: rect, displayW: dw, displayH: dh))
                }
            }

            let payload = OcrPayload(width: displayW, height: displayH, words: words)
            let jsonData = try JSONEncoder().encode(payload)
            FileHandle.standardOutput.write(jsonData)
        } catch {
            fputs("macos_vision_ocr_failed: \(error.localizedDescription)\n", stderr)
            exit(6)
        }
    }
}
