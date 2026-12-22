// Copyright OpenDive Contributors - SPDX-License-Identifier: Apache-2.0
// Persistent Apple Neural Engine on-device streaming speech helper.
// Uses macOS 26+ SpeechAnalyzer/SpeechTranscriber (zero Speech TCC prompt, true streaming)
// with automatic fallback to legacy SFSpeechRecognizer on macOS 14-15.
// Protocol: newline-delimited JSON on stdin/stdout; exits 0 immediately on stdin EOF.

@preconcurrency import AVFoundation
import Foundation
import Speech

let emitQueue = DispatchQueue(label: "ai.opendive.apple-speech.emit")

func emitJSON(_ payload: [String: Any]) {
    emitQueue.sync {
        guard var data = try? JSONSerialization.data(withJSONObject: payload) else { return }
        data.append(0x0A)
        FileHandle.standardOutput.write(data)
    }
}

func sanitizeContextual(_ raw: Any?) -> [String] {
    guard let list = raw as? [Any] else { return [] }
    var out: [String] = []
    var seen = Set<String>()
    for item in list {
        guard let s = item as? String else { continue }
        let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { continue }
        if seen.insert(trimmed.lowercased()).inserted {
            out.append(trimmed)
            if out.count >= 100 { break }
        }
    }
    return out
}

func decodePcm16Buffer(base64Pcm16: String, sampleRate: Double) -> AVAudioPCMBuffer? {
    guard let raw = Data(base64Encoded: base64Pcm16), raw.count >= 2 else { return nil }
    let count = raw.count / 2
    guard let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 1, interleaved: false),
          let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(count)),
          let dst = buf.floatChannelData?[0] else { return nil }
    buf.frameLength = AVAudioFrameCount(count)
    raw.withUnsafeBytes { ptr in
        let b = ptr.bindMemory(to: UInt8.self)
        for i in 0..<count {
            dst[i] = Float(Int16(bitPattern: UInt16(b[i * 2]) | (UInt16(b[i * 2 + 1]) << 8))) / 32768.0
        }
    }
    return buf
}

func decodeNativeInt16Buffer(base64Pcm16: String, sampleRate: Double) -> AVAudioPCMBuffer? {
    guard let raw = Data(base64Encoded: base64Pcm16), raw.count >= 2 else { return nil }
    let count = raw.count / 2
    guard let fmt = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: sampleRate, channels: 1, interleaved: false),
          let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(count)),
          let dst = buf.int16ChannelData?[0] else { return nil }
    buf.frameLength = AVAudioFrameCount(count)
    raw.withUnsafeBytes { ptr in
        let b = ptr.bindMemory(to: UInt8.self)
        for i in 0..<count {
            dst[i] = Int16(bitPattern: UInt16(b[i * 2]) | (UInt16(b[i * 2 + 1]) << 8))
        }
    }
    return buf
}

func joinTranscriptPiece(_ base: String, _ piece: String) -> String {
    if base.isEmpty { return piece }
    if piece.isEmpty { return base }
    let baseEndsSpace = base.last?.isWhitespace ?? false
    let pieceStartsSpace = piece.first?.isWhitespace ?? false
    let pieceStartsPunct = piece.first.map { ".,!?;:'\"".contains($0) } ?? false
    if baseEndsSpace || pieceStartsSpace || pieceStartsPunct {
        return base + piece
    }
    return base + " " + piece
}

protocol SpeechWorkerProtocol: AnyObject {
    func handleLine(_ line: String)
    func shutdownAndExit() -> Never
}

// MARK: - macOS 26+ SpeechAnalyzer (Apple Neural Engine, zero Speech TCC, true streaming)

@available(macOS 26.0, *)
final class SpeechAnalyzerWorker: SpeechWorkerProtocol, @unchecked Sendable {
    private let queue = DispatchQueue(label: "ai.opendive.apple-speech.analyzer")
    private let installedLocales: [Locale]
    private let defaultLocale: Locale
    private let targetFormat: AVAudioFormat
    private var defaultContextualStrings: [String] = []

    private var sessionGen: UInt64 = 0
    private var analyzer: SpeechAnalyzer?
    private var inputBuilder: AsyncStream<AnalyzerInput>.Continuation?
    private var converter: AVAudioConverter?
    private var converterSrcRate: Double = 0
    private var sessionTask: Task<Void, Never>?
    private var finalizedText = ""
    private var volatileText = ""
    private var lastEmittedPartial = ""
    private var pendingFinalizeId: String?
    private var finalizeStartNs: UInt64 = 0
    private var finalizeTimer: DispatchWorkItem?

    init(installedLocales: [Locale], defaultLocale: Locale, targetFormat: AVAudioFormat) {
        self.installedLocales = installedLocales
        self.defaultLocale = defaultLocale
        self.targetFormat = targetFormat
    }

    private func resolveLocale(_ requested: String) -> Locale {
        let norm = requested.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "-", with: "_").lowercased()
        if !norm.isEmpty {
            if let exact = installedLocales.first(where: { $0.identifier.replacingOccurrences(of: "-", with: "_").lowercased() == norm }) {
                return exact
            }
            let langPrefix = norm.split(separator: "_").first.map(String.init) ?? norm
            if let sameLang = installedLocales.first(where: { $0.identifier.replacingOccurrences(of: "-", with: "_").lowercased().hasPrefix(langPrefix + "_") || $0.identifier.lowercased() == langPrefix }) {
                return sameLang
            }
        }
        return defaultLocale
    }

    func handleLine(_ line: String) {
        guard let data = line.data(using: .utf8),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let cmd = obj["cmd"] as? String else { return }
        queue.async {
            switch cmd {
            case "set_context":
                self.defaultContextualStrings = sanitizeContextual(obj["contextual_strings"])
            case "start":
                let raw = (obj["locale"] as? String) ?? ""
                let phrases = obj["contextual_strings"] != nil ? sanitizeContextual(obj["contextual_strings"]) : self.defaultContextualStrings
                self.startSession(localeId: raw, contextualStrings: phrases)
            case "audio":
                let sr = (obj["sample_rate"] as? Double) ?? Double(obj["sample_rate"] as? Int ?? 16000)
                self.appendAudio(base64Pcm16: (obj["pcm16_b64"] as? String) ?? "", sampleRate: sr > 0 ? sr : 16000.0)
            case "finalize":
                self.finalizeSession(id: (obj["id"] as? String) ?? "")
            case "cancel":
                self.cancelSession()
            default:
                break
            }
        }
    }

    func shutdownAndExit() -> Never {
        queue.sync { self.cancelSession() }
        exit(0)
    }

    private func currentCombinedText() -> String {
        joinTranscriptPiece(finalizedText, volatileText).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func cancelSession() {
        sessionGen &+= 1
        finalizeTimer?.cancel(); finalizeTimer = nil; pendingFinalizeId = nil
        inputBuilder?.finish(); inputBuilder = nil
        sessionTask?.cancel(); sessionTask = nil
        if let activeAnalyzer = analyzer {
            analyzer = nil
            Task.detached { await activeAnalyzer.cancelAndFinishNow() }
        }
        converter = nil; converterSrcRate = 0
        finalizedText = ""; volatileText = ""; lastEmittedPartial = ""
    }

    private func startSession(localeId: String, contextualStrings: [String]) {
        cancelSession()
        let locale = resolveLocale(localeId)
        // Full accuracy neural decoder (omit .fastResults draft mode which degrades accented speech).
        let transcriber = SpeechTranscriber(
            locale: locale,
            transcriptionOptions: [],
            reportingOptions: [.volatileResults],
            attributeOptions: []
        )
        let newAnalyzer = SpeechAnalyzer(modules: [transcriber])
        let (inputSeq, builder) = AsyncStream<AnalyzerInput>.makeStream()
        analyzer = newAnalyzer
        inputBuilder = builder
        let gen = sessionGen
        let phrases = Array(contextualStrings.prefix(100))

        sessionTask = Task.detached(priority: .userInitiated) { [weak self] in
            if !phrases.isEmpty {
                let ctx = AnalysisContext()
                ctx.contextualStrings[.general] = phrases
                _ = try? await newAnalyzer.setContext(ctx)
            }
            let readerTask = Task {
                do {
                    for try await res in transcriber.results {
                        let piece = String(res.text.characters)
                        let isFinal = res.isFinal
                        self?.queue.async {
                            guard let self, self.sessionGen == gen else { return }
                            if isFinal {
                                self.finalizedText = joinTranscriptPiece(self.finalizedText, piece)
                                self.volatileText = ""
                            } else {
                                self.volatileText = piece
                            }
                            let combined = self.currentCombinedText()
                            if !combined.isEmpty && combined != self.lastEmittedPartial {
                                self.lastEmittedPartial = combined
                                emitJSON(["type": "partial", "text": combined])
                            }
                        }
                    }
                } catch {}
            }
            do {
                try await newAnalyzer.start(inputSequence: inputSeq)
                try await newAnalyzer.finalizeAndFinishThroughEndOfInput()
            } catch {}
            _ = await readerTask.value
            self?.queue.async {
                guard let self, self.sessionGen == gen else { return }
                self.resolvePendingFinalize(text: self.currentCombinedText())
            }
        }
    }

    private func appendAudio(base64Pcm16: String, sampleRate: Double) {
        guard let builder = inputBuilder else { return }
        if targetFormat.commonFormat == .pcmFormatInt16 && targetFormat.channelCount == 1 && abs(targetFormat.sampleRate - sampleRate) < 1.0 {
            if let nativeBuf = decodeNativeInt16Buffer(base64Pcm16: base64Pcm16, sampleRate: sampleRate) {
                builder.yield(AnalyzerInput(buffer: nativeBuf))
            }
            return
        }
        guard let srcBuf = decodePcm16Buffer(base64Pcm16: base64Pcm16, sampleRate: sampleRate) else { return }
        if srcBuf.format == targetFormat {
            builder.yield(AnalyzerInput(buffer: srcBuf))
            return
        }
        if converter == nil || converterSrcRate != sampleRate {
            converter = AVAudioConverter(from: srcBuf.format, to: targetFormat)
            converterSrcRate = sampleRate
        }
        guard let conv = converter else { return }
        let ratio = targetFormat.sampleRate / sampleRate
        let outCap = AVAudioFrameCount(Double(srcBuf.frameLength) * ratio) + 64
        guard let dstBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCap) else { return }
        var convErr: NSError?
        var consumed = false
        conv.convert(to: dstBuf, error: &convErr) { _, outStatus in
            if consumed { outStatus.pointee = .noDataNow; return nil }
            consumed = true
            outStatus.pointee = .haveData
            return srcBuf
        }
        if dstBuf.frameLength > 0 {
            builder.yield(AnalyzerInput(buffer: dstBuf))
        }
    }

    private func finalizeSession(id: String) {
        let now = DispatchTime.now().uptimeNanoseconds
        guard analyzer != nil, let builder = inputBuilder else {
            emitJSON(["type": "final", "id": id, "text": currentCombinedText(), "latency_ms": 0.0])
            cancelSession()
            return
        }
        pendingFinalizeId = id
        finalizeStartNs = now
        inputBuilder = nil
        builder.finish()

        let gen = sessionGen
        let timer = DispatchWorkItem { [weak self] in
            guard let self, self.sessionGen == gen, self.pendingFinalizeId == id else { return }
            self.resolvePendingFinalize(text: self.currentCombinedText())
        }
        finalizeTimer = timer
        queue.asyncAfter(deadline: .now() + 1.4, execute: timer)
    }

    private func resolvePendingFinalize(text: String) {
        guard let id = pendingFinalizeId else { return }
        pendingFinalizeId = nil
        finalizeTimer?.cancel(); finalizeTimer = nil
        let ms = Double(DispatchTime.now().uptimeNanoseconds - finalizeStartNs) / 1_000_000.0
        emitJSON(["type": "final", "id": id, "text": text, "latency_ms": (ms * 100.0).rounded() / 100.0])
        cancelSession()
    }
}

// MARK: - Legacy macOS 14-15 Fallback (SFSpeechRecognizer)

final class LegacySpeechWorker: SpeechWorkerProtocol {
    private let queue = DispatchQueue(label: "ai.opendive.apple-speech.state")
    private let authorized: Bool
    private var recognizer: SFSpeechRecognizer?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var sessionGen: UInt64 = 0
    private var latestPartial = ""
    private var finalText: String?
    private var taskFinished = false
    private var pendingFinalizeId: String?
    private var finalizeStartNs: UInt64 = 0
    private var finalizeTimer: DispatchWorkItem?
    private var defaultContextualStrings: [String] = []

    init(authorized: Bool) { self.authorized = authorized }

    func handleLine(_ line: String) {
        guard let data = line.data(using: .utf8),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let cmd = obj["cmd"] as? String else { return }
        queue.async {
            switch cmd {
            case "set_context":
                self.defaultContextualStrings = sanitizeContextual(obj["contextual_strings"])
            case "start":
                let raw = (obj["locale"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                let phrases = obj["contextual_strings"] != nil ? sanitizeContextual(obj["contextual_strings"]) : self.defaultContextualStrings
                self.startSession(localeId: raw.isEmpty ? "en-US" : raw, contextualStrings: phrases)
            case "audio":
                let sr = (obj["sample_rate"] as? Double) ?? Double(obj["sample_rate"] as? Int ?? 16000)
                if let req = self.request, let buf = decodePcm16Buffer(base64Pcm16: (obj["pcm16_b64"] as? String) ?? "", sampleRate: sr > 0 ? sr : 16000.0) {
                    req.append(buf)
                }
            case "finalize": self.finalizeSession(id: (obj["id"] as? String) ?? "")
            case "cancel": self.cancelSession()
            default: break
            }
        }
    }

    func shutdownAndExit() -> Never { queue.sync { self.cancelSession() }; exit(0) }

    private func cancelSession() {
        sessionGen &+= 1
        finalizeTimer?.cancel(); finalizeTimer = nil; pendingFinalizeId = nil
        request?.endAudio(); request = nil; task?.cancel(); task = nil
        latestPartial = ""; finalText = nil; taskFinished = false
    }

    private func startSession(localeId: String, contextualStrings: [String]) {
        cancelSession()
        guard authorized else { return }
        let rec = SFSpeechRecognizer(locale: Locale(identifier: localeId)) ?? SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
        guard let rec, rec.isAvailable else { return }
        let req = SFSpeechAudioBufferRecognitionRequest()
        req.shouldReportPartialResults = true
        req.requiresOnDeviceRecognition = rec.supportsOnDeviceRecognition
        req.taskHint = .dictation
        if !contextualStrings.isEmpty { req.contextualStrings = Array(contextualStrings.prefix(100)) }
        recognizer = rec; request = req; let gen = sessionGen
        task = rec.recognitionTask(with: req) { [weak self] result, error in
            self?.queue.async {
                guard let self, self.sessionGen == gen else { return }
                if let result {
                    let text = result.bestTranscription.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !text.isEmpty && text != self.latestPartial { self.latestPartial = text; emitJSON(["type": "partial", "text": text]) }
                    if result.isFinal {
                        self.taskFinished = true
                        self.finalText = text.isEmpty ? self.latestPartial : text
                        self.resolvePendingFinalize(text: self.finalText ?? self.latestPartial)
                    }
                } else if error != nil {
                    self.taskFinished = true; self.resolvePendingFinalize(text: self.finalText ?? self.latestPartial)
                }
            }
        }
    }

    private func finalizeSession(id: String) {
        let now = DispatchTime.now().uptimeNanoseconds
        request?.endAudio()
        if task == nil || taskFinished {
            emitJSON(["type": "final", "id": id, "text": finalText ?? latestPartial, "latency_ms": 0.0])
            cancelSession(); return
        }
        pendingFinalizeId = id; finalizeStartNs = now
        let gen = sessionGen
        let timer = DispatchWorkItem { [weak self] in
            guard let self, self.sessionGen == gen, self.pendingFinalizeId == id else { return }
            self.resolvePendingFinalize(text: self.finalText ?? self.latestPartial)
        }
        finalizeTimer = timer
        queue.asyncAfter(deadline: .now() + 1.8, execute: timer)
    }

    private func resolvePendingFinalize(text: String) {
        guard let id = pendingFinalizeId else { return }
        pendingFinalizeId = nil; finalizeTimer?.cancel(); finalizeTimer = nil
        let ms = Double(DispatchTime.now().uptimeNanoseconds - finalizeStartNs) / 1_000_000.0
        emitJSON(["type": "final", "id": id, "text": text, "latency_ms": (ms * 100.0).rounded() / 100.0])
        cancelSession()
    }
}

// MARK: - Bootstrap

func resolveLegacyAuthorization() -> Bool {
    let status = SFSpeechRecognizer.authorizationStatus()
    if status == .authorized { return true }
    if ProcessInfo.processInfo.environment["OPENDIVE_APPLE_SPEECH_NO_PROMPT"] == "1" { return false }
    guard status == .notDetermined,
          Bundle.main.object(forInfoDictionaryKey: "NSSpeechRecognitionUsageDescription") != nil else { return false }
    let sem = DispatchSemaphore(value: 0)
    var granted = false
    SFSpeechRecognizer.requestAuthorization { s in granted = (s == .authorized); sem.signal() }
    _ = sem.wait(timeout: .now() + 15.0)
    return granted
}

func bootstrapWorker() -> SpeechWorkerProtocol {
    let forceLegacy = ProcessInfo.processInfo.environment["OPENDIVE_APPLE_SPEECH_LEGACY"] == "1"
    if !forceLegacy, #available(macOS 26.0, *) {
        let sem = DispatchSemaphore(value: 0)
        var resolved: (SpeechAnalyzerWorker, String)?
        Task.detached {
            if SpeechTranscriber.isAvailable {
                let installed = await SpeechTranscriber.installedLocales
                if !installed.isEmpty {
                    let preferred = installed.first(where: { $0.identifier == "en_CA" })
                        ?? installed.first(where: { $0.identifier == "en_US" })
                        ?? installed.first(where: { $0.identifier.hasPrefix("en") })
                        ?? installed[0]
                    let probe = SpeechTranscriber(
                        locale: preferred,
                        transcriptionOptions: [],
                        reportingOptions: [.volatileResults],
                        attributeOptions: []
                    )
                    if let bestFmt = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [probe]) {
                        let worker = SpeechAnalyzerWorker(installedLocales: installed, defaultLocale: preferred, targetFormat: bestFmt)
                        resolved = (worker, preferred.identifier.replacingOccurrences(of: "_", with: "-"))
                    }
                }
            }
            sem.signal()
        }
        _ = sem.wait(timeout: .now() + 3.0)
        if let (worker, locStr) = resolved {
            emitJSON(["type": "ready", "authorized": true, "on_device": true, "locale": locStr, "engine": "speech_analyzer"])
            return worker
        }
    }

    let isAuthorized = resolveLegacyAuthorization()
    let defaultRec = SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
    emitJSON(["type": "ready", "authorized": isAuthorized, "on_device": defaultRec?.supportsOnDeviceRecognition ?? false, "locale": "en-US", "engine": "sf_speech_recognizer"])
    return LegacySpeechWorker(authorized: isAuthorized)
}

let worker = bootstrapWorker()
DispatchQueue(label: "ai.opendive.apple-speech.stdin").async {
    while let line = readLine(strippingNewline: true) {
        let t = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if !t.isEmpty { worker.handleLine(t) }
    }
    worker.shutdownAndExit()
}
RunLoop.main.run()
