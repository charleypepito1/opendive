// Copyright OpenDive Contributors — SPDX-License-Identifier: Apache-2.0
// Persistent Apple Neural Engine on-device streaming speech helper (SFSpeechRecognizer).
// Protocol: newline-delimited JSON on stdin/stdout; exits 0 immediately on stdin EOF.

import AVFoundation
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

final class SpeechWorker {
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

    private func sanitizeContextual(_ raw: Any?) -> [String] {
        guard let list = raw as? [Any] else { return [] }
        var out: [String] = []
        var seen = Set<String>()
        for item in list {
            guard let s = item as? String else { continue }
            let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            let key = trimmed.lowercased()
            if seen.insert(key).inserted {
                out.append(trimmed)
                if out.count >= 100 { break }
            }
        }
        return out
    }

    func handleLine(_ line: String) {
        guard let data = line.data(using: .utf8),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let cmd = obj["cmd"] as? String else { return }
        queue.async {
            switch cmd {
            case "set_context":
                self.defaultContextualStrings = self.sanitizeContextual(obj["contextual_strings"])
            case "start":
                let raw = (obj["locale"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                let phrases: [String]
                if let explicit = obj["contextual_strings"] {
                    phrases = self.sanitizeContextual(explicit)
                } else {
                    phrases = self.defaultContextualStrings
                }
                self.startSession(localeId: raw.isEmpty ? "en-US" : raw, contextualStrings: phrases)
            case "audio":
                let sr = (obj["sample_rate"] as? Double) ?? Double(obj["sample_rate"] as? Int ?? 16000)
                self.appendAudio(base64Pcm16: (obj["pcm16_b64"] as? String) ?? "", sampleRate: sr > 0 ? sr : 16000.0)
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
        if !contextualStrings.isEmpty {
            req.contextualStrings = Array(contextualStrings.prefix(100))
        }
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

    private func appendAudio(base64Pcm16: String, sampleRate: Double) {
        guard let req = request, let raw = Data(base64Encoded: base64Pcm16), raw.count >= 2 else { return }
        let count = raw.count / 2
        guard let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 1, interleaved: false),
              let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(count)),
              let dst = buf.floatChannelData?[0] else { return }
        buf.frameLength = AVAudioFrameCount(count)
        raw.withUnsafeBytes { ptr in
            let b = ptr.bindMemory(to: UInt8.self)
            for i in 0..<count {
                dst[i] = Float(Int16(bitPattern: UInt16(b[i * 2]) | (UInt16(b[i * 2 + 1]) << 8))) / 32768.0
            }
        }
        req.append(buf)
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

func resolveAuthorization() -> Bool {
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

let isAuthorized = resolveAuthorization()
let defaultRec = SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
emitJSON(["type": "ready", "authorized": isAuthorized, "on_device": defaultRec?.supportsOnDeviceRecognition ?? false, "locale": "en-US"])
let worker = SpeechWorker(authorized: isAuthorized)
DispatchQueue(label: "ai.opendive.apple-speech.stdin").async {
    while let line = readLine(strippingNewline: true) {
        let t = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if !t.isEmpty { worker.handleLine(t) }
    }
    worker.shutdownAndExit()
}
RunLoop.main.run()
