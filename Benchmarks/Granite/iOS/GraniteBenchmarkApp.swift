import AVFoundation
import Darwin
import Foundation
import STTCoreAI
import SwiftUI
import Synchronization

/// Explicitly launched hardware benchmark. This app is not an XCTest target,
/// does not open Lexeme's store, and never downloads models automatically.
@main
struct GraniteBenchmarkApp: App {
    @State private var status = "Waiting for --run-granite-benchmark."
    @State private var hasStarted = false

    var body: some Scene {
        WindowGroup {
            ScrollView {
                Text(status).font(.system(.body, design: .monospaced))
                    .textSelection(.enabled).padding()
            }
            .task {
                guard !hasStarted, ProcessInfo.processInfo.arguments.contains("--run-granite-benchmark") else { return }
                hasStarted = true
                let screenSleep = ScreenSleepService()
                screenSleep.setScreenSleepDisabled(true)
                defer { screenSleep.setScreenSleepDisabled(false) }
                status = "Preparing Granite…"
                do {
                    let result = try await Task.detached { try await DeviceBenchmark.run() }.value
                    status = result
                } catch {
                    status = error.localizedDescription
                    let root = URL.documentsDirectory
                    let data = try? JSONSerialization.data(withJSONObject: ["error": status], options: [.prettyPrinted])
                    try? data?.write(to: root.appendingPathComponent("benchmark-error.json"), options: .atomic)
                    print("Granite benchmark failed: \(status)")
                }
            }
        }
    }
}

private enum DeviceBenchmark {
    static func run() async throws -> String {
        let arguments = ProcessInfo.processInfo.arguments
        func option(_ key: String) -> String? {
            guard let index = arguments.firstIndex(of: key), index + 1 < arguments.count else { return nil }
            return arguments[index + 1]
        }
        guard let modelName = option("--model"), let audioName = option("--audio") else {
            throw GraniteError.invalidBundle("Pass --model and --audio relative to Documents.")
        }
        let root = URL.documentsDirectory
        let audio = root.appendingPathComponent(audioName)
        let file = try AVAudioFile(forReading: audio)
        guard file.processingFormat.channelCount == 1, file.processingFormat.sampleRate == 16000,
              file.length > 0, file.length <= Int64(UInt32.max),
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)) else {
            throw GraniteError.invalidBundle("Expected nonempty mono 16 kHz audio.")
        }
        try file.read(into: buffer)
        guard let channel = buffer.floatChannelData?[0] else { throw GraniteError.invalidBundle("Unable to read PCM.") }
        let pcm = Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
        let peak = Mutex<UInt64>(footprint())
        let sampler = Task.detached {
            while !Task.isCancelled {
                let value = footprint()
                peak.withLock { $0 = max($0, value) }
                try? await Task.sleep(for: .milliseconds(20))
            }
        }
        defer { sampler.cancel() }
        let clock = ContinuousClock()
        let loadStart = clock.now
        let bundle = try GraniteModelBundle(directory: root.appendingPathComponent(modelName))
        let runtime = try GraniteTranscriber(bundle: bundle)
        try await runtime.prepare()
        let load = seconds(loadStart.duration(to: clock.now))
        let loadPeak = peak.withLock { $0 }
        peak.withLock { $0 = footprint() }
        let warmup = try await runtime.transcribe(pcm: pcm)
        let warmupPeak = peak.withLock { $0 }
        peak.withLock { $0 = footprint() }
        let thermalStart = ProcessInfo.processInfo.thermalState.rawValue
        var times: [Double] = []
        var texts: [String] = []
        for _ in 0..<max(1, Int(option("--runs") ?? "3") ?? 3) {
            let start = clock.now
            let transcript = try await runtime.transcribe(pcm: pcm)
            let elapsed = seconds(start.duration(to: clock.now))
            times.append(elapsed)
            texts.append(transcript.text)
            print("Granite run: \(elapsed)s — \(transcript.text)")
        }
        let report: [String: Any] = [
            "backend": "Core AI, prefer Neural Engine", "model": modelName,
            "revision": GraniteModelBundle.revision, "os": ProcessInfo.processInfo.operatingSystemVersionString,
            "weight_precision": bundle.weightPrecision, "activation_precision": bundle.activationPrecision,
            "audio": audioName, "audio_seconds": Double(pcm.count) / 16000,
            "load_seconds": load, "inference_seconds": times, "texts": texts,
            "warmup_text": warmup.text, "warmup_draft": warmup.draft, "token_ids": warmup.tokenIDs,
            "specialization_cache_rebuilds": await runtime.specializationCacheRebuilds,
            "load_peak_footprint_bytes": loadPeak, "warmup_peak_footprint_bytes": warmupPeak,
            "inference_peak_footprint_bytes": peak.withLock { $0 },
            "memory_scope": "Process phys_footprint sampled every 20 ms; excludes external driver allocations",
            "thermal_start": thermalStart, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue
        ]
        let json = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        try json.write(to: root.appendingPathComponent(option("--output") ?? "benchmark-result.json"), options: .atomic)
        return String(decoding: json, as: UTF8.self)
    }

    static func seconds(_ value: Duration) -> Double {
        Double(value.components.seconds) + Double(value.components.attoseconds) / 1e18
    }

    static func footprint() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? info.phys_footprint : 0
    }
}
