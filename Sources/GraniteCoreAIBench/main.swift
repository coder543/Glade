import AVFoundation
import CoreAI
import Foundation
import STTCoreAI
import Synchronization
import Darwin

func footprint() -> UInt64 {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &info) { pointer in
        pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return status == KERN_SUCCESS ? info.phys_footprint : 0
}

@main struct Benchmark {
    static func main() async {
        setbuf(stdout, nil)
        do { try await run() }
        catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(EXIT_FAILURE)
        }
    }

    static func run() async throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        func option(_ name: String) -> String? {
            guard let index = arguments.firstIndex(of: name), index + 1 < arguments.count else { return nil }
            return arguments[index + 1]
        }
        if arguments.contains("--clear-cache") {
            guard let path = option("--model") else { throw GraniteError.invalidBundle("missing --model") }
            let bundle = try GraniteModelBundle(directory: URL(fileURLWithPath: path))
            for name in GraniteModelBundle.componentNames {
                let url = bundle.directory.appendingPathComponent(name + ".aimodel")
                try AIModelCache.default.deleteEntries(for: url)
            }
            print("Removed this benchmark's compiled cache entries for \(path)")
            return
        }
        guard let audioPath = option("--audio") else {
            print("Usage: granite-coreai-bench --model BUNDLE --audio MONO_16K_WAV [--runs 3] [--output result.json] [--features-output features.f32]")
            return
        }
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: audioPath))
        guard file.processingFormat.channelCount == 1, file.processingFormat.sampleRate == 16000,
              file.length > 0, file.length <= Int64(UInt32.max),
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)) else {
            throw GraniteError.invalidBundle("benchmark requires nonempty mono 16 kHz audio")
        }
        try file.read(into: buffer)
        guard let channel = buffer.floatChannelData?[0] else { throw GraniteError.invalidBundle("unable to decode PCM") }
        let pcm = Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
        if let path = option("--features-output") {
            let features = try GraniteFeatures().extract(pcm)
            try features.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path)) }
            print("Wrote \(features.count) feature values")
            if option("--model") == nil { return }
        }
        guard let modelPath = option("--model") else { throw GraniteError.invalidBundle("missing --model") }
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
        let start = clock.now
        let bundle = try GraniteModelBundle(directory: URL(fileURLWithPath: modelPath))
        let diagnosticDirectory = option("--diagnostics").map { URL(fileURLWithPath: $0) }
        if let diagnosticDirectory {
            try FileManager.default.createDirectory(at: diagnosticDirectory, withIntermediateDirectories: true)
        }
        let observer: (@Sendable (String, String, [Float16]) throws -> Void)?
        if let directory = diagnosticDirectory {
            observer = { stage, output, values in
                try values.withUnsafeBytes {
                    try Data($0).write(to: directory.appendingPathComponent("\(stage)-\(output).f16"))
                }
            }
        } else { observer = nil }
        let transcriber = try GraniteTranscriber(bundle: bundle, diagnosticOutput: observer)
        try await transcriber.prepare()
        let load = seconds(start.duration(to: clock.now))
        let loadPeak = peak.withLock { $0 }
        peak.withLock { $0 = footprint() }
        print("Loaded in \(load)s")
        let warmup = try await transcriber.transcribe(pcm: pcm)
        print("Draft: \(warmup.draft)")
        let warmupPeak = peak.withLock { $0 }
        peak.withLock { $0 = footprint() }
        var times: [Double] = []
        var texts: [String] = []
        let thermalStart = ProcessInfo.processInfo.thermalState.rawValue
        let runs = max(1, Int(option("--runs") ?? "3") ?? 3)
        for run in 0..<runs {
            let start = clock.now
            let output = try await transcriber.transcribe(pcm: pcm)
            let elapsed = seconds(start.duration(to: clock.now))
            times.append(elapsed)
            texts.append(output.text)
            print("Run \(run + 1): \(elapsed)s — \(output.text)")
        }
        let report: [String: Any] = [
            "backend": "Core AI, prefer Neural Engine", "weight_precision": bundle.weightPrecision,
            "diagnostic_output_enabled": diagnosticDirectory != nil,
            "activation_precision": bundle.activationPrecision, "revision": GraniteModelBundle.revision,
            "audio": audioPath, "audio_seconds": Double(pcm.count) / 16000,
            "load_seconds": load, "inference_seconds": times, "texts": texts,
            "specialization_cache_rebuilds": await transcriber.specializationCacheRebuilds,
            "warmup_text": warmup.text, "warmup_draft": warmup.draft,
            "token_ids": warmup.tokenIDs,
            "peak_footprint_bytes": max(loadPeak, warmupPeak, peak.withLock { $0 }),
            "load_peak_footprint_bytes": loadPeak, "warmup_peak_footprint_bytes": warmupPeak,
            "inference_peak_footprint_bytes": peak.withLock { $0 },
            "memory_scope": "Process phys_footprint sampled every 20 ms, including loading; excludes external driver allocations",
            "os": ProcessInfo.processInfo.operatingSystemVersionString,
            "thermal_start": thermalStart,
            "thermal_end": ProcessInfo.processInfo.thermalState.rawValue
        ]
        let json = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        if let path = option("--output") { try json.write(to: URL(fileURLWithPath: path)) }
        print(String(decoding: json, as: UTF8.self))
    }

    static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }
}
