import AVFoundation
import FluidAudio
import Foundation

private actor ReferenceSession {
    let english: StreamingNemotronAsrManager?
    let multilingual: StreamingNemotronMultilingualAsrManager?
    let language: String
    init(multilingual: Bool, language: String) {
        self.english = multilingual ? nil : StreamingNemotronAsrManager(requestedChunkSize: .ms1120)
        self.multilingual = multilingual ? StreamingNemotronMultilingualAsrManager() : nil
        self.language = language
    }
    func loadModels(from directory: URL) async throws {
        if let english { try await english.loadModels(from: directory) }
        if let multilingual { try await multilingual.loadModels(from: directory) }
    }
    func reset() async {
        if let english { await english.reset() }
        if let multilingual { await multilingual.reset(); await multilingual.setLanguage(language) }
    }
    func process(audioBuffer: sending AVAudioPCMBuffer) async throws {
        if let english { _ = try await english.process(audioBuffer: audioBuffer) }
        else if let multilingual { _ = try await multilingual.process(audioBuffer: audioBuffer) }
    }
    func getPartialTranscript() async -> String {
        if let english { return await english.getPartialTranscript() }
        return await multilingual!.getPartialTranscript()
    }
    func finish() async throws -> String {
        if let english { return try await english.finish() }
        return try await multilingual!.finish()
    }
    func cleanup() async {
        if let english { await english.cleanup() }
        if let multilingual { await multilingual.cleanup() }
    }
}

/// Black-box public streaming API benchmark. State persists between updates;
/// reset happens only between complete repetitions of the audio stream.
@main struct NemotronReferenceBenchmark {
    nonisolated static func makeBuffer(_ samples: [Float]) -> sending AVAudioPCMBuffer {
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000,
                                   channels: 1, interleaved: false)!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))!
        buffer.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer {
            buffer.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count)
        }
        return buffer
    }

    static func main() async throws {
        let args = CommandLine.arguments
        func option(_ name: String) -> String? {
            guard let index = args.firstIndex(of: name), index + 1 < args.count else { return nil }
            return args[index + 1]
        }
        guard let directory = option("--model"), let audio = option("--audio"),
              let output = option("--output") else {
            print("NemotronFluidReference --model DIRECTORY --audio WAV --output JSON [--runs 3] [--paced]")
            return
        }
        let runs = Int(option("--runs") ?? "3") ?? 3
        guard runs > 0 else { throw NSError(domain: "Positive run count required", code: 1) }
        let samples = try AudioConverter().resampleAudioFile(URL(filePath: audio))
        let chunk = 17920  // 1120 ms of new audio, exactly one selected update tier.
        var chunks: [[Float]] = []
        for start in stride(from: 0, to: samples.count, by: chunk) {
            let count = min(chunk, samples.count - start)
            chunks.append(Array(samples[start..<start + count]))
        }
        let multilingual = args.contains("--multilingual")
        let manager = ReferenceSession(multilingual: multilingual, language: option("--language") ?? "auto")
        let begin = ProcessInfo.processInfo.systemUptime
        try await manager.loadModels(from: URL(filePath: directory))
        let load = ProcessInfo.processInfo.systemUptime - begin
        print("Prepared FluidAudio Nemotron in \(load) seconds")
        fflush(stdout)
        var rows: [[String: Any]] = []
        var expected: String?
        for run in 0...runs {
            await manager.reset()
            let start = ProcessInfo.processInfo.systemUptime
            let thermal = ProcessInfo.processInfo.thermalState.rawValue
            var updates: [Double] = []
            var availableSamples = 0
            var changes = 0, last = ""
            for pcm in chunks {
                availableSamples += pcm.count
                if args.contains("--paced"), run > 0 {
                    let deadline = start + Double(availableSamples) / 16000
                    let remaining = deadline - ProcessInfo.processInfo.systemUptime
                    if remaining > 0 { try await Task.sleep(for: .seconds(remaining)) }
                }
                let buffer = makeBuffer(pcm)
                let step = ProcessInfo.processInfo.systemUptime
                _ = try await manager.process(audioBuffer: buffer)
                // The process return value is empty in this pinned revision;
                // use the public accessor to include live transcript delivery.
                let partial = await manager.getPartialTranscript()
                updates.append(ProcessInfo.processInfo.systemUptime - step)
                if partial != last { changes += 1; last = partial }
            }
            let finishStart = ProcessInfo.processInfo.systemUptime
            let text = try await manager.finish()
            let finish = ProcessInfo.processInfo.systemUptime - finishStart
            let elapsed = ProcessInfo.processInfo.systemUptime - start
            let work = updates.reduce(0, +) + finish
            guard expected == nil || expected == text else {
                throw NSError(domain: "Streaming reference transcript changed between runs", code: 2)
            }
            expected = text
            let sorted = updates.sorted()
            func percentile(_ fraction: Double) -> Double {
                sorted[min(sorted.count - 1, Int(Double(sorted.count - 1) * fraction))]
            }
            rows.append(["run": run, "warmup": run == 0, "text": text,
                         "wall_seconds": elapsed, "processing_seconds": work,
                         "update_seconds": updates, "finish_seconds": finish,
                         "median_update_seconds": percentile(0.5), "p95_update_seconds": percentile(0.95),
                         "maximum_update_seconds": sorted.last!, "partial_changes": changes,
                         "processing_rtfx": Double(samples.count) / 16000 / work,
                         "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue])
            print("Run \(run): \(work)s processing, median update \(percentile(0.5)*1000)ms, p95 \(percentile(0.95)*1000)ms")
            fflush(stdout)
        }
        await manager.cleanup()
        let report: [String: Any] = ["backend": "FluidAudio public streaming API",
            "library_revision": "5c51c5c93afff0d89594a2a93c3103e790ba648c",
            "model_revision": multilingual ? "1a41b75758b0337ff67db7d5408280aaaf23074e" : "e673531caa6d25ab7baf5a8c14c9b99ba1551838",
            "multilingual": multilingual, "language": option("--language") ?? "auto",
            "chunk_milliseconds": 1120, "sample_count": samples.count,
            "audio_seconds": Double(samples.count)/16000, "load_seconds": load,
            "paced": args.contains("--paced"), "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled,
            "scope": "Preloaded PCM; each public process call includes frontend, stateful encoder and RNNT decoding. End-of-stream finish measured separately. Reset only between recordings. Processing time excludes pacing sleeps.",
            "runs": rows]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(filePath: output), options: .atomic)
    }
}
