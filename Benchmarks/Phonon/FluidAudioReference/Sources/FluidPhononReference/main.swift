import AVFoundation
import FluidAudio
import Foundation
import Synchronization
import Darwin

@main struct ReferenceBenchmark {
    struct Chunk: Sendable {
        let start: Int
        let samples: [Float]
    }
    static func seconds(_ d: Duration) -> Double {
        Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
    }

    static func main() async throws {
        setbuf(stdout, nil)
        let arguments = CommandLine.arguments
        if arguments == [arguments[0], "--configuration"] {
            print(String(reflecting: ASRConfig.default))
            print("maxModelSamples: \(ASRConstants.maxModelSamples)")
            print("sampleRate: \(ASRConstants.sampleRate)")
            print("standardOverlapFrames: \(ASRConstants.standardOverlapFrames)")
            print("samplesPerEncoderFrame: \(ASRConstants.samplesPerEncoderFrame)")
            return
        }
        func option(_ name: String) -> String? {
            guard let i = arguments.firstIndex(of: name), i + 1 < arguments.count else { return nil }
            return arguments[i + 1]
        }
        guard arguments.count >= 5, let count = Int(arguments[3]), count > 0 else {
            throw NSError(domain: "Usage: FluidAudioReference MODEL_DIRECTORY AUDIO RUNS OUTPUT_JSON [--chunks PLAN --concurrency 4]", code: 1)
        }
        let model = URL(filePath: arguments[1]), audio = URL(filePath: arguments[2])
        let file = try AVAudioFile(forReading: audio)
        let duration = Double(file.length) / file.processingFormat.sampleRate
        var chunks: [Chunk] = []
        if let path = option("--chunks") {
            let samples = try AudioConverter().resampleAudioFile(audio)
            let lines = try String(contentsOfFile: path, encoding: .utf8).split(separator: "\n")
            var expectedStart = 0
            for line in lines {
                let fields = line.split(separator: " ").compactMap { Int($0) }
                guard fields.count == 2, fields[0] == expectedStart, fields[1] > 0,
                      fields[1] <= ASRConstants.maxModelSamples,
                      fields[0] + fields[1] <= samples.count else {
                    throw NSError(domain: "Chunk plan must cover contiguous audio with chunks <= 15 seconds", code: 2)
                }
                chunks.append(Chunk(start: fields[0], samples: Array(samples[fields[0]..<fields[0]+fields[1]])))
                expectedStart += fields[1]
            }
            guard expectedStart == samples.count else { throw NSError(domain: "Incomplete chunk plan", code: 3) }
        }
        let concurrency = chunks.isEmpty ? 1 : (Int(option("--concurrency") ?? "4") ?? 4)
        guard (1...4).contains(concurrency) else { throw NSError(domain: "Concurrency must be 1...4", code: 4) }
        var managers: [AsrManager] = []
        var drains: [Task<Void, Never>] = []
        let peak = Mutex<[String: UInt64]>(MemoryMetrics.snapshot())
        let sampler = Task.detached {
            while !Task.isCancelled {
                let memory = MemoryMetrics.snapshot()
                peak.withLock { peaks in
                    for (key, value) in memory { peaks[key] = max(peaks[key, default: 0], value) }
                }
                try? await Task.sleep(for: .milliseconds(20))
            }
        }
        defer { sampler.cancel() }
        let clock = ContinuousClock(), start = clock.now
        print("Loading FluidAudio Phonon-2")
        // Only public API calls: no implementation or converted model inspection.
        let loaded = try AsrModels.loadLocal(from: model, version: .phonon2)
        let decoderTiming = DecoderTiming()
        let profileDecoder = arguments.contains("--profile-decoder")
        let models = profileDecoder ? AsrModels(encoder: loaded.encoder, preprocessor: loaded.preprocessor,
            decoder: DecoderTimingModel(wrapping: loaded.decoder, name: "decoder", timing: decoderTiming),
            joint: DecoderTimingModel(wrapping: loaded.joint, name: "joint", timing: decoderTiming),
            ctcHead: loaded.ctcHead, configuration: loaded.configuration,
            vocabulary: loaded.vocabulary, version: loaded.version) : loaded
        let repair = !arguments.contains("--no-seam-repair")
        for _ in 0..<concurrency {
            let manager = AsrManager(config: .init(seamGapRepair: repair))
            try await manager.loadModels(models)
            managers.append(manager)
            let stream = await manager.transcriptionProgressStream
            drains.append(Task { do { for try await _ in stream {} } catch {} })
        }
        let load = seconds(start.duration(to: clock.now))
        let loadPeak = peak.withLock { $0 }
        print("Loaded in \(load)s")
        let pool = managers, inputs = chunks
        var rows: [[String: Any]] = []
        var expectedTexts: [String]?
        for run in 0...count {
            decoderTiming.reset()
            peak.withLock { $0 = MemoryMetrics.snapshot() }
            let thermal = ProcessInfo.processInfo.thermalState.rawValue
            let begin = clock.now
            let results: [(Int, String, Int)]
            if inputs.isEmpty {
                var state = try TdtDecoderState()
                let transcript = try await pool[0].transcribe(audio, decoderState: &state)
                results = [(0, transcript.text, transcript.tokenTimings?.count ?? 0)]
            } else {
                results = try await withThrowingTaskGroup(of: [(Int, String, Int)].self) { group in
                    for lane in 0..<concurrency {
                        group.addTask {
                            var values: [(Int, String, Int)] = []
                            for index in stride(from: lane, to: inputs.count, by: concurrency) {
                                var state = try TdtDecoderState()
                                let transcript = try await pool[lane].transcribe(inputs[index].samples, decoderState: &state)
                                values.append((index, transcript.text, transcript.tokenTimings?.count ?? 0))
                            }
                            return values
                        }
                    }
                    var values: [(Int, String, Int)] = []
                    for try await result in group { values += result }
                    return values.sorted { $0.0 < $1.0 }
                }
            }
            let elapsed = seconds(begin.duration(to: clock.now))
            let endMemory = MemoryMetrics.snapshot()
            peak.withLock { peaks in
                for (key, value) in endMemory { peaks[key] = max(peaks[key, default: 0], value) }
            }
            let texts = results.map { $0.1 }
            guard expectedTexts == nil || expectedTexts == texts else { throw NSError(domain: "Unstable reference transcript", code: 5) }
            expectedTexts = texts
            rows.append(["run": run, "warmup": run == 0, "seconds": elapsed,
                "rtfx": duration / elapsed, "text": texts.joined(separator: " "), "chunk_texts": texts,
                "token_count": results.reduce(0) { $0 + $1.2 },
                "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
                "sampled_peak_bytes": peak.withLock { $0 }, "end_memory_bytes": endMemory,
                "decoder_prediction_profile": decoderTiming.snapshot()])
            print("FluidAudio Phonon-2 run \(run): \(elapsed) s, \(duration / elapsed)x")
            fflush(stdout)
        }
        for drain in drains { drain.cancel() }
        for manager in managers { await manager.cleanup() }
        let report: [String: Any] = ["backend": "FluidAudio", "version": "phonon2",
            "revision": "ea63ac36fcadb8a6611d0f58a8e4a0e7dd4381e2", "configuration": repair ? "default" : "seamGapRepair=false",
            "decoder_profile_enabled": profileDecoder,
            "mode": chunks.isEmpty ? "default_file_api" : "identical_independent_chunks",
            "timing_scope": chunks.isEmpty ? "File API, including reading and internal chunk handling" : "Prepared runtime, preloaded identical PCM chunks; all inference and text assembly included",
            "chunk_concurrency": concurrency,
            "public_maximum_samples": ASRConstants.maxModelSamples,
            "public_standard_overlap_frames": ASRConstants.standardOverlapFrames,
            "chunks": chunks.map { ["start_sample": $0.start, "sample_count": $0.samples.count] },
            "audio": audio.path, "audio_seconds": duration, "load_seconds": load,
            "load_sampled_peak_bytes": loadPeak,
            "memory_scope": "Public task_vm_info ledgers sampled every 20 ms; simultaneous physical footprint plus neural and graphics no-footprint. Excludes unattributed driver/system memory; do not add per-field peaks.",
            "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled, "runs": rows]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(filePath: arguments[4]), options: .atomic)
    }
}
