import Foundation
import CoreAI
import STTCoreAI
import Synchronization
import Darwin

/// Same timing/memory scope as the larger Parakeet benchmark, for the hybrid model.
enum HybridBenchmark {
    static func run(model: String, audio: String, output: String, args: [String]) async throws {
        func option(_ name: String) -> String? {
            guard let i = args.firstIndex(of: name), i+1 < args.count else { return nil }; return args[i+1]
        }
        let bundle = try ParakeetHybridModelBundle(directory: URL(fileURLWithPath: model))
        let placementName = option("--decoder") ?? "auto"
        let placement = ParakeetDecoderPlacement(rawValue: placementName)
        guard let mode = ParakeetDecodingMode(rawValue: option("--decoding") ?? bundle.defaultDecodingMode.rawValue),
              placementName == "auto" || placement != nil,
              let chunkSeconds = Double(option("--chunk-seconds") ?? String(bundle.chunkSeconds)),
              chunkSeconds.isFinite, chunkSeconds >= 1, chunkSeconds <= bundle.maximumAudioSeconds,
              let batch = Int(option("--batch") ?? (placement == .cpu ? "32" : "128")),
              (1...(placement == .cpu ? 32 : 128)).contains(batch),
              let count = Int(option("--runs") ?? "3"), count > 0 else { throw GraniteError.invalidBundle("invalid hybrid benchmark options") }
        let reader = try STTAudioFileReader(url: URL(fileURLWithPath: audio))
        var samples: [Float] = []
        while let next = try reader.read() { samples += next }
        let size = Int((chunkSeconds*16000).rounded())
        let offsets = Array(stride(from: 0, to: samples.count, by: size))
        let chunks = offsets.map { Array(samples[$0..<min(samples.count,$0+size)]) }
        guard !chunks.isEmpty else { throw GraniteError.invalidBundle("empty benchmark audio") }
        if args.contains("--respecialize") {
            for name in bundle.modelNames { try STTModelCache.deleteEntries(for: bundle.directory.appendingPathComponent(name+".aimodel")) }
        }
        let profile = Mutex<[String:[Double]]>([:])
        let peak = Mutex<[String:UInt64]>(MemoryMetrics.snapshot())
        let sampler = Task.detached {
            while !Task.isCancelled {
                let values = MemoryMetrics.snapshot()
                peak.withLock { for (key,value) in values { $0[key] = max($0[key,default:0],value) } }
                try? await Task.sleep(for: .milliseconds(10))
            }
        }
        defer { sampler.cancel() }
        let diagnostics = option("--diagnostics").map { URL(fileURLWithPath: $0) }
        if let diagnostics { try FileManager.default.createDirectory(at: diagnostics, withIntermediateDirectories: true) }
        let observer: (@Sendable (String,[Float]) throws -> Void)?
        if diagnostics != nil || args.contains("--validate-intermediates") {
            observer = { name, values in
                guard values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
                if let diagnostics { try values.withUnsafeBytes { try Data($0).write(to: diagnostics.appendingPathComponent(name+".f32")) } }
            }
        } else { observer = nil }
        let start = ProcessInfo.processInfo.systemUptime
        let runtime = try ParakeetHybridTranscriber(bundle: bundle, mode: mode, decoderPlacement: placement,
            encoderConcurrency: option("--encoder-concurrency").flatMap(Int.init),
            preparationProgress: { print("Prepare \($0.asset) \($0.phase.rawValue) \($0.seconds)s") },
            stageTiming: { name, seconds in profile.withLock { $0[name,default:[]].append(seconds) } }, diagnosticOutput: observer)
        let initialization = ProcessInfo.processInfo.systemUptime-start
        let prepareStart = ProcessInfo.processInfo.systemUptime
        try await runtime.prepare()
        let prepare = ProcessInfo.processInfo.systemUptime-prepareStart
        let preparationStages = profile.withLock { $0 }
        print("Prepared \(mode.rawValue) in \(prepare)s")
        var expected: [[Int]] = []
        for chunk in chunks { expected.append(try await runtime.transcribe(pcm: chunk).tokenIDs) }
        if let delay = option("--trace-delay").flatMap(Double.init) { print("Trace ready pid \(getpid())"); try await Task.sleep(for: .seconds(delay)) }
        var runs: [[String:Any]] = []; var first: [[Int]]?
        for index in 0..<count {
            profile.withLock { $0 = [:] }; peak.withLock { $0 = MemoryMetrics.snapshot() }
            let start = ProcessInfo.processInfo.systemUptime
            var results: [GraniteTranscript] = []
            for offset in stride(from: 0, to: chunks.count, by: batch) {
                results += try await runtime.transcribeBatch(pcm: Array(chunks[offset..<min(chunks.count,offset+batch)]))
            }
            let seconds = ProcessInfo.processInfo.systemUptime-start
            let tokens = results.map(\.tokenIDs)
            if let first, tokens != first {
                let changed = tokens.indices.filter { tokens[$0] != first[$0] }
                throw GraniteError.invalidBundle("unstable hybrid output at chunks \(changed)")
            }; first = tokens
            let differences = tokens.indices.filter { tokens[$0] != expected[$0] }
            let memory = MemoryMetrics.snapshot()
            peak.withLock { for (key,value) in memory { $0[key] = max($0[key,default:0],value) } }
            runs.append(["inference_seconds":seconds,"rtfx":Double(samples.count)/16000/seconds,
                "text":results.map(\.text).joined(separator:" "),"token_ids":tokens,
                "different_from_separate_chunks":differences,
                "word_timings":try JSONSerialization.jsonObject(with: JSONEncoder().encode(results.map(\.wordTimings))),
                "token_timings":try JSONSerialization.jsonObject(with: JSONEncoder().encode(results.map(\.tokenTimings))),
                "stage_seconds":profile.withLock { $0 },"sampled_peak_bytes":peak.withLock { $0 }])
            print("Run \(index+1): \(seconds)s, \(Double(samples.count)/16000/seconds)x; separate differences \(differences)")
            if chunks.count < 3 { print(results.map(\.text).joined(separator:" ")) }
        }
        var evidence: [String:STTModelPlacement] = [:]
        for name in bundle.modelNames where name != "decoder_batch" || (mode == .tdt && placement != .cpu) {
            evidence[name] = STTModelCache.placement(for:bundle.directory.appendingPathComponent(name+".aimodel"),
                options:SpecializationOptions(preferredComputeUnitKind:name == "decoder_batch" && placement == .gpu ? .gpu : .neuralEngine))
        }
        let report: [String:Any] = ["repository":"nvidia/parakeet-tdt_ctc-110m","revision":bundle.revision,
            "mode":mode.rawValue,"precision":bundle.precision,"decoder_placement":placementName,
            "audio_seconds":Double(samples.count)/16000,"chunk_seconds":chunkSeconds,"frame_buckets":[bundle.frames],
            "host_initialization_seconds":initialization,"preparation_seconds":prepare,"preparation_stages":preparationStages,
            "timing_scope":"Prepared runtime; frontend, encoder, decoder and native timings included; audio reading and chunk planning excluded.",
            "memory_scope":"10 ms samples of simultaneous client plus attributed accelerator no-footprint memory; excludes unattributed driver/compiler memory.",
            "compiler_placement":try JSONSerialization.jsonObject(with:JSONEncoder().encode(evidence)),
            "chunks":zip(offsets,chunks).map { ["start_sample":$0.0,"sample_count":$0.1.count] },"runs":runs]
        try JSONSerialization.data(withJSONObject:report,options:[.prettyPrinted,.sortedKeys]).write(to:URL(fileURLWithPath:output))
    }
}
