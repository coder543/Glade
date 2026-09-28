import CoreAI
import Darwin
import Foundation
import STTCoreAI
import Synchronization

@main struct NemotronBenchmark {
    static func main() async {
        setbuf(stdout, nil)
        do { try await run() }
        catch {
            if let error = error as? CoreAI.AssetError { print("AssetError", error.kind, error.debugMessage ?? "<none>") }
            FileHandle.standardError.write(Data("\(error)\n".utf8)); exit(1)
        }
    }

    static func run() async throws {
        let args = CommandLine.arguments
        func option(_ name: String) -> String? {
            guard let i = args.firstIndex(of: name), i+1 < args.count else { return nil }
            return args[i+1]
        }
        guard let model = option("--model"), let audio = option("--audio"), let output = option("--output") else {
            print("nemotron-coreai-bench --model BUNDLE --audio WAV --output JSON [--runs 3] [--paced] [--diagnostics DIRECTORY]")
            return
        }
        let runs = Int(option("--runs") ?? "3") ?? 3
        guard runs > 0 else { throw GraniteError.invalidBundle("positive run count required") }
        let reader = try STTAudioFileReader(url: URL(filePath: audio))
        var samples: [Float] = []
        while let pcm = try reader.read() { samples.append(contentsOf: pcm) }
        let chunkSamples = Int(option("--update-samples") ?? "17920") ?? 17920
        guard chunkSamples > 0 else { throw GraniteError.invalidBundle("positive update size required") }
        let chunks = stride(from: 0, to: samples.count, by: chunkSamples).map {
            Array(samples[$0..<min(samples.count, $0+chunkSamples)])
        }
        let bundle = try NemotronModelBundle(directory: URL(filePath: model))
        let reuseOutputs = !args.contains("--allocate-outputs")
        let profile = Mutex<[String: [Double]]>([:])
        let diagnostics = option("--diagnostics").map { URL(filePath: $0) }
        let collecting = Mutex(true)
        if let diagnostics {
            guard !FileManager.default.fileExists(atPath: diagnostics.path) else {
                throw GraniteError.invalidBundle("diagnostics directory already exists")
            }
            try FileManager.default.createDirectory(at: diagnostics, withIntermediateDirectories: true)
        }
        let observer: (@Sendable (String, [Float]) throws -> Void)?
        if let diagnostics {
            observer = { name, values in
                guard collecting.withLock({ $0 }) else { return }
                let url = diagnostics.appendingPathComponent(name+".f32")
                if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
                let file = try FileHandle(forWritingTo: url)
                defer { try? file.close() }
                try file.seekToEnd()
                try values.withUnsafeBytes { try file.write(contentsOf: Data($0)) }
            }
        } else { observer = nil }
        let runtime = try NemotronStreamingTranscriber(bundle: bundle,
            language: option("--language") ?? "auto",
            decoderJointBatchSize: option("--joint-batch-size").flatMap(Int.init),
            reuseOutputs: reuseOutputs,
            stageTiming: { name, seconds in profile.withLock { $0[name, default: []].append(seconds) } },
            diagnosticOutput: observer)
        let prepareStart = ProcessInfo.processInfo.systemUptime
        try await runtime.prepare()
        let prepare = ProcessInfo.processInfo.systemUptime-prepareStart
        print("Prepared", prepare)
        let preparationProfile = profile.withLock { $0 }
        var rows: [[String: Any]] = [], expected: [Int]?
        for run in 0...runs {
            if run == 1, let delay = option("--trace-delay").flatMap(Double.init) {
                print("Trace ready pid \(getpid())")
                try await Task.sleep(for: .seconds(delay))
            }
            try await runtime.reset()
            profile.withLock { $0.removeAll() }
            let start = ProcessInfo.processInfo.systemUptime, thermal = ProcessInfo.processInfo.thermalState.rawValue
            var times: [Double] = [], received = 0, changes = 0, previous = ""
            for chunk in chunks {
                received += chunk.count
                if args.contains("--paced") && run > 0 {
                    let remaining = start+Double(received)/16000-ProcessInfo.processInfo.systemUptime
                    if remaining > 0 { try await Task.sleep(for: .seconds(remaining)) }
                }
                let step = ProcessInfo.processInfo.systemUptime
                let partial = try await runtime.process(pcm: chunk)
                times.append(ProcessInfo.processInfo.systemUptime-step)
                if partial.text != previous { changes += 1; previous = partial.text }
            }
            let finishStart = ProcessInfo.processInfo.systemUptime
            let result = try await runtime.finish()
            let finish = ProcessInfo.processInfo.systemUptime-finishStart
            let wall = ProcessInfo.processInfo.systemUptime-start
            collecting.withLock { $0 = false }
            guard expected == nil || expected == result.tokenIDs else {
                throw GraniteError.invalidBundle("Nemotron tokens changed between identical streams")
            }
            expected = result.tokenIDs
            let sorted = times.sorted(), seconds = times.reduce(0,+)+finish
            func percentile(_ fraction: Double) -> Double { sorted[min(sorted.count-1, Int(Double(sorted.count-1)*fraction))] }
            rows.append(["run": run, "warmup": run == 0, "text": result.text, "token_ids": result.tokenIDs,
                "token_frames": result.tokenFrames, "encoder_updates": result.encoderUpdates,
                "samples_received": result.samplesReceived, "wall_seconds": wall,
                "processing_seconds": seconds, "processing_rtfx": Double(samples.count)/16000/seconds,
                "update_seconds": times, "finish_seconds": finish,
                "median_update_seconds": percentile(0.5), "p95_update_seconds": percentile(0.95),
                "maximum_update_seconds": sorted.last!, "partial_changes": changes,
                "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
                "stages": profile.withLock { $0 }, "memory": MemoryMetrics.snapshot()])
            print("Run", run, "processing", seconds, "median ms", percentile(0.5)*1000,
                  "p95 ms", percentile(0.95)*1000, "encoder updates", result.encoderUpdates)
        }
        let report: [String: Any] = ["backend": bundle.usesANEDecoder ? "Core AI ANE preference, encoder and RNNT" : "Core AI ANE preference + Accelerate RNNT",
            "repository": bundle.repository, "revision": bundle.revision, "chunk_milliseconds": bundle.chunkMilliseconds,
            "delivery_samples": chunkSamples, "sample_count": samples.count, "audio_seconds": Double(samples.count)/16000,
            "reuse_outputs": reuseOutputs,
            "language": option("--language") ?? "auto",
            "joint_batch_size_override": option("--joint-batch-size") ?? "bundle default",
            "load_seconds": prepare, "preparation_stages": preparationProfile, "paced": args.contains("--paced"),
            "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled, "runs": rows,
            "scope": "Preloaded PCM. Full streaming process and partial transcript delivery; frontend, causal subsampling, persistent encoder and RNNT. Final flush included. Sleeps excluded. Reset between recordings only."]
        try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys,.prettyPrinted])
            .write(to: URL(filePath: output), options: .atomic)
    }
}
