import Darwin
import Foundation
import STTCoreAI
import Synchronization

private func footprint() -> UInt64 {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &info) { pointer in
        pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return status == KERN_SUCCESS ? info.phys_footprint : 0
}

@main struct QwenAlignerBenchmark {
    private struct Segment: Decodable {
        let startSample: Int
        let sampleCount: Int
        let text: String
    }
    static func main() async {
        setbuf(stdout, nil)
        do { try await run() }
        catch { FileHandle.standardError.write(Data("\(error)\n".utf8)); exit(1) }
    }

    static func run() async throws {
        let args = CommandLine.arguments
        func option(_ key: String) -> String? {
            guard let index = args.firstIndex(of: key), index + 1 < args.count else { return nil }
            return args[index + 1]
        }
        if let path = option("--graph-fixture"), let output = option("--output") {
            try await GraphProbe.run(manifest: URL(filePath: path), output: URL(filePath: output))
            return
        }
        guard let model = option("--model"), let audio = option("--audio"), let output = option("--output"),
              (option("--text") != nil) != (option("--segments") != nil) else {
            throw GraniteError.invalidBundle("--model BUNDLE --audio FILE (--text FILE | --segments JSON) --output JSON [--runs 3] [--capture-dir DIR] [--trace-delay SECONDS]")
        }
        let runs = Int(option("--runs") ?? "3") ?? 3
        guard runs > 0 else { throw GraniteError.invalidBundle("positive run count required") }
        let transcript = try option("--text").map { try String(contentsOfFile: $0, encoding: .utf8) }
        let peak = Mutex<UInt64>(footprint())
        let monitor = Task.detached {
            while !Task.isCancelled {
                peak.withLock { $0 = max($0, footprint()) }
                try? await Task.sleep(for: .milliseconds(10))
            }
        }
        defer { monitor.cancel() }
        let bundle = try QwenForcedAlignerBundle(directory: URL(filePath: model))
        let stages = Mutex<[String: [Double]]>([:])
        let capture = Mutex(true)
        let captureDirectory = option("--capture-dir").map { URL(filePath: $0) }
        if let captureDirectory { try FileManager.default.createDirectory(at: captureDirectory, withIntermediateDirectories: true) }
        let observer: (@Sendable (String, [Float]) throws -> Void)?
        if let captureDirectory {
            observer = { name, values in
                guard capture.withLock({ $0 }) else { return }
                try values.withUnsafeBytes { try Data($0).write(to: captureDirectory.appendingPathComponent(name + ".f32")) }
            }
        } else { observer = nil }
        let initialization = ProcessInfo.processInfo.systemUptime
        let runtime = try QwenForcedAligner(bundle: bundle, preparationProgress: { progress in
            if progress.phase == .starting { print("Preparing", progress.asset) }
            else { print("Prepared", progress.asset, progress.seconds, "seconds") }
        }, stageTiming: { key, seconds in stages.withLock { $0[key, default: []].append(seconds) } }, diagnosticOutput: observer)
        let initializationSeconds = ProcessInfo.processInfo.systemUptime - initialization
        let begin = ProcessInfo.processInfo.systemUptime
        try await runtime.prepare()
        let preparation = ProcessInfo.processInfo.systemUptime - begin
        let preparationStages = stages.withLock { $0 }
        let preparationPeak = peak.withLock { $0 }
        let reader = try STTAudioFileReader(url: URL(filePath: audio))
        var pcm: [Float] = []
        while let part = try reader.read() { pcm += part }
        let segments: [Segment]
        if let path = option("--segments") {
            guard captureDirectory == nil else { throw GraniteError.invalidBundle("capture one alignment at a time") }
            segments = try JSONDecoder().decode([Segment].self, from: Data(contentsOf: URL(filePath: path)))
        } else { segments = [Segment(startSample: 0, sampleCount: pcm.count, text: transcript!)] }
        var end = 0
        for segment in segments {
            guard segment.startSample == end, segment.sampleCount > 0, segment.sampleCount <= pcm.count - end,
                  !segment.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw GraniteError.invalidBundle("alignment plan must contain ordered, contiguous, nonempty segments")
            }
            end += segment.sampleCount
        }
        guard end == pcm.count else { throw GraniteError.invalidBundle("alignment plan must cover every audio sample") }
        var rows: [[String: Any]] = []
        var expected: [Int]?
        for run in 0...runs {
            if run == 1, let delay = option("--trace-delay").flatMap(Double.init) {
                print("Trace ready pid", getpid())
                try await Task.sleep(for: .seconds(delay))
            }
            stages.withLock { $0.removeAll() }
            let thermal = ProcessInfo.processInfo.thermalState.rawValue
            peak.withLock { $0 = footprint() }
            let start = ProcessInfo.processInfo.systemUptime
            var results: [QwenAlignmentResult] = []
            for segment in segments {
                let samples = segments.count == 1 ? pcm : Array(pcm[segment.startSample..<(segment.startSample + segment.sampleCount)])
                results.append(try await runtime.align(pcm: samples, transcript: segment.text, language: option("--language") ?? "en"))
            }
            let seconds = ProcessInfo.processInfo.systemUptime - start
            capture.withLock { $0 = false }
            try await runtime.setDiagnosticOutput(nil)
            let classes = results.flatMap(\.timestampClasses)
            if let expected, classes != expected {
                throw GraniteError.invalidBundle("unstable Qwen timestamp classes")
            }
            expected = classes
            let objects = try results.map { try JSONSerialization.jsonObject(with: JSONEncoder().encode($0)) }
            var row: [String: Any] = ["warmup": run == 0, "seconds": seconds, "rtfx": Double(pcm.count) / 16000 / seconds,
                         "peak_footprint_bytes": peak.withLock { max($0, footprint()) },
                         "stages": stages.withLock { $0 },
                         "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue]
            if segments.count == 1 { row["result"] = objects[0] }
            else { row["segments"] = zip(segments, objects).map { ["start_sample": $0.startSample, "sample_count": $0.sampleCount, "result": $1] as [String: Any] } }
            rows.append(row)
            print("Run", run, seconds, "seconds;", Double(pcm.count) / 16000 / seconds, "RTFx;", results.reduce(0) { $0 + $1.words.count }, "words")
        }
        try await runtime.unload()
        let report: [String: Any] = ["repository": bundle.repository, "revision": bundle.revision,
            "precision": bundle.precision, "initialization_seconds": initializationSeconds,
            "preparation_seconds": preparation, "preparation_stages": preparationStages,
            "preparation_peak_footprint_bytes": preparationPeak,
            "audio_seconds": Double(pcm.count) / 16000, "runs": rows,
            "scope": "CPU frontend and tokenization, Core AI ANE-preferred neural stages, timestamp repair. Excludes initialization, preparation, file I/O and warmup. Placement requires a separate trace."]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(filePath: output))
    }
}
