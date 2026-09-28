import CoreAI
import Darwin
import Foundation
import STTCoreAI
import Synchronization

@main struct DiarizationBenchmark {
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
        guard let path = option("--model"), let output = option("--output") else {
            print("diarization-coreai-bench --model BUNDLE --output JSON [--fixtures | --audio WAV] [--runs 3]")
            return
        }
        let root = URL(filePath: path), bundle = try NemotronDiarizationModelBundle(directory: root)
        let profile = Mutex<[String: [Double]]>([:])
        let diagnosticRoot = option("--diagnostics").map { URL(filePath: $0) }
        let collecting = Mutex(true)
        let observer: (@Sendable (String, [Float]) throws -> Void)?
        if let diagnosticRoot {
            guard !FileManager.default.fileExists(atPath: diagnosticRoot.path) else { throw GraniteError.invalidBundle("diagnostic directory exists") }
            try FileManager.default.createDirectory(at: diagnosticRoot, withIntermediateDirectories: true)
            observer = { name, values in
                guard collecting.withLock({ $0 }) else { return }
                let url = diagnosticRoot.appendingPathComponent(name+".f32")
                if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
                let file = try FileHandle(forWritingTo: url); defer { try? file.close() }
                try file.seekToEnd()
                try values.withUnsafeBytes { try file.write(contentsOf: Data($0)) }
            }
        } else { observer = nil }
        let runtime = try NemotronDiarizer(bundle: bundle,
            stageTiming: { key, seconds in profile.withLock { $0[key, default: []].append(seconds) } },
            diagnosticOutput: observer)
        let start = ProcessInfo.processInfo.systemUptime
        try await runtime.prepare()
        let preparation = ProcessInfo.processInfo.systemUptime-start
        let preparationStages = profile.withLock { $0 }
        print("Prepared", preparation, preparationStages)
        var report: [String: Any] = ["repository": bundle.repository, "revision": bundle.revision,
            "profile": bundle.profile, "preparation_seconds": preparation, "preparation_stages": preparationStages]
        if args.contains("--fixtures") {
            struct Reference: Decodable {
                struct Fixture: Decodable { let index, valid_positions: Int }
                let fixtures: [Fixture]
            }
            let reference = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: root.appendingPathComponent("reference.json")))
            var records: [[String: Any]] = []
            for fixture in reference.fixtures {
                let data = try Data(contentsOf: root.appendingPathComponent("hidden-\(fixture.index).f16"))
                let values = data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)).map(Float.init) }
                var input = [Float](repeating: 0, count: fixture.valid_positions*512)
                for t in 0..<fixture.valid_positions { for c in 0..<512 {
                    input[t*512+c] = values[c*bundle.encoderCapacity+t]
                } }
                let expectedData = try Data(contentsOf: root.appendingPathComponent("expected-\(fixture.index).f32"))
                let expected = expectedData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let begin = ProcessInfo.processInfo.systemUptime
                let actual = try await runtime.evaluateEmbeddings(input)
                let elapsed = ProcessInfo.processInfo.systemUptime-begin
                guard expected.count == actual.count else { throw GraniteError.invalidBundle("fixture shape mismatch") }
                var squared = 0.0, magnitude = 0.0, maxError: Float = 0
                for (a, e) in zip(actual, expected) {
                    squared += pow(Double(a-e), 2); magnitude += pow(Double(e), 2); maxError = max(maxError, abs(a-e))
                }
                let relative = sqrt(squared/max(magnitude, 1e-20))
                print("Fixture", fixture.index, "relative RMS", relative, "max", maxError, "seconds", elapsed)
                records.append(["index": fixture.index, "relative_rms": relative, "max_absolute": maxError, "seconds": elapsed])
                guard relative < 0.05 else { throw GraniteError.invalidBundle("native diarization fixture exceeds 5% relative RMS") }
            }
            report["fixtures"] = records
        } else {
            guard let audio = option("--audio") else { throw GraniteError.invalidBundle("--audio required") }
            let reader = try STTAudioFileReader(url: URL(filePath: audio))
            var pcm: [Float] = []
            while let part = try reader.read() { pcm.append(contentsOf: part) }
            if let seconds = option("--seconds").flatMap(Double.init) { pcm = Array(pcm.prefix(Int(seconds*16000))) }
            let runs = Int(option("--runs") ?? "3") ?? 3
            let chunk = Int(option("--update-samples") ?? "40960") ?? 40960
            guard runs > 0, chunk > 0 else { throw GraniteError.invalidBundle("positive runs and chunk required") }
            var rows: [[String: Any]] = [], expected: [Float]?
            for index in 0...runs {
                if index == 1, let delay = option("--trace-delay").flatMap(Double.init) {
                    print("Trace ready pid \(getpid())")
                    try await Task.sleep(for: .seconds(delay))
                }
                try await runtime.reset(); profile.withLock { $0.removeAll() }
                var values: [Float] = [], times: [Double] = []
                let begin = ProcessInfo.processInfo.systemUptime
                let thermal = ProcessInfo.processInfo.thermalState.rawValue
                for first in stride(from: 0, to: pcm.count, by: chunk) {
                    let step = ProcessInfo.processInfo.systemUptime
                    let updates = try await runtime.process(pcm: Array(pcm[first..<min(pcm.count, first+chunk)]))
                    for update in updates {
                        guard update.startFrame == values.count/8 else { throw GraniteError.invalidBundle("noncontiguous diarization") }
                        values.append(contentsOf: update.probabilities)
                    }
                    times.append(ProcessInfo.processInfo.systemUptime-step)
                }
                for update in try await runtime.finish() {
                    guard update.startFrame == values.count/8 else { throw GraniteError.invalidBundle("noncontiguous diarization tail") }
                    values.append(contentsOf: update.probabilities)
                }
                let elapsed = ProcessInfo.processInfo.systemUptime-begin
                collecting.withLock { $0 = false }
                let firstSamples = (bundle.chunkFrames+bundle.rightContextFrames)*8*160-160+200
                let frames = pcm.count < firstSamples ? pcm.count/160 : max(0, (pcm.count-256)/160+1)
                guard values.count == frames*8, values.allSatisfy(\.isFinite),
                      expected == nil || expected == values else { throw GraniteError.invalidBundle("unstable or incomplete diarization") }
                expected = values
                rows.append(["warmup": index == 0, "seconds": elapsed, "update_seconds": times,
                    "stages": profile.withLock { $0 }, "thermal_start": thermal,
                    "thermal_end": ProcessInfo.processInfo.thermalState.rawValue, "memory": MemoryMetrics.snapshot()])
                print("Run", index, elapsed, "RTFx", Double(pcm.count)/16000/elapsed)
            }
            let probabilityFile = URL(filePath: output).deletingPathExtension().appendingPathExtension("probabilities.f32")
            try expected!.withUnsafeBytes { try Data($0).write(to: probabilityFile) }
            report["runs"] = rows; report["samples"] = pcm.count; report["probabilities"] = probabilityFile.path
            report["timing_scope"] = "CPU frontend, ANE embedding/encoder, CPU cache and probability delivery. Excludes preparation, file I/O and warmup."
        }
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(filePath: output))
    }
}
