@preconcurrency import CoreML
import FluidAudio
import Foundation

/// Public API baseline using the same output-type adapter as the app.
/// The dependency's model, feature extraction and state updater are unchanged.
@main struct DiarizationReference {
    static func main() async throws {
        let args = CommandLine.arguments
        func option(_ name: String) -> String? {
            guard let i = args.firstIndex(of: name), i+1 < args.count else { return nil }
            return args[i+1]
        }
        guard let path = option("--model"), let audio = option("--audio"), let output = option("--output") else {
            print("DiarizationFluidReference --model DIRECTORY --audio WAV --output JSON --profile fast32|fast128")
            return
        }
        let profile = option("--profile") ?? "fast32"
        guard ["fast32", "fast128"].contains(profile) else { throw NSError(domain: "Invalid profile", code: 1) }
        var config = profile == "fast32" ? Nemotron3Config.fast32 : .fast128
        config.modelFileName = "monolithic/"+config.modelFileName
        let start = ProcessInfo.processInfo.systemUptime
        let loaded = try await Nemotron3Models.load(config: config, directory: URL(filePath: path), computeUnits: .all)
        let models = try Nemotron3Models(config: config, model: DiarizationCoreMLModel(wrapping: loaded.model),
                                        silenceEmbedding: loaded.silenceEmbedding)
        let diarizer = Nemotron3Diarizer(config: config, models: models)
        let preparation = ProcessInfo.processInfo.systemUptime-start
        print("Prepared", preparation); fflush(stdout)
        var pcm = try AudioConverter().resampleAudioFile(URL(filePath: audio))
        if let seconds = option("--seconds").flatMap(Double.init) { pcm = Array(pcm.prefix(Int(seconds*16000))) }
        let runs = Int(option("--runs") ?? "3") ?? 3
        let chunk = Int(option("--update-samples") ?? "40960") ?? 40960
        guard runs > 0, chunk > 0 else { throw NSError(domain: "Invalid count", code: 1) }
        var rows: [[String: Any]] = [], expected: [Float]?
        for index in 0...runs {
            diarizer.reset()
            let begin = ProcessInfo.processInfo.systemUptime, thermal = ProcessInfo.processInfo.thermalState.rawValue
            var values: [Float] = [], frames = 0
            for first in stride(from: 0, to: pcm.count, by: chunk) {
                diarizer.appendAudio(Array(pcm[first..<min(pcm.count, first+chunk)]))
                for result in try diarizer.processBufferedAudio() {
                    values.append(contentsOf: result.probabilities); frames += result.frameCount
                }
            }
            for result in try diarizer.finishStream() {
                values.append(contentsOf: result.probabilities); frames += result.frameCount
            }
            let elapsed = ProcessInfo.processInfo.systemUptime-begin
            guard values.allSatisfy(\.isFinite), expected == nil || expected == values else {
                throw NSError(domain: "Unstable reference probabilities", code: 1)
            }
            expected = values
            rows.append(["warmup": index == 0, "seconds": elapsed, "frames": frames,
                         "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
                         "memory": MemoryMetrics.snapshot()])
            print("Run", index, elapsed, "RTFx", Double(pcm.count)/16000/elapsed); fflush(stdout)
        }
        let report: [String: Any] = ["backend": "FluidAudio public API, Core ML all compute units",
            "dependency_revision": "5c51c5c93afff0d89594a2a93c3103e790ba648c", "profile": profile,
            "preparation_seconds": preparation, "samples": pcm.count, "runs": rows,
            "timing_scope": "Streaming frontend, inference, cache and probability delivery; excludes preparation, I/O and warmup."]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(filePath: output))
    }
}
