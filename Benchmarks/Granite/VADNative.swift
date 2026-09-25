import Darwin
import Foundation

/// Build alongside Sources/STTCoreAI/*.swift for explicit placement/quality checks.
@main struct VADNative {
    static func main() async throws {
        setbuf(stdout, nil)
        let args = CommandLine.arguments
        guard args.count >= 4 else { print("VADNative BUNDLE AUDIO OUTPUT [TRACE_DELAY]"); return }
        let policy = SileroVAD.ComputePolicy(rawValue: ProcessInfo.processInfo.environment["STT_VAD_COMPUTE"] ?? "cpu")!
        let vad = try SileroVAD(directory: URL(fileURLWithPath: args[1]), computePolicy: policy)
        try await vad.prepare()
        if args.count > 4 {
            print("Trace ready pid", getpid())
            try await Task.sleep(for: .seconds(Double(args[4])!))
        }
        let reader = try STTAudioFileReader(url: URL(fileURLWithPath: args[2]))
        var result: [SpeechProbability] = []
        let start = ProcessInfo.processInfo.systemUptime
        while let samples = try reader.read() { result += try await vad.analyze(samples, final: false) }
        result += try await vad.analyze([], final: true)
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        let report: [String: Any] = ["seconds": elapsed, "compute_policy": policy.rawValue, "audio_seconds": reader.duration,
            "samples": result.reduce(0) { $0 + $1.sampleCount },
            "probabilities": result.map(\.probability)]
        try JSONSerialization.data(withJSONObject: report).write(to: URL(fileURLWithPath: args[3]))
        print("VAD", elapsed, "seconds", result.count, "frames")
        if args.count > 4 { try await Task.sleep(for: .seconds(2)) }
    }
}
