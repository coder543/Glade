import Darwin
import Foundation
import Glade

@main struct VADBenchmark {
  static func main() async {
    do {
      try await run()
      await ModelPreparationLog.flush()
    } catch {
      await ModelPreparationLog.flush()
      FileHandle.standardError.write(Data("\(error)\n".utf8))
      exit(1)
    }
  }

  static func run() async throws {
    let args = CommandLine.arguments
    func option(_ name: String) -> String? {
      guard let index = args.firstIndex(of: name), index + 1 < args.count else { return nil }
      return args[index + 1]
    }
    guard let model = option("--model"), let audio = option("--audio"),
      let output = option("--output"),
      let runs = Int(option("--runs") ?? "3"), (1...20).contains(runs),
      let compute = SileroVAD.ComputePolicy(rawValue: option("--compute") ?? "cpu")
    else {
      throw STTError.invalidBundle(
        "vad-coreai-bench --model DIR --audio WAV --output JSON [--runs 3] [--compute cpu|ane]")
    }
    guard !FileManager.default.fileExists(atPath: output) else {
      throw STTError.invalidBundle("Output already exists")
    }
    let reader = try STTAudioFileReader(url: URL(filePath: audio))
    var chunks: [[Float]] = []
    while let chunk = try reader.read(seconds: 1) { chunks.append(chunk) }
    let sampleCount = chunks.reduce(0) { $0 + $1.count }
    guard sampleCount > 0 else { throw STTError.invalidBundle("Empty audio") }
    let runtime = try SileroVAD(directory: URL(filePath: model), computePolicy: compute)
    let start = ProcessInfo.processInfo.systemUptime
    try await runtime.prepare()
    let preparation = ProcessInfo.processInfo.systemUptime - start
    do {
      var samples: [Double] = []
      var frames = 0
      for pass in 0...runs {
        try? await runtime.reset()
        let begin = ProcessInfo.processInfo.systemUptime
        var observedSamples = 0
        var observedFrames = 0
        for chunk in chunks {
          let probabilities = try await runtime.analyze(try STTMono16kPCM(samples: chunk), final: false)
          observedSamples += probabilities.reduce(0) { $0 + $1.sampleCount }
          observedFrames += probabilities.count
        }
        let tail = try await runtime.analyze(try STTMono16kPCM(samples: []), final: true)
        observedSamples += tail.reduce(0) { $0 + $1.sampleCount }
        observedFrames += tail.count
        let elapsed = ProcessInfo.processInfo.systemUptime - begin
        guard observedSamples == sampleCount else {
          throw STTError.invalidBundle("VAD did not retain all audio")
        }
        if pass > 0 { samples.append(elapsed) }
        frames = observedFrames
      }
      let median = samples.sorted()[samples.count / 2]
      let report: [String: Any] = [
        "date": ISO8601DateFormatter().string(from: Date()),
        "audio_seconds": Double(sampleCount) / 16000,
        "preparation_seconds": preparation,
        "seconds": median, "run_seconds": samples, "frames": frames,
        "compute": compute.rawValue,
        "timing_scope":
          "Preloaded one-second chunks; inference, host copies and probability aggregation. Preparation, reset, warmup and output writing excluded.",
      ]
      let data = try JSONSerialization.data(
        withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
      try data.write(to: URL(filePath: output), options: .withoutOverwriting)
      try? await runtime.unload()
    } catch {
      try? await runtime.unload()
      throw error
    }
  }
}
