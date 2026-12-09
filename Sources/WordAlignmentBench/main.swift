import Darwin
import Foundation
import Glade

/// Explicit real-model benchmark. Corpus paths, transcripts and results stay
/// outside the checkout. Each call records failures rather than omitting clips.
@main struct WordAlignmentBenchmark {
  struct Input: Decodable {
    let id: String
    let audio: String
    let text: String
  }
  struct Run: Encodable {
    let seconds: Double
    let preparationSeconds: Double
    let text: String
    let words: [STTWordTiming]
    let error: String?
  }
  struct Clip: Encodable {
    let id: String
    let audioSeconds: Double
    let runs: [Run]
  }
  struct Report: Encodable {
    let mode: String
    let preparationSeconds: Double
    let warmupSeconds: Double
    let clips: [Clip]
    let timingScope: String
  }

  static func main() async {
    setbuf(stdout, nil)
    do {
      try await run()
      await ModelPreparationLog.flush()
    } catch {
      await ModelPreparationLog.flush()
      FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
      exit(1)
    }
  }

  static func run() async throws {
    let args = CommandLine.arguments
    func option(_ key: String) -> String? {
      guard let index = args.firstIndex(of: key), index + 1 < args.count else { return nil }
      return args[index + 1]
    }
    guard let mode = option("--mode"), ["native", "mfa", "qwen"].contains(mode),
      let model = option("--model"), let corpus = option("--corpus"),
      let output = option("--output"), let runs = Int(option("--runs") ?? "3"), runs > 0
    else {
      throw STTError.invalidBundle(
        "word-alignment-bench --mode native|mfa|qwen --model DIR --corpus JSON --output JSON [--runs 3]"
      )
    }
    let inputs = try JSONDecoder().decode(
      [Input].self, from: Data(contentsOf: URL(filePath: corpus)))
    guard !inputs.isEmpty, Set(inputs.map(\.id)).count == inputs.count else {
      throw STTError.invalidBundle("benchmark needs nonempty, uniquely identified inputs")
    }
    guard !FileManager.default.fileExists(atPath: output) else {
      throw STTError.invalidBundle("benchmark output already exists")
    }
    let directory = URL(filePath: model)
    let recognizer: (any STTTranscribing)?
    let aligner: (any STTForcedAligning)?
    switch mode {
    case "native":
      recognizer = try ParakeetModelBundle(directory: directory).makeTranscriber()
      aligner = nil
    case "mfa":
      recognizer = nil
      // Retain complete independent MFA paths, including estimates from the
      // search-stability check. No native/Qwen backup can improve this baseline.
      aligner = STTFallbackWordAligner(
        primary: MFAForcedAligner(bundle: try MFAForcedAlignerBundle(directory: directory)),
        onDiagnostic: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    default:
      recognizer = nil
      aligner = try QwenForcedAligner(bundle: QwenForcedAlignerBundle(directory: directory))
    }
    func predict(_ pcm: [Float], text: String) async throws -> (String, [STTWordTiming]) {
      if let recognizer {
        let result = try await recognizer.transcribe(pcm: try STTMono16kPCM(samples: pcm))
        return (result.text, result.wordTimings ?? [])
      }
      if text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return (text, []) }
      let words = try await aligner!.wordTimings(
        pcm: try STTMono16kPCM(samples: pcm), transcript: text, language: "en")
      guard !words.isEmpty else {
        throw STTError.invalidBundle(
          "forced alignment returned no words for a nonempty transcript")
      }
      return (text, words)
    }
    let began = ProcessInfo.processInfo.systemUptime
    try await recognizer?.prepare()
    try await aligner?.prepare()
    let preparation = ProcessInfo.processInfo.systemUptime - began
    print("Prepared", mode, preparation, "seconds")
    var clips: [Clip] = []
    var warmup = 0.0
    do {
      for (index, input) in inputs.enumerated() {
        try Task.checkCancellation()
        let reader = try STTAudioFileReader(url: URL(filePath: input.audio))
        var pcm: [Float] = []
        while let part = try reader.read() { pcm += part }
        let maximum: Double
        if let recognizer {
          maximum = await recognizer.maximumAudioSeconds
        } else {
          maximum = await aligner!.maximumAudioSeconds
        }
        guard !pcm.isEmpty, Double(pcm.count) / 16000 <= maximum else {
          throw STTError.invalidBundle("benchmark clip exceeds the runtime's audio limit")
        }
        if index == 0 {
          let start = ProcessInfo.processInfo.systemUptime
          _ = try? await predict(pcm, text: input.text)
          try Task.checkCancellation()
          warmup = ProcessInfo.processInfo.systemUptime - start
        }
        var measured: [Run] = []
        for _ in 0..<runs {
          // The fallback wrapper releases MFA after an uncertain path. Restore
          // it outside the prepared-call timer and retain that cost separately.
          let prepareStart = ProcessInfo.processInfo.systemUptime
          if mode == "mfa" { try await aligner?.prepare() }
          let reprepare = mode == "mfa" ? ProcessInfo.processInfo.systemUptime - prepareStart : 0
          let start = ProcessInfo.processInfo.systemUptime
          do {
            let (text, words) = try await predict(pcm, text: input.text)
            measured.append(
              Run(
                seconds: ProcessInfo.processInfo.systemUptime - start,
                preparationSeconds: reprepare,
                text: text, words: words, error: nil))
          } catch {
            try Task.checkCancellation()
            if error is CancellationError { throw error }
            measured.append(
              Run(
                seconds: ProcessInfo.processInfo.systemUptime - start,
                preparationSeconds: reprepare,
                text: mode == "native" ? "" : input.text, words: [],
                error: error.localizedDescription))
          }
        }
        clips.append(Clip(id: input.id, audioSeconds: Double(pcm.count) / 16000, runs: measured))
        print(index + 1, "/", inputs.count, input.id, measured.last!.words.count, "words")
      }
      try await recognizer?.unload()
      try await aligner?.unload()
    } catch {
      try? await recognizer?.unload()
      try? await aligner?.unload()
      throw error
    }
    let report = Report(
      mode: mode, preparationSeconds: preparation, warmupSeconds: warmup, clips: clips,
      timingScope:
        "Prepared serial calls including model frontend, word-timing postprocessing and uncertainty teardown. Excludes initial preparation, initial warmup, file reading and report writing. Per-call MFA re-preparation is recorded separately outside the call timer. MFA compares independent search widths and retains estimated words; no backup aligner."
    )
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(report).write(to: URL(filePath: output), options: .withoutOverwriting)
  }
}
