import CryptoKit
import Darwin
import FluidAudio
import Foundation

@main struct FluidSpeechReference {
  static func main() async {
    do { try await run() } catch {
      FileHandle.standardError.write(Data("\(error)\n".utf8))
      exit(1)
    }
  }

  static func footprint() -> UInt64 {
    var value = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
      MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &value) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    return result == KERN_SUCCESS ? value.phys_footprint : 0
  }

  static func run() async throws {
    let args = CommandLine.arguments
    func option(_ flag: String) -> String? {
      guard let index = args.firstIndex(of: flag), index + 1 < args.count else { return nil }
      return args[index + 1]
    }
    guard let model = option("--model"), let audio = option("--audio"),
      let output = option("--output"), !FileManager.default.fileExists(atPath: output),
      let runs = Int(option("--runs") ?? "3"), runs > 0, runs <= 10
    else {
      throw NSError(
        domain: "Use --model DIR --audio WAV --output NEW_JSON [--chunks PLAN --runs3]", code: 1)
    }
    let pcm = try AudioConverter().resampleAudioFile(URL(filePath: audio))
    var chunks: [[Float]] = []
    if let path = option("--chunks") {
      var next = 0
      for line in try String(contentsOfFile: path, encoding: .utf8).split(separator: "\n") {
        let fields = line.split(separator: " ").compactMap { Int($0) }
        guard fields.count == 2, fields[0] == next, fields[1] > 0, fields[1] <= 240000,
          fields[0] + fields[1] <= pcm.count
        else { throw NSError(domain: "Invalid contiguous fifteen-second chunk plan", code: 2) }
        chunks.append(Array(pcm[fields[0]..<(fields[0] + fields[1])]))
        next += fields[1]
      }
      guard next == pcm.count else { throw NSError(domain: "Incomplete chunk plan", code: 3) }
    } else {
      chunks = [pcm]
    }
    let begin = ProcessInfo.processInfo.systemUptime
    let models = try await AsrModels.load(from: URL(filePath: model), version: .fluidParakeetPro)
    let recognizer = AsrManager()
    try await recognizer.initialize(models: models)
    let preparation = ProcessInfo.processInfo.systemUptime - begin
    let duration = Double(pcm.count) / 16000
    var samples: [[String: Any]] = []
    var expected: [String]?
    var warmupSeconds = 0.0
    for run in 0...runs {
      var memory = footprint()
      let start = ProcessInfo.processInfo.systemUptime
      var texts: [String] = []
      for chunk in chunks {
        texts.append(try await recognizer.transcribe(chunk, source: .system).text)
        memory = max(memory, footprint())
      }
      let elapsed = ProcessInfo.processInfo.systemUptime - start
      if let expected, expected != texts {
        throw NSError(domain: "Nondeterministic Core ML transcript", code: 4)
      }
      expected = texts
      if run == 0 {
        warmupSeconds = elapsed
        continue
      }
      samples.append([
        "run": run, "seconds": elapsed, "audioSeconds": duration,
        "rtfx": duration / elapsed, "text": texts.joined(separator: " "),
        "chunkTexts": texts, "sampledProcessFootprintBytes": memory,
      ])
      print(String(format: "pass%d %.3fs %.2f×", run, elapsed, duration / elapsed))
    }
    let report: [String: Any] = [
      "runtime": "FluidAudio", "commit": "386f7195670b77f2954c7ee143ec63fcb50b6c3b",
      "date": ISO8601DateFormatter().string(from: Date()), "preparationSeconds": preparation,
      "warmupSeconds": warmupSeconds, "samples": samples, "chunkCount": chunks.count,
      "configuredComputeUnits": String(describing: models.configuration.computeUnits),
      "timingScope":
        "Preloaded PCM; official frontend, encoder, decoder, tokenization, native timing and per-request cleanup. Loading, WAV reading, chunk planning, warmup and report writing excluded.",
      "memoryMeasurement":
        "Process physical footprint sampled after each chunk; excludes unsampled peaks and unattributed accelerator allocations.",
      "audioSha256": SHA256.hash(
        data: try Data(contentsOf: URL(filePath: audio), options: .mappedIfSafe)
      ).map { String(format: "%02x", $0) }.joined(),
    ]
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
      .write(to: URL(filePath: output), options: .withoutOverwriting)
  }
}
