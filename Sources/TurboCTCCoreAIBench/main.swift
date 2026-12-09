import Darwin
import Foundation
import Glade
import Synchronization

private func footprint() -> UInt64 {
  var info = task_vm_info_data_t()
  var count = mach_msg_type_number_t(
    MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
  let status = withUnsafeMutablePointer(to: &info) { p in
    p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
      task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
    }
  }
  return status == KERN_SUCCESS ? info.phys_footprint : 0
}

@main struct TurboCTCBenchmark {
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
    func option(_ name: String) -> String? {
      guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
      return args[i + 1]
    }
    func waitForTraceFile(_ name: String) async throws {
      guard let path = option(name) else { return }
      let deadline = ProcessInfo.processInfo.systemUptime + 300
      while !FileManager.default.fileExists(atPath: path) {
        try Task.checkCancellation()
        guard ProcessInfo.processInfo.systemUptime < deadline else {
          throw STTError.invalidBundle("Trace driver did not supply \(name)")
        }
        try await Task.sleep(for: .milliseconds(50))
      }
    }
    guard let model = option("--model"), let audio = option("--audio"),
      let output = option("--output")
    else {
      print(
        "turboctc-coreai-bench --model BUNDLE --audio FILE --output JSON [--runs 3] [--diagnostics DIRECTORY] [--chunks FILE]"
      )
      return
    }
    let bundle = try TurboCTCModelBundle(directory: URL(fileURLWithPath: model))
    let reader = try STTAudioFileReader(url: URL(fileURLWithPath: audio))
    var chunker = try STTChunker(maximumSeconds: min(60, bundle.maximumAudioSeconds))
    var chunks: [STTAudioChunk] = []
    while let pcm = try reader.read() {
      chunker.append(try STTMono16kPCM(samples: pcm))
      while let chunk = chunker.next() { chunks.append(chunk) }
    }
    while let chunk = chunker.next(final: true) { chunks.append(chunk) }
    if let path = option("--chunks") {
      let text =
        chunks.map { "\($0.startSample) \($0.pcm.samples.count)" }.joined(separator: "\n") + "\n"
      try text.write(toFile: path, atomically: true, encoding: .utf8)
    }
    if let path = option("--features-output"), let chunk = chunks.first {
      let features = try TurboCTCFeatures().extract(chunk.pcm)
      try features.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path)) }
    }
    let peak = Mutex<UInt64>(footprint())
    let sampler = Task.detached {
      while !Task.isCancelled {
        let value = footprint()
        peak.withLock { $0 = max($0, value) }
        try? await Task.sleep(for: .milliseconds(20))
      }
    }
    defer { sampler.cancel() }
    let diagnostics = option("--diagnostics").map { URL(fileURLWithPath: $0) }
    if let diagnostics {
      try FileManager.default.createDirectory(at: diagnostics, withIntermediateDirectories: true)
    }
    let observer: (@Sendable (String, String, [Float16]) throws -> Void)?
    if let directory = diagnostics {
      observer = { stage, name, values in
        try values.withUnsafeBytes {
          try Data($0).write(to: directory.appendingPathComponent("\(stage)-\(name).f16"))
        }
      }
    } else {
      observer = nil
    }
    let profile = Mutex<[String: [Double]]>([:])
    let timing: (@Sendable (String, Double) -> Void)?
    if args.contains("--profile") {
      timing = { name, seconds in profile.withLock { $0[name, default: []].append(seconds) } }
    } else {
      timing = nil
    }
    let encoderConcurrency = Int(option("--encoder-concurrency") ?? "2") ?? 2
    let runtime = try TurboCTCTranscriber(
      bundle: bundle, encoderConcurrency: encoderConcurrency,
      preparationProgress: { p in
        print(
          "Prepare \(p.asset) \(p.phase.rawValue) \(p.completedAssets)/\(p.totalAssets) \(p.seconds)s"
        )
      }, diagnosticOutput: observer, stageTiming: timing)
    let begin = ProcessInfo.processInfo.systemUptime
    try await runtime.prepare()
    let preparation = ProcessInfo.processInfo.systemUptime - begin
    print("Prepared in \(preparation)s")
    var expected: [[Int]] = []
    for chunk in chunks {
      expected.append(try await runtime.transcribe(pcm: chunk.pcm).tokenIDs)
    }
    if let ready = option("--ready-file") {
      try Data().write(to: URL(filePath: ready), options: .atomic)
    }
    try await waitForTraceFile("--release-file")
    var runs: [[String: Any]] = []
    for index in 0..<(Int(option("--runs") ?? "3") ?? 3) {
      peak.withLock { $0 = footprint() }
      profile.withLock { $0.removeAll() }
      let thermal = ProcessInfo.processInfo.thermalState.rawValue
      let begin = ProcessInfo.processInfo.systemUptime
      var results: [STTTranscript] = []
      for first in stride(from: 0, to: chunks.count, by: 32) {
        results += try await runtime.transcribeBatch(
          pcm: chunks[first..<min(chunks.count, first + 32)].map(\.pcm))
      }
      let seconds = ProcessInfo.processInfo.systemUptime - begin
      guard results.map(\.tokenIDs) == expected else {
        throw STTError.invalidBundle("unstable TurboCTC token sequence")
      }
      let text = results.map(\.text).joined(separator: " ")
      let duration = Double(chunks.reduce(0) { $0 + $1.pcm.samples.count }) / 16000
      runs.append([
        "run": index + 1, "inference_seconds": seconds, "audio_seconds": duration,
        "rtfx": duration / seconds, "text": text, "token_ids": results.map(\.tokenIDs),
        "word_timings": try JSONSerialization.jsonObject(
          with: JSONEncoder().encode(results.map(\.wordTimings))),
        "token_timings": try JSONSerialization.jsonObject(
          with: JSONEncoder().encode(results.map(\.tokenTimings))),
        "peak_footprint_bytes": peak.withLock { $0 }, "thermal_start": thermal,
        "stage_seconds": profile.withLock { $0 },
        "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
      ])
      print("Run \(index + 1): \(seconds)s, \(duration / seconds)x, \(peak.withLock { $0 }) bytes")
      if chunks.count == 1 { print(text) }
    }
    let report: [String: Any] = [
      "backend": "Core AI, ANE preferred", "model": model, "audio": audio,
      "weight_precision": bundle.weightPrecision,
      "activation_precision": bundle.activationPrecision,
      "revision": bundle.revision, "preparation_seconds": preparation,
      "encoder_concurrency": encoderConcurrency,
      "timing_scope":
        "Prepared runtime; includes CPU frontend and all model stages; file reading and chunk planning excluded",
      "diagnostics": diagnostics != nil, "frame_buckets": bundle.frameBuckets,
      "stage_boundaries": bundle.stageBoundaries,
      "chunks": chunks.map {
        ["start_sample": $0.startSample, "sample_count": Int64($0.pcm.samples.count)]
      }, "runs": runs,
    ]
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
      .write(to: URL(fileURLWithPath: output))
    if let measured = option("--measurement-finished-file") {
      try Data().write(to: URL(filePath: measured), options: .atomic)
    }
    try await waitForTraceFile("--trace-finished-file")
    try? await runtime.unload()
  }
}
