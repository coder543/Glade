import CoreAI
import Darwin
import Foundation
import Glade
import Synchronization

@main struct CohereBenchmark {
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
    guard let model = option("--model"), let audio = option("--audio"),
      let output = option("--output")
    else {
      print(
        "cohere-coreai-bench --model BUNDLE --audio FILE --output JSON [--batch-size N] [--encoder-concurrency 2] [--runs 3] [--decoder ane|cpu|gpu] [--language en|auto] [--style verbatim|clean] [--no-word-timings] [--align-text FILE] [--allocate-decoder-outputs] [--profile] [--respecialize]"
      )
      return
    }
    let directory = URL(fileURLWithPath: model)
    let bundle = try CohereModelBundle(directory: directory)
    let respecialize = args.contains("--respecialize")
    if respecialize {
      let alignmentOnly = option("--align-text") != nil
      let names =
        alignmentOnly
        ? bundle.alignmentModelNames
        : bundle.modelNames.filter {
          (option("--decoder") != "cpu" || !$0.hasPrefix("decoder_"))
            && (!args.contains("--no-word-timings") || !$0.hasPrefix("word_"))
        }
      for name in names {
        let asset = directory.appendingPathComponent("\(name).aimodel").resolvingSymlinksInPath()
        guard FileManager.default.fileExists(atPath: asset.path) else {
          throw STTError.invalidBundle("respecialization requires source asset \(name)")
        }
        try STTModelCache.deleteEntries(for: asset)
        print("Removed public Core AI cache entries for \(name)")
      }
    }
    let reader = try STTAudioFileReader(url: URL(fileURLWithPath: audio))
    if let path = option("--align-text") {
      guard reader.duration <= bundle.maximumAudioSeconds else {
        throw STTError.invalidBundle(
          "Cohere forced alignment requires one bounded audio window")
      }
      let transcript = try String(contentsOf: URL(fileURLWithPath: path), encoding: .utf8)
      let aligner = try bundle.makeForcedAligner()
      let pcm = try reader.read(seconds: bundle.maximumAudioSeconds) ?? []
      let timings = try await aligner.wordTimings(
        pcm: try STTMono16kPCM(samples: pcm), transcript: transcript,
        language: GladeLanguage(identifier: option("--language") ?? "en")!)
      try? await aligner.unload()
      let encoder = JSONEncoder()
      encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
      try encoder.encode(timings).write(to: URL(fileURLWithPath: output))
      return
    }
    let chunkSeconds = Double(option("--chunk-seconds") ?? "35") ?? 35
    guard chunkSeconds <= bundle.maximumAudioSeconds else {
      throw STTError.invalidBundle("chunk too long")
    }
    var planner = try STTChunker(maximumSeconds: chunkSeconds)
    var chunks: [STTAudioChunk] = []
    while let pcm = try reader.read() {
      planner.append(try STTMono16kPCM(samples: pcm))
      while let chunk = planner.next() { chunks.append(chunk) }
    }
    while let chunk = planner.next(final: true) { chunks.append(chunk) }
    if let path = option("--chunks") {
      try (chunks.map { "\($0.startSample) \($0.pcm.count)" }.joined(separator: "\n") + "\n")
        .write(toFile: path, atomically: true, encoding: .utf8)
    }
    if let path = option("--features-output") {
      let features = try CohereFeatures(directory: directory).extract(chunks[0].pcm)
      try features.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path)) }
      if args.contains("--features-only") { return }
    }
    let defaultBatch = bundle.recordingBatchSize
    let batch = Int(option("--batch-size") ?? String(defaultBatch)) ?? defaultBatch
    guard (1...32).contains(batch),
      let style = SpeechTranscriptionStyle(rawValue: option("--style") ?? "verbatim"),
      !chunks.isEmpty
    else { throw STTError.invalidBundle("invalid benchmark input, batch size, or style") }
    let concurrency = option("--encoder-concurrency").flatMap(Int.init)
    let profile = Mutex<[String: [Double]]>([:])
    let preparationStages = Mutex<[String: Double]>([:])
    let timing: (@Sendable (String, Double) -> Void)?
    if args.contains("--profile") {
      timing = { name, seconds in profile.withLock { $0[name, default: []].append(seconds) } }
    } else {
      timing = nil
    }
    let peak = Mutex<[String: UInt64]>(MemoryMetrics.snapshot())
    let sampler = Task.detached {
      while !Task.isCancelled {
        let current = MemoryMetrics.snapshot()
        peak.withLock { p in for (key, value) in current { p[key] = max(p[key, default: 0], value) }
        }
        try? await Task.sleep(for: .milliseconds(20))
      }
    }
    defer { sampler.cancel() }
    let runtime = try CohereTranscriber(
      bundle: bundle, language: GladeLanguage(identifier: option("--language") ?? "en")!, style: style, batchSize: batch,
      includeWordTimings: !args.contains("--no-word-timings"),
      encoderConcurrency: concurrency,
      decoderPlacement: CohereDecoderPlacement(rawValue: option("--decoder") ?? "ane") ?? .ane,
      reuseDecoderOutputs: !args.contains("--allocate-decoder-outputs"),
      preparationProgress: { p in
        print(
          "Prepare \(p.asset) \(p.phase.rawValue) \(p.completedAssets)/\(p.totalAssets) \(p.seconds)s"
        )
        if p.phase == .ready { preparationStages.withLock { $0[p.asset] = p.seconds } }
      }, stageTiming: timing)
    if let path = option("--reference-projected") {
      let data = try Data(contentsOf: URL(fileURLWithPath: path))
      let source = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
      let capacity = source.count / 1024
      let frames = (chunks[0].pcm.count / 160 + 7) / 8
      var values = source
      for t in 0..<capacity {
        for c in 0..<1024 { values[c * capacity + t] = source[t * 1024 + c] }
      }
      let results = try await runtime.decode(chunks: [
        .init(
          values: values, frames: frames, capacity: capacity, sampleCount: chunks[0].pcm.count)
      ])
      try JSONSerialization.data(
        withJSONObject: [
          "text": results[0].text, "token_ids": results[0].tokenIDs,
          "stage_seconds": profile.withLock { $0 },
        ], options: [.prettyPrinted, .sortedKeys]
      ).write(to: URL(fileURLWithPath: output))
      print(results[0].text)
      return
    }
    let begin = ProcessInfo.processInfo.systemUptime
    try await runtime.prepare()
    let preparation = ProcessInfo.processInfo.systemUptime - begin
    print("Prepared in \(preparation)s")
    let placement = STTModelCache.loadedPlacements(in: directory).map {
      [
        "asset": $0.asset.lastPathComponent, "status": $0.placement.status.rawValue,
        "detail": $0.placement.detail,
      ]
    }
    for item in placement {
      print("Placement \(item["asset"]!): \(item["status"]!)")
    }
    if let path = option("--encoder-output") {
      let encoded = try await runtime.encode(pcm: chunks[0].pcm.samples)
      try encoded.values.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path)) }
    }
    let scheduleBatch = runtime.recordingBatchSize
    var expected: [[Int]] = []
    for first in stride(from: 0, to: chunks.count, by: scheduleBatch) {
      let results = try await runtime.transcribeBatch(
        pcm: chunks[first..<min(chunks.count, first + scheduleBatch)].map(\.pcm))
      expected += results.map(\.tokenIDs)
    }
    if let delay = option("--trace-delay").flatMap(Double.init) {
      print("Trace ready pid \(getpid())")
      try await Task.sleep(for: .seconds(delay))
    }
    var runs: [[String: Any]] = []
    for index in 0..<(Int(option("--runs") ?? "3") ?? 3) {
      peak.withLock { $0 = MemoryMetrics.snapshot() }
      profile.withLock { $0.removeAll() }
      let thermal = ProcessInfo.processInfo.thermalState.rawValue
      let begin = ProcessInfo.processInfo.systemUptime
      var results: [STTTranscript] = []
      for first in stride(from: 0, to: chunks.count, by: scheduleBatch) {
        results += try await runtime.transcribeBatch(
          pcm: chunks[first..<min(chunks.count, first + scheduleBatch)].map(\.pcm))
      }
      let seconds = ProcessInfo.processInfo.systemUptime - begin
      guard results.map(\.tokenIDs) == expected else {
        throw STTError.invalidBundle("unstable Cohere tokens")
      }
      let duration = Double(chunks.reduce(0) { $0 + $1.pcm.count }) / 16000
      let text = results.map(\.text).joined(separator: " ")
      runs.append([
        "run": index + 1, "inference_seconds": seconds, "audio_seconds": duration,
        "rtfx": duration / seconds,
        "text": text, "token_ids": results.map(\.tokenIDs),
        "word_timings": try JSONSerialization.jsonObject(
          with: JSONEncoder().encode(results.map(\.wordTimings))),
        "sampled_peak_bytes": peak.withLock { $0 },
        "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
        "stage_seconds": profile.withLock { $0 },
      ])
      print("Run \(index+1): \(seconds)s, \(duration/seconds)x, memory \(peak.withLock{$0})")
      if chunks.count == 1 { print(text) }
    }
    try? await runtime.unload()
    let report: [String: Any] = [
      "model": model, "audio": audio, "revision": bundle.sourceRevision,
      "repository": bundle.sourceRepository, "language": option("--language") ?? "en",
      "transcription_style": style.rawValue,
      "precision": bundle.precision,
      "decoder_placement": option("--decoder") ?? "ane",
      "reuse_decoder_outputs": !args.contains("--allocate-decoder-outputs"), "batch_size": batch,
      "encoder_concurrency": concurrency ?? (bundle.supportsNativeWordTimings ? 4 : 2),
      "preparation_seconds": preparation,
      "preparation_asset_seconds": preparationStages.withLock { $0 }, "placement": placement,
      "public_cache_invalidated": respecialize,
      "timing_scope":
        "Prepared runtime, frontend plus encoder, decoder and enabled word timings; excludes file reading and chunk planning",
      "chunks": chunks.map {
        ["start_sample": $0.startSample, "sample_count": Int64($0.pcm.count)]
      }, "runs": runs,
    ]
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
      .write(to: URL(fileURLWithPath: output))
  }
}
