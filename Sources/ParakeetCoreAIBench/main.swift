import CoreAI
import Darwin
import Foundation
import Glade
import Synchronization

@main struct ParakeetBenchmark {
  private struct Chunk {
    let samples: [Float]
    let startSample: Int64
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
        "parakeet-coreai-bench --model BUNDLE --audio FILE --output JSON [--runs 3] [--diagnostics DIRECTORY] [--validate-intermediates] [--chunks FILE]"
      )
      return
    }
    let header =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: URL(fileURLWithPath: model).appendingPathComponent("metadata.json")))
      as? [String: Any]
    if header?["format"] as? String == "parakeet-hybrid-coreai-v1" {
      try await HybridBenchmark.run(model: model, audio: audio, output: output, args: args)
      return
    }
    let bundle = try ParakeetModelBundle(directory: URL(fileURLWithPath: model))
    if args.contains("--respecialize") {
      // Clear only this bundle's public cache entries, never the system
      // cache or another model. Underlying ANE cache state stays opaque.
      for name in bundle.modelNames {
        try STTModelCache.deleteEntries(
          for: bundle.directory.appendingPathComponent(name + ".aimodel"))
      }
      print("Invalidated public Core AI cache entries for \(bundle.modelNames.count) assets")
    }
    let reader = try STTAudioFileReader(url: URL(fileURLWithPath: audio))
    let chunkSeconds =
      option("--chunk-seconds").flatMap(Double.init) ?? bundle.runtimePolicy?.chunkSeconds ?? 15
    guard chunkSeconds.isFinite, chunkSeconds >= 0.1, chunkSeconds <= bundle.maximumAudioSeconds
    else {
      throw STTError.invalidBundle("chunk duration must fit the model")
    }
    let chunkPolicy = option("--chunk-policy") ?? bundle.runtimePolicy?.chunkPolicy ?? "fixed"
    let boundarySearchSeconds = option("--boundary-search-seconds").flatMap(Double.init)
    let planningStart = ProcessInfo.processInfo.systemUptime
    var vadPreparationSeconds = 0.0
    var vadAnalysisSeconds = 0.0
    var chunks: [Chunk] = []
    if chunkPolicy == "phonon" {
      let chunker = try PhononChunker(bundle: bundle, maximumSeconds: chunkSeconds)
      while let samples = try reader.read() {
        chunks += try await chunker.append(try STTMono16kPCM(samples: samples)).map {
          Chunk(samples: $0.pcm.samples, startSample: $0.startSample)
        }
      }
      chunks += try await chunker.append(try STTMono16kPCM(samples: []), final: true).map {
        Chunk(samples: $0.pcm.samples, startSample: $0.startSample)
      }
    } else if chunkPolicy == "quiet" || chunkPolicy == "silero" {
      let vad: SileroVAD?
      if chunkPolicy == "silero" {
        guard let path = option("--vad") else {
          throw STTError.invalidBundle("silero chunking requires --vad")
        }
        vad = try SileroVAD(directory: URL(fileURLWithPath: path), computePolicy: .cpu)
        let start = ProcessInfo.processInfo.systemUptime
        try await vad?.prepare()
        vadPreparationSeconds = ProcessInfo.processInfo.systemUptime - start
      } else {
        vad = nil
      }
      var chunker = try STTChunker(
        maximumSeconds: chunkSeconds, boundarySearchSeconds: boundarySearchSeconds)
      while let pcm = try reader.read() {
        chunker.append(try STTMono16kPCM(samples: pcm))
        if let vad {
          let start = ProcessInfo.processInfo.systemUptime
          chunker.appendSpeech(try await vad.analyze(try STTMono16kPCM(samples: pcm), final: false))
          vadAnalysisSeconds += ProcessInfo.processInfo.systemUptime - start
        }
        while let chunk = chunker.next() {
          chunks.append(Chunk(samples: chunk.pcm.samples, startSample: chunk.startSample))
        }
      }
      if let vad {
        let start = ProcessInfo.processInfo.systemUptime
        chunker.appendSpeech(try await vad.analyze(try STTMono16kPCM(samples: []), final: true))
        vadAnalysisSeconds += ProcessInfo.processInfo.systemUptime - start
        try? await vad.unload()
      }
      while let chunk = chunker.next(final: true) {
        chunks.append(Chunk(samples: chunk.pcm.samples, startSample: chunk.startSample))
      }
    } else if chunkPolicy == "learned" {
      let chunker = try ParakeetUltraChunker(bundle: bundle, maximumSeconds: chunkSeconds)
      let preparationStart = ProcessInfo.processInfo.systemUptime
      try await chunker.prepare()
      vadPreparationSeconds = ProcessInfo.processInfo.systemUptime - preparationStart
      while let pcm = try reader.read() {
        let start = ProcessInfo.processInfo.systemUptime
        let planned = try await chunker.append(try STTMono16kPCM(samples: pcm))
        vadAnalysisSeconds += ProcessInfo.processInfo.systemUptime - start
        chunks += planned.map { Chunk(samples: $0.pcm.samples, startSample: $0.startSample) }
      }
      let start = ProcessInfo.processInfo.systemUptime
      chunks += try await chunker.append(try STTMono16kPCM(samples: []), final: true).map {
        Chunk(samples: $0.pcm.samples, startSample: $0.startSample)
      }
      vadAnalysisSeconds += ProcessInfo.processInfo.systemUptime - start
      if let path = option("--vad-probabilities") {
        let source = try STTAudioFileReader(url: URL(fileURLWithPath: audio))
        var block: [Float] = []
        while let pcm = try source.read(), block.count < 120 * 16000 { block += pcm }
        let values = try await chunker.probabilities(try STTMono16kPCM(samples: Array(block.prefix(120 * 16000))))
        try values.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path)) }
      }
    } else if chunkPolicy == "fixed" {
      let capacity = Int((chunkSeconds * 16000).rounded())
      var pending: [Float] = []
      var start: Int64 = 0
      while let pcm = try reader.read() {
        pending.append(contentsOf: pcm)
        while pending.count >= capacity {
          chunks.append(Chunk(samples: Array(pending.prefix(capacity)), startSample: start))
          pending.removeFirst(capacity)
          start += Int64(capacity)
        }
      }
      if !pending.isEmpty { chunks.append(Chunk(samples: pending, startSample: start)) }
    } else {
      throw STTError.invalidBundle(
        "chunk policy must be fixed, quiet, silero, learned or phonon")
    }
    let planningSeconds = ProcessInfo.processInfo.systemUptime - planningStart
    if let path = option("--chunks") {
      let text =
        chunks.map { "\($0.startSample) \($0.samples.count)" }.joined(separator: "\n") + "\n"
      try text.write(toFile: path, atomically: true, encoding: .utf8)
    }
    if let path = option("--features-output"), let chunk = chunks.first {
      let pcm =
        bundle.leadingSilenceSamples > 0 && !chunk.samples.isEmpty
        ? [Float](repeating: 0, count: bundle.leadingSilenceSamples) + chunk.samples : chunk.samples
      let features = try ParakeetFeatures(directory: bundle.directory).extract(try STTMono16kPCM(samples: pcm))
      try features.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path)) }
    }
    var memoryPhases = ["audio_loaded": MemoryMetrics.snapshot()]
    let peak = Mutex<[String: UInt64]>(MemoryMetrics.snapshot())
    let sampler = Task.detached {
      while !Task.isCancelled {
        let values = MemoryMetrics.snapshot()
        peak.withLock { peaks in
          for (key, value) in values { peaks[key] = max(peaks[key, default: 0], value) }
        }
        try? await Task.sleep(for: .milliseconds(20))
      }
    }
    defer { sampler.cancel() }
    let diagnostics = option("--diagnostics").map { URL(fileURLWithPath: $0) }
    let validatesIntermediates = diagnostics != nil || args.contains("--validate-intermediates")
    if let diagnostics {
      try FileManager.default.createDirectory(at: diagnostics, withIntermediateDirectories: true)
    }
    let observer: (@Sendable (String, [Float]) throws -> Void)?
    if validatesIntermediates {
      observer = { name, values in
        guard values.allSatisfy(\.isFinite) else {
          throw STTError.invalidBundle("nonfinite Parakeet \(name) output")
        }
        if let directory = diagnostics {
          try values.withUnsafeBytes {
            try Data($0).write(to: directory.appendingPathComponent("\(name).f32"))
          }
        }
      }
    } else {
      observer = nil
    }
    let profile = Mutex<[String: [Double]]>([:])
    let timing: (@Sendable (String, Double) -> Void)?
    if args.contains("--profile") || args.contains("--decoder-profile") {
      timing = { name, seconds in profile.withLock { $0[name, default: []].append(seconds) } }
    } else {
      timing = nil
    }
    let placement =
      ParakeetDecoderPlacement(
        rawValue: option("--decoder") ?? bundle.runtimePolicy?.decoder ?? "cpu") ?? .cpu
    var decoderOptions: ParakeetDecoderOptions = []
    if args.contains("--decoder-reuse-outputs") || bundle.runtimePolicy?.decoderReuseOutputs == true
    {
      decoderOptions.insert(.reuseOutputs)
    }
    if args.contains("--decoder-cache-features")
      || bundle.runtimePolicy?.decoderCacheFeatures == true
    {
      decoderOptions.insert(.cachedFeatures)
    }
    if args.contains("--decoder-profile") { decoderOptions.insert(.profileTiming) }
    let encoderConcurrency =
      option("--encoder-concurrency").flatMap(Int.init) ?? bundle.runtimePolicy?.encoderConcurrency
      ?? 1
    let initializationStart = ProcessInfo.processInfo.systemUptime
    let runtime = try ParakeetTranscriber(
      bundle: bundle, decoderPlacement: placement,
      decoderOptions: decoderOptions,
      encoderConcurrency: encoderConcurrency,
      preparationProgress: { p in
        print(
          "Prepare \(p.asset) \(p.phase.rawValue) \(p.completedAssets)/\(p.totalAssets) \(p.seconds)s"
        )
      }, stageTiming: timing, diagnosticOutput: observer)
    let initializationSeconds = ProcessInfo.processInfo.systemUptime - initializationStart
    if let delay = option("--preparation-trace-delay").flatMap(Double.init) {
      print("Trace ready pid \(getpid())")
      try await Task.sleep(for: .seconds(delay))
    }
    let begin = ProcessInfo.processInfo.systemUptime
    try await runtime.prepare()
    let preparation = ProcessInfo.processInfo.systemUptime - begin
    let preparationStages = profile.withLock { $0 }
    memoryPhases["prepared"] = MemoryMetrics.snapshot()
    print("Prepared in \(preparation)s")
    var expected: [[Int]] = []
    var independentTexts: [String] = []
    for chunk in chunks {
      let result = try await runtime.transcribe(pcm: try STTMono16kPCM(samples: chunk.samples))
      expected.append(result.tokenIDs)
      independentTexts.append(result.text)
    }
    memoryPhases["warmed"] = MemoryMetrics.snapshot()
    if let ready = option("--ready-file") {
      try Data().write(to: URL(filePath: ready), options: .atomic)
    }
    try await waitForTraceFile("--release-file")
    if let delay = option("--trace-delay").flatMap(Double.init) {
      print("Trace ready pid \(getpid())")
      try await Task.sleep(for: .seconds(delay))
    }
    let maximumBatch = placement == .cpu ? 32 : 128
    let batchSize =
      option("--batch").flatMap(Int.init)
      ?? min(bundle.runtimePolicy?.decoderBatchSize ?? 1, maximumBatch)
    guard (1...maximumBatch).contains(batchSize) else {
      throw STTError.invalidBundle("batch size must be 1...\(maximumBatch) for this decoder")
    }
    var firstBatchTokens: [[Int]]?
    var runs: [[String: Any]] = []
    for index in 0..<(Int(option("--runs") ?? "3") ?? 3) {
      peak.withLock { $0 = MemoryMetrics.snapshot() }
      profile.withLock { $0.removeAll() }
      let thermal = ProcessInfo.processInfo.thermalState.rawValue
      let begin = ProcessInfo.processInfo.systemUptime
      var results: [STTTranscript] = []
      if batchSize > 1 {
        for first in stride(from: 0, to: chunks.count, by: batchSize) {
          results += try await runtime.transcribeBatch(
            pcm: try chunks[first..<min(chunks.count, first + batchSize)].map { try STTMono16kPCM(samples: $0.samples) })
        }
      } else {
        for chunk in chunks { results.append(try await runtime.transcribe(pcm: try STTMono16kPCM(samples: chunk.samples))) }
      }
      let seconds = ProcessInfo.processInfo.systemUptime - begin
      let endMemory = MemoryMetrics.snapshot()
      peak.withLock { peaks in
        for (key, value) in endMemory { peaks[key] = max(peaks[key, default: 0], value) }
      }
      let tokens = results.map(\.tokenIDs)
      let differences = expected.indices.filter { tokens[$0] != expected[$0] }
      guard differences.isEmpty || (args.contains("--allow-decoder-rounding") && placement != .cpu)
      else {
        throw STTError.invalidBundle(
          "Parakeet batch differs from separate decoding in \(differences.count) chunks")
      }
      if let firstBatchTokens, tokens != firstBatchTokens {
        throw STTError.invalidBundle("unstable Parakeet token sequence")
      }
      firstBatchTokens = tokens
      let text = results.map(\.text).joined(separator: " ")
      let duration = Double(chunks.reduce(0) { $0 + $1.samples.count }) / 16000
      runs.append([
        "run": index + 1, "inference_seconds": seconds, "audio_seconds": duration,
        "rtfx": duration / seconds, "text": text, "token_ids": results.map(\.tokenIDs),
        "word_timings": try JSONSerialization.jsonObject(
          with: JSONEncoder().encode(results.map(\.wordTimings))),
        "token_timings": try JSONSerialization.jsonObject(
          with: JSONEncoder().encode(results.map(\.tokenTimings))),
        "different_from_separate_decoding_chunks": differences,
        "peak_footprint_bytes": peak.withLock { $0["client_footprint", default: 0] },
        "sampled_peak_bytes": peak.withLock { $0 }, "end_memory_bytes": endMemory,
        "thermal_start": thermal,
        "stage_seconds": profile.withLock { $0 },
        "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
      ])
      print("Run \(index + 1): \(seconds)s, \(duration / seconds)x, memory \(peak.withLock { $0 })")
      if chunks.count == 1 { print(text) }
    }
    var compilerPlacement: [String: STTModelPlacement] = [:]
    let usedAssets =
      (bundle.fusedSubsampling ? [] : ["subsampling"]) + bundle.encoderAssetNames
      + (placement == .cpu
        ? [] : (bundle.batchedDecoderOnly ? ["decoder_batch"] : ["decoder", "decoder_batch"]))
    for name in usedAssets {
      guard
        let asset = ["aimodelc", "aimodel"].map({
          bundle.directory.appendingPathComponent("\(name).\($0)")
        })
        .first(where: { FileManager.default.fileExists(atPath: $0.path) })
      else {
        throw STTError.invalidBundle("missing Core AI asset \(name)")
      }
      let device: ComputeUnitKind =
        name.hasPrefix("decoder") && placement == .gpu ? .gpu : .neuralEngine
      compilerPlacement[asset.lastPathComponent] = STTModelCache.placement(
        for: asset.resolvingSymlinksInPath(),
        options: SpecializationOptions(preferredComputeUnitKind: device))
    }
    if let measured = option("--measurement-finished-file") {
      try Data().write(to: URL(filePath: measured), options: .atomic)
    }
    try await waitForTraceFile("--trace-finished-file")
    try? await runtime.unload()
    memoryPhases["unloaded"] = MemoryMetrics.snapshot()
    let report: [String: Any] = [
      "backend": "Core AI, ANE preferred", "model": model, "audio": audio,
      "precision": bundle.precision, "decoder_placement": placement.rawValue,
      "decoder_batch_size": batchSize,
      "encoder_concurrency": encoderConcurrency,
      "encoder_batch_size": bundle.encoderBatchSize,
      "encoder_batch_layout": bundle.encoderBatchLayout,
      "external_encoder_weights": bundle.externalEncoderWeights,
      "batched_decoder_only": bundle.batchedDecoderOnly,
      "decoder_options": decoderOptions.rawValue, "fused_subsampling": bundle.fusedSubsampling,
      "chunk_policy": chunkPolicy, "chunk_seconds": chunkSeconds, "chunk_overlap_seconds": 0,
      "boundary_search_seconds": boundarySearchSeconds as Any? ?? NSNull(),
      "vad_bundle": option("--vad") as Any? ?? NSNull(),
      "planning_seconds": planningSeconds, "vad_preparation_seconds": vadPreparationSeconds,
      "vad_analysis_seconds": vadAnalysisSeconds,
      "repository": bundle.repository, "revision": bundle.revision,
      "preparation_seconds": preparation,
      "host_initialization_seconds": initializationSeconds,
      "preparation_stage_seconds": preparationStages,
      "compiler_placement": try JSONSerialization.jsonObject(
        with: JSONEncoder().encode(compilerPlacement)),
      "public_cache_invalidated": args.contains("--respecialize"),
      "preparation_scope":
        "runtime.prepare(): Core AI model initialization and function loading, plus external encoder weight expansion when configured; host decoder initialization, audio I/O, chunk planning, warmup and inference excluded",
      "timing_scope":
        "Prepared runtime; includes CPU frontend and all model stages; file reading and chunk planning excluded",
      "diagnostics": diagnostics != nil, "validates_intermediates": validatesIntermediates,
      "frame_buckets": bundle.frameBuckets,
      "memory_phases_bytes": memoryPhases,
      "memory_scope":
        "Current public task ledgers, sampled every 20 ms. Client plus neural/accelerator no-footprint sums simultaneous nonoverlapping attribution; accelerator includes neural and graphics. Excludes unattributed compiler/driver/system memory. Per-field peaks must not be added.",
      "separate_decoding_text": independentTexts.joined(separator: " "),
      "separate_decoding_token_ids": expected,
      "chunks": chunks.map {
        ["start_sample": $0.startSample, "sample_count": Int64($0.samples.count)]
      }, "runs": runs,
    ]
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
      .write(to: URL(fileURLWithPath: output))
  }
}
