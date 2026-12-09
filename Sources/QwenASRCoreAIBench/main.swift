import CoreAI
import Darwin
import Foundation
import Glade
import Synchronization

private struct MemoryCheckpoint: Codable, Sendable {
  let event: String
  let seconds: Double
  let bytes: [String: UInt64]
}

@main struct QwenASRBenchmark {
  static func main() async {
    setbuf(stdout, nil)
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
    if let manifest = option("--gpu-shape-probe"), let output = option("--output") {
      try await GPUShapeProbe.run(
        manifest: URL(filePath: manifest), output: URL(filePath: output),
        variant: option("--probe-variant") ?? "dynamic", frequent: args.contains("--frequent"),
        clear: args.contains("--clear-cache"))
      return
    }
    if let asset = option("--probe-asset"), let output = option("--output") {
      try await probeAsset(
        URL(filePath: asset), output: URL(filePath: output),
        order: option("--probe-order")?.split(separator: ",").map(String.init))
      return
    }
    guard let model = option("--model"), let output = option("--output"),
      (option("--audio") != nil) != (option("--manifest") != nil)
    else {
      throw STTError.invalidBundle(
        "--model BUNDLE --audio FILE --output JSON [--batch 8] [--decoder ane|gpu] [--runs 3] [--capture-dir DIR]"
      )
    }
    let bundle = try QwenASRModelBundle(directory: URL(filePath: model))
    let batch = Int(option("--batch") ?? "\(bundle.decoderBatches.last!)") ?? 0
    let runs = Int(option("--runs") ?? "3") ?? 0
    guard bundle.decoderBatches.contains(batch), runs > 0,
      let placement = QwenASRDecoderPlacement(rawValue: option("--decoder") ?? "ane")
    else {
      throw STTError.invalidBundle("unsupported batch, decoder placement or run count")
    }
    let files =
      try option("--manifest").map {
        try JSONDecoder().decode([String].self, from: Data(contentsOf: URL(filePath: $0)))
      }
      ?? [option("--audio")!]
    guard !files.isEmpty else { throw STTError.invalidBundle("empty audio manifest") }
    let maximum = Int(bundle.maximumAudioSeconds * 16000)
    var chunks: [[Float]] = []
    for file in files {
      let reader = try STTAudioFileReader(url: URL(filePath: file))
      var pcm: [Float] = []
      pcm.reserveCapacity(maximum)
      while let part = try reader.read() {
        var offset = 0
        while offset < part.count {
          let count = min(maximum - pcm.count, part.count - offset)
          pcm.append(contentsOf: part[offset..<offset + count])
          offset += count
          if pcm.count == maximum {
            chunks.append(pcm)
            pcm = []
            pcm.reserveCapacity(maximum)
          }
        }
      }
      if !pcm.isEmpty { chunks.append(pcm) }
    }
    let samples = chunks.reduce(0) { $0 + $1.count }
    let stages = Mutex<[String: [Double]]>([:])
    let captures = Mutex(true)
    let auditStart = ProcessInfo.processInfo.systemUptime
    let audit = Mutex<[MemoryCheckpoint]>([])
    let checkpoint: (@Sendable (String) -> Void)?
    if args.contains("--memory-audit") {
      checkpoint = { name in
        let row = MemoryCheckpoint(
          event: name, seconds: ProcessInfo.processInfo.systemUptime - auditStart,
          bytes: MemoryMetrics.snapshot())
        audit.withLock { $0.append(row) }
      }
    } else {
      checkpoint = nil
    }
    checkpoint?("before_runtime_init")
    let captureURL = option("--capture-dir").map { URL(filePath: $0) }
    guard captureURL == nil || chunks.count == 1 else {
      throw STTError.invalidBundle("capture requires one chunk")
    }
    if let captureURL {
      try FileManager.default.createDirectory(at: captureURL, withIntermediateDirectories: true)
    }
    let observer: (@Sendable (String, [Float]) throws -> Void)?
    if let captureURL {
      observer = { name, values in
        guard captures.withLock({ $0 }) else { return }
        try values.withUnsafeBytes {
          try Data($0).write(to: captureURL.appendingPathComponent(name + ".f32"))
        }
      }
    } else {
      observer = nil
    }
    let runtime = try QwenASRTranscriber(
      bundle: bundle, language: option("--language").flatMap(GladeLanguage.init(identifier:)), decoderPlacement: placement,
      preparationProgress: { p in print(p.phase.rawValue, p.asset, p.seconds) },
      stageTiming: { name, time in stages.withLock { $0[name, default: []].append(time) } },
      diagnosticOutput: observer,
      memoryCheckpoint: checkpoint)
    checkpoint?("after_runtime_init")
    let start = ProcessInfo.processInfo.systemUptime
    let peak = Mutex(MemoryMetrics.snapshot())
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
    try await runtime.prepare()
    let preparation = ProcessInfo.processInfo.systemUptime - start
    print("Prepared", preparation)
    checkpoint?("after_prepare")
    let preparationStages = stages.withLock { $0 }
    var placementEvidence: [String: STTModelPlacement] = [:]
    for name in args.contains("--skip-placement") ? [] : bundle.modelNames {
      let url = bundle.directory.appendingPathComponent(name + ".aimodel")
      placementEvidence[name + "/ane"] = STTModelCache.placement(for: url)
      if placement == .gpu && (name.hasPrefix("text_") || name == "head") {
        placementEvidence[name + "/gpu"] = STTModelCache.placement(
          for: url,
          options: SpecializationOptions(preferredComputeUnitKind: .gpu))
      }
    }
    print("Placement", placementEvidence.mapValues { $0.status.rawValue })
    checkpoint?("after_placement")
    var rows: [[String: Any]] = []
    var expected: [[Int]]?
    for run in 0...runs {
      if run == 1 {
        if let ready = option("--ready-file") {
          try Data().write(to: URL(filePath: ready), options: .atomic)
        }
        try await waitForTraceFile("--release-file")
      }
      if run == 1, let delay = option("--trace-delay").flatMap(Double.init) {
        print("Trace ready pid", getpid())
        try await Task.sleep(for: .seconds(delay))
      }
      stages.withLock { $0.removeAll() }
      peak.withLock { $0 = MemoryMetrics.snapshot() }
      let thermal = ProcessInfo.processInfo.thermalState.rawValue
      let begin = ProcessInfo.processInfo.systemUptime
      var results: [STTTranscript] = []
      for first in stride(from: 0, to: chunks.count, by: batch) {
        results += try await runtime.transcribeBatch(
          pcm: try Array(chunks[first..<min(chunks.count, first + batch)]).map {
            try STTMono16kPCM(samples: $0)
          })
      }
      let seconds = ProcessInfo.processInfo.systemUptime - begin
      checkpoint?("run_\(run)_returned")
      captures.withLock { $0 = false }
      let tokens = results.map(\.tokenIDs)
      guard expected == nil || tokens == expected else {
        throw STTError.invalidBundle("unstable Qwen ASR token IDs")
      }
      expected = tokens
      let text = results.map(\.text).joined(separator: " ")
      rows.append([
        "warmup": run == 0, "inference_seconds": seconds, "rtfx": Double(samples) / 16000 / seconds,
        "text": text, "token_ids": tokens, "stage_seconds": stages.withLock { $0 },
        "chunk_texts": results.map(\.text),
        "sampled_peak_bytes": peak.withLock { $0 }, "end_memory_bytes": MemoryMetrics.snapshot(),
        "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
      ])
      print("Run", run, seconds, "seconds", Double(samples) / 16000 / seconds, "RTFx")
      if chunks.count == 1 { print(text) }
    }
    let waitForTrace = option("--trace-finished-file") != nil
    if !waitForTrace { try? await runtime.unload() }
    if checkpoint != nil && !waitForTrace {
      try await Task.sleep(for: .seconds(1))
      checkpoint?("unloaded_after_one_second")
    }
    let report: [String: Any] = [
      "repository": bundle.repository, "revision": bundle.revision,
      "precision": bundle.precision, "decoder_placement": placement.rawValue, "batch_size": batch,
      "preparation_seconds": preparation, "preparation_stage_seconds": preparationStages,
      "audio_seconds": Double(samples) / 16000, "chunks": chunks.map(\.count), "runs": rows,
      "placement_evidence": try JSONSerialization.jsonObject(
        with: JSONEncoder().encode(placementEvidence)),
      "memory_scope":
        "Public task ledgers sampled every 20 ms; combined client and neural no-footprint attribution excludes unattributed system memory. Do not add per-field peaks.",
      "timing_scope":
        "Prepared runtime: CPU features, audio encoder, text prefill and autoregressive generation; excludes file I/O, preparation and report writing",
      "diagnostics": captureURL != nil,
    ]
    var auditedReport = report
    if checkpoint != nil {
      auditedReport["memory_audit"] = try JSONSerialization.jsonObject(
        with: JSONEncoder().encode(audit.withLock { $0 }))
    }
    try JSONSerialization.data(
      withJSONObject: auditedReport, options: [.prettyPrinted, .sortedKeys]
    ).write(to: URL(filePath: output))
    if let measured = option("--measurement-finished-file") {
      try Data().write(to: URL(filePath: measured), options: .atomic)
    }
    try await waitForTraceFile("--trace-finished-file")
    if waitForTrace { try? await runtime.unload() }
  }

  static func probeAsset(_ asset: URL, output: URL, order: [String]?) async throws {
    var rows: [MemoryCheckpoint] = []
    let start = ProcessInfo.processInfo.systemUptime
    func checkpoint(_ name: String) {
      let row = MemoryCheckpoint(
        event: name, seconds: ProcessInfo.processInfo.systemUptime - start,
        bytes: MemoryMetrics.snapshot())
      rows.append(row)
      print(name, row.bytes)
    }
    checkpoint("before_specialization")
    var model: AIModel? = try await STTModelCache.load(
      contentsOf: asset, options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
    checkpoint("after_specialization")
    var functions: [String: InferenceFunction] = [:]
    for name in order ?? model!.functionNames.sorted() {
      functions[name] = try autoreleasepool { try model!.loadFunction(named: name) }
      checkpoint("loaded_" + name)
    }
    for name in functions.keys.sorted() {
      guard let function = functions[name] else { throw STTError.missingOutput(name) }
      var inputs: [String: NDArray] = [:]
      for key in function.descriptor.inputNames {
        guard case .ndArray(let descriptor) = function.descriptor.inputDescriptor(of: key) else {
          throw STTError.invalidBundle("non-tensor probe input")
        }
        var value = NDArray(shape: descriptor.shape, scalarType: .float16)
        value.mutableView(as: Float16.self).withUnsafeMutablePointer { pointer, shape, strides in
          for b in 0..<shape[0] {
            for c in 0..<shape[1] {
              for h in 0..<shape[2] {
                for w in 0..<shape[3] {
                  pointer[b * strides[0] + c * strides[1] + h * strides[2] + w * strides[3]] =
                    key == "cos" ? 1 : 0
                }
              }
            }
          }
        }
        inputs[key] = value
      }
      var result = try await function.run(inputs: inputs)
      for key in Array(result.names) { _ = result.remove(key) }
      checkpoint("ran_" + name)
    }
    functions.removeAll()
    model = nil
    checkpoint("unloaded")
    try await Task.sleep(for: .seconds(1))
    checkpoint("unloaded_after_one_second")
    try JSONEncoder().encode(rows).write(to: output)
  }
}
