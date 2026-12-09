import AVFoundation
import CryptoKit
import Darwin
import Foundation
import Glade
import GladeMingTiny
import MLX
import Synchronization

private struct TinyBenchmarkOptions {
  let model, output: URL
  let text, policy, voice: String
  let language, referenceTranscript: String?
  var gladeLanguage: GladeLanguage? { language.flatMap(GladeLanguage.init(identifier:)) }
  let referenceAudio: URL?
  let compute: MOSSCodecComputePolicy
  let runs: Int
  let seed: UInt64
  let gates: [String: URL]

  init(arguments: [String]) throws {
    let allowed: Set<String> = [
      "--model", "--output", "--text", "--text-file", "--language", "--voice",
      "--voice-file", "--voice-transcript", "--runs", "--seed", "--policy", "--device",
      "--ready-file", "--release-file", "--measurement-finished-file", "--trace-finished-file",
    ]
    guard arguments.count.isMultiple(of: 2) else {
      throw TTSError.invalidRequest("Each Tiny benchmark option needs a value")
    }
    var values: [String: String] = [:]
    for i in stride(from: 0, to: arguments.count, by: 2) {
      let name = arguments[i]
      guard allowed.contains(name), values[name] == nil else {
        throw TTSError.invalidRequest("Unknown or repeated Tiny benchmark option: \(name)")
      }
      values[name] = arguments[i + 1]
    }
    guard let model = values["--model"], let output = values["--output"],
      let runs = Int(values["--runs"] ?? "3"), (1...100).contains(runs),
      let seed = UInt64(values["--seed"] ?? "1234"),
      let compute = MOSSCodecComputePolicy(rawValue: values["--device"] ?? "ane"),
      compute == .neuralEngine || compute == .gpu,
      ["phased", "overlapped"].contains(values["--policy"] ?? "phased"),
      values["--text"] == nil || values["--text-file"] == nil
    else { throw TTSError.invalidRequest("Invalid Tiny benchmark configuration") }
    let audio = values["--voice-file"].map { URL(filePath: $0) }
    guard (audio != nil) == (values["--voice-transcript"] != nil),
      audio == nil || values["--voice"] == nil,
      audio != nil || values["--language"] == nil
    else {
      throw TTSError.invalidRequest(
        "Use either --voice NAME, or --voice-file AUDIO with --voice-transcript TEXT; "
          + "only a reference-conditioned request accepts --language")
    }
    self.model = URL(filePath: model)
    self.output = URL(filePath: output)
    self.runs = runs
    self.seed = seed
    self.compute = compute
    self.policy = values["--policy"] ?? "phased"
    self.voice = values["--voice"] ?? (audio == nil ? "US_James" : "reference-conditioned")
    self.language = values["--language"]
    self.referenceAudio = audio
    self.referenceTranscript = values["--voice-transcript"]
    self.text =
      try values["--text-file"].map { try String(contentsOfFile: $0, encoding: .utf8) }
      ?? values["--text"]
      ?? "Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade."
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw TTSError.invalidRequest("Tiny benchmark text is empty")
    }
    let names = [
      "--ready-file", "--release-file", "--measurement-finished-file", "--trace-finished-file",
    ]
    gates = Dictionary(
      uniqueKeysWithValues: names.compactMap { name in
        values[name].map { (name, URL(filePath: $0)) }
      })
    guard gates.isEmpty || gates.count == names.count else {
      throw TTSError.invalidRequest("Tracing requires all four gate files")
    }
    let destinations =
      [self.output, waveform("warmup")]
      + (0..<runs).map { waveform("run-\($0)") } + Array(gates.values)
    guard
      Set(destinations.map { $0.resolvingSymlinksInPath().standardizedFileURL.path }).count
        == destinations.count
    else {
      throw TTSError.invalidRequest(
        "Benchmark output, waveforms and trace gates must have distinct paths")
    }
    for url in destinations {
      guard !FileManager.default.fileExists(atPath: url.path) else {
        throw TTSError.invalidRequest(
          "Refusing to overwrite benchmark evidence or a trace gate: \(url.path)")
      }
    }
  }

  func waveform(_ suffix: String) -> URL {
    URL(filePath: output.path + ".\(suffix).wav")
  }
}

private struct TinyStageMetrics {
  var seconds: [String: Double] = [:]
  var calls: [String: Int] = [:]
}

/// One ordinary full-text request, with opt-in source-chunk evidence for
/// diagnosing joins and early stops. No warmups or throughput claims.
func renderTiny(arguments: [String]) async throws {
  let options = try TinyBenchmarkOptions(
    arguments: arguments.contains("--runs") ? arguments : arguments + ["--runs", "1"])
  guard options.runs == 1, options.gates.isEmpty else {
    throw TTSError.invalidRequest("A listening render uses one pass and no trace gates")
  }
  try FileManager.default.createDirectory(
    at: options.output.deletingLastPathComponent(), withIntermediateDirectories: true)
  struct Chunk: Codable, Sendable {
    let order: [Int]
    let source: String
    let targetText: String
    let seed: UInt64
    let task, language: String?
    let promptTokenIDs, speakerPositions: [Int]
    let acousticStart: Int?
    let minimumDecodeSteps, maximumDecodeSteps: Int
    let startSeconds, audioSeconds: Double
  }
  struct Capture {
    var pcm: [Float] = []
    var chunks: [Chunk] = []
  }
  let capture = Mutex(Capture())
  let references =
    try options.referenceAudio.map {
      [
        MingTinyVoiceReference(
          audio: try TTSVoiceReference(audioURL: $0), transcript: options.referenceTranscript)
      ]
    } ?? []
  let execution: TTSExecutionPolicy = options.policy == "phased" ? .phased() : .overlapped
  let bundle = try MingTinyModelBundle(directory: options.model)
  let runtime = try MingTinySynthesizer(
    bundle: bundle,
    task: references.isEmpty ? .voice(options.voice) : .speech,
    references: references, audioComputePolicy: options.compute, executionPolicy: execution)
  do {
    try await runtime.prepare()
    let session = TTSSynthesisSession(runtime)
    let metrics = try await session.offline(
      [TTSRequest(.text(options.text), language: options.gladeLanguage, seed: options.seed)],
      execution: execution
    ) { chunk in
      guard case .text(let source) = chunk.input else {
        throw TTSError.unsupportedInput("Expected text")
      }
      let target = source.split(whereSeparator: \.isWhitespace).joined(separator: " ")
      let description = try await runtime.describePrompt(text: target, language: options.gladeLanguage)
      capture.withLock {
        $0.chunks.append(
          Chunk(
            order: chunk.order, source: source,
            targetText: target,
            seed: options.seed,
            task: description.request.name, language: description.request.targetLanguage,
            promptTokenIDs: description.input.ids,
            speakerPositions: description.input.speakerPositions,
            acousticStart: description.input.acousticStart,
            minimumDecodeSteps: description.request.minimumDecodeSteps,
            maximumDecodeSteps: description.request.maximumDecodeSteps,
            startSeconds: Double($0.pcm.count) / 44100, audioSeconds: chunk.audio.audioSeconds))
        $0.pcm += chunk.audio.pcm
      }
    }
    let collected = capture.withLock { $0 }
    try tinyWriteWaveform(
      try TTSAudio(pcm: collected.pcm, sampleRate: 44100), to: options.waveform("run-0"))
    struct ModelIdentity: Codable {
      let repository, revision, source_repository, source_revision: String
    }
    let modelIdentity = try JSONDecoder().decode(
      ModelIdentity.self, from: Data(contentsOf: options.model.appending(path: "metadata.json")))
    struct Report: Encodable {
      let purpose = "Functional full-text listening render; not a throughput benchmark"
      let controller = "Glade full-text controller"
      let model: ModelIdentity
      let audioComputePreference, executionPolicy: String
      let referenceAudioSHA256, referenceTranscript: String?
      let modelMetadataSHA256, languageManifestSHA256: String
      let executableSHA256: String?
      let chunks: [Chunk]
      let generationStatistics: TTSGenerationStatistics?
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(
      Report(
        model: modelIdentity,
        audioComputePreference: options.compute.rawValue, executionPolicy: options.policy,
        referenceAudioSHA256: try options.referenceAudio.map(tinyFileSHA256),
        referenceTranscript: options.referenceTranscript,
        modelMetadataSHA256: try tinyFileSHA256(options.model.appending(path: "metadata.json")),
        languageManifestSHA256: try tinyFileSHA256(
          bundle.languageDirectory.appending(path: "mapped-weights.json")),
        executableSHA256: try Bundle.main.executableURL.map(tinyFileSHA256),
        chunks: collected.chunks, generationStatistics: metrics.generationStatistics)
    )
    .write(to: options.output, options: .atomic)
    try await runtime.unload()
  } catch {
    try? await runtime.unload()
    throw error
  }
}

private func tinyMemory() -> [String: UInt64] {
  var info = task_vm_info_data_t()
  var count = mach_msg_type_number_t(
    MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
  let status = withUnsafeMutablePointer(to: &info) {
    $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
      task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
    }
  }
  var result: [String: UInt64] = [
    "mlx_active_bytes": UInt64(Memory.activeMemory),
    "mlx_cached_bytes": UInt64(Memory.cacheMemory),
  ]
  if status == KERN_SUCCESS {
    let neural = UInt64(max(0, info.ledger_tag_neural_nofootprint_total))
    result["resident_bytes"] = info.resident_size
    result["phys_footprint_bytes"] = info.phys_footprint
    result["neural_nofootprint_bytes"] = neural
    result["phys_footprint_plus_neural_bytes"] = info.phys_footprint + neural
  }
  return result
}

private func tinyCPUSeconds() -> Double? {
  var usage = rusage()
  guard getrusage(RUSAGE_SELF, &usage) == 0 else { return nil }
  return Double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec)
    + Double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1_000_000
}

private func tinyWriteWaveform(_ audio: TTSAudio, to url: URL) throws {
  guard audio.channels == 1, audio.sampleRate == 44100, !audio.pcm.isEmpty,
    audio.pcm.count <= Int(UInt32.max), audio.pcm.allSatisfy(\.isFinite),
    let format = AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 1),
    let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(audio.pcm.count))
  else { throw TTSError.invalidRequest("Invalid Tiny benchmark waveform") }
  pcm.frameLength = pcm.frameCapacity
  audio.pcm.withUnsafeBufferPointer {
    pcm.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count)
  }
  let file = try AVAudioFile(forWriting: url, settings: format.settings)
  try file.write(from: pcm)
}

private func tinyWaitForGate(_ url: URL?) async throws {
  guard let url else { return }
  let deadline = ProcessInfo.processInfo.systemUptime + 300
  while !FileManager.default.fileExists(atPath: url.path) {
    try Task.checkCancellation()
    guard ProcessInfo.processInfo.systemUptime < deadline else {
      throw TTSError.invalidRequest("Trace driver did not create \(url.lastPathComponent)")
    }
    try await Task.sleep(for: .milliseconds(50))
  }
}

private func tinyWriteJSON(_ value: [String: Any], to url: URL) throws {
  try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
    .write(to: url, options: .atomic)
}

private func tinyFileSHA256(_ url: URL) throws -> String {
  SHA256.hash(data: try Data(contentsOf: url)).map { String(format: "%02x", $0) }.joined()
}

private func tinyProgress(_ message: String) {
  FileHandle.standardOutput.write(Data((message + "\n").utf8))
}

func benchmarkTiny(arguments: [String]) async throws {
  let options = try TinyBenchmarkOptions(arguments: arguments)
  try FileManager.default.createDirectory(
    at: options.output.deletingLastPathComponent(), withIntermediateDirectories: true)
  let stages = Mutex(TinyStageMetrics())
  let peaks = Mutex<[String: UInt64]>([:])
  let sampler = Task.detached {
    while !Task.isCancelled {
      // Take the sample under the same lock as resets so an earlier sample
      // cannot be attributed to the next measurement interval.
      peaks.withLock { peak in
        for (key, value) in tinyMemory() { peak[key] = max(peak[key, default: 0], value) }
      }
      try? await Task.sleep(for: .milliseconds(20))
    }
  }
  defer { sampler.cancel() }
  func resetMetrics() {
    stages.withLock { $0 = TinyStageMetrics() }
    peaks.withLock { $0 = tinyMemory() }
  }
  func captureMetrics() -> [String: Any] {
    let memory = peaks.withLock { peak in
      for (key, value) in tinyMemory() { peak[key] = max(peak[key, default: 0], value) }
      return peak
    }
    let stage = stages.withLock { $0 }
    return ["stage_seconds": stage.seconds, "stage_calls": stage.calls, "memory_peaks": memory]
  }
  resetMetrics()
  let preparationStart = ProcessInfo.processInfo.systemUptime
  let bundle = try MingTinyModelBundle(directory: options.model)
  let references =
    try options.referenceAudio.map {
      [
        MingTinyVoiceReference(
          audio: try TTSVoiceReference(audioURL: $0), transcript: options.referenceTranscript)
      ]
    } ?? []
  let runtime = try MingTinySynthesizer(
    bundle: bundle, task: references.isEmpty ? .voice(options.voice) : .speech,
    references: references, audioComputePolicy: options.compute,
    executionPolicy: options.policy == "phased" ? .phased() : .overlapped,
    timing: { name, seconds in
      stages.withLock {
        $0.seconds[name, default: 0] += seconds
        $0.calls[name, default: 0] += 1
      }
    })
  do {
    tinyProgress("Tiny preparation starting")
    try await runtime.prepare()
    let preparationSeconds = ProcessInfo.processInfo.systemUptime - preparationStart
    let preparationMetrics = captureMetrics()
    tinyProgress("Tiny prepared in \(preparationSeconds)s; same-text warmup starting")
    resetMetrics()
    let warmStart = ProcessInfo.processInfo.systemUptime
    let beforeWarm = await runtime.generationStatistics
    let warm = try await runtime.synthesize(
      text: options.text, language: options.gladeLanguage, seed: options.seed)
    let warmGeneration = await runtime.generationStatistics.since(beforeWarm)
    let warmSeconds = ProcessInfo.processInfo.systemUptime - warmStart
    let warmMetrics = captureMetrics()
    try tinyWriteWaveform(warm.audio, to: options.waveform("warmup"))
    tinyProgress("Tiny warmup completed in \(warmSeconds)s; \(warm.latentFrames) latent frames")
    if let ready = options.gates["--ready-file"] {
      try Data().write(to: ready, options: .atomic)
    }
    try await tinyWaitForGate(options.gates["--release-file"])
    var measurements: [[String: Any]] = []
    for index in 0..<options.runs {
      try Task.checkCancellation()
      tinyProgress("Tiny measured run \(index + 1)/\(options.runs) starting")
      resetMetrics()
      let beforeRun = await runtime.generationStatistics
      let cpuStart = tinyCPUSeconds()
      let started = ProcessInfo.processInfo.systemUptime
      let result = try await runtime.synthesize(
        text: options.text, language: options.gladeLanguage, seed: options.seed)
      let generation = await runtime.generationStatistics.since(beforeRun)
      let seconds = ProcessInfo.processInfo.systemUptime - started
      let cpuEnd = tinyCPUSeconds()
      var row = captureMetrics()
      let waveform = options.waveform("run-\(index)")
      try tinyWriteWaveform(result.audio, to: waveform)
      guard seconds.isFinite, seconds > 0 else {
        throw TTSError.invalidRequest("Invalid Tiny benchmark duration")
      }
      row["index"] = index
      row["seconds"] = seconds
      row["audio_seconds"] = result.audio.audioSeconds
      row["rtfx"] = result.audio.audioSeconds / seconds
      row["native_utterances"] = result.nativeUtterances
      row["generation_statistics"] = try JSONSerialization.jsonObject(
        with: JSONEncoder().encode(generation))
      row["latent_frames"] = result.latentFrames
      row["stop_probabilities"] = result.stopProbabilities
      row["waveform"] = waveform.path
      row["waveform_sha256"] = try tinyFileSHA256(waveform)
      if let cpuStart, let cpuEnd { row["process_cpu_seconds"] = max(0, cpuEnd - cpuStart) }
      measurements.append(row)
      tinyProgress(
        "Tiny run \(index + 1): \(result.audio.audioSeconds)s audio / \(seconds)s = \(result.audio.audioSeconds / seconds)x"
      )
    }
    let language = try await runtime.resolvedLanguage(
      for: TTSRequest(.text(options.text), language: options.gladeLanguage, seed: options.seed))
    let metadataURL = options.model.appending(path: "metadata.json")
    let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: metadataURL))
    let referenceHash = try options.referenceAudio.map {
      try TTSVoiceReference(audioURL: $0).audioFingerprint()
    }
    try tinyWriteJSON(
      [
        "runtime": "Glade", "harness": "ming-tiny-bench", "model_metadata": metadata,
        "model_metadata_sha256": try tinyFileSHA256(metadataURL),
        "language_manifest_sha256": try tinyFileSHA256(
          bundle.languageDirectory.appending(path: "mapped-weights.json")),
        "text": options.text, "language": language.identifier, "voice": options.voice,
        "reference_audio": options.referenceAudio?.path as Any? ?? NSNull(),
        "reference_audio_sha256": referenceHash as Any? ?? NSNull(),
        "reference_transcript": options.referenceTranscript as Any? ?? NSNull(),
        "seed": options.seed, "audio_device_preference": options.compute.rawValue,
        "language_backend": "MLX GPU", "execution_policy": options.policy,
        "phase_boundary": "complete_utterance", "incremental_audio": false,
        "timing_scope": "warm_text_to_audio", "concurrent_requests": 1,
        "timing_includes_recurring_phase_loading": true,
        "stage_timings_may_be_nested": true,
        "memory_sample_interval_ms": 20,
        "memory_counters_overlap":
          "MLX active/cache and resident bytes are diagnostic views, not additions to physical footprint",
        "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
        "preparation_seconds": preparationSeconds, "preparation": preparationMetrics,
        "warmup_seconds": warmSeconds, "warmup": warmMetrics,
        "warmup_waveform": options.waveform("warmup").path,
        "warmup_native_utterances": warm.nativeUtterances,
        "warmup_generation_statistics": try JSONSerialization.jsonObject(
          with: JSONEncoder().encode(warmGeneration)),
        "utterance_planning": "Glade full-text controller", "runs": measurements,
        "compiler_placement": STTModelCache.loadedPlacements(in: bundle.directory).map { loaded in
          [
            "asset": loaded.asset.lastPathComponent, "status": loaded.placement.status.rawValue,
            "detail": loaded.placement.detail, "functions": loaded.placement.functions,
          ] as [String: Any]
        },
      ], to: options.output)
    if let finished = options.gates["--measurement-finished-file"] {
      try Data().write(to: finished, options: .atomic)
    }
    try await tinyWaitForGate(options.gates["--trace-finished-file"])
    try await runtime.unload()
  } catch {
    try? await runtime.unload()
    throw error
  }
}
