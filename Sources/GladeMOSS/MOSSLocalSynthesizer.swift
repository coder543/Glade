import Foundation
import Glade
import MLX

public struct MOSSLocalModelBundle: Sendable {
  public let languageDirectory, codecDirectory: URL
  public init(languageDirectory: URL, codecDirectory: URL) throws {
    let configuration = try JSONDecoder().decode(
      MOSSLocalLanguage.Configuration.self,
      from: Data(contentsOf: languageDirectory.appending(path: "config.json")))
    try configuration.validate()
    _ = try MOSSMappedWeights(directory: languageDirectory, modelFamily: "moss_tts_local_v1_5")
    guard
      FileManager.default.fileExists(
        atPath: languageDirectory.appending(path: "tokenizer.json").path)
    else {
      throw MOSSError.invalidBundle("Missing Local tokenizer")
    }
    let codec =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: codecDirectory.appending(path: "metadata.json"))) as? [String: Any]
    guard codec?["schema_version"] as? Int == 2, codec?["sample_rate"] as? Int == 48000,
      codec?["codebooks"] as? Int == 12, codec?["channels"] as? Int == 2
    else {
      throw MOSSError.invalidBundle(
        "Local Transformer requires the v2 stereo codec with twelve codebooks")
    }
    self.languageDirectory = languageDirectory
    self.codecDirectory = codecDirectory
  }
}

/// Validated v2-codec reference codes (12 codebooks). Construction is
/// the only supported way to build conditioning for the synthesizer;
/// raw code arrays are no longer accepted at the public boundary.
public struct MOSSLocalVoiceConditioning: Sendable {
  public let codes: [Int32]
  public init(codes: [Int32]) throws {
    guard codes.count.isMultiple(of: 12), codes.count <= 12 * 7500,
      codes.allSatisfy({ (0..<1024).contains($0) })
    else { throw TTSError.invalidRequest("Invalid Local reference codes") }
    self.codes = codes
  }
}

/// Native Swift GPU generation and Core AI stereo waveform decoding.
/// The encoded reference belongs to this model's v2 codec, not the older MOSS codec.
public actor MOSSLocalSynthesizer: TTSSynthesizing, TTSBatchSessionBackend,
  TTSIncrementalUnitBackend, TTSAlignmentValidating, TTSGenerationReporting
{
  public let bundle: MOSSLocalModelBundle
  public nonisolated let maximumBatchSize: Int
  public let budget: MOSSGenerationBudget
  private let maximumKVCacheBytes: Int
  private let processor: MOSSLocalTextProcessor
  let decoder: MOSSAudioDecoder
  private let referenceCodes: [Int32]
  var weightResidency: MOSSWeightResidency
  var minimumPhaseFrames: Int
  var retainedAudioSeconds = 8.0
  var streamBlockFrames = 16
  private var codecPrepared = false
  public internal(set) var lastMaximumBatchSize = 0
  public internal(set) var lastMaximumKVCacheBytes = 0
  public internal(set) var lastStageSeconds: [String: Double] = [:]
  public private(set) var generationStatistics = TTSGenerationStatistics()
  private var model: MOSSLocalLanguage?
  var busy = false
  var sessionActive = false
  public init(
    bundle: MOSSLocalModelBundle, maximumBatchSize: Int? = nil,
    maximumKVCacheBytes: Int = 1024 * 1024 * 1024, budget: MOSSGenerationBudget = .standard,
    voiceConditioning: MOSSLocalVoiceConditioning? = nil,
    weightResidency: MOSSWeightResidency = .releaseForCodec,
    minimumPhaseFrames: Int = 128, codecComputePolicy: MOSSCodecComputePolicy? = nil
  ) throws {
    let maximumBatchSize = maximumBatchSize ?? 2
    guard (1...16).contains(maximumBatchSize), maximumKVCacheBytes > 0,
      (1...5000).contains(minimumPhaseFrames)
    else { throw TTSError.invalidRequest("Invalid Local synthesis configuration") }
    self.bundle = bundle
    self.maximumBatchSize = maximumBatchSize
    self.budget = budget
    self.maximumKVCacheBytes = maximumKVCacheBytes
    self.referenceCodes = voiceConditioning?.codes ?? []
    self.weightResidency = weightResidency
    self.minimumPhaseFrames = minimumPhaseFrames
    processor = try MOSSLocalTextProcessor(
      tokenizerURL: bundle.languageDirectory.appending(path: "tokenizer.json"))
    // Keep assets across all append calls in a rendering phase; releasing
    // after each block would reopen all 23 graphs eight times per phase.
    decoder = try MOSSAudioDecoder(
      directory: bundle.codecDirectory, residency: .resident, computePolicy: codecComputePolicy)
  }
  public func prepare() async throws {
    guard !sessionActive else { throw TTSError.busy }
    try await prepareForSession()
  }
  func prepareForSession() async throws {
    try requireIdle(&busy, TTSError.busy)
    defer { busy = false }
    if !codecPrepared || weightResidency == .resident {
      if weightResidency == .releaseForCodec {
        model = nil
        Memory.clearCache()
      }
      try await decoder.prepare()
      codecPrepared = true
    }
    try await releaseCodecWeights()
    try load()
  }
  private func load() throws {
    if model == nil { model = try MOSSLocalLanguage(directory: bundle.languageDirectory) }
  }
  private func releaseCodecWeights() async throws {
    if weightResidency == .releaseForCodec { try await decoder.releaseWeights() }
  }
  public func unload() async throws {
    guard !busy, !sessionActive else { throw TTSError.busy }
    model = nil
    try await decoder.unload()
    Memory.clearCache()
  }
  private func validate(_ request: TTSRequest) throws -> String {
    guard case .text(let text) = request.input else {
      throw TTSError.unsupportedInput("Local Transformer requires text")
    }
    guard request.voice == nil, request.speed == 1 else {
      throw TTSError.invalidRequest(
        "Set Local Transformer reference conditioning on its synthesizer; speed control is unsupported"
      )
    }
    return text
  }
  private func limit(_ text: String) throws -> Int {
    try MOSSLocalTextPlan.generationLimit(text, budget: budget)
  }
  package func validateAlignmentRequests(_ requests: [TTSRequest]) throws {
    for request in requests { try MOSSLocalTextPlan.validateAlignment(request, budget: budget) }
  }
  package nonisolated var synthesisCapabilities: TTSSynthesisCapabilities {
    TTSSynthesisCapabilities(
      maximumBatchSize: maximumBatchSize, incrementalAudio: true, phaseBoundary: .codecBlock,
      supportsLanguageSelection: true, supportsSeed: true)
  }
  package func planRequests(_ requests: [TTSRequest]) throws -> [TTSWorkUnit] {
    try requests.enumerated().flatMap { index, request in
      let parts = try MOSSLocalTextPlan.units(validate(request), budget: budget)
      return parts.enumerated().map { part, text in
        var piece = request
        piece.input = .text(text)
        return TTSWorkUnit(order: [index, part], request: piece)
      }
    }
  }
  package func batchCount(for units: ArraySlice<TTSWorkUnit>) -> Int {
    var prompts: [Int] = []
    var limits: [Int] = []
    for unit in units.prefix(maximumBatchSize) {
      guard let text = try? validate(unit.request),
        let rows = try? processor.prompt(
          text: text,
          language: unit.request.language?.englishName ?? "English", referenceCodes: referenceCodes)
      else { break }
      guard let limit = try? limit(text) else { break }
      let positions = rows.count / 13
      guard positions + limit <= 32768,
        let size = try? budget.cacheBytes(
          promptPositions: prompts + [positions], generationLimits: limits + [limit]),
        size <= maximumKVCacheBytes
      else { break }
      prompts.append(positions)
      limits.append(limit)
    }
    return max(1, prompts.count)
  }
  public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
    guard !busy, !sessionActive else { throw TTSError.busy }
    let units = try planRequests([request])
    sessionActive = true
    defer { sessionActive = false }
    lastStageSeconds = [:]
    lastMaximumBatchSize = 0
    lastMaximumKVCacheBytes = 0
    var pcm: [Float] = []
    var start = 0
    while start < units.count {
      let count = batchCount(for: units[start...])
      let batch = Array(units[start..<start + count])
      for chunk in try await renderBatch(batch) { pcm += chunk.audio.pcm }
      start += count
    }
    return try TTSAudio(pcm: pcm, sampleRate: 48000, channels: 2)
  }
  private struct Generated {
    let codes: [Int32]
    let completed: Bool
    let positions: Int
  }
  private func generate(_ requests: [TTSRequest]) throws -> [Generated] {
    try load()
    let prompts = try requests.map { request in
      let rows = try processor.prompt(
        text: validate(request), language: request.language?.englishName ?? "English",
        referenceCodes: referenceCodes)
      guard try rows.count / 13 + limit(validate(request)) <= 32768 else {
        throw TTSError.invalidRequest("Local prompt exceeds native context")
      }
      return rows
    }
    let limits = try requests.map { try limit(validate($0)) }
    let sizes = try budget.cacheBytes(
      promptPositions: prompts.map { $0.count / 13 }, generationLimits: limits)
    guard sizes <= maximumKVCacheBytes else {
      throw TTSError.invalidRequest("Local batch exceeds the KV memory budget")
    }
    lastMaximumBatchSize = max(lastMaximumBatchSize, requests.count)
    lastMaximumKVCacheBytes = max(lastMaximumKVCacheBytes, sizes)
    var caches: [MOSSLocalLanguage.Cache] = []
    var h: [MLXArray] = []
    let prefillStart = ProcessInfo.processInfo.systemUptime
    for rows in prompts {
      let prepared = try model!.prefill(rows)
      h.append(prepared.0)
      caches.append(prepared.1)
    }
    var cache = model!.merge(&caches)
    var hidden = concatenated(h)
    eval(hidden, cache.layers.compactMap(\.keys), cache.layers.compactMap(\.values))
    lastStageSeconds["prefill", default: 0] += ProcessInfo.processInfo.systemUptime - prefillStart
    var lanes = Array(requests.indices)
    var codes = requests.map { _ in [Int32]() }
    var completed = Array(repeating: false, count: requests.count)
    var positions = completed.map { _ in 0 }
    let random = requests.map { MLXRandom.RandomState(seed: $0.seed) }
    while !lanes.isEmpty {
      try Task.checkCancellation()
      var rows: [[Int32]] = []
      var keep: [Int] = []
      let localStart = ProcessInfo.processInfo.systemUptime
      let frame = try model!.frame(hidden, random: lanes.map { random[$0] })
      lastStageSeconds["local", default: 0] += ProcessInfo.processInfo.systemUptime - localStart
      for (index, lane) in lanes.enumerated() {
        positions[lane] += 1
        if frame.ended[index] {
          completed[lane] = true
          continue
        }
        codes[lane] += frame.codes[index]
        if positions[lane] < limits[lane] {
          keep.append(index)
          rows.append([151656] + frame.codes[index])
        }
      }
      if keep.isEmpty { break }
      let globalStart = ProcessInfo.processInfo.systemUptime
      if keep.count != lanes.count { model!.compact(&cache, keep: keep) }
      lanes = keep.map { lanes[$0] }
      hidden = model!.hidden(MLXArray(rows.flatMap { $0 }, [lanes.count, 1, 13]), cache: &cache)
      eval(hidden, cache.layers.compactMap(\.keys), cache.layers.compactMap(\.values))
      lastStageSeconds["global", default: 0] += ProcessInfo.processInfo.systemUptime - globalStart
    }
    return requests.indices.map {
      TTSGenerationLog.attempt(
        completed: completed[$0], model: "mossLocalTTS", statistics: &generationStatistics)
      return Generated(codes: codes[$0], completed: completed[$0], positions: positions[$0])
    }
  }
  package func renderBatch(_ units: [TTSWorkUnit]) async throws -> [TTSOutputChunk] {
    try requireIdle(&busy, TTSError.busy)
    defer { busy = false }
    guard !units.isEmpty, units.count <= maximumBatchSize else {
      throw TTSError.invalidRequest("Invalid Local batch")
    }
    do {
      try await releaseCodecWeights()
      let generated = try generate(units.map(\.request))
      if weightResidency == .releaseForCodec {
        model = nil
        Memory.clearCache()
      }
      var result: [TTSOutputChunk] = []
      for (unit, output) in zip(units, generated) {
        guard !output.codes.isEmpty else {
          throw TTSError.invalidRequest("Local Transformer returned no speech")
        }
        let pcm: [Float]
        if output.completed {
          let start = ProcessInfo.processInfo.systemUptime
          pcm = try await decoder.decode(codes: output.codes)
          lastStageSeconds["codec", default: 0] += ProcessInfo.processInfo.systemUptime - start
        } else {
          pcm = try await recover(unit.request, from: output)
        }
        result.append(
          TTSOutputChunk(
            order: unit.order, input: unit.request.input,
            audio: try TTSAudio(pcm: pcm, sampleRate: 48000, channels: 2)))
      }
      try await releaseCodecWeights()
      return result
    } catch {
      if weightResidency == .releaseForCodec {
        model = nil
        Memory.clearCache()
      }
      try? await releaseCodecWeights()
      throw error
    }
  }
  private func recover(_ request: TTSRequest, from first: Generated) async throws -> [Float] {
    var pending: [(text: String, retries: Int)] = [(try validate(request), 0)]
    var initial: Generated? = first
    var pcm: [Float] = []
    var attempt: UInt64 = 0
    while let unit = pending.first {
      var piece = request
      piece.input = .text(unit.text)
      piece.seed = request.seed &+ attempt
      attempt &+= 1
      let output: Generated
      if let first = initial {
        output = first
        initial = nil
      } else {
        try await releaseCodecWeights()
        output = try generate([piece])[0]
      }
      if output.completed {
        pending.removeFirst()
        guard !output.codes.isEmpty else {
          throw TTSError.invalidRequest("Local Transformer returned no speech")
        }
        if weightResidency == .releaseForCodec {
          model = nil
          Memory.clearCache()
        }
        pcm += try await decoder.decode(codes: output.codes)
      } else if unit.retries < 2, try limit(unit.text) < budget.maximumGeneratedPositions {
        pending[0].retries += 1
      } else {
        let parts = try MOSSLocalTextPlan.partition(unit.text, count: 2)
        guard parts.count > 1 else {
          throw TTSError.invalidRequest(
            "Local Transformer repeatedly exhausted an indivisible input")
        }
        pending.replaceSubrange(0...0, with: parts.map { ($0, 0) })
        TTSGenerationLog.retrySplit(model: "mossLocalTTS", statistics: &generationStatistics)
      }
    }
    return pcm
  }
  package func streamUnit(
    _ request: TTSRequest, receive: @escaping @Sendable (TTSAudio) async throws -> Void
  ) async throws {
    try requireIdle(&busy, TTSError.busy)
    defer { busy = false }
    let text = try validate(request)
    let rows = try processor.prompt(
      text: text, language: request.language?.englishName ?? "English", referenceCodes: referenceCodes)
    let limit = try limit(text)
    guard rows.count / 13 + limit <= 32768,
      try budget.cacheBytes(promptPositions: [rows.count / 13], generationLimits: [limit])
        <= maximumKVCacheBytes
    else {
      throw TTSError.invalidRequest("Local stream exceeds its context or memory budget")
    }
    lastMaximumBatchSize = max(lastMaximumBatchSize, 1)
    lastMaximumKVCacheBytes = max(
      lastMaximumKVCacheBytes,
      try budget.cacheBytes(promptPositions: [rows.count / 13], generationLimits: [limit]))
    try await releaseCodecWeights()
    try load()
    var (hidden, cache) = try model!.prefill(rows)
    var pending: [Int32] = []
    var retained: [Float] = []
    var generatedFrames = 0
    let random = MLXRandom.RandomState(seed: request.seed)
    let stream = try await decoder.beginStream()
    do {
      for position in 0..<limit {
        try Task.checkCancellation()
        let frame = try model!.frame(hidden, random: [random])
        if frame.ended[0] || position + 1 == limit {
          TTSGenerationLog.attempt(
            completed: frame.ended[0], model: "mossLocalTTS", statistics: &generationStatistics)
        }
        if !frame.ended[0] {
          pending += frame.codes[0]
          generatedFrames += 1
        } else if generatedFrames == 0 {
          throw TTSError.invalidRequest("Local Transformer returned no speech")
        }
        if pending.count >= 12 * minimumPhaseFrames || frame.ended[0] {
          if weightResidency == .releaseForCodec {
            model = nil
            Memory.clearCache()
          }
          let capacity = min(streamBlockFrames, await decoder.maximumFramesPerChunk)
          for first in stride(from: 0, to: pending.count, by: 12 * capacity) {
            retained += try await decoder.append(
              codes: Array(pending[first..<min(pending.count, first + 12 * capacity)]), to: stream)
          }
          pending.removeAll(keepingCapacity: true)
          // Retain eight seconds until termination. A runout cannot
          // pass unfinished trailing words off as completed speech.
          let keep = Int(ceil(retainedAudioSeconds * 48000)) * 2
          let send = frame.ended[0] ? retained.count : max(0, retained.count - keep)
          if send > 0 {
            try await receive(
              try TTSAudio(pcm: Array(retained.prefix(send)), sampleRate: 48000, channels: 2))
            retained.removeFirst(send)
          }
          if frame.ended[0] {
            try await decoder.endStream(stream)
            try await releaseCodecWeights()
            return
          }
          try await releaseCodecWeights()
          try load()
        }
        if position + 1 == limit { throw MOSSError.streamingRecoveryUnavailable }
        hidden = model!.hidden(MLXArray([151656] + frame.codes[0], [1, 1, 13]), cache: &cache)
        eval(hidden, cache.layers.compactMap(\.keys), cache.layers.compactMap(\.values))
      }
    } catch {
      if weightResidency == .releaseForCodec {
        model = nil
        Memory.clearCache()
      }
      try? await decoder.endStream(stream)
      try? await releaseCodecWeights()
      throw error
    }
  }
}
