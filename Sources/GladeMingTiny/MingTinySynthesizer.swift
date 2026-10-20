import Foundation
import Glade
import MLX
import os

/// A recording and, for acoustic-continuation tasks, its matching transcript.
/// The order of references defines speaker_1, speaker_2, ... for Podcast.
public struct MingTinyVoiceReference: Sendable {
  public let audio: TTSVoiceReference
  public let transcript: String?
  public init(audio: TTSVoiceReference, transcript: String? = nil) {
    self.audio = audio
    self.transcript = transcript
  }
}

public struct MingTinySynthesisResult: Sendable {
  public let audio: TTSAudio
  public let stopped: Bool
  public let latentFrames: Int
  public let stopProbabilities: [Float]
}

/// Native task/prompt preparation, a GPU language backbone, and Core AI audio
/// generation. Each request emits the complete upstream utterance. Use the
/// shared session interface for ordered online/offline delivery across requests.
public actor MingTinySynthesizer: TTSSynthesizing, TTSLanguageResolving, TTSNativeSessionBackend,
  TTSSourceAlignmentResolving
{
  public let bundle: MingTinyModelBundle
  private let task: MingTinyTask
  private let references: [MingTinyVoiceReference]
  private let prompt: MingTinyPrompt
  private let audio: MingTinyAudio
  private let executionPolicy: TTSExecutionPolicy
  private var model: MingTinyLanguage?
  private var preparedReference: PreparedReference?
  private var busy = false
  private let timing: (@Sendable (String, Double) -> Void)?
  private let signposter = OSSignposter(subsystem: "Glade", category: "MingTinyLanguage")

  private struct PreparedReference {
    let speakers: [[Float]]
    let posterior: MingTinyAudio.Posterior?
  }

  public init(
    bundle: MingTinyModelBundle, task: MingTinyTask = .speech,
    references: [MingTinyVoiceReference] = [], audioComputePolicy: MOSSCodecComputePolicy? = nil,
    executionPolicy: TTSExecutionPolicy = .phased(),
    timing: (@Sendable (String, Double) -> Void)? = nil
  ) throws {
    guard references.count <= 32 else {
      throw TTSError.invalidRequest("Too many Ming Tiny speakers")
    }
    try Self.validateConfiguration(task: task, references: references)
    if case .voice(let id) = task, !bundle.voices.contains(where: { $0.id == id }) {
      throw TTSError.invalidRequest("Unknown Ming Tiny built-in voice")
    }
    self.bundle = bundle
    self.task = task
    self.references = references
    self.timing = timing
    try executionPolicy.validate()
    self.executionPolicy = executionPolicy
    prompt = try MingTinyPrompt(
      tokenizerData: Data(
        contentsOf: MingTinyModelBundle.file(bundle.metadata.tokenizer, in: bundle.directory)))
    audio = try MingTinyAudio(bundle: bundle.audio, compute: audioComputePolicy, timing: timing)
  }

  public func prepare() async throws {
    guard !busy else { throw TTSError.busy }
    busy = true
    defer { busy = false }
    try await prepareReference()
    try await audio.prepare()
    if executionPolicy.isPhased { try await audio.prepare(includeCodec: false) }
    try loadLanguage()
  }

  public func unload() async throws {
    guard !busy else { throw TTSError.busy }
    busy = true
    defer { busy = false }
    model?.unload()
    model = nil
    try await audio.unload()
  }

  /// The native result exposes runout explicitly. The common TTS interface
  /// refuses to present a capped, unfinished utterance as completed speech.
  public func synthesize(text: String, language: String? = nil, seed: UInt64? = nil)
    async throws -> MingTinySynthesisResult
  {
    guard !busy else { throw TTSError.busy }
    busy = true
    defer { busy = false }
    let resolved = try resolve(text: text, language: language)
    return try await generate(
      resolved, seed: seed ?? resolved.defaultSeed, phased: executionPolicy.isPhased)
  }

  public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
    guard !busy else { throw TTSError.busy }
    busy = true
    defer { busy = false }
    return try complete(
      await generate(resolve(request), seed: request.seed, phased: executionPolicy.isPhased))
  }

  private func resolve(_ request: TTSRequest) throws -> MingTinyResolvedTask {
    guard case .text(let text) = request.input, request.speed == 1, request.voice == nil else {
      throw TTSError.unsupportedInput(
        "Ming Tiny accepts ordinary text; choose voices and delivery controls on its synthesizer")
    }
    return try resolve(text: text, language: request.language)
  }

  private func resolve(text: String, language: String?) throws -> MingTinyResolvedTask {
    try MingTinyResolvedTask.resolve(
      task: task, text: text,
      targetLanguage: language ?? ((task == .speech || task == .paralinguistic) ? "English" : nil),
      referenceCount: references.count,
      referenceTranscripts: Self.needsAcoustic(task) ? references.map { $0.transcript ?? "" } : nil)
  }

  private static func needsAcoustic(_ task: MingTinyTask) -> Bool {
    switch task {
    case .speech, .paralinguistic, .podcast: true
    default: false
    }
  }

  static func validateConfiguration(task: MingTinyTask, references: [MingTinyVoiceReference]) throws
  {
    let probe =
      task == .podcast
      ? references.indices.map { "speaker_\($0 + 1): Test." }.joined(separator: "\n") : "Test."
    _ = try MingTinyResolvedTask.resolve(
      task: task, text: probe,
      targetLanguage: task == .speech || task == .paralinguistic ? "English" : nil,
      referenceCount: references.count,
      referenceTranscripts: needsAcoustic(task) ? references.map { $0.transcript ?? "" } : nil)
  }

  private func prepareReference() async throws {
    guard preparedReference == nil else { return }
    if references.isEmpty {
      preparedReference = PreparedReference(speakers: [], posterior: nil)
      return
    }
    let requiresAcoustic = Self.needsAcoustic(task)
    let started = ProcessInfo.processInfo.systemUptime
    let speaker = try MingTinySpeaker(directory: bundle.speakerDirectory)
    var embeddings: [[Float]] = []
    var continuation: [Float] = []
    for reference in references {
      try Task.checkCancellation()
      let wave = try MingTinyReferenceAudio.read(reference.audio.audioURL)
      let mono = try MingTinyReferenceAudio.resample(wave.pcm, from: wave.sampleRate, to: 16000)
      let features = try MingTinyReferenceAudio.speakerFeatures(mono)
      embeddings.append(try speaker.embedding(features: features.values, frames: features.frames))
      if requiresAcoustic {
        let waveform = try MingTinyReferenceAudio.resample(
          wave.pcm, from: wave.sampleRate, to: 44100)
        guard waveform.count <= bundle.metadata.context_capacity * 3528 - continuation.count else {
          throw TTSError.invalidRequest("Ming Tiny references exceed the acoustic prompt budget")
        }
        continuation += waveform
      }
    }
    // The native Podcast path concatenates waveforms before encoding; encoding
    // references independently would change the causal VAE state at each join.
    let posterior = requiresAcoustic ? try await audio.encode(pcm: continuation) : nil
    preparedReference = PreparedReference(speakers: embeddings, posterior: posterior)
    timing?("prepare/reference", ProcessInfo.processInfo.systemUptime - started)
  }

  private func loadLanguage() throws {
    guard model == nil else { return }
    let started = ProcessInfo.processInfo.systemUptime
    model = try MingTinyLanguage(directory: bundle.languageDirectory)
    timing?("prepare/language", ProcessInfo.processInfo.systemUptime - started)
  }

  private func generate(_ request: MingTinyResolvedTask, seed: UInt64, phased: Bool)
    async throws -> MingTinySynthesisResult
  {
    try Task.checkCancellation()
    try await prepareReference()
    guard let reference = preparedReference,
      reference.speakers.count == request.referenceCount,
      request.needsAcousticReference == (reference.posterior != nil)
    else { throw TTSError.invalidRequest("Ming Tiny conditioning does not match the task") }
    var cpuRandom = MingTinyRandom(seed: seed, stream: .flow)
    var deviceRandom = MingTinyRandom(seed: seed, stream: .device)
    var latent: [Float] = []
    if let posterior = reference.posterior {
      var noise = [Float](repeating: 0, count: posterior.means.count)
      // Source posterior draws use channel-major [1,64,T] order.
      for channel in 0..<64 {
        for frame in 0..<posterior.frames {
          noise[frame * 64 + channel] = deviceRandom.normal()
        }
      }
      latent = try posterior.sample(noise: noise)
    }
    let input = try prompt.input(request, referenceFrames: latent.count / 64)
    guard input.ids.count <= bundle.metadata.context_capacity - request.maximumDecodeSteps else {
      throw TTSError.invalidRequest(
        "Ming Tiny's text and reference leave insufficient context for the requested speech")
    }
    try await audio.prepare(includeCodec: !phased)
    let acousticRows = latent.isEmpty ? [] : try await audio.aggregate(latent)
    var speakers: [[Float]] = []
    if request.conditioning == .maskedSpeaker {
      speakers = [Array(repeating: 0, count: 1536)]
    } else {
      for embedding in reference.speakers {
        speakers.append(try await audio.projectSpeaker(embedding))
      }
    }
    try loadLanguage()
    guard let model else { throw TTSError.invalidRequest("Ming Tiny language model did not load") }
    var cache = model.emptyCache()
    var hidden: [Float] = []
    let started = ProcessInfo.processInfo.systemUptime
    // Prefill in bounded groups, preserving positions and per-layer state.
    do {
      let interval = signposter.beginInterval("Prefill", id: signposter.makeSignpostID())
      defer { signposter.endInterval("Prefill", interval) }
      for start in stride(from: 0, to: input.ids.count, by: 16) {
        try Task.checkCancellation()
        let end = min(start + 16, input.ids.count)
        let rows = try model.embeddings(tokenIDs: input.ids[start..<end].map(Int32.init))
        for (speaker, position) in input.speakerPositions.enumerated()
        where (start..<end).contains(position) {
          guard speakers.indices.contains(speaker) else {
            throw TTSError.invalidRequest("Missing Tiny speaker row")
          }
          rows[0, position - start, 0...] = MLXArray(speakers[speaker]).asType(
            model.configuration.dtype)
        }
        if let first = input.acousticStart {
          let from = max(start, first)
          if from < end {
            for position in from..<end {
              let source = (position - first) * 1536
              rows[0, position - start, 0...] = MLXArray(
                Array(acousticRows[source..<source + 1536])
              )
              .asType(model.configuration.dtype)
            }
          }
        }
        let output = try model.hidden(rows, cache: &cache)
        hidden = output[0, end - start - 1, 0...].asType(.float32).asArray(Float.self)
      }
    }
    timing?("language/prefill", ProcessInfo.processInfo.systemUptime - started)
    var history = latent.isEmpty ? [Float](repeating: 0, count: 64) : Array(latent.suffix(64))
    var generated: [Float] = []
    var probabilities: [Float] = []
    var stopped = false
    for step in 0..<request.maximumDecodeSteps {
      try Task.checkCancellation()
      let noise = (0..<64).map { _ in cpuRandom.normal() }
      // Zero-temperature SDE still consumes the source device RNG stream.
      for _ in 0..<640 { _ = deviceRandom.normal() }
      let sampled = try await audio.sample(condition: hidden, history: history, initialNoise: noise)
      generated += sampled
      history = sampled
      let probability = try await audio.stopProbability(hidden)
      probabilities.append(probability)
      if step + 1 >= request.minimumDecodeSteps, probability > 0.5 {
        stopped = true
        break
      }
      if step + 1 == request.maximumDecodeSteps { break }
      let next = try await audio.aggregate(sampled)
      let begin = ProcessInfo.processInfo.systemUptime
      let interval = signposter.beginInterval("Decode", id: signposter.makeSignpostID())
      defer { signposter.endInterval("Decode", interval) }
      let output = try model.hidden(MLXArray(next).reshaped(1, 1, 1536), cache: &cache)
      hidden = output.asType(.float32).asArray(Float.self)
      timing?("language/decode", ProcessInfo.processInfo.systemUptime - begin)
    }
    cache.reset()
    if phased {
      model.unload()
      self.model = nil
    }
    let pcm = try await audio.decode(generated, releaseGenerationNetworks: phased)
    return MingTinySynthesisResult(
      audio: TTSAudio(pcm: pcm, sampleRate: 44100),
      stopped: stopped, latentFrames: generated.count / 64, stopProbabilities: probabilities)
  }

  private func complete(_ result: MingTinySynthesisResult) throws -> TTSAudio {
    guard result.stopped else {
      throw TTSError.invalidRequest(
        "Ming Tiny reached its speech-generation limit before finishing. Submit a shorter utterance."
      )
    }
    return result.audio
  }

  package func resolvedLanguage(for request: TTSRequest) throws -> String {
    let resolved = try resolve(request)
    if case .dialect = task { return "Chinese" }
    return resolved.targetLanguage
      ?? (resolved.text.unicodeScalars.contains { (0x3400...0x9fff).contains($0.value) }
        ? "Chinese" : "English")
  }
  package func sourceAlignmentUnavailableReason(for request: TTSRequest) throws -> String? {
    _ = try resolve(request)
    return Self.alignmentUnavailableReason(task: task)
  }
  static func alignmentUnavailableReason(task: MingTinyTask) -> String? {
    switch task {
    case .podcast:
      "Source word timings are unavailable for Podcast text containing speaker-control labels."
    case .paralinguistic:
      "Source word timings are unavailable for paralinguistic speech containing nonverbal controls."
    default: nil
    }
  }
  package var synthesisCapabilities: TTSSynthesisCapabilities { TTSSynthesisCapabilities() }
  package func runOffline(
    _ requests: [TTSRequest], execution: TTSExecutionPolicy, delivery: TTSAudioDelivery,
    receive: @escaping @Sendable (TTSOutputChunk) async throws -> Void
  ) async throws {
    guard !busy else { throw TTSError.busy }
    busy = true
    defer { busy = false }
    for (index, request) in requests.enumerated() {
      let result = try await generate(
        resolve(request), seed: request.seed, phased: execution.isPhased)
      try await receive(
        TTSOutputChunk(order: [index], input: request.input, audio: complete(result)))
    }
  }
  package func runOnline(
    _ requests: [TTSRequest], execution: TTSExecutionPolicy, options: TTSOnlineOptions,
    buffer: TTSPlaybackBuffer,
    receive: @escaping @Sendable (TTSStreamPacket) async throws -> Void
  ) async throws {
    guard !busy else { throw TTSError.busy }
    busy = true
    defer { busy = false }
    try await prepareReference()
    try await audio.prepare(includeCodec: !execution.isPhased)
    try loadLanguage()
    for (index, request) in requests.enumerated() {
      if !(await buffer.canAdmit) { try await buffer.waitForDemand() }
      if await buffer.usesAdaptivePolicy { await buffer.productionStarted() }
      let result = try await generate(
        resolve(request), seed: request.seed, phased: execution.isPhased)
      try await receive(TTSStreamPacket(requestIndex: index, audio: complete(result)))
      await buffer.completedUnit()
    }
  }

}
