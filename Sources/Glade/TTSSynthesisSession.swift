import Foundation

public enum TTSExecutionPolicy: Sendable, Equatable {
  /// Keep stages resident; overlap generation and rendering where supported.
  case overlapped
  /// Release stage weights at the backend's supported boundaries. The minimum
  /// applies to intermediate codec phases; a completed unit may flush less.
  case phased(minimumAudioSeconds: Double = 10.24)

  package var isPhased: Bool { if case .phased = self { true } else { false } }
  package func validate() throws {
    if case .phased(let seconds) = self,
      !seconds.isFinite || !(0.08...300).contains(seconds)
    {
      throw TTSError.invalidRequest("Invalid minimum synthesis phase duration")
    }
  }
}

public enum TTSAudioDelivery: Sendable { case sourceOrder, completionOrder }

public struct TTSSynthesisCapabilities: Sendable, Equatable {
  public enum PhaseBoundary: Sendable { case utteranceBatch, codecBlock }
  public let maximumBatchSize: Int
  public let incrementalAudio: Bool
  public let overlapsGenerationAndRendering: Bool
  public let phaseBoundary: PhaseBoundary
  /// Which `TTSRequest` fields this backend honors. A field set to
  /// false is not silently ignored by the session: validation
  /// throws `TTSError.unsupportedInput` before synthesis when a
  /// request sets it (voice/language non-nil, speed != 1, seed !=
  /// the default 42, phoneme input). Direct `synthesize(_:)` calls
  /// keep each backend's own guards.
  public let supportsVoiceSelection: Bool
  public let supportsLanguageSelection: Bool
  public let supportsSpeedControl: Bool
  public let supportsSeed: Bool
  public let supportsPhonemeInput: Bool
  /// The session alignment pass accepts `spokenText` as source text
  /// for word timings on every backend; direct `synthesize(_:)`
  /// ignores it everywhere.
  public let supportsSpokenText: Bool

  package init(
    maximumBatchSize: Int = 1, incrementalAudio: Bool = false,
    overlapsGenerationAndRendering: Bool = false,
    phaseBoundary: PhaseBoundary = .utteranceBatch,
    supportsVoiceSelection: Bool = false,
    supportsLanguageSelection: Bool = false,
    supportsSpeedControl: Bool = false,
    supportsSeed: Bool = false,
    supportsPhonemeInput: Bool = false,
    supportsSpokenText: Bool = true
  ) {
    self.maximumBatchSize = maximumBatchSize
    self.incrementalAudio = incrementalAudio
    self.overlapsGenerationAndRendering = overlapsGenerationAndRendering
    self.phaseBoundary = phaseBoundary
    self.supportsVoiceSelection = supportsVoiceSelection
    self.supportsLanguageSelection = supportsLanguageSelection
    self.supportsSpeedControl = supportsSpeedControl
    self.supportsSeed = supportsSeed
    self.supportsPhonemeInput = supportsPhonemeInput
    self.supportsSpokenText = supportsSpokenText
  }
}

public struct TTSOnlineOptions: Sendable {
  /// Preferred audio delivery granularity, rounded to a native codec block.
  public let blockAudioSeconds: Double
  /// Undelivered tail available to backends that recover generation runouts.
  public let retainedAudioSeconds: Double
  public static let standard = try! TTSOnlineOptions()
  public init(blockAudioSeconds: Double = 1.28, retainedAudioSeconds: Double = 8) throws {
    guard blockAudioSeconds.isFinite, (0.08...60).contains(blockAudioSeconds),
      retainedAudioSeconds.isFinite, (0...60).contains(retainedAudioSeconds)
    else {
      throw TTSError.invalidRequest("Invalid synthesis streaming durations")
    }
    self.blockAudioSeconds = blockAudioSeconds
    self.retainedAudioSeconds = retainedAudioSeconds
  }
}

public struct TTSOutputChunk: Sendable {
  /// Source path: request index, followed by any split/recovery indices.
  /// Lexicographic order reconstructs the original submission order.
  public let order: [Int]
  public let input: TTSInput
  public let audio: TTSAudio
  public init(order: [Int], input: TTSInput, audio: TTSAudio) {
    self.order = order
    self.input = input
    self.audio = audio
  }
}

public struct TTSRunMetrics: Sendable {
  public let audioSeconds: Double
  /// Includes planning, any loading, callback backpressure and playback waits.
  public let wallSeconds: Double
  public let firstAudioSeconds: Double?
  /// Time inside MFA calls, including its initial model load, if requested.
  public let wordAlignmentSeconds: Double
  /// Active generation and recurring phase/callback work. Adaptive online
  /// sessions exclude initial preparation and deliberate playback-buffer waits.
  /// Other sessions retain the full session wall time.
  public let generationSeconds: Double
  /// Initial preparation reported by a host that prepares before the session.
  public let preparationSeconds: Double
  /// Nil for a backend without decoder-attempt reporting. Values belong to this
  /// run, even when the same synthesizer is reused across benchmark passes.
  public let generationStatistics: TTSGenerationStatistics?
  public init(
    audioSeconds: Double, wallSeconds: Double, firstAudioSeconds: Double?,
    wordAlignmentSeconds: Double,
    generationSeconds: Double? = nil, preparationSeconds: Double = 0,
    generationStatistics: TTSGenerationStatistics? = nil
  ) {
    self.audioSeconds = audioSeconds
    self.wallSeconds = wallSeconds
    self.firstAudioSeconds = firstAudioSeconds
    self.wordAlignmentSeconds = wordAlignmentSeconds
    self.generationSeconds = generationSeconds ?? wallSeconds
    self.preparationSeconds = preparationSeconds
    self.generationStatistics = generationStatistics
  }
}

/// One common online/offline contract. The app owns PCM storage and playback.
/// Callbacks are serial and awaited; cancellation joins backend work before this
/// session becomes reusable. Do not share its backend with another active session.
public actor TTSSynthesisSession {
  private let backend: any TTSSynthesizing
  private let now: @Sendable () -> Double
  private var busy = false
  public init(_ backend: any TTSSynthesizing) {
    self.init(backend, now: { ProcessInfo.processInfo.systemUptime })
  }
  init(_ backend: any TTSSynthesizing, now: @escaping @Sendable () -> Double) {
    self.backend = backend
    self.now = now
  }

  public var capabilities: TTSSynthesisCapabilities {
    get async {
      if let native = backend as? any TTSNativeSessionBackend {
        return native.synthesisCapabilities
      }
      if let batch = backend as? any TTSBatchSessionBackend {
        return batch.synthesisCapabilities
      }
      // Backends that do not declare session capabilities keep the
      // permissive legacy behavior: their own synthesize() guards
      // decide field support. All of Glade's session backends
      // declare accurate capabilities and get strict validation.
      return TTSSynthesisCapabilities(
        supportsVoiceSelection: true, supportsLanguageSelection: true,
        supportsSpeedControl: true, supportsSeed: true, supportsPhonemeInput: true)
    }
  }

  /// Eager synthesis, with bounded batches. Completion-order delivery lets an
  /// offline writer persist finished units without waiting for an earlier one.
  public func offline(
    _ requests: [TTSRequest], execution: TTSExecutionPolicy = .overlapped,
    delivery: TTSAudioDelivery = .sourceOrder,
    wordAlignment: TTSWordAlignment? = nil,
    receive: @escaping @Sendable (TTSOutputChunk) async throws -> Void
  ) async throws -> TTSRunMetrics {
    try begin(requests, execution: execution)
    let start = now()
    defer { busy = false }
    try await validateRequestCapabilities(requests)
    let baseline = await (backend as? any TTSGenerationReporting)?.generationStatistics
    let requests = try await resolveLanguages(
      requests, checkSourceMapping: wordAlignment != nil && delivery == .sourceOrder)
    if wordAlignment != nil, let validator = backend as? any TTSAlignmentValidating {
      try await validator.validateAlignmentRequests(requests)
    }
    let sink = TTSDeliverySink(
      begin: start, now: now, requests: requests, delivery: delivery, alignment: wordAlignment,
      sourceMappingResolver: backend as? any TTSSourceAlignmentResolving, receiveChunk: receive)
    do {
      if let native = backend as? any TTSNativeSessionBackend {
        try await native.runOffline(requests, execution: execution, delivery: delivery) {
          try await sink.chunk($0)
        }
      } else {
        try await runBatches(
          requests, execution: execution, delivery: delivery, buffer: nil, sink: sink)
      }
      try Task.checkCancellation()
      try await sink.validateCompletion()
      try await sink.finishWordTimings()
      if execution.isPhased { try await backend.unload() }
      return await sink.finish(generationStatistics: generationStatistics(since: baseline))
    } catch {
      _ = await sink.finish()
      try? await backend.unload()
      throw error
    }
  }

  /// Generate ahead until the high watermark, drain all admitted work to
  /// playable audio, then wait for the low watermark. No partly completed
  /// batch is parked while waiting for playback. The buffer belongs to this run.
  public func online(
    _ requests: [TTSRequest], buffer: TTSPlaybackBuffer,
    execution: TTSExecutionPolicy = .overlapped,
    options: TTSOnlineOptions = .standard,
    wordAlignment: TTSWordAlignment? = nil,
    receive: @escaping @Sendable (TTSAudio) async throws -> Void
  ) async throws -> TTSRunMetrics {
    try begin(requests, execution: execution)
    let start = now()
    defer { busy = false }
    try await validateRequestCapabilities(requests)
    let baseline = await (backend as? any TTSGenerationReporting)?.generationStatistics
    let requests = try await resolveLanguages(requests, checkSourceMapping: wordAlignment != nil)
    if wordAlignment != nil, let validator = backend as? any TTSAlignmentValidating {
      try await validator.validateAlignmentRequests(requests)
    }
    // A failed attempt to reuse a buffer must not close its existing run.
    try await buffer.attach()
    let sink = TTSDeliverySink(
      begin: start, now: now, requests: requests, buffer: buffer, alignment: wordAlignment,
      receiveAudio: receive)
    do {
      if let native = backend as? any TTSNativeSessionBackend {
        try await native.runOnline(requests, execution: execution, options: options, buffer: buffer)
        {
          try await sink.audio($0.audio, requestIndex: $0.requestIndex)
        }
      } else {
        try await runBatches(
          requests, execution: execution, delivery: .sourceOrder, buffer: buffer, sink: sink)
      }
      try Task.checkCancellation()
      try await sink.validateCompletion()
      try await sink.finishWordTimings()
      let finalBuffer = await buffer.status
      guard finalBuffer.completedThroughSeconds == finalBuffer.bufferedRange.upperBound else {
        throw TTSError.invalidRequest("Synthesis ended with an incomplete online unit")
      }
      if execution.isPhased { try await backend.unload() }
      await buffer.finish()
      return await sink.finish(generationStatistics: generationStatistics(since: baseline))
    } catch {
      _ = await sink.finish()
      try? await backend.unload()
      await buffer.finish(error: error)
      throw error
    }
  }

  private func begin(_ requests: [TTSRequest], execution: TTSExecutionPolicy) throws {
    guard !busy else { throw TTSError.busy }
    try Task.checkCancellation()
    try execution.validate()
    guard !requests.isEmpty else {
      throw TTSError.invalidRequest("Supply at least one synthesis request")
    }
    for request in requests {
      let value: String
      switch request.input {
      case .text(let text), .phonemes(let text): value = text
      }
      guard !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
        request.speed.isFinite, request.speed > 0
      else {
        throw TTSError.invalidRequest("Supply nonempty input and a positive, finite speech speed")
      }
    }
    busy = true
  }

  private func generationStatistics(since baseline: TTSGenerationStatistics?) async
    -> TTSGenerationStatistics?
  {
    guard let baseline, let reporter = backend as? any TTSGenerationReporting else { return nil }
    return await reporter.generationStatistics.since(baseline)
  }

  /// Up-front request-field validation against the backend's declared
  /// capabilities, so unsupported controls fail with a named field
  /// instead of being silently ignored (or failing mid-plan with a
  /// backend-specific message). Direct `synthesize(_:)` is unaffected.
  private func validateRequestCapabilities(_ requests: [TTSRequest]) async throws {
    let capabilities = await capabilities
    for request in requests {
      if request.voice != nil, !capabilities.supportsVoiceSelection {
        throw TTSError.unsupportedInput(
          "This synthesizer does not accept voice selection; use its built-in or configured voice")
      }
      if request.language != nil, !capabilities.supportsLanguageSelection {
        throw TTSError.unsupportedInput(
          "This synthesizer does not accept a target language; it detects language from the text")
      }
      if request.speed != 1, !capabilities.supportsSpeedControl {
        throw TTSError.unsupportedInput("This synthesizer does not support speed control")
      }
      if request.seed != 42, !capabilities.supportsSeed {
        throw TTSError.unsupportedInput("This synthesizer does not support seed selection")
      }
      if case .phonemes = request.input, !capabilities.supportsPhonemeInput {
        throw TTSError.unsupportedInput("This synthesizer requires text input, not phonemes")
      }
      if request.spokenText != nil, !capabilities.supportsSpokenText {
        throw TTSError.unsupportedInput(
          "This synthesizer does not accept spoken-text alignment overrides")
      }
    }
  }

  private func resolveLanguages(
    _ requests: [TTSRequest], checkSourceMapping: Bool
  ) async throws -> [TTSRequest] {
    var result = requests
    for index in result.indices {
      if let resolver = backend as? any TTSLanguageResolving {
        result[index].alignmentLanguage = try await resolver.resolvedLanguage(for: requests[index])
      } else {
        result[index].alignmentLanguage = requests[index].language ?? .english
      }
      result[index].sourceAlignmentUnavailableReason = nil
      if checkSourceMapping {
        result[index].sourceAlignmentUnavailableReason =
          try await TTSWordAlignment.sourceMappingUnavailableReason(
            for: requests[index], using: backend as? any TTSSourceAlignmentResolving)
      }
    }
    return result
  }

  private func runBatches(
    _ requests: [TTSRequest], execution: TTSExecutionPolicy,
    delivery: TTSAudioDelivery, buffer: TTSPlaybackBuffer?, sink: TTSDeliverySink
  ) async throws {
    let batch = backend as? any TTSBatchSessionBackend
    if let buffer, await buffer.usesAdaptivePolicy {
      // Prepare before planning so the generation clock includes text
      // processing while excluding only the initial model load.
      try await backend.prepare()
      await buffer.productionStarted()
    }
    let units: [TTSWorkUnit]
    if let batch {
      units = try await batch.planRequests(requests)
    } else {
      units = requests.enumerated().map { TTSWorkUnit(order: [$0.offset], request: $0.element) }
    }
    guard !units.isEmpty, Set(units.map(\.order)).count == units.count,
      units.allSatisfy({ !$0.order.isEmpty && $0.order.allSatisfy { $0 >= 0 } }),
      units.map(\.order) == units.map(\.order).sorted(by: { $0.lexicographicallyPrecedes($1) })
    else {
      throw TTSError.invalidRequest("Synthesis backend returned an invalid source plan")
    }
    var index = 0
    while index < units.count {
      try Task.checkCancellation()
      if let buffer, !(await buffer.canAdmit) { try await buffer.waitForDemand() }
      let count = if let batch { await batch.batchCount(for: units[index...]) } else { 1 }
      let maximum = await capabilities.maximumBatchSize
      guard count > 0, count <= min(maximum, units.count - index) else {
        throw TTSError.invalidRequest("Synthesis backend returned an invalid batch size")
      }
      let admitted = Array(units[index..<index + count])
      if let buffer, await buffer.usesAdaptivePolicy {
        await buffer.productionStarted()
      }
      if let buffer, let streaming = backend as? any TTSIncrementalUnitBackend, count == 1 {
        try await streaming.streamUnit(admitted[0].request) {
          try await sink.audio($0, requestIndex: admitted[0].order[0])
        }
        if execution.isPhased { try await backend.unload() }
        await buffer.completedUnit()
        index += 1
        continue
      }
      let chunks: [TTSOutputChunk]
      if let batch {
        chunks = try await batch.renderBatch(admitted)
      } else {
        let unit = admitted[0]
        chunks = [
          TTSOutputChunk(
            order: unit.order, input: unit.request.input,
            audio: try await backend.synthesize(unit.request))
        ]
      }
      // Validate the whole batch before delivering any part of it.
      guard chunks.count == admitted.count, Set(chunks.map(\.order)) == Set(admitted.map(\.order)),
        chunks.allSatisfy({ chunk in
          admitted.contains { $0.order == chunk.order && $0.request.input == chunk.input }
        })
      else {
        throw TTSError.invalidRequest("Synthesis backend lost or duplicated a batch result")
      }
      for chunk in chunks { try TTSDeliverySink.validate(chunk.audio) }
      // Phased backends release before a callback can suspend for a writer.
      if execution.isPhased { try await backend.unload() }
      let ready =
        delivery == .sourceOrder
        ? chunks.sorted { $0.order.lexicographicallyPrecedes($1.order) } : chunks
      if let first = ready.first {
        await buffer?.producedBatch(firstSourceAudioSeconds: first.audio.audioSeconds)
      }
      for chunk in ready {
        try Task.checkCancellation()
        try await sink.chunk(chunk)
        await buffer?.completedUnit()
      }
      index += count
    }
  }
}

package struct TTSWorkUnit: Sendable {
  package let order: [Int]
  package let request: TTSRequest
  package init(order: [Int], request: TTSRequest) {
    self.order = order
    self.request = request
  }
}

package protocol TTSBatchSessionBackend: TTSSynthesizing {
  nonisolated var synthesisCapabilities: TTSSynthesisCapabilities { get }
  func planRequests(_ requests: [TTSRequest]) throws -> [TTSWorkUnit]
  func batchCount(for units: ArraySlice<TTSWorkUnit>) -> Int
  func renderBatch(_ units: [TTSWorkUnit]) async throws -> [TTSOutputChunk]
}

package protocol TTSIncrementalUnitBackend: TTSSynthesizing {
  func streamUnit(
    _ request: TTSRequest, receive: @escaping @Sendable (TTSAudio) async throws -> Void)
    async throws
}

/// Optimized backends own their numerical scheduler, but use the same delivery
/// sink and buffer. They must drain admitted work before waiting for demand.
package protocol TTSNativeSessionBackend: TTSSynthesizing {
  nonisolated var synthesisCapabilities: TTSSynthesisCapabilities { get }
  func runOffline(
    _ requests: [TTSRequest], execution: TTSExecutionPolicy, delivery: TTSAudioDelivery,
    receive: @escaping @Sendable (TTSOutputChunk) async throws -> Void) async throws
  func runOnline(
    _ requests: [TTSRequest], execution: TTSExecutionPolicy, options: TTSOnlineOptions,
    buffer: TTSPlaybackBuffer, receive: @escaping @Sendable (TTSStreamPacket) async throws -> Void)
    async throws
}

/// Isolates callback bookkeeping and rejects late/concurrent backend callbacks.
private actor TTSDeliverySink {
  let begin: Double
  let now: @Sendable () -> Double
  let requests: [TTSRequest]
  let delivery: TTSAudioDelivery
  let buffer: TTSPlaybackBuffer?
  let receiveChunk: (@Sendable (TTSOutputChunk) async throws -> Void)?
  let receiveAudio: (@Sendable (TTSAudio) async throws -> Void)?
  let timing: TTSWordTimingCollector?
  let sourceMappingResolver: (any TTSSourceAlignmentResolving)?
  var timingRequest: Int?, timingOffset = 0.0
  var open = true, delivering = false, rate: Int?, channels: Int?, seconds = 0.0, first: Double?
  var seen: Set<[Int]> = [], previous: [Int]?
  var deliveredRequests: Set<Int> = []

  init(
    begin: Double, now: @escaping @Sendable () -> Double,
    requests: [TTSRequest], delivery: TTSAudioDelivery = .sourceOrder,
    buffer: TTSPlaybackBuffer? = nil,
    alignment: TTSWordAlignment? = nil,
    sourceMappingResolver: (any TTSSourceAlignmentResolving)? = nil,
    receiveChunk: (@Sendable (TTSOutputChunk) async throws -> Void)? = nil,
    receiveAudio: (@Sendable (TTSAudio) async throws -> Void)? = nil
  ) {
    self.begin = begin
    self.now = now
    self.delivery = delivery
    self.buffer = buffer
    self.receiveChunk = receiveChunk
    self.receiveAudio = receiveAudio
    self.requests = requests
    self.timing = alignment.map(TTSWordTimingCollector.init)
    self.sourceMappingResolver = alignment == nil ? nil : sourceMappingResolver
  }
  static func validate(_ audio: TTSAudio) throws {
    guard audio.sampleRate > 0, (1...2).contains(audio.channels), !audio.pcm.isEmpty,
      audio.pcm.count.isMultiple(of: audio.channels), audio.pcm.allSatisfy(\.isFinite)
    else {
      throw TTSError.invalidRequest("Synthesis produced empty or invalid PCM")
    }
  }
  func chunk(_ chunk: TTSOutputChunk) async throws {
    guard !chunk.order.isEmpty, chunk.order.allSatisfy({ $0 >= 0 }), !seen.contains(chunk.order),
      delivery != .sourceOrder || previous == nil
        || previous!.lexicographicallyPrecedes(chunk.order)
    else {
      throw TTSError.invalidRequest("Synthesis delivered duplicate or unordered audio")
    }
    try await deliver(chunk.audio, chunk: chunk, requestIndex: chunk.order[0])
    seen.insert(chunk.order)
    previous = chunk.order
  }
  func audio(_ audio: TTSAudio, requestIndex: Int) async throws {
    try await deliver(audio, chunk: nil, requestIndex: requestIndex)
  }
  private func deliver(_ audio: TTSAudio, chunk: TTSOutputChunk?, requestIndex: Int) async throws {
    try Task.checkCancellation()
    guard open, !delivering, requests.indices.contains(requestIndex) else {
      throw TTSError.invalidRequest("Synthesis callback outlived or overlapped its run")
    }
    if delivery == .sourceOrder, let timingRequest, requestIndex < timingRequest {
      throw TTSError.invalidRequest("Synthesis delivered requests out of source order")
    }
    try Self.validate(audio)
    guard rate == nil || rate == audio.sampleRate, channels == nil || channels == audio.channels
    else {
      throw TTSError.invalidRequest("Synthesis changed PCM format")
    }
    delivering = true
    defer { delivering = false }
    let arrival = now() - begin
    if let chunk, let receiveChunk {
      try await receiveChunk(chunk)
    } else if let receiveAudio {
      try await receiveAudio(audio)
    }
    if timingRequest != requestIndex {
      timingRequest = requestIndex
      timingOffset = seconds
    }
    rate = audio.sampleRate
    channels = audio.channels
    seconds += audio.audioSeconds
    deliveredRequests.insert(requestIndex)
    if first == nil { first = arrival }
    await buffer?.receivedAudio(
      seconds: audio.audioSeconds, requestIndex: requestIndex,
      measureProduction: chunk == nil)
    let request = requests[requestIndex]
    if let chunk, delivery == .completionOrder {
      let text: String?
      var alignmentRequest = request
      alignmentRequest.input = chunk.input
      if chunk.input == request.input {
        text = request.alignmentText
      } else if case .text(let value) = chunk.input {
        text = value
        alignmentRequest.spokenText = nil
      } else {
        text = nil
        alignmentRequest.spokenText = nil
      }
      let unavailable = try await TTSWordAlignment.sourceMappingUnavailableReason(
        for: alignmentRequest, using: sourceMappingResolver)
      try await timing?.append(
        audio, order: chunk.order, text: text, language: request.alignmentLanguage!, offset: nil,
        unavailableReason: unavailable)
      try await timing?.endScope()
    } else {
      try await timing?.append(
        audio, order: [requestIndex], text: request.alignmentText,
        language: request.alignmentLanguage!,
        offset: timingOffset, unavailableReason: request.sourceAlignmentUnavailableReason)
    }
    try Task.checkCancellation()
  }
  func finish(generationStatistics: TTSGenerationStatistics? = nil) async -> TTSRunMetrics {
    open = false
    await timing?.close()
    let wall = now() - begin
    return TTSRunMetrics(
      audioSeconds: seconds, wallSeconds: wall,
      firstAudioSeconds: first, wordAlignmentSeconds: await timing?.inferenceSeconds ?? 0,
      generationSeconds: await buffer?.activeGenerationSeconds,
      generationStatistics: generationStatistics)
  }
  func finishWordTimings() async throws { try await timing?.endScope() }
  func validateCompletion() throws {
    guard !delivering, seconds > 0, deliveredRequests.count == requests.count else {
      throw TTSError.invalidRequest(
        "Synthesis ended without complete audio delivery for every request")
    }
  }
}
