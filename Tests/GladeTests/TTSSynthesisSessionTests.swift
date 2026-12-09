import Foundation
import Testing

@testable import Glade

private enum SessionTestError: Error { case expected }
private actor SessionGate {
  var open = false
  var waiters: [CheckedContinuation<Void, Never>] = []
  func wait() async {
    if open { return }
    await withCheckedContinuation { waiters.append($0) }
  }
  func release() {
    open = true
    let pending = waiters
    waiters.removeAll()
    for waiter in pending { waiter.resume() }
  }
}
private actor OutputLog {
  var chunks: [TTSOutputChunk] = []
  var audio: [TTSAudio] = []
  func append(_ chunk: TTSOutputChunk) { chunks.append(chunk) }
  func append(_ samples: TTSAudio) { audio.append(samples) }
}
private actor BatchTestSynthesizer: TTSBatchSessionBackend {
  enum Mode: Sendable {
    case normal, reversed, duplicate, missing, wrongInput, nan, changedRate, stereo,
      changedChannels, brokenStereo, failure, zeroBatch, invalidPlan
  }
  var mode: Mode
  var calls: [[Int]] = [], unloads = 0
  let batchSize: Int
  init(_ mode: Mode = .normal, batchSize: Int = 2) {
    self.mode = mode
    self.batchSize = batchSize
  }
  func reset(_ mode: Mode = .normal) {
    self.mode = mode
    calls = []
    unloads = 0
  }
  nonisolated var synthesisCapabilities: TTSSynthesisCapabilities {
    TTSSynthesisCapabilities(maximumBatchSize: batchSize)
  }
  func prepare() {}
  func unload() { unloads += 1 }
  func synthesize(_ request: TTSRequest) throws -> TTSAudio { throw SessionTestError.expected }
  func planRequests(_ requests: [TTSRequest]) -> [TTSWorkUnit] {
    requests.enumerated().map {
      TTSWorkUnit(order: mode == .invalidPlan ? [0] : [$0.offset], request: $0.element)
    }
  }
  func batchCount(for units: ArraySlice<TTSWorkUnit>) -> Int {
    mode == .zeroBatch ? 0 : min(batchSize, units.count)
  }
  func renderBatch(_ units: [TTSWorkUnit]) throws -> [TTSOutputChunk] {
    calls.append(units.map { $0.order[0] })
    if mode == .failure { throw SessionTestError.expected }
    var result = try units.map { unit in
      TTSOutputChunk(
        order: unit.order, input: mode == .wrongInput ? .text("incorrect") : unit.request.input,
        audio: try TTSAudio(
          pcm: mode == .nan ? [.nan] : [Float(unit.order[0]), 0],
          sampleRate: mode == .changedRate && unit.order[0] > 0 ? 2 : 1,
          channels: mode == .stereo || mode == .changedChannels && unit.order[0] > 0
            ? 2 : mode == .brokenStereo ? 0 : 1))
    }
    switch mode {
    case .reversed: result.reverse()
    case .duplicate: result = [result[0], result[0]]
    case .missing: result.removeLast()
    default: break
    }
    return result
  }
}

private actor SimpleTestSynthesizer: TTSSynthesizing {
  var calls = 0, unloads = 0
  func prepare() {}
  func unload() { unloads += 1 }
  func synthesize(_ request: TTSRequest) throws -> TTSAudio {
    calls += 1
    return try TTSAudio(pcm: [0.25, 0.5], sampleRate: 2)
  }
}

private actor NativeTestSynthesizer: TTSNativeSessionBackend {
  var later: (@Sendable (TTSStreamPacket) async throws -> Void)?
  nonisolated var synthesisCapabilities: TTSSynthesisCapabilities {
    TTSSynthesisCapabilities(incrementalAudio: true)
  }
  func prepare() {}
  func unload() {}
  func synthesize(_ request: TTSRequest) throws -> TTSAudio { try TTSAudio(pcm: [1], sampleRate: 1) }
  func runOffline(
    _ requests: [TTSRequest], execution: TTSExecutionPolicy, delivery: TTSAudioDelivery,
    receive: @escaping @Sendable (TTSOutputChunk) async throws -> Void
  ) async throws {
    try await receive(
      TTSOutputChunk(order: [0], input: requests[0].input, audio: synthesize(requests[0])))
  }
  func runOnline(
    _ requests: [TTSRequest], execution: TTSExecutionPolicy, options: TTSOnlineOptions,
    buffer: TTSPlaybackBuffer, receive: @escaping @Sendable (TTSStreamPacket) async throws -> Void
  ) async throws {
    later = receive
    try await receive(TTSStreamPacket(requestIndex: 0, audio: synthesize(requests[0])))
    await buffer.completedUnit()
  }
  func emitLate() async throws {
    try await later?(TTSStreamPacket(requestIndex: 0, audio: try TTSAudio(pcm: [1], sampleRate: 1)))
  }
}

private actor IncrementalTestSynthesizer: TTSSynthesizing, TTSIncrementalUnitBackend {
  var units = 0, blocks = 0, unloads = 0
  func prepare() {}
  func unload() { unloads += 1 }
  func synthesize(_ request: TTSRequest) throws -> TTSAudio { throw SessionTestError.expected }
  func streamUnit(
    _ request: TTSRequest, receive: @escaping @Sendable (TTSAudio) async throws -> Void
  ) async throws {
    units += 1
    for _ in 0..<4 {
      try Task.checkCancellation()
      try await receive(try TTSAudio(pcm: [0.25], sampleRate: 2))
      blocks += 1
    }
  }
}

struct TTSSynthesisSessionTests {
  private func requests(_ count: Int) -> [TTSRequest] {
    (0..<count).map { TTSRequest(.text("Unit \($0).")) }
  }

  @Test func declaredCapabilitiesRejectUnsupportedRequestFields() async throws {
    // BatchTestSynthesizer declares no request-field support: setting
    // voice, language, speed, seed, or phoneme input must fail up
    // front with unsupportedInput instead of being silently ignored.
    let session = TTSSynthesisSession(BatchTestSynthesizer())
    for request in [
      TTSRequest(.text("Hi."), voice: "someone"),
      TTSRequest(.text("Hi."), language: GladeLanguage(identifier: "fr")!),
      TTSRequest(.text("Hi."), speed: 2),
      TTSRequest(.text("Hi."), seed: 7),
      TTSRequest(.phonemes("həlˈoʊ")),
    ] {
      do {
        _ = try await session.offline([request]) { _ in }
        Issue.record("expected unsupportedInput, got success")
      } catch let error as TTSError {
        guard case .unsupportedInput = error else {
          Issue.record("expected unsupportedInput, got \(error)")
          throw error
        }
      }
    }
    // Session remains usable for plain requests afterwards.
    #expect(try await session.offline(requests(1)) { _ in }.audioSeconds == 2)
  }

  @Test func nativeBackendCannotSilentlySkipALaterRequest() async throws {
    let session = TTSSynthesisSession(NativeTestSynthesizer())
    await #expect(throws: TTSError.self) { try await session.offline(requests(2)) { _ in } }
    let buffer = try TTSPlaybackBuffer()
    await #expect(throws: TTSError.self) {
      try await session.online(requests(2), buffer: buffer) { _ in }
    }
    #expect(await buffer.status.bufferedRange == 0..<1)
    // One request remains valid, and failure must leave the session reusable.
    #expect(try await session.offline(requests(1)) { _ in }.audioSeconds == 1)
  }

  @Test func stereoDurationsAndChannelChangesAreHandled() async throws {
    let backend = BatchTestSynthesizer(.stereo)
    let session = TTSSynthesisSession(backend)
    let report = try await session.offline(requests(2)) { _ in }
    #expect(report.audioSeconds == 2)
    await backend.reset(.changedChannels)
    await #expect(throws: TTSError.self) { try await session.offline(requests(2)) { _ in } }
    await backend.reset(.brokenStereo)
    await #expect(throws: TTSError.self) { try await session.offline(requests(1)) { _ in } }
  }

  @Test func ordersReversedResultsAndHandlesPartialFinalBatch() async throws {
    let backend = BatchTestSynthesizer(.reversed)
    let log = OutputLog()
    let session = TTSSynthesisSession(backend)
    let report = try await session.offline(requests(5)) { await log.append($0) }
    #expect(await log.chunks.map(\.order) == [[0], [1], [2], [3], [4]])
    #expect(await backend.calls == [[0, 1], [2, 3], [4]])
    #expect(report.audioSeconds == 10)
    #expect(report.firstAudioSeconds != nil)
    #expect(await session.capabilities.maximumBatchSize == 2)
  }

  @Test func completionOrderRetainsStableSourceIdentifiers() async throws {
    let log = OutputLog()
    _ = try await TTSSynthesisSession(BatchTestSynthesizer(.reversed)).offline(
      requests(3), delivery: .completionOrder
    ) {
      await log.append($0)
    }
    #expect(await log.chunks.map(\.order) == [[1], [0], [2]])
  }

  @Test(arguments: [
    BatchTestSynthesizer.Mode.duplicate, .missing, .wrongInput, .nan, .failure, .zeroBatch,
    .invalidPlan,
  ])
  fileprivate func invalidBackendOutputDoesNotReachClientAndSessionCanRecover(
    _ mode: BatchTestSynthesizer.Mode
  ) async throws {
    let backend = BatchTestSynthesizer(mode)
    let log = OutputLog()
    let session: TTSSynthesisSession
    session = TTSSynthesisSession(backend)
    await #expect(throws: (any Error).self) {
      try await session.offline(requests(2)) { await log.append($0) }
    }
    #expect(await log.chunks.isEmpty)
    #expect(await backend.unloads == 1)
    await backend.reset()
    _ = try await session.offline(requests(1)) { await log.append($0) }
    #expect(await log.chunks.count == 1)
  }

  @Test func changingSampleRateFailsWithoutDeliveringTheChangedAudio() async throws {
    let log = OutputLog()
    await #expect(throws: (any Error).self) {
      try await TTSSynthesisSession(BatchTestSynthesizer(.changedRate)).offline(requests(2)) {
        await log.append($0)
      }
    }
    #expect(await log.chunks.count == 1)
  }

  @Test func phasedReleasesBeforeCallbackAndBackpressureBlocksNextBatch() async throws {
    let backend = BatchTestSynthesizer(batchSize: 1)
    let session = TTSSynthesisSession(backend)
    let arrived = SessionGate()
    let resume = SessionGate()
    let run = Task {
      try await session.offline(requests(2), execution: .phased()) { chunk in
        if chunk.order == [0] {
          #expect(await backend.unloads == 1)
          await arrived.release()
          await resume.wait()
        }
      }
    }
    await arrived.wait()
    #expect(await backend.calls == [[0]])
    await #expect(throws: TTSError.self) { try await session.offline(requests(1)) { _ in } }
    await resume.release()
    _ = try await run.value
    #expect(await backend.calls == [[0], [1]])
  }

  @Test func onlineDrainsEveryAdmittedUnitBeforeSleepingAndRefillsAtBoundary() async throws {
    let backend = BatchTestSynthesizer()
    let log = OutputLog()
    let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 1, highWaterSeconds: 2)
    let updates = await buffer.updates()
    let run = Task {
      try await TTSSynthesisSession(backend).online(
        requests(3), buffer: buffer, execution: .phased()
      ) { await log.append($0) }
    }
    for await status in updates {
      if status.state == .waitingForPlayback {
        #expect(status.bufferedRange == 0..<4)
        #expect(status.completedThroughSeconds == 4)
        #expect(await log.audio.count == 2)
        #expect(await backend.calls == [[0, 1]])
        #expect(await backend.unloads == 1)
        try await buffer.updatePlaybackPosition(seconds: 3)
        break
      }
    }
    _ = try await run.value
    #expect(await buffer.status.state == .finished)
    #expect(await buffer.status.completedThroughSeconds == 6)
    #expect(await backend.calls == [[0, 1], [2]])
  }

  @Test func cancellationWhilePausedClosesBufferAndAllowsNextRun() async throws {
    let backend = BatchTestSynthesizer(batchSize: 1)
    let session = TTSSynthesisSession(backend)
    let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 0, highWaterSeconds: 1)
    let updates = await buffer.updates()
    let run = Task { try await session.online(requests(2), buffer: buffer) { _ in } }
    for await status in updates { if status.state == .waitingForPlayback { break } }
    run.cancel()
    await #expect(throws: CancellationError.self) { try await run.value }
    if case .failed = await buffer.status.state {
    } else {
      Issue.record("Cancelled buffer remained open")
    }
    #expect(await backend.calls == [[0]])
    _ = try await session.offline(requests(1)) { _ in }
    #expect(await backend.calls == [[0], [0]])
  }

  @Test func cancellationDuringDeliveryNeverStartsAnotherBatch() async throws {
    let backend = BatchTestSynthesizer(batchSize: 1)
    let arrived = SessionGate()
    let resume = SessionGate()
    let run = Task {
      try await TTSSynthesisSession(backend).offline(requests(3)) { _ in
        await arrived.release()
        await resume.wait()
      }
    }
    await arrived.wait()
    run.cancel()
    await resume.release()
    await #expect(throws: CancellationError.self) { try await run.value }
    #expect(await backend.calls == [[0]])
  }

  @Test func receiverFailureUnloadsAndKeepsOnlyAcknowledgedAudioInBuffer() async throws {
    let backend = BatchTestSynthesizer()
    let buffer = try TTSPlaybackBuffer()
    await #expect(throws: SessionTestError.self) {
      try await TTSSynthesisSession(backend).online(requests(2), buffer: buffer) { _ in
        throw SessionTestError.expected
      }
    }
    #expect(await buffer.status.bufferedRange == 0..<0)
    #expect(await backend.unloads == 1)
  }

  @Test func anySynthesizerCanUseBothInterfacesWithoutNativeBatching() async throws {
    let backend = SimpleTestSynthesizer()
    let session = TTSSynthesisSession(backend)
    let first = try await session.offline(requests(2)) { _ in }
    let buffer = try TTSPlaybackBuffer()
    let second = try await session.online(requests(2), buffer: buffer, execution: .phased()) { _ in
    }
    #expect(first.audioSeconds == 2 && second.audioSeconds == 2)
    #expect(await backend.calls == 4)
    #expect(await session.capabilities.phaseBoundary == .utteranceBatch)
    #expect(await buffer.status.completedThroughSeconds == 2)
  }

  @Test func lateNativeCallbackCannotModifyFinishedBufferOrNextRun() async throws {
    let backend = NativeTestSynthesizer()
    let session = TTSSynthesisSession(backend)
    let buffer = try TTSPlaybackBuffer()
    _ = try await session.online(requests(1), buffer: buffer) { _ in }
    await #expect(throws: TTSError.self) { try await backend.emitLate() }
    #expect(await buffer.status.bufferedRange == 0..<1)
    #expect(await buffer.status.state == .finished)
    let next = try await session.offline(requests(1)) { _ in }
    #expect(next.audioSeconds == 1)
  }

  @Test func incrementalBackendFinishesItsUnitBeforePausing() async throws {
    let backend = IncrementalTestSynthesizer()
    let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 0.5, highWaterSeconds: 1)
    let events = await buffer.updates()
    let run = Task {
      try await TTSSynthesisSession(backend).online(
        requests(2), buffer: buffer, execution: .phased()
      ) { _ in }
    }
    for await status in events {
      if status.state == .waitingForPlayback {
        #expect(await backend.units == 1)
        #expect(await backend.blocks == 4)
        #expect(await backend.unloads == 1)
        #expect(status.bufferedRange == 0..<2)
        #expect(status.completedThroughSeconds == 2)
        try await buffer.updatePlaybackPosition(seconds: 1.5)
        break
      }
    }
    let report = try await run.value
    #expect(report.audioSeconds == 4)
    #expect(await backend.blocks == 8)
  }

  @Test func incrementalReceiverErrorStopsFurtherBlocks() async throws {
    let backend = IncrementalTestSynthesizer()
    let buffer = try TTSPlaybackBuffer()
    await #expect(throws: SessionTestError.self) {
      try await TTSSynthesisSession(backend).online(requests(2), buffer: buffer) { _ in
        throw SessionTestError.expected
      }
    }
    #expect(await backend.units == 1)
    #expect(await backend.blocks == 0)
    #expect(await backend.unloads == 1)
  }

  @Test func invalidRequestsAndDurationsDoNotPoisonSession() async throws {
    let session = TTSSynthesisSession(SimpleTestSynthesizer())
    for value in ["", "  \n\t"] {
      await #expect(throws: TTSError.self) {
        try await session.offline([TTSRequest(.text(value))]) { _ in }
      }
    }
    for speed: Float in [0, -1, .nan, .infinity] {
      await #expect(throws: TTSError.self) {
        try await session.offline([TTSRequest(.text("Hello"), speed: speed)]) { _ in }
      }
    }
    for seconds in [0.0, -1, .nan, .infinity, 301] {
      await #expect(throws: TTSError.self) {
        try await session.offline(requests(1), execution: .phased(minimumAudioSeconds: seconds)) {
          _ in
        }
      }
    }
    _ = try await session.offline(requests(1)) { _ in }
  }

  @Test func phonemeSplitsPreserveUnicodeAndEverySourceCharacter() throws {
    let input = "həˈloʊ.  a\u{301}bc  ɪɹlɚŋ; next phrase!"
    for capacity in 2...20 {
      let chunks = try TTSPhonemePlan.split(input, capacity: capacity)
      #expect(chunks.joined() == input)
      #expect(chunks.allSatisfy { $0.unicodeScalars.count <= capacity })
      #expect(chunks.allSatisfy { !$0.hasPrefix("\u{301}") })
    }
    #expect(throws: TTSError.self) { try TTSPhonemePlan.split("a\u{301}", capacity: 1) }
  }

  @Test func perChunkSeedsWrapInsteadOfTrapping() throws {
    let units = try TTSPhonemePlan.units(
      [TTSRequest(.phonemes("abc def"), seed: .max)], capacity: 4, model: "test",
      phonemize: { _, _ in
        Issue.record("Explicit phonemes must not invoke G2P")
        return []
      }
    ) { _ in }
    #expect(units.map { $0.request.seed } == [.max, 0])
    #expect(units.map(\.order) == [[0, 0], [0, 1]])
  }
}
