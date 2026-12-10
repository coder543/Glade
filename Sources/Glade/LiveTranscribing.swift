import Foundation

/// One streaming live-transcription runtime fed incrementally with mono
/// 16 kHz Float PCM. `process` may be called any number of times until
/// `finish()`; `onUpdate` mirrors every returned update for clients that
/// prefer callbacks. `suspend()` releases loaded graphs while preserving
/// stream state (resume with `prepare()` + more PCM); `unload()` releases
/// graphs and resets stream state, after which the runtime behaves like
/// a fresh one. All shipped conformers throw `STTError.busy` on
/// concurrent calls.
public protocol STTLiveTranscribing<Update>: Sendable {
  associatedtype Update: Sendable
  func prepare() async throws
  func process(
    pcm: STTMono16kPCM, policy: NemotronPreviewPolicy,
    onUpdate: (@Sendable (Update) async -> Void)?
  ) async throws -> Update
  func finish() async throws -> Update
  func reset() async throws
  func suspend() async throws
  func unload() async throws
}

extension STTLiveTranscribing {
  /// Convenience for default live-policy delivery without a callback.
  /// On dual-preview runtimes this may return a provisional update.
  public func process(pcm: STTMono16kPCM) async throws -> Update {
    try await process(pcm: pcm, policy: .live, onUpdate: nil)
  }
}

/// Type-erased live transcriber, so existential drivers (e.g.
/// catalog `makeLiveTranscriber` results) can satisfy generic
/// wrappers such as `STTTieredLiveTranscriber`.
public struct AnySTTLiveTranscriber<Update: Sendable>: STTLiveTranscribing {
  private let prepareAction: @Sendable () async throws -> Void
  private let processAction: @Sendable (
    STTMono16kPCM, NemotronPreviewPolicy, (@Sendable (Update) async -> Void)?
  ) async throws -> Update
  private let finishAction: @Sendable () async throws -> Update
  private let resetAction: @Sendable () async throws -> Void
  private let suspendAction: @Sendable () async throws -> Void
  private let unloadAction: @Sendable () async throws -> Void

  public init<T: STTLiveTranscribing>(_ base: T) where T.Update == Update {
    prepareAction = { try await base.prepare() }
    processAction = { try await base.process(pcm: $0, policy: $1, onUpdate: $2) }
    finishAction = { try await base.finish() }
    resetAction = { try await base.reset() }
    suspendAction = { try await base.suspend() }
    unloadAction = { try await base.unload() }
  }

  public init(erasing base: any STTLiveTranscribing<Update>) {
    prepareAction = { try await base.prepare() }
    processAction = { try await base.process(pcm: $0, policy: $1, onUpdate: $2) }
    finishAction = { try await base.finish() }
    resetAction = { try await base.reset() }
    suspendAction = { try await base.suspend() }
    unloadAction = { try await base.unload() }
  }

  public func prepare() async throws { try await prepareAction() }
  public func process(
    pcm: STTMono16kPCM, policy: NemotronPreviewPolicy,
    onUpdate: (@Sendable (Update) async -> Void)?
  ) async throws -> Update {
    try await processAction(pcm, policy, onUpdate)
  }
  public func finish() async throws -> Update { try await finishAction() }
  public func reset() async throws { try await resetAction() }
  public func suspend() async throws { try await suspendAction() }
  public func unload() async throws { try await unloadAction() }
}

/// One streaming speaker-diarization runtime fed incrementally with mono
/// 16 kHz Float PCM. `suspend()` releases loaded graphs while preserving
/// speaker/stream state; `unload()` does the same on every shipped
/// conformer — call `reset()` explicitly to clear state. Concurrent
/// calls throw `STTError.busy` on shipped conformers.
public protocol STTDiarizing: Sendable {
  func prepare() async throws
  func process(pcm: STTMono16kPCM) async throws -> [NemotronDiarizationUpdate]
  func finish() async throws -> [NemotronDiarizationUpdate]
  func reset() async throws
  func suspend() async throws
  func unload() async throws
}

/// Session helper absorbing the chunk→timeline feeding loop both clients
/// hand-roll: appends diarization updates to a speaker activity timeline
/// and returns the turns completed by each call.
public struct STTDiarizationSession: Sendable {
  public let diarizer: any STTDiarizing
  public private(set) var timeline = STTSpeakerActivityTimeline()

  public init(diarizer: any STTDiarizing) {
    self.diarizer = diarizer
  }

  public mutating func prepare() async throws { try await diarizer.prepare() }

  /// Processes one PCM chunk, appends its updates to the timeline, and
  /// returns the turns completed by this chunk.
  public mutating func process(pcm: STTMono16kPCM) async throws -> [STTSpeakerTurn] {
    for update in try await diarizer.process(pcm: pcm) {
      try timeline.append(update)
    }
    return timeline.takeChangedTurns() ?? []
  }

  public mutating func finish() async throws -> [STTSpeakerTurn] {
    for update in try await diarizer.finish() {
      try timeline.append(update)
    }
    return timeline.takeChangedTurns() ?? []
  }

  public mutating func reset() async throws {
    try await diarizer.reset()
    timeline = STTSpeakerActivityTimeline()
  }

  public func suspend() async throws { try await diarizer.suspend() }

  public func unload() async throws { try await diarizer.unload() }
}
