import Foundation
import Glade
import MLX

public enum EarlybirdEncoderPolicy: String, Sendable, Codable { case mlx, ane }

public enum EarlybirdComputePolicy: String, Sendable, Codable { case gpu, cpu }

/// Native Swift streaming recognizer with original packed weights. Each session
/// is one bounded utterance; callers must reset between utterances. Exceeding
/// the learned audio-position capacity is an error, never silent history loss.
public actor EarlybirdStreamingTranscriber {
  public let bundle: EarlybirdModelBundle
  public let computePolicy: EarlybirdComputePolicy
  public let encoderPolicy: EarlybirdEncoderPolicy
  private var busy = false
  private let guesses: Int
  private var network: EarlybirdNetwork?
  private var pending: [Float] = []
  private var accepted = 0
  private var finished = false
  private var failed = false

  public init(
    bundle: EarlybirdModelBundle, computePolicy: EarlybirdComputePolicy = .gpu,
    encoderPolicy: EarlybirdEncoderPolicy? = nil, guesses: Int = 0
  ) throws {
    guard (0...2).contains(guesses) else {
      throw STTError.invalidBundle("Earlybird guesses must be 0...2")
    }
    self.bundle = bundle
    self.computePolicy = computePolicy
    self.encoderPolicy = encoderPolicy ?? (bundle.prefersANEEncoder ? .ane : .mlx)
    self.guesses = guesses
  }

  private func perform<T>(_ body: () throws -> T) throws -> T {
    try Device.withDefaultDevice(computePolicy == .gpu ? .gpu : .cpu) { try MLX.withError(body) }
  }

  public func prepare() async throws {
    try requireIdle(&busy, STTError.busy)
    defer { busy = false }
    try Task.checkCancellation()
    guard network == nil else { return }
    let ane =
      encoderPolicy == .ane ? try await EarlybirdANEEncoder(directory: bundle.directory) : nil
    let loaded = try perform {
      try EarlybirdNetwork(
        bundle: bundle, guesses: guesses, computePolicy: computePolicy, aneEncoder: ane)
    }
    try Task.checkCancellation()
    network = loaded
  }

  public func reset() async throws {
    try Task.checkCancellation()
    guard !busy else { throw STTError.busy }
    guard let network else {
      throw STTError.invalidState("Earlybird requires preparation")
    }
    try perform { network.reset() }
    pending = []
    accepted = 0
    finished = false
    failed = false
  }

  public func unload() async throws {
    guard !busy else { throw STTError.busy }
    network = nil
    pending = []
    accepted = 0
    finished = false
    failed = false
  }

  package func writeDiagnosticSnapshot(to url: URL) throws {
    guard let network, !busy, !failed else {
      throw STTError.invalidBundle("Earlybird requires an idle prepared session")
    }
    try perform { try network.writeDiagnosticSnapshot(to: url) }
  }

  /// PCM is mono Float32 at 16 kHz. Delivery chunk size does not change the
  /// fixed 80 ms inference cadence. Updates include provisional revisions.
  public func process(pcm pcm16k: STTMono16kPCM) async throws -> [EarlybirdStreamingUpdate] {
    let pcm = pcm16k.samples
    try Task.checkCancellation()
    guard !busy else { throw STTError.busy }
    guard let network, !finished, !failed else {
      throw STTError.invalidState("Earlybird requires a prepared/reset session")
    }
    guard pcm.allSatisfy(\.isFinite), pcm.count <= bundle.maximumAudioSamples - accepted else {
      throw STTError.invalidBundle(
        "Earlybird needs finite PCM within its utterance capacity; reset between utterances")
    }
    busy = true
    defer { busy = false }
    accepted += pcm.count
    var updates: [EarlybirdStreamingUpdate] = []
    do {
      var offset = 0
      while offset < pcm.count {
        try Task.checkCancellation()
        let count = min(bundle.stepSamples - pending.count, pcm.count - offset)
        pending.append(contentsOf: pcm[offset..<(offset + count)])
        offset += count
        if pending.count == bundle.stepSamples {
          updates.append(try await network.step(pending))
          pending.removeAll(keepingCapacity: true)
        }
      }
    } catch {
      failed = true
      throw error
    }
    return updates
  }

  public func finish() async throws -> EarlybirdStreamingUpdate {
    try Task.checkCancellation()
    guard !busy else { throw STTError.busy }
    guard let network, !failed else {
      throw STTError.invalidState("Earlybird requires a prepared/reset session")
    }
    if finished { return network.update() }
    busy = true
    defer { busy = false }
    do {
      try Task.checkCancellation()
      let result = pending.isEmpty ? network.update() : try await network.step(pending, final: true)
      try Task.checkCancellation()
      pending = []
      finished = true
      return result
    } catch {
      failed = true
      throw error
    }
  }
}
