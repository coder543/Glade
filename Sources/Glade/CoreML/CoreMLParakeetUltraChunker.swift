import Foundation

/// Ultra's native VAD is a Core ML graph. Both Apple backends use the same
/// source normalization and contiguous, pause-based chunk planner.
public actor CoreMLParakeetUltraChunker: STTModelChunking {
  private let capacity: Int
  private let graph: CoreMLTDTGraph
  private let features: ParakeetFeatures
  private var planner: ParakeetUltraAudioPlanner
  private var busy = false

  init(directory: URL, capacity: Int, graph: CoreMLTDTGraph, maximumSeconds: Double) throws {
    guard capacity >= 384 else { throw STTError.invalidBundle("Ultra VAD tile is too small") }
    self.capacity = capacity
    self.graph = graph
    features = try ParakeetFeatures(directory: directory)
    planner = try ParakeetUltraAudioPlanner(maximumSeconds: maximumSeconds)
  }

  public func append(_ samples16k: STTMono16kPCM, final: Bool) async throws -> [STTAudioChunk] {
    let samples = samples16k.samples
    guard !busy else { throw STTError.busy }
    guard samples.allSatisfy(\.isFinite) else {
      throw STTError.invalidInput("invalid Ultra audio")
    }
    busy = true
    defer { busy = false }
    planner.append(samples)
    if final, let short = planner.finishShortRecording() { return short }
    var chunks: [STTAudioChunk] = []
    while let block = planner.nextBlock(final: final) {
      try Task.checkCancellation()
      let probabilities = block.count < 320 ? [] : try await head(block)
      chunks += planner.accept(block, probabilities: probabilities)
    }
    if final { chunks += planner.finish() }
    return chunks
  }

  /// Complete source-block probabilities for explicit numerical qualification.
  public func probabilities(_ pcm16k: STTMono16kPCM) async throws -> [Float] {
    let pcm = pcm16k.samples
    try requireIdle(&busy, STTError.busy)
    defer { busy = false }
    return try await head(pcm)
  }

  private func head(_ pcm: [Float]) async throws -> [Float] {
    guard (320...120 * 16000).contains(pcm.count), pcm.allSatisfy(\.isFinite) else {
      throw STTError.invalidInput("Ultra VAD requires 20 ms to 120 s")
    }
    let mel = try features.extract(STTMono16kPCM(trustedSamples: pcm))
    let physical = mel.count / 128
    let valid = pcm.count / 160
    let frames = (valid + 7) / 8
    let physicalFrames = (physical + 7) / 8
    // Eight-frame halos cover the source subsampler and five-position head.
    // Tile offsets preserve the source's global stride-eight phase.
    let core = capacity - 16
    var probabilities = [Float](repeating: 0, count: frames)
    for first in stride(from: 0, to: frames, by: core) {
      try Task.checkCancellation()
      let startFrame = max(0, first - 8)
      let startMel = startFrame * 8
      let count = min(core, frames - first)
      let offset = first - startFrame
      let endMel = min(startMel + capacity * 8, physical)
      let input = Array(mel[(startMel * 128)..<(endMel * 128)])
      let result = try await graph.speechProbabilities(
        mel: input, validMelFrames: valid - startMel,
        physicalFrames: min(capacity, physicalFrames - startFrame), capacity: capacity)
      for i in 0..<count { probabilities[first + i] = result[offset + i] }
    }
    return probabilities
  }
}
