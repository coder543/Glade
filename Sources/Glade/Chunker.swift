import Foundation

public struct STTAudioChunk: Sendable {
  public let pcm: STTMono16kPCM
  public let startSample: Int64
  // Keep the original recurrent VAD results for capacity-driven subdivision.
  let speech: [SpeechProbability]

  public init(pcm: STTMono16kPCM, startSample: Int64) {
    self.init(pcm: pcm, startSample: startSample, speech: [])
  }

  init(pcm: STTMono16kPCM, startSample: Int64, speech: [SpeechProbability]) {
    self.pcm = pcm
    self.startSample = startSample
    self.speech = speech
  }

  init(samples: [Float], startSample: Int64, speech: [SpeechProbability] = []) {
    self.init(
      pcm: STTMono16kPCM(trustedSamples: samples), startSample: startSample, speech: speech)
  }
}

/// Bounded, contiguous chunks. Prefer a quiet 400-ms window in the final
/// quarter of each chunk (or an explicit search window); keep the remainder for the next chunk, including
/// silence. No overlap, transcript deduplication, or dropped input samples.
public struct STTChunker: Sendable {
  private var pending: [Float] = []
  private var speech: [SpeechProbability] = []
  private let maximum: Int
  private let minimum: Int
  private let fixedLength: Bool
  public private(set) var consumedSamples: Int64 = 0
  public var bufferedSamples: Int { pending.count }
  public var isFixedLength: Bool { fixedLength }

  public init(
    maximumSeconds: Double = 60, startSample: Int64 = 0, fixedLength: Bool = false,
    boundarySearchSeconds: Double? = nil
  ) throws {
    guard maximumSeconds.isFinite, maximumSeconds >= 0.1, maximumSeconds <= 300 else {
      throw STTError.invalidInput("chunk capacity must be between 0.1 and 300 seconds")
    }
    if let boundarySearchSeconds {
      guard boundarySearchSeconds.isFinite, boundarySearchSeconds >= 0,
        boundarySearchSeconds <= maximumSeconds
      else {
        throw STTError.invalidInput("boundary search must fit within the chunk capacity")
      }
    }
    self.fixedLength = fixedLength
    maximum = Int(maximumSeconds * 16_000) / 320 * 320
    if let boundarySearchSeconds {
      // Round inward so the selected boundary cannot exceed the allowed
      // shortening, even for search windows below a 20-ms frame.
      minimum = max(320, maximum - Int(boundarySearchSeconds * 16_000) / 320 * 320)
    } else {
      minimum = max(320, maximum * 3 / 4 / 320 * 320)
    }
    consumedSamples = startSample
  }

  public mutating func append(_ samples16k: STTMono16kPCM) {
    pending.append(contentsOf: samples16k.samples)
  }

  public mutating func appendSpeech(_ probabilities: [SpeechProbability]) {
    speech.append(contentsOf: probabilities)
  }

  /// The chunk `next(final:)` would return, WITHOUT consuming it:
  /// pending audio, counters, and speech probabilities are all
  /// retained, so a later `next(final:)` re-emits the same span
  /// (for recomputation after a temporary preview decode).
  public func pendingChunk(final: Bool = true) -> STTAudioChunk? {
    guard let shape = chunkShape(final: final) else { return nil }
    return STTAudioChunk(
      samples: Array(pending.prefix(shape.count)), startSample: consumedSamples,
      speech: shape.probabilities)
  }

  public mutating func next(final: Bool = false) -> STTAudioChunk? {
    guard let shape = chunkShape(final: final) else { return nil }
    let result = STTAudioChunk(
      samples: Array(pending.prefix(shape.count)), startSample: consumedSamples,
      speech: shape.probabilities)
    pending.removeFirst(shape.count)
    consumedSamples += Int64(shape.count)
    speech.removeAll { $0.startSample + Int64($0.sampleCount) <= consumedSamples - 3200 }
    return result
  }

  private func chunkShape(final: Bool) -> (count: Int, probabilities: [SpeechProbability])? {
    guard !pending.isEmpty, final || pending.count > maximum else { return nil }
    let count: Int
    if final && pending.count <= maximum {
      count = pending.count
    } else {
      count = fixedLength ? maximum : speechBoundary() ?? quietBoundary()
    }
    let end = consumedSamples + Int64(count)
    let probabilities = speech.filter {
      $0.startSample < end && $0.startSample + Int64($0.sampleCount) > consumedSamples
    }
    return (count, probabilities)
  }

  private func speechBoundary() -> Int? {
    // Veto speech even when it is quiet. Among likely non-speech windows,
    // retain the quiet-boundary policy instead of ranking tiny differences
    // in already-low speech probabilities. Never discard non-speech audio.
    guard !speech.isEmpty else { return nil }
    var candidates: Set<Int> = []
    for center in stride(from: maximum, through: minimum, by: -320) {
      let start = consumedSamples + Int64(center - 3200)
      let end = start + 6400
      var total = 0
      var score = 0.0
      for frame in speech {
        let overlap = max(
          0, min(end, frame.startSample + Int64(frame.sampleCount)) - max(start, frame.startSample))
        total += Int(overlap)
        score += Double(overlap) * Double(frame.probability)
      }
      if total == 6400, score / 6400 < 0.35 { candidates.insert(center) }
    }
    return candidates.isEmpty ? nil : quietBoundary(allowed: candidates)
  }

  private func quietBoundary(allowed: Set<Int>? = nil) -> Int {
    let step = 320
    let radius = 10  // 20-ms frames; 400-ms analysis window.
    let frames = maximum / step
    guard frames >= 2 * radius else { return maximum }
    let analysisFrames = min(pending.count / step, frames + radius)
    var power = [Double](repeating: 0, count: analysisFrames + 1)
    for frame in 0..<analysisFrames {
      var sum = 0.0
      for sample in pending[(frame * step)..<((frame + 1) * step)] {
        sum += Double(sample) * Double(sample)
      }
      power[frame + 1] = power[frame] + sum
    }
    let last = min(frames, analysisFrames - radius)
    let first = max(radius, minimum / step)
    guard first <= last else { return maximum }
    var best = maximum
    var lowest = Double.infinity
    for center in stride(from: last, through: first, by: -1) {
      if let allowed, !allowed.contains(center * step) { continue }
      let energy = power[center + radius] - power[center - radius]
      if energy < lowest {
        lowest = energy
        best = center * step
      }
    }
    return best
  }
}
