import Foundation

/// Finds one pause per utterance in sample time, after more than
/// `silenceSeconds` of silence. After a pause is reported the detector
/// stays disarmed until speech is heard again, so a long run of silence
/// triggers at most once. Optionally, sustained speech longer than
/// `forcedBreakpointAfterSeconds` instead reports the quietest point in
/// the preceding `forcedBreakpointWindowSeconds`, so callers still get a
/// low-energy place to cut continuous audio. Frame times are 16 kHz
/// sample positions, matching `SpeechProbability`.
public struct STTPauseDetector: Sendable {
  public let speechProbability: Float
  public let silenceProbability: Float
  public let armingFrames: Int
  public let silenceSeconds: Double
  public let forcedBreakpointAfterSeconds: Double?
  public let forcedBreakpointWindowSeconds: Double

  private var heardSpeech = false
  private var quietSamples = 0
  private var speechStartedSample: Int64?
  private var armingStreak = 0
  private var armingStreakStartSample: Int64 = 0
  private var recentFrames: [(startSample: Int64, sampleCount: Int, probability: Float)] = []

  public init(
    speechProbability: Float = 0.35,
    silenceProbability: Float = 0.35,
    armingFrames: Int = 3,
    silenceSeconds: Double = 2,
    forcedBreakpointAfterSeconds: Double? = 300,
    forcedBreakpointWindowSeconds: Double = 30
  ) {
    self.speechProbability = speechProbability
    self.silenceProbability = silenceProbability
    self.armingFrames = max(1, armingFrames)
    self.silenceSeconds = silenceSeconds
    self.forcedBreakpointAfterSeconds = forcedBreakpointAfterSeconds
    self.forcedBreakpointWindowSeconds = forcedBreakpointWindowSeconds
  }

  /// Consumes one VAD frame; returns the sample position at which to cut
  /// when a pause (or forced breakpoint) completes, else nil.
  public mutating func consume(_ frame: SpeechProbability) -> Int64? {
    if forcedBreakpointAfterSeconds != nil {
      recentFrames.append((frame.startSample, frame.sampleCount, frame.probability))
      let window = Int64(forcedBreakpointWindowSeconds * 16_000)
      recentFrames.removeAll { $0.startSample < frame.startSample - window }
    }
    if frame.probability >= speechProbability {
      if !heardSpeech {
        if armingStreak == 0 { armingStreakStartSample = frame.startSample }
        armingStreak += 1
        if armingStreak >= armingFrames {
          heardSpeech = true
          speechStartedSample = armingStreakStartSample
        }
      }
      quietSamples = 0
    } else if frame.probability >= silenceProbability {
      // Between thresholds: not arming, but resets the quiet run.
      armingStreak = 0
      quietSamples = 0
    } else {
      armingStreak = 0
      if heardSpeech {
        quietSamples += frame.sampleCount
        if quietSamples > Int64(silenceSeconds * 16_000) {
          return emit(at: frame.startSample + Int64(frame.sampleCount))
        }
      }
    }
    if let forcedBreakpointAfterSeconds, heardSpeech, let speechStartedSample,
      frame.startSample - speechStartedSample > Int64(forcedBreakpointAfterSeconds * 16_000),
      let breakpoint = lowestEnergyBreakpoint()
    {
      return emit(at: breakpoint, restartSpeechClockAtBreakpoint: true)
    }
    return nil
  }

  private mutating func emit(
    at sample: Int64, restartSpeechClockAtBreakpoint: Bool = false
  ) -> Int64? {
    quietSamples = 0
    armingStreak = 0
    // For a forced breakpoint in the past, frames after it are kept: a
    // genuine pause inside that window must still be detectable rather
    // than silently discarded with the pre-breakpoint frames.
    recentFrames.removeAll { $0.startSample < sample }
    if restartSpeechClockAtBreakpoint {
      heardSpeech = true
      speechStartedSample = sample
      // Recompute the quiet run from retained trailing frames so silence
      // straddling the emit keeps its accumulated length.
      for frame in recentFrames.reversed() {
        guard frame.probability < silenceProbability else { break }
        quietSamples += frame.sampleCount
      }
    } else {
      heardSpeech = false
      speechStartedSample = nil
    }
    return sample
  }

  private func lowestEnergyBreakpoint() -> Int64? {
    guard !recentFrames.isEmpty else { return nil }
    var bestIndex = recentFrames.startIndex
    var bestScore = Float.greatestFiniteMagnitude
    for index in recentFrames.indices {
      let lower = max(recentFrames.startIndex, index - 2)
      let upper = min(recentFrames.indices.last!, index + 2)
      var sum: Float = 0
      for candidate in lower...upper { sum += recentFrames[candidate].probability }
      let score = sum / Float(upper - lower + 1)
      if score < bestScore {
        bestScore = score
        bestIndex = index
      }
    }
    let frame = recentFrames[bestIndex]
    return frame.startSample + Int64(frame.sampleCount)
  }
}
