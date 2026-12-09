import Foundation

/// Preserve short pauses and replace only the interior of sustained pauses.
/// Kept ranges refer to the original resampled recording's sample clock.
struct RecordingPausePlan {
  private var activity: STTSpeechActivity
  private var position: Int64 = 0
  private var speechStart: Int64?
  private var lastSpeechEnd: Int64 = 0
  private var keptThrough: Int64 = 0
  private var kept: [Range<Int64>] = []
  private var protectedSpeech: [Range<Int64>] = []

  init() throws { activity = try STTSpeechActivity() }

  mutating func append(_ frames: [SpeechProbability]) throws {
    for frame in frames {
      guard frame.startSample == position, frame.sampleCount > 0,
        frame.probability.isFinite, (0...1).contains(frame.probability)
      else { throw STTError.invalidBundle("invalid recording speech coverage") }
      if activity.consume(frame) {
        if speechStart == nil { speechStart = position }
      } else {
        completeSpeech()
      }
      position += Int64(frame.sampleCount)
    }
  }

  mutating func finish(sampleCount: Int64) throws -> [Range<Int64>] {
    guard sampleCount == position else {
      throw STTError.invalidBundle("incomplete recording speech coverage")
    }
    completeSpeech()
    trimPause(end: position, paddingBefore: 32_000, paddingAfter: 0)
    if keptThrough < position { kept.append(keptThrough..<position) }
    var result: [Range<Int64>] = []
    for range in (kept + protectedSpeech).sorted(by: { $0.lowerBound < $1.lowerBound }) {
      Self.merge(range.lowerBound..<min(position, range.upperBound), into: &result)
    }
    return result
  }

  private mutating func completeSpeech() {
    guard let speechStart else { return }
    if position - speechStart > 16_000 {
      // A short intervening speech event must not truncate the protection
      // around a nearby long event. Keep those ranges independently.
      Self.merge(max(0, speechStart - 160_000)..<(position + 160_000), into: &protectedSpeech)
    }
    if lastSpeechEnd == 0 {
      trimPause(end: speechStart, paddingBefore: 0, paddingAfter: 32_000)
    } else {
      trimPause(end: speechStart, paddingBefore: 16_000, paddingAfter: 16_000)
    }
    lastSpeechEnd = position
    self.speechStart = nil
  }

  private mutating func trimPause(end: Int64, paddingBefore: Int64, paddingAfter: Int64) {
    guard end - lastSpeechEnd >= 320_000 else { return }
    let first = lastSpeechEnd + paddingBefore
    let last = end - paddingAfter
    guard first < last else { return }
    if keptThrough < first { kept.append(keptThrough..<first) }
    keptThrough = last
  }

  private static func merge(_ range: Range<Int64>, into ranges: inout [Range<Int64>]) {
    if let last = ranges.last, range.lowerBound <= last.upperBound {
      ranges[ranges.count - 1] = last.lowerBound..<max(last.upperBound, range.upperBound)
    } else {
      ranges.append(range)
    }
  }

  static func scan(fileURL: URL, vad: any VoiceActivityDetecting) async throws -> [Range<Int64>] {
    let reader = try STTAudioFileReader(url: fileURL)
    var plan = try Self()
    var samples: Int64 = 0
    do {
      try await vad.prepare()
      try await vad.reset()
      while let pcm = try reader.readMono16k() {
        try Task.checkCancellation()
        try plan.append(try await vad.analyze(pcm, final: false))
        samples += Int64(pcm.count)
      }
      try plan.append(try await vad.analyze(STTMono16kPCM(trustedSamples: []), final: true))
      let ranges = try plan.finish(sampleCount: samples)
      try? await vad.unload()
      return ranges
    } catch {
      try? await vad.unload()
      throw error
    }
  }
}
