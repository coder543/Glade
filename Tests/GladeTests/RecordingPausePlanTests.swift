import Testing

@testable import Glade

private func keptSamples(_ runs: [(duration: Int, speech: Bool)]) throws -> [Range<Int64>] {
  var plan = try RecordingPausePlan()
  var position: Int64 = 0
  for run in runs {
    for _ in 0..<run.duration {
      try plan.append([
        .init(startSample: position, sampleCount: 16_000, probability: run.speech ? 0.9 : 0.1)
      ])
      position += 16_000
    }
  }
  return try plan.finish(sampleCount: position)
}

@Test func longPausesWithBriefSpeechKeepTwoSecondsOnce() throws {
  let ranges = try keptSamples([(1, true), (600, false), (1, true)])
  #expect(ranges == [0..<32_000, 9_600_000..<9_632_000])
}

@Test func longSpeechKeepsTenSecondsOnEachAdjacentEdge() throws {
  let ranges = try keptSamples([(60, false), (2, true), (60, false), (2, true), (60, false)])
  #expect(ranges == [800_000..<1_152_000, 1_792_000..<2_144_000])
}

@Test func longSpeechProtectionExtendsPastBriefSpeech() throws {
  let ranges = try keptSamples([
    (2, true), (1, false), (1, true), (40, false), (1, true), (1, false), (2, true),
  ])
  #expect(ranges == [0..<192_000, 576_000..<768_000])
}

@Test func shortPausesAndOverlappingProtectionKeepOriginalAudio() throws {
  #expect(try keptSamples([(1, true), (19, false), (1, true)]) == [0..<336_000])
  #expect(try keptSamples([(2, true), (20, false), (2, true)]) == [0..<384_000])
  #expect(try keptSamples([(19, false)]) == [0..<304_000])
  #expect(try keptSamples([(20, false)]) == [0..<32_000])
}

@Test func missingVADResultsCannotRemoveAudio() throws {
  var plan = try RecordingPausePlan()
  try plan.append([.init(startSample: 0, sampleCount: 512, probability: 0.01)])
  #expect(throws: GraniteError.self) { try plan.finish(sampleCount: 1024) }
}
