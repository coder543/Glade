import Foundation
import Testing

@testable import Glade

struct STTSpeakerAttributionTests {
  private func frames() -> [Float] {
    (0..<50).flatMap { frame in
      (0..<8).map { slot -> Float in
        if slot == 0 { return 0.65 }
        if slot == 1, (10..<40).contains(frame) { return 0.95 }
        return 0.05
      }
    }
  }

  @Test func overlappingVoicesUseConfidenceAndQueriesCanMoveBackwards() throws {
    var timeline = STTSpeakerActivityTimeline()
    try timeline.append(startFrame: 0, probabilities: frames())
    let attribution = STTSpeakerAttribution(turns: timeline.turns)
    #expect(attribution.slot(start: 0.42, end: 0.48) == 0)
    #expect(attribution.slot(start: 0.15, end: 0.35) == 1)
    #expect(attribution.slot(start: 0.01, end: 0.08) == 0)
    #expect(attribution.slot(start: 0.2, end: 0.2) == 1)
    #expect(attribution.slot(start: 0.6, end: 0.7) == nil)
    #expect(attribution.slot(start: 0.6, end: 0.7, live: true) == 0)
  }

  @Test func chunksPreserveTheSameConfidenceTimeline() throws {
    let probabilities = frames()
    var whole = STTSpeakerActivityTimeline()
    try whole.append(startFrame: 0, probabilities: probabilities)
    for size in [1, 7, 32] {
      var streamed = STTSpeakerActivityTimeline()
      for start in stride(from: 0, to: 50, by: size) {
        try streamed.append(
          startFrame: start,
          probabilities: Array(probabilities[start * 8..<min(50, start + size) * 8]))
      }
      #expect(streamed.turns == whole.turns)
    }
  }

  @Test func invalidUpdatesDoNotChangeTheTimeline() throws {
    var timeline = STTSpeakerActivityTimeline()
    let invalid: [[Float]] = [
      [0], Array(repeating: .nan, count: 8),
      Array(repeating: -0.1, count: 8), Array(repeating: 1.1, count: 8),
    ]
    for probabilities in invalid {
      #expect(throws: STTSpeakerActivityError.self) {
        try timeline.append(startFrame: 0, probabilities: probabilities)
      }
      #expect(timeline.frameCount == 0)
    }
    try timeline.append(startFrame: 0, probabilities: frames())
    #expect(throws: STTSpeakerActivityError.self) {
      try timeline.append(startFrame: 49, probabilities: [Float](repeating: 0, count: 8))
    }
    #expect(timeline.frameCount == 50)
  }

  @Test func configuredFrameDurationSurvivesClippingAndShifting() throws {
    var timeline = STTSpeakerActivityTimeline(
      speakerCount: 2, frameSeconds: 0.02, minimumTurnDuration: 0.04)
    try timeline.append(startFrame: 0, probabilities: [0.9, 0.1, 0.9, 0.1, 0.6, 0.1])
    let turn = try #require(timeline.turns.first)
    #expect(timeline.audioTime == 0.06)
    let clipped = try #require(turn.clipped(from: 0.04, through: 0.06)).shifted(by: 20)
    #expect(abs(clipped.weightedOverlap(from: 20.04, through: 20.06) - 0.012) < 0.000001)
  }

  @Test func nemotronUpdatesRequireTheirCanonicalSpeakerCountAndCadence() throws {
    let update = NemotronDiarizationUpdate(
      startFrame: 0, probabilities: Array(repeating: 0.9, count: 8 * 20))
    var canonical = STTSpeakerActivityTimeline()
    try canonical.append(update)
    #expect(canonical.frameCount == 20)
    var differentCadence = STTSpeakerActivityTimeline(frameSeconds: 0.02)
    #expect(throws: STTSpeakerActivityError.self) { try differentCadence.append(update) }
    #expect(differentCadence.frameCount == 0)
    var differentSlots = STTSpeakerActivityTimeline(speakerCount: 4)
    #expect(throws: STTSpeakerActivityError.self) { try differentSlots.append(update) }
    #expect(differentSlots.frameCount == 0)
  }

  @Test func fragmentsSumWithoutDoubleCountingAndLongLivedTurnsRemainVisible() {
    let attribution = STTSpeakerAttribution(turns: [
      .init(slot: 0, startTime: 0, endTime: 0.3),
      .init(slot: 0, startTime: 0.1, endTime: 0.3),
      .init(slot: 0, startTime: 0.6, endTime: 1),
      .init(slot: 1, startTime: 0.2, endTime: 0.7),
      .init(slot: 2, startTime: 0, endTime: 100),
    ])
    #expect(attribution.slot(start: 50, end: 51) == 2)
    let fragments = STTSpeakerAttribution(turns: attribution.turns.filter { $0.slot != 2 })
    #expect(fragments.slot(start: 0, end: 1) == 0)
  }

  @Test func shortUnknownGapsRequireMatchingIdentitiesAndRespectTheDurationLimit() {
    var speakers: [String?] = ["a", nil, "a", nil, "b"]
    STTSpeakerAttribution.fillShortGaps(
      in: &speakers,
      startTime: { Double($0) * 0.2 }, endTime: { Double($0) * 0.2 + 0.1 })
    #expect(speakers == ["a", "a", "a", nil, "b"])
    var long: [Int?] = [0, nil, 0]
    STTSpeakerAttribution.fillShortGaps(
      in: &long,
      startTime: { _ in 1 }, endTime: { _ in 3 })
    #expect(long == [0, nil, 0])
  }
}
