import Foundation
import Glade
import XCTest

@testable import GladeMingTiny

final class MingTinySynthesisContractTests: XCTestCase {
  func testSamplerReproducesOriginalRoundingAtEveryRetainedBoundary() throws {
    struct Fixture: Decodable {
      struct Step: Decodable {
        let state, conditional, unconditional, expected: [Float]
        let delta: Float
      }
      let cases: [Step]
    }
    let url = try XCTUnwrap(
      Bundle.module.url(forResource: "ming-tiny-sampler-rounding", withExtension: "json"))
    let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
    XCTAssertEqual(fixture.cases.count, 9)
    for step in fixture.cases {
      XCTAssertEqual(step.state.count, 64)
      for index in 0..<64 {
        let value = MingTinyAudio.euler(
          state: step.state[index], conditional: step.conditional[index],
          unconditional: step.unconditional[index], delta: step.delta)
        XCTAssertEqual(value, step.expected[index])
      }
    }
  }

  func testPodcastConfigurationAcceptsEveryOrderedSpeaker() throws {
    let voice = MingTinyVoiceReference(
      audio: try TTSVoiceReference(audioURL: URL(filePath: "/dev/null")), transcript: "A reference."
    )
    for count in [2, 3, 8] {
      XCTAssertNoThrow(
        try MingTinySynthesizer.validateConfiguration(
          task: .podcast, references: Array(repeating: voice, count: count)))
    }
    XCTAssertThrowsError(
      try MingTinySynthesizer.validateConfiguration(task: .podcast, references: [voice]))
  }

  func testSpeakerOnlyControlsDoNotRequireReferenceTranscript() throws {
    let voice = MingTinyVoiceReference(
      audio: try TTSVoiceReference(audioURL: URL(filePath: "/dev/null")))
    XCTAssertNoThrow(
      try MingTinySynthesizer.validateConfiguration(task: .emotion(.happy), references: [voice]))
    XCTAssertNoThrow(
      try MingTinySynthesizer.validateConfiguration(
        task: .instruction("Speak quietly."), references: [voice]))
    XCTAssertThrowsError(
      try MingTinySynthesizer.validateConfiguration(task: .speech, references: [voice]))
    XCTAssertNoThrow(
      try MingTinySynthesizer.validateConfiguration(
        task: .voiceDesign("A gentle voice."), references: []))
    XCTAssertThrowsError(
      try MingTinySynthesizer.validateConfiguration(
        task: .voiceDesign("A gentle voice."), references: [voice]))
  }

  func testControlLabelsDoNotReceiveMisleadingSourceTimings() {
    XCTAssertNotNil(MingTinySynthesizer.alignmentUnavailableReason(task: .podcast))
    XCTAssertNotNil(MingTinySynthesizer.alignmentUnavailableReason(task: .paralinguistic))
    XCTAssertNil(MingTinySynthesizer.alignmentUnavailableReason(task: .speech))
    XCTAssertNil(MingTinySynthesizer.alignmentUnavailableReason(task: .emotion(.neutral)))
  }

  func testReferencePosteriorRemainsReusableAcrossNoiseDraws() throws {
    let posterior = MingTinyAudio.Posterior(means: [1, 2], deviations: [0.5, 2])
    XCTAssertEqual(try posterior.sample(noise: [0, 0]), [1, 2])
    XCTAssertEqual(try posterior.sample(noise: [2, -1]), [2, 0])
    XCTAssertThrowsError(try posterior.sample(noise: [0]))
    XCTAssertThrowsError(try posterior.sample(noise: [.nan, 0]))
    XCTAssertEqual(posterior.means, [1, 2])
  }

  func testStopProbabilityRetainsFP32PrecisionAcrossThreshold() throws {
    let value = try MingTinyAudio.probability(logits: [0, 0.00099945068359375])
    XCTAssertGreaterThan(value, 0.5)
    XCTAssertLessThan(value, 0.501)
    XCTAssertEqual(try MingTinyAudio.probability(logits: [1, 1]), 0.5)
    XCTAssertThrowsError(try MingTinyAudio.probability(logits: [.infinity, 1]))
  }
}
