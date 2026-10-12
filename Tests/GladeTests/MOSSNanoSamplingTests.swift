import XCTest

@testable import Glade

final class MOSSNanoSamplingTests: XCTestCase {
  func testTopKThresholdRetainsTies() throws {
    let c = try MOSSNanoSampling.candidates(
      [1, 0.5, 0.5, 0], temperature: 1, topK: 2, topP: 1, repetitionPenalty: 1, seen: [])
    XCTAssertEqual(c.map(\.id), [0, 1, 2])
  }
  func testNucleusIncludesCrossingTokenAndZeroDisablesIt() throws {
    func candidates(_ p: Float) throws -> [Int] {
      try MOSSNanoSampling.candidates(
        [0, 0, 0, 0], temperature: 1, topK: 4, topP: p, repetitionPenalty: 1, seen: []
      ).map(\.id)
    }
    XCTAssertEqual(try candidates(0.5), [0, 1, 2])
    XCTAssertEqual(try candidates(0), try candidates(1))
  }
  func testRepetitionPenaltyMovesPositiveAndNegativeScoresDown() throws {
    let c = try MOSSNanoSampling.candidates(
      [2, 1.5, -1, -1.5], temperature: 1, topK: 4, topP: 1, repetitionPenalty: 2, seen: [0, 2])
    XCTAssertEqual(c.map(\.id), [1, 0, 3, 2])
    XCTAssertThrowsError(
      try MOSSNanoSampling.candidates(
        [.nan], temperature: 1, topK: 1, topP: 1, repetitionPenalty: 1, seen: []))
  }
}
