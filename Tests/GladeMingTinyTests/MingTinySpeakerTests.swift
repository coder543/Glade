import MLX
import XCTest

@testable import GladeMingTiny

final class MingTinySpeakerTests: XCTestCase {
  func testContextMeanUsesWholeReferenceAndUnpaddedFinalSegment() throws {
    let features = MLXArray([Float(1), 2, 3, 10], [1, 4, 1])
    let summary = try MingTinySpeaker.contextSummary(
      features, segmentFrames: 3, countIncludePadding: false)
    XCTAssertEqual(summary.asArray(Float.self), [6, 6, 6, 14])
  }

  func testContextSummaryPreservesEveryFrameAndChannel() throws {
    let values = (0..<205).flatMap { [Float($0), Float($0 * 2)] }
    let summary = try MingTinySpeaker.contextSummary(
      MLXArray(values, [1, 205, 2]), segmentFrames: 100, countIncludePadding: false)
    XCTAssertEqual(summary.shape, [1, 205, 2])
    let actual = summary.asArray(Float.self)
    for frame in 0..<205 {
      let segmentMean: Float = frame < 100 ? 49.5 : frame < 200 ? 149.5 : 202
      XCTAssertEqual(actual[frame * 2], 102 + segmentMean, accuracy: 1e-5)
      XCTAssertEqual(actual[frame * 2 + 1], 204 + 2 * segmentMean, accuracy: 1e-5)
    }
  }

  func testOfficialRuntimePoolingDenominatorAroundSegmentBoundaries() throws {
    for frames in [99, 100, 101, 205] {
      let values = (0..<frames).map { Float($0 + 1) }
      let actual = try MingTinySpeaker.contextSummary(
        MLXArray(values, [1, frames, 1]), segmentFrames: 100, countIncludePadding: true
      )
      .asArray(Float.self)
      let global = values.reduce(0, +) / Float(frames)
      for frame in 0..<frames {
        let start = frame / 100 * 100
        let segment = values[start..<min(start + 100, frames)].reduce(0, +) / 100
        XCTAssertEqual(actual[frame], global + segment, accuracy: 1e-5)
      }
    }
  }

  func testStatisticsUsesUnbiasedVarianceAndMeanThenDeviationOrdering() throws {
    let stats = try MingTinySpeaker.statistics(
      MLXArray([Float(1), 10, 2, 20, 3, 30], [1, 3, 2]))
    XCTAssertEqual(stats.shape, [1, 4])
    XCTAssertEqual(stats.asArray(Float.self), [2, 20, 1, 10])
  }

  func testStatisticsRejectsTooFewFramesInsteadOfReturningNaN() {
    XCTAssertThrowsError(
      try MingTinySpeaker.statistics(MLXArray.zeros([1, 1, 2], dtype: .float32)))
    XCTAssertThrowsError(
      try MingTinySpeaker.contextSummary(
        MLXArray.zeros([1, 3, 2], dtype: .float32), segmentFrames: 0, countIncludePadding: true))
  }
}
