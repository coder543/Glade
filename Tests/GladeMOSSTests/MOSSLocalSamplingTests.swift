import MLX
import XCTest

@testable import GladeMOSS

final class MOSSLocalSamplingTests: XCTestCase {
  func testOlderMOSSKeepsExactTopKAndIncludesNucleusEquality() {
    let (_, ties) = MOSSSampling.filtered(MLXArray.zeros([1, 4]), topK: 2, topP: 1)
    XCTAssertEqual(ties.size, 2)
    let (_, nucleus) = MOSSSampling.filtered(MLXArray.zeros([1, 4]), topK: 4, topP: 0.5)
    XCTAssertEqual(isFinite(nucleus).asArray(Bool.self), [true, true, true, false])
  }
  func testTopKRetainsTiesAtTheThreshold() {
    let (_, logits) = MOSSLocalSampling.filtered(
      MLXArray([Float(0.9), 0.8, 0.8, 0.1], [1, 4]), topK: 2, topP: 1)
    XCTAssertEqual(isFinite(logits).asArray(Bool.self), [true, true, true, false])
  }
  func testTopPIncludesTheCrossingTokenAtAnExactThreshold() {
    let (_, logits) = MOSSLocalSampling.filtered(MLXArray.zeros([1, 4]), topK: 4, topP: 0.5)
    XCTAssertEqual(isFinite(logits).asArray(Bool.self), [true, true, true, false])
  }
}
