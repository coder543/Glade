import MLX
import XCTest

@testable import GladeMOSS

final class MOSSCacheTests: XCTestCase {
  func testForkedPromptDoesNotMutateTheCachedPrefix() {
    var original = MOSSLanguage.LayerCache()
    original.append(
      keys: MLXArray.ones([1, 2, 4, 4]), values: MLXArray.ones([1, 2, 4, 4]) * 2, at: 0)
    var fork = original.fork(prefix: 4)
    fork.append(
      keys: MLXArray.ones([1, 2, 1, 4]) * 9, values: MLXArray.ones([1, 2, 1, 4]) * 8, at: 0)
    XCTAssertEqual(original.keys![0, 0, 0, 0].item(Float.self), 1)
    XCTAssertEqual(original.values![0, 0, 0, 0].item(Float.self), 2)
    XCTAssertEqual(fork.keys![0, 0, 0, 0].item(Float.self), 9)
  }
  func testKeysAndValuesStayIndependentThroughAppendAndGrowth() {
    var cache = MOSSLanguage.LayerCache()
    cache.append(
      keys: MLXArray.ones([1, 2, 256, 4]), values: MLXArray.ones([1, 2, 256, 4]) * 2, at: 0)
    XCTAssertTrue(cache.keys!.asArray(Float.self).allSatisfy { $0 == 1 })
    XCTAssertTrue(cache.values!.asArray(Float.self).allSatisfy { $0 == 2 })
    cache.append(
      keys: MLXArray.ones([1, 2, 1, 4]) * 3, values: MLXArray.ones([1, 2, 1, 4]) * 4, at: 256)
    XCTAssertTrue(cache.keys![0..., 0..., 0..<256, 0...].asArray(Float.self).allSatisfy { $0 == 1 })
    XCTAssertTrue(
      cache.values![0..., 0..., 0..<256, 0...].asArray(Float.self).allSatisfy { $0 == 2 })
    XCTAssertEqual(cache.keys![0, 0, 256, 0].item(Float.self), 3)
    XCTAssertEqual(cache.values![0, 0, 256, 0].item(Float.self), 4)
  }
}
