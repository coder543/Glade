import XCTest

@testable import GladeMingTiny

final class MingTinyRandomTests: XCTestCase {
  func testFlowRetainsThePreviousSequence() {
    var random = MingTinyRandom(seed: 1234, stream: .flow)
    let actual = (0..<8).map { _ in random.normal().bitPattern }
    // Golden Float32 values from the pre-extraction CPU LCG/Box–Muller stream.
    XCTAssertEqual(
      actual,
      [
        0x3e14_b894, 0x3ca3_26a5, 0x3f63_95fd, 0x3f7e_5563,
        0x3c3f_fab0, 0x3f39_8b78, 0xbe10_bcfd, 0xbedf_5562,
      ])
  }

  func testDeviceStreamIsReproducibleAndDistinctForEdgeSeeds() {
    let seeds: [UInt64] = [0, 1, 42, 1234, 1 << 63, .max]
    for seed in seeds {
      var flow = MingTinyRandom(seed: seed, stream: .flow)
      var device = MingTinyRandom(seed: seed, stream: .device)
      var repeated = MingTinyRandom(seed: seed, stream: .device)
      let flowPrefix = (0..<32).map { _ in flow.normal() }
      let devicePrefix = (0..<32).map { _ in device.normal() }
      XCTAssertEqual(devicePrefix, (0..<32).map { _ in repeated.normal() })
      XCTAssertNotEqual(devicePrefix, flowPrefix)
      XCTAssertTrue((flowPrefix + devicePrefix).allSatisfy(\.isFinite))
    }
  }

  func testDeviceConsumptionDoesNotAdvanceFlow() {
    var flow = MingTinyRandom(seed: 1234, stream: .flow)
    var control = MingTinyRandom(seed: 1234, stream: .flow)
    var device = MingTinyRandom(seed: 1234, stream: .device)
    // Reference posterior and the source's zero-temperature SDE draws consume
    // device randomness without perturbing the CPU flow-noise trajectory.
    for _ in 0..<(102 * 64 + 640) { _ = device.normal() }
    XCTAssertEqual((0..<64).map { _ in flow.normal() }, (0..<64).map { _ in control.normal() })
  }
}
