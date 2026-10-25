import MLX
import XCTest

@testable import GladeMOSS

final class MOSSBackendTests: XCTestCase {
  func testNativeMLXFailureThrowsInsteadOfTrapping() throws {
    XCTAssertThrowsError(
      try MOSSBackend.perform("Preparing speech prompt") {
        let left = MLXArray(0..<10, [2, 5])
        let right = MLXArray(0..<15, [3, 5])
        return left + right
      }
    ) { error in
      guard case MOSSError.backendFailure(let stage, let detail) = error else {
        return XCTFail("Unexpected error: \(error)")
      }
      XCTAssertEqual(stage, "Preparing speech prompt")
      XCTAssertTrue(detail.contains("broadcast"), detail)
    }
    // A failure must not poison the following request's scoped handler.
    XCTAssertEqual(try MOSSBackend.perform("Next request") { 42 }, 42)
  }

  func testCancellationAndOtherSwiftErrorsKeepTheirIdentity() {
    XCTAssertThrowsError(try MOSSBackend.perform("Generating speech") { throw CancellationError() })
    {
      XCTAssertTrue($0 is CancellationError)
    }
    XCTAssertThrowsError(
      try MOSSBackend.perform("Loading speech generator") {
        throw MOSSError.invalidBundle("missing weights")
      }
    ) { error in
      guard case MOSSError.invalidBundle("missing weights") = error else {
        return XCTFail("Unexpected error: \(error)")
      }
    }
  }
}
