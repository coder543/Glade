import Foundation
import MLX
import XCTest
@testable import GladeMOSS

final class MOSSMappedWeightsTests: XCTestCase {
    func testMappedTensorRunsOnGPUWithoutChangingValues() throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: "moss-map-test-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = MLXArray(0..<512).asType(.float16).reshaped(8,64)
        try MOSSMappedWeights.write(directory: directory, arrays: [("test",source)], linears: [:])
        let weights = try MOSSMappedWeights(directory: directory)
        let mapped = try weights.array("test", shape: [8,64], dtype: .float16)
        XCTAssertEqual((mapped*2).asArray(Float16.self), (0..<512).map { Float16($0*2) })
        XCTAssertThrowsError(try weights.array("test", shape: [4,128], dtype: .float16))
        XCTAssertThrowsError(try weights.array("test", shape: [8,64], dtype: .uint32))
    }
}
