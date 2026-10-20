import Foundation
import MLX
import XCTest

@testable import GladeMingTiny

final class MingTinyLanguageMathTests: XCTestCase {
  private func assertClose(
    _ actual: MLXArray, _ expected: [Float], accuracy: Float = 1e-5,
    file: StaticString = #filePath, line: UInt = #line
  ) {
    let values = actual.asType(.float32).asArray(Float.self)
    XCTAssertEqual(values.count, expected.count, file: file, line: line)
    for (a, b) in zip(values, expected) {
      XCTAssertEqual(a, b, accuracy: accuracy, file: file, line: line)
    }
  }

  func testSafeDecayIsSigmoidBoundNotClampedSoftplus() {
    let raw = MLXArray([Float(-100), 0, 100, 1], [1, 1, 2, 2])
    let result = MingTinyLanguageMath.decay(
      raw, aLog: MLXArray([Float(0), log(2)]), dtBias: MLXArray([Float(0), 1, 0, -1]))
    assertClose(result, [0, -5 / (1 + exp(-1)), -5, -2.5])
    XCTAssertTrue(isFinite(result).all().item(Bool.self))
  }

  func testConvolutionCarriesRawProjectionAcrossPrefillAndOneStep() {
    let input = MLXArray([Float(1), 2, 3, 4, 5], [1, 5, 1])
    let weight = MLXArray([Float(1), 2, 3, 4], [1, 1, 4])
    var wholeState: MLXArray?
    let whole = MingTinyLanguageMath.shortConvolution(input, weight: weight, state: &wholeState)
    let raw: [Float] = [4, 11, 20, 30, 40]
    assertClose(whole, raw.map { $0 / (1 + exp(-$0)) })
    assertClose(wholeState!, [2, 3, 4, 5])

    var incrementalState: MLXArray?
    var pieces: [MLXArray] = []
    for range in [0..<2, 2..<3, 3..<5] {
      pieces.append(
        MingTinyLanguageMath.shortConvolution(
          input[0..., range, 0...], weight: weight, state: &incrementalState))
    }
    assertClose(concatenated(pieces, axis: 1), whole.asArray(Float.self))
    assertClose(incrementalState!, wholeState!.asArray(Float.self))
  }

  func testDeltaStateSurvivesPrefillDecodeBoundaryAndIncludesCurrentToken() {
    // Orthogonal keys make the hand-calculated state explicit. Each update
    // removes the projected old value before writing the new value.
    let q = MLXArray([Float(1), 0, 0, 1, 1, 0], [1, 3, 1, 2])
    let k = q
    let v = MLXArray([Float(2), 4, 10], [1, 3, 1, 1])
    let g = MLXArray.full([1, 3, 1, 2], values: MLXArray(log(Float(0.5))))
    let beta = MLXArray([Float(1), 1, 0.5], [1, 3, 1])
    var fullState: MLXArray?
    let full = MingTinyLanguageMath.deltaAttention(
      queries: q, keys: k, values: v, logDecay: g, beta: beta, state: &fullState)
    assertClose(full, [2, 4, 5.25].map { $0 / sqrt(2) })
    assertClose(fullState!, [5.25, 2])

    var carried: MLXArray?
    let prefill = MingTinyLanguageMath.deltaAttention(
      queries: q[0..., 0..<2, 0..., 0...], keys: k[0..., 0..<2, 0..., 0...],
      values: v[0..., 0..<2, 0..., 0...], logDecay: g[0..., 0..<2, 0..., 0...],
      beta: beta[0..., 0..<2, 0...], state: &carried)
    let decode = MingTinyLanguageMath.deltaAttention(
      queries: q[0..., 2..<3, 0..., 0...], keys: k[0..., 2..<3, 0..., 0...],
      values: v[0..., 2..<3, 0..., 0...], logDecay: g[0..., 2..<3, 0..., 0...],
      beta: beta[0..., 2..<3, 0...], state: &carried)
    assertClose(concatenated([prefill, decode], axis: 1), full.asArray(Float.self))
    assertClose(carried!, fullState!.asArray(Float.self))
  }

  func testInterleavedRotaryUsesAdjacentPairsAndAbsoluteCacheOffset() {
    let input = MLXArray([Float(1), 2, 3, 4], [1, 1, 1, 4])
    assertClose(
      MingTinyLanguageMath.rotaryInterleaved(input, offset: 0, theta: 10_000),
      [1, 3, 2, 4])
    let expected: [Float] = [
      cos(1) - 2 * sin(1), 3 * cos(0.01) - 4 * sin(0.01),
      2 * cos(1) + sin(1), 4 * cos(0.01) + 3 * sin(0.01),
    ]
    assertClose(
      MingTinyLanguageMath.rotaryInterleaved(input, offset: 1, theta: 10_000), expected)
  }

  func testRouterBiasChangesSelectionButNotMixtureProbabilities() {
    let router = MLXArray([Float(-3), -2, -1, 0, 1, 2, 3, 4], [8, 1])
    let routing = MingTinyLanguageMath.route(
      MLXArray([Float(1)], [1, 1]), router: router,
      expertBias: MLXArray([Float(100), 100, 0, 0, 50, 50, 0, 0]),
      groupCount: 4, selectedGroups: 2, selectedExperts: 2)
    XCTAssertEqual(routing.indices.asArray(Int32.self), [1, 0])
    let a = 1 / (1 + exp(Float(2)))
    let b = 1 / (1 + exp(Float(3)))
    assertClose(routing.weights, [2.5 * a / (a + b), 2.5 * b / (a + b)])
    assertClose(routing.weights.sum(axis: -1), [2.5])
  }

  func testRouterSelectsGroupsByTheirTwoBestExperts() {
    let routing = MingTinyLanguageMath.route(
      MLXArray.zeros([1, 1]), router: MLXArray.zeros([8, 1]),
      expertBias: MLXArray([Float(10), 0, 6, 6, 1, 1, -1, -1]),
      groupCount: 4, selectedGroups: 1, selectedExperts: 2)
    XCTAssertEqual(Set(routing.indices.asArray(Int32.self)), [2, 3])
    assertClose(routing.weights, [1.25, 1.25])
  }

  func testRouterRetainsBF16SourceRoundingAndFP32MixtureWeights() {
    let input = MLXArray([Float(1)], [1, 1]).asType(.bfloat16)
    let router = MLXArray([Float(-0.125), 0.257, 0.397, 0.529], [4, 1])
    let routing = MingTinyLanguageMath.route(
      input, router: router, expertBias: MLXArray.zeros([4]),
      groupCount: 2, selectedGroups: 1, selectedExperts: 2)
    XCTAssertEqual(routing.logits.dtype, .bfloat16)
    XCTAssertEqual(routing.weights.dtype, .float32)
    XCTAssertEqual(routing.indices.asArray(Int32.self), [3, 2])
    // These are the exact BF16 sigmoid values after the source's two casts.
    let first: Float = 0.62890625
    let second: Float = 0.59765625
    assertClose(routing.weights, [2.5 * first / (first + second), 2.5 * second / (first + second)])
  }

  func testGatheredExpertsPreserveTokenAndSelectedExpertAxes() {
    let values = (0..<(3 * 2 * 64)).map { Float($0 % 23) / 23 - 0.5 }
    let original = MLXArray(values, [3, 2, 64])
    let (packed, scales, biases) = quantized(original, groupSize: 64, bits: 4)
    let input = MLXArray((0..<128).map { Float($0 % 11) / 11 }, [2, 1, 64])
    let ids = MLXArray([Int32(2), 0, 1, 2], [2, 2])
    let actual = gatherQuantizedMM(
      input, packed, scales: scales, biases: biases,
      lhsIndices: MLXArray([Int32(0), 1], [2, 1]), rhsIndices: ids,
      groupSize: 64, bits: 4)
    let unpacked = dequantized(packed, scales: scales, biases: biases, groupSize: 64, bits: 4)
    var expected: [MLXArray] = []
    for (token, experts) in [[2, 0], [1, 2]].enumerated() {
      expected.append(stacked(experts.map { matmul(input[token], unpacked[$0].T) }))
    }
    XCTAssertEqual(actual.shape, [2, 2, 1, 2])
    assertClose(actual, stacked(expected).asArray(Float.self), accuracy: 2e-5)

    // The down projection gathers weights again, but each selected expert now
    // has its own activation row rather than sharing a token's original input.
    let expertInputs = MLXArray(
      (0..<256).map { Float($0 % 17) / 17 }, [2, 2, 1, 64])
    let projected = gatherQuantizedMM(
      expertInputs, packed, scales: scales, biases: biases,
      rhsIndices: ids, groupSize: 64, bits: 4)
    var expectedDown: [MLXArray] = []
    for (token, experts) in [[2, 0], [1, 2]].enumerated() {
      expectedDown.append(
        stacked(
          experts.enumerated().map { slot, expert in
            matmul(expertInputs[token, slot], unpacked[expert].T)
          }))
    }
    assertClose(projected, stacked(expectedDown).asArray(Float.self), accuracy: 2e-5)
  }

  func testBF16NormDoesNotOverflowAtFP16MagnitudeBoundary() {
    let source = MLXArray([Float(74_369), -66_738, 1, 0], [1, 4]).asType(.bfloat16)
    let result = MingTinyLanguageMath.rmsNorm(
      source, weight: MLXArray.ones([4], dtype: .bfloat16), epsilon: 1e-6)
    XCTAssertEqual(result.dtype, .bfloat16)
    XCTAssertTrue(isFinite(result).all().item(Bool.self))
  }

  func testFiniteBoundaryRejectsPoisonedStateEvenWhenOutputIsFinite() throws {
    let output = MLXArray([Float(1), 2])
    XCTAssertNoThrow(try MingTinyLanguageMath.requireFinite([output], context: "test"))
    for invalid in [Float.nan, Float.infinity, -Float.infinity] {
      XCTAssertThrowsError(
        try MingTinyLanguageMath.requireFinite(
          [output, MLXArray([Float(0), invalid])], context: "cache"))
    }
  }
}
