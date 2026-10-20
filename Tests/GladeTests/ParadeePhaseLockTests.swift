import Foundation
import Testing

@testable import Glade

@Test func paradeePhaseLockPreservesUnvoicedAudioAtItsExactThreshold() throws {
  let wave = (0..<2048).map { Float(sin(Double($0) * 0.07) + 0.2 * cos(Double($0) * 0.13)) }
  let source = (0..<2048).map { Float(sin(Double($0) * 0.09)) }
  let filter = try ParadeePhaseLock()
  let result = try filter.apply(wave: wave, source: source, f0: [Float](repeating: 60, count: 8))
  #expect(result == wave)
}

@Test func paradeePhaseLockPreservesIdenticalSourcePhaseThroughChunkEdges() throws {
  let firstFrequency: Double = 2 * Double.pi * 3000 / 24000
  let secondFrequency: Double = 2 * Double.pi * 4500 / 24000
  let wave: [Float] = (0..<4096).map { sample in
    let first = 0.3 * sin(Double(sample) * firstFrequency)
    let second = 0.15 * cos(Double(sample) * secondFrequency)
    return Float(first + second)
  }
  let result = try ParadeePhaseLock().apply(
    wave: wave, source: wave, f0: [Float](repeating: 200, count: 14))
  #expect(result.count == wave.count)
  #expect(zip(result, wave).allSatisfy { abs($0 - $1) < 1e-5 })
}

@Test func paradeeCompactSourcePreservesProjectedGaussianVarianceAndDeterminism() throws {
  let weights: [Float] = [0.2, -0.1, 0.3, -0.25, 0.4, 0.15, -0.05, 0.1, 0.2]
  let signal = KokoroSignal(sourceWeight: weights, sourceBias: 0)
  let f0 = [Float](repeating: 0, count: 256)
  let a = try signal.source(f0: f0, seed: 42, compactNoise: true)
  let b = try signal.source(f0: f0, seed: 42, compactNoise: true)
  #expect(a == b)
  let linear = a.map { Double(atanhf($0)) }
  let mean = linear.reduce(0, +) / Double(linear.count)
  let variance = linear.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(linear.count)
  let expected = weights.reduce(0.0) { $0 + Double($1) * Double($1) } * pow(0.1 / 3, 2)
  #expect(abs(mean) < 0.0005)
  #expect(abs(variance / expected - 1) < 0.03)
}

@Test func paradeePhaseLockRejectsUnequalSourceAndWaveformWithoutTruncating() throws {
  let filter = try ParadeePhaseLock()
  #expect(throws: KokoroError.self) {
    try filter.apply(
      wave: [Float](repeating: 0, count: 2048),
      source: [Float](repeating: 0, count: 2049), f0: [100])
  }
}
