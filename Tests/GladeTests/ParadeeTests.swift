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

#if os(macOS)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["PARADEE_REFERENCE_QUALIFICATION"] == "1"))
  func paradeeNativePhaseFilterMatchesReleasedReference() throws {
    let path = try #require(ProcessInfo.processInfo.environment["PARADEE_REFERENCE_FIXTURE"])
    let fixture = URL(filePath: path).appendingPathComponent("fixture")
    func floats(_ name: String) throws -> [Float] {
      try Data(contentsOf: fixture.appendingPathComponent(name + ".f32")).withUnsafeBytes {
        Array($0.bindMemory(to: Float.self))
      }
    }
    let wave = try floats("waveform")
    let source = try floats("source")
    let f0 = try floats("f0")
    let expected = try floats("filtered")
    let actual = try ParadeePhaseLock().apply(wave: wave, source: source, f0: f0)
    #expect(actual.count == expected.count)
    let error = zip(actual, expected).reduce(0.0) { $0 + pow(Double($1.0) - Double($1.1), 2) }
    let power = expected.reduce(0.0) { $0 + Double($1) * Double($1) }
    let rms = sqrt(error / power)
    print("Paradee native phase filter reference relative RMS: \(rms)")
    #expect(rms < 0.002)
  }
#endif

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
