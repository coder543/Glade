import Foundation
import Testing

@testable import Glade

private func paradeeSignalFixture() throws -> ParadeeSignalFixture {
  let url = try #require(
    Bundle.module.url(forResource: "paradee-v11-signal", withExtension: "json"))
  return try JSONDecoder().decode(ParadeeSignalFixture.self, from: Data(contentsOf: url))
}

private struct ParadeeSignalFixture: Decodable {
  let f0, noise, parameters, burst, source, cycles, voiced, pcm: [Float]
  let initialCycles: Double
  let buffers: [String: [Float]]

  func signal() throws -> ParadeeSignal {
    try ParadeeSignal(
      warp: #require(buffers["head.M"]), burstWarp: #require(buffers["head.Mb"]),
      window: #require(buffers["head.window"]), burstWindow: #require(buffers["head.wb"]))
  }
}

private func paradeeRelativeError(_ actual: [Float], _ expected: [Float]) -> Double {
  guard actual.count == expected.count else { return .infinity }
  let error = zip(actual, expected).reduce(0.0) { $0 + pow(Double($1.0) - Double($1.1), 2) }
  let energy = expected.reduce(0.0) { $0 + Double($1) * Double($1) }
  return sqrt(error / max(energy, Double.leastNormalMagnitude))
}

@Test func paradeeV11HarmonicSourceMatchesOriginalDoublePrecisionPhase() throws {
  let fixture = try paradeeSignalFixture()
  let actual = try ParadeeSignal.harmonicSource(
    f0: fixture.f0, initialCycles: fixture.initialCycles)
  #expect(actual.samples.count == fixture.f0.count * 300)
  #expect(actual.voiced == fixture.voiced)
  #expect(paradeeRelativeError(actual.cycles, fixture.cycles) < 0.000001)
  #expect(paradeeRelativeError(actual.samples, fixture.source) < 0.0002)
}

@Test func paradeeV11SignalMatchesOriginalSourceFilterAndReversedBurstNoise() throws {
  let fixture = try paradeeSignalFixture()
  let actual = try fixture.signal().render(
    parameters: fixture.parameters, burst: fixture.burst, f0: fixture.f0,
    seed: 999, gaussian: fixture.noise, initialCycles: fixture.initialCycles)
  #expect(actual.count == fixture.pcm.count)
  #expect(actual.allSatisfy { $0.isFinite })
  #expect(paradeeRelativeError(actual, fixture.pcm) < 0.0005)
}

@Test func paradeeV11CenteredNativeTransformsReconstructNeutralSourcesAtBothEdges() throws {
  let fixture = try paradeeSignalFixture()
  let n = fixture.f0.count
  var parameters = [Float](repeating: 0, count: 1282 * n)
  // log-gains zero, phase 1+0i, pulse shift zero, periodic noise gains zero.
  for group in 0..<2 {
    for point in 0..<80 {
      for row in 0..<n { parameters[(group * 641 + 80 + point) * n + row] = 1 }
    }
  }
  let actual = try fixture.signal().render(
    parameters: parameters, burst: [Float](repeating: 0, count: 96 * n), f0: fixture.f0,
    seed: 0, gaussian: fixture.noise, initialCycles: fixture.initialCycles)
  let source = try ParadeeSignal.harmonicSource(
    f0: fixture.f0, initialCycles: fixture.initialCycles
  ).samples
  let expected = source.indices.map {
    source[$0] + fixture.noise[$0] + fixture.noise[source.count - 1 - $0]
  }
  #expect(paradeeRelativeError(actual, expected) < 0.00001)
  #expect(abs(actual[0] - expected[0]) < 0.00001)
  #expect(abs(actual[actual.count - 1] - expected[expected.count - 1]) < 0.00001)
}

@Test func paradeeV11RejectsMalformedHeadAndNoiseWithoutIndexingThem() throws {
  let fixture = try paradeeSignalFixture()
  let signal = try fixture.signal()
  #expect(throws: KokoroError.self) {
    try signal.render(parameters: [], burst: fixture.burst, f0: fixture.f0, seed: 0)
  }
  #expect(throws: KokoroError.self) {
    try signal.render(
      parameters: fixture.parameters, burst: fixture.burst, f0: fixture.f0,
      seed: 0, gaussian: [0])
  }
  #expect(throws: KokoroError.self) {
    try ParadeeSignal.harmonicSource(f0: [.nan, 100])
  }
  #expect(throws: KokoroError.self) {
    try ParadeeSignal.harmonicSource(f0: [100, 100], initialCycles: .infinity)
  }
}

@Test func paradeeV11ResourceValidationRejectsOverlappingAndTruncatedBuffers() throws {
  let fixture = try paradeeSignalFixture()
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  let names = ["head.M", "head.Mb", "head.window", "head.wb"]
  let shapes = [[301, 80], [76, 24], [600], [150]]
  var data = Data()
  var layout: [String: [String: Any]] = [:]
  for (index, name) in names.enumerated() {
    let values = try #require(fixture.buffers[name])
    layout[name] = ["offset": data.count / 4, "count": values.count, "shape": shapes[index]]
    for value in values {
      var bits = value.bitPattern.littleEndian
      withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
    }
  }
  let layoutURL = directory.appendingPathComponent("signal.json")
  let dataURL = directory.appendingPathComponent("signal.f32")
  try JSONSerialization.data(withJSONObject: layout).write(to: layoutURL)
  try data.write(to: dataURL)
  try ParadeeSignal.validateResources(in: directory)
  layout["head.wb"]?["offset"] = 0
  try JSONSerialization.data(withJSONObject: layout).write(to: layoutURL)
  #expect(throws: KokoroError.self) { try ParadeeSignal.validateResources(in: directory) }
  try data.dropLast(4).write(to: dataURL)
  #expect(throws: KokoroError.self) { try ParadeeSignal.validateResources(in: directory) }
}

@Test func paradeeV11NativeFFTMatchesDirectDFTAndCenteredRoundtrip() throws {
  for (size, hop) in [(600, 150), (150, 75)] {
    let signal = (0..<(size * 2)).map { i -> Float in
      let x = Double(i)
      return Float(
        0.3 * cos(2 * Double.pi * 7 * x / Double(size)) + 0.2 * sin(x * 0.071) + x * 0.00003)
    }
    let transform = try ParadeeSignal.Fourier(
      size: size, hop: hop, window: [Float](repeating: 1, count: size))
    let spectrum = try transform.spectrum(signal)
    let frame = size / 2 / hop
    let bins = size / 2 + 1
    for k in [0, 1, 7, 23, size / 2 - 1, size / 2] {
      var expectedReal: Double = 0
      var expectedImaginary: Double = 0
      for i in 0..<size {
        let phase = -2 * Double.pi * Double(k * i) / Double(size)
        expectedReal += Double(signal[i]) * cos(phase)
        expectedImaginary += Double(signal[i]) * sin(phase)
      }
      #expect(abs(Double(spectrum.real[frame * bins + k]) - expectedReal) < 0.0002)
      #expect(abs(Double(spectrum.imaginary[frame * bins + k]) - expectedImaginary) < 0.0002)
    }
    let recovered = try transform.inverse(spectrum, length: signal.count)
    #expect(paradeeRelativeError(recovered, signal) < 0.000002)
    #expect(zip(recovered, signal).allSatisfy { abs($0 - $1) < 0.000002 })
  }
}
