import Foundation
import Testing

@testable import Glade

@Test func kokoroPhonemeIndicesCountUnicodeScalarsAndKeepBoundaryTokens() throws {
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  let names = ["text", "prosody", "acoustic", "vocoder"]
  for name in names {
    try FileManager.default.createDirectory(
      at: directory.appendingPathComponent(name + ".aimodel"), withIntermediateDirectories: true)
  }
  for name in ["cpu.f32", "cpu.json", "af_test.f32"] {
    try Data().write(to: directory.appendingPathComponent(name))
  }
  let frontend = directory.appendingPathComponent("frontend")
  try FileManager.default.createDirectory(at: frontend, withIntermediateDirectories: true)
  for name in [
    "metadata.json", "tensors.json", "weights.f32", "us_gold.json.zlib", "us_silver.json.zlib",
  ] {
    try Data().write(to: frontend.appendingPathComponent(name))
  }
  let metadata: [String: Any] = [
    "schema_version": 1, "model_family": "kokoro", "sample_rate": 24000,
    "token_capacity": 4, "frame_capacity": 16, "style_dimension": 256, "voices": ["af_test"],
    "vocoder_batch_capacity": 1, "voice_languages": ["af_test": "en-US"],
    "model_names": names, "normalization": "masked_full_utterance",
    "vocabulary": ["a": 1, "\u{301}": 2],
    "compute_units": Dictionary(uniqueKeysWithValues: names.map { ($0, "neural_engine") }),
    "frontend": ["format": "misaki-v1", "directory": "frontend", "languages": ["en-US"]],
  ]
  try JSONSerialization.data(withJSONObject: metadata).write(
    to: directory.appendingPathComponent("metadata.json"))
  let bundle = try KokoroModelBundle(directory: directory)
  #expect(try bundle.tokens(for: "a\u{301}") == [0, 1, 2, 0])
  #expect(try bundle.tokens(for: "a«") == [0, 1, 0])
  #expect(throws: KokoroError.self) { try bundle.tokens(for: "a\u{301}a") }
  #expect(throws: KokoroError.self) { try bundle.tokens(for: "x") }
}

@Test func kokoroBidirectionalRecurrenceKeepsReverseContextAndOriginalGateOrder() throws {
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  var values: [Float] = []
  var layout: [String: [String: Any]] = [:]
  for suffix in ["_l0", "_l0_reverse"] {
    for (name, tensor, shape) in [
      ("weight_ih", [Float(0), 0, 1, 0], [4, 1]),
      ("weight_hh", [Float](repeating: 0, count: 4), [4, 1]),
      ("bias_ih", [Float](repeating: 0, count: 4), [4]),
      ("bias_hh", [Float](repeating: 0, count: 4), [4]),
    ] {
      layout["test." + name + suffix] = [
        "offset": values.count, "count": tensor.count, "shape": shape,
      ]
      values += tensor
    }
  }
  try values.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent("cpu.f32")) }
  try JSONSerialization.data(withJSONObject: layout).write(
    to: directory.appendingPathComponent("cpu.json"))
  let cpu = try KokoroCPU(directory: directory)
  let input: [Float] = [0.3, -0.4, 0.2]
  let actual = try cpu.bidirectional("test", input: input, frames: input.count)
  var forward: [Float] = []
  var reverse: [Float] = []
  var c: Float = 0
  for x in input {
    c = 0.5 * c + 0.5 * tanhf(x)
    forward.append(0.5 * tanhf(c))
  }
  c = 0
  for x in input.reversed() {
    c = 0.5 * c + 0.5 * tanhf(x)
    reverse.append(0.5 * tanhf(c))
  }
  reverse.reverse()
  for i in input.indices {
    #expect(abs(actual[i * 2] - forward[i]) < 1e-6)
    #expect(abs(actual[i * 2 + 1] - reverse[i]) < 1e-6)
  }
  #expect(actual[1] != actual[0])
}

@Test func kokoroNoiseIsReproducibleAndHasTheOriginalGaussianDistribution() {
  let a = KokoroSignal.gaussian(count: 100_000, seed: 42)
  let b = KokoroSignal.gaussian(count: 100_000, seed: 42)
  #expect(a == b)
  #expect(a != KokoroSignal.gaussian(count: 100_000, seed: 43))
  let mean = a.reduce(Double(0)) { $0 + Double($1) } / Double(a.count)
  let power = a.reduce(Double(0)) { $0 + Double($1) * Double($1) } / Double(a.count)
  #expect(abs(mean) < 0.015)
  #expect(abs(power - 1) < 0.03)
  let finite = a.allSatisfy { $0.isFinite }
  #expect(finite)
}

@Test func kokoroSourceUsesPeriodicHannAndOriginalReflectPadding() throws {
  let signal = KokoroSignal(sourceWeight: [Float](repeating: 0, count: 9), sourceBias: atanhf(0.25))
  let result = try signal.harmonics(f0: [0, 0], seed: 42)
  let frames = 121
  #expect(result.count == frames * 22)
  for t in 0..<frames {
    #expect(abs(result[t] - 2.5) < 1e-5)
    #expect(abs(result[frames + t] - 1.25) < 1e-5)
    #expect(abs(abs(result[12 * frames + t]) - Float.pi) < 1e-5)
    for k in 2..<11 { #expect(result[k * frames + t] < 1e-6) }
  }
}

@Test func kokoroInverseOverlapAddUsesTheWindowEnvelope() throws {
  let signal = KokoroSignal(sourceWeight: [Float](repeating: 0, count: 9), sourceBias: 0)
  let frames = 8
  var spectrum = [Float](repeating: -40, count: frames * 22)
  for t in 0..<frames { spectrum[t] = logf(20) }
  for t in frames * 11..<spectrum.count { spectrum[t] = 0 }
  let wave = try signal.inverse(spectrum: spectrum, frames: frames)
  #expect(wave.count == 35)
  for sample in wave.indices {
    var numerator: Double = 0
    var denominator: Double = 0
    for t in 0..<frames {
      let n = sample - t * 5 + 10
      if (0..<20).contains(n) {
        let window = 0.5 - 0.5 * cos(2 * Double.pi * Double(n) / 20)
        numerator += window
        denominator += window * window
      }
    }
    #expect(abs(Double(wave[sample]) - numerator / denominator) < 1e-5)
  }
}

#if os(macOS)
  /// Explicit reference qualification only; a model path cannot enable this test.
  @Test(.enabled(if: ProcessInfo.processInfo.environment["KOKORO_REFERENCE_QUALIFICATION"] == "1"))
  func kokoroSignalMatchesOriginalReference() throws {
    let path = try #require(ProcessInfo.processInfo.environment["KOKORO_REFERENCE_FIXTURE"])
    let directory = URL(filePath: path)
    let fixture = directory.appendingPathComponent("fixture")
    func floats(_ name: String) throws -> [Float] {
      try Data(contentsOf: fixture.appendingPathComponent(name + ".f32"))
        .withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
    let signal = try KokoroSignal(cpu: KokoroCPU(directory: directory))
    let f0 = try floats("f0")
    let expected = try floats("harmonics")
    let actual = try signal.harmonics(f0: f0, seed: 42, gaussian: floats("gaussian"))
    let frames = actual.count / 22
    var magnitudeError: Double = 0
    var magnitudePower: Double = 0
    var phaseError: Double = 0
    for k in 0..<11 {
      for t in 0..<frames {
        let a = Double(actual[k * frames + t])
        let b = Double(expected[k * frames + t])
        magnitudeError += (a - b) * (a - b)
        magnitudePower += b * b
        let difference = Double(actual[(11 + k) * frames + t] - expected[(11 + k) * frames + t])
        let wrapped = atan2(sin(difference), cos(difference))
        phaseError += wrapped * wrapped * b * b
      }
    }
    let magnitudeRMS = sqrt(magnitudeError / magnitudePower)
    let phaseRMS = sqrt(phaseError / magnitudePower)
    let spectrum = try floats("spectrum")
    let expectedWave = try floats("waveform")
    let wave = try signal.inverse(spectrum: spectrum, frames: frames)
    let wavePower = expectedWave.reduce(0.0) { $0 + Double($1) * Double($1) }
    let waveError = zip(wave, expectedWave).reduce(0.0) { $0 + pow(Double($1.0) - Double($1.1), 2) }
    let inverseRMS = sqrt(waveError / wavePower)
    print(
      "Kokoro signal reference: magnitude \(magnitudeRMS), wrapped phase \(phaseRMS), inverse \(inverseRMS)"
    )
    #expect(magnitudeRMS < 0.01)
    #expect(phaseRMS < 0.01)
    #expect(inverseRMS < 1e-5)
  }
#endif
