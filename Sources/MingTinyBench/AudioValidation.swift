import CryptoKit
import Foundation
import Glade
import GladeMingTiny
import MLX

/// Numeric qualification uses the original source's hidden states and noise.
/// This isolates audio conversion from language quantization and RNG differences.
func audioReference(directory: URL, bundle: URL, output: URL) async throws {
  let reference = try TinyLanguageReference(directory: directory)
  let model = try MingTinyModelBundle(directory: bundle)
  let runtime = try MingTinyAudio(bundle: model.audio)
  func values(_ key: String) throws -> [Float] {
    try reference.tensor(key).asType(.float32).asArray(Float.self)
  }
  struct Row: Codable {
    let component: String
    let difference: Difference
  }
  struct Report: Codable {
    let purpose: String
    let referenceSHA256, tensorSHA256: String
    let rows: [Row]
    let nativeTensors, nativeTensorSHA256: String
  }
  var rows: [Row] = []
  var retained: [String: MLXArray] = [:]
  do {
    try await runtime.prepare()
    for step in 0..<3 {
      try Task.checkCancellation()
      let prefix = "step\(step)"
      let generated = try await runtime.sample(
        condition: values(prefix + ".flow.condition"),
        history: values(prefix + ".flow.history"),
        initialNoise: values(prefix + ".flow.noise0"))
      rows.append(
        try Row(
          component: "flow/step\(step)",
          difference: Difference(actual: generated, expected: values(prefix + ".flow.latent.0"))))
      if step < 2 {
        let aggregated = try await runtime.aggregate(values(prefix + ".flow.latent.0"))
        rows.append(
          try Row(
            component: "aggregator/step\(step)",
            difference: Difference(
              actual: aggregated, expected: values("step\(step + 1).language.input.inputs_embeds")))
        )
      }
    }
    let speaker = try await runtime.projectSpeaker(values("speaker_projection.input"))
    rows.append(
      try Row(
        component: "speaker projection",
        difference: Difference(actual: speaker, expected: values("speaker_projection.output"))))
    var actual: [Float] = []
    var expected: [Float] = []
    let latentShape = try reference.tensor("latents").shape
    guard latentShape.count == 3, latentShape[0] == 1, latentShape[2] == 64,
      (1...600).contains(latentShape[1])
    else { throw TTSError.invalidRequest("Invalid source latent shape") }
    for step in 0..<latentShape[1] {
      actual.append(try await runtime.stopProbability(values("step\(step).stop.input")))
      let probabilities = try values("step\(step).stop.probabilities")
      guard probabilities.count == 2 else {
        throw TTSError.invalidRequest("Invalid source stop probability")
      }
      expected.append(probabilities[1])
    }
    rows.append(
      try Row(
        component: "stop probabilities", difference: Difference(actual: actual, expected: expected))
    )
    let decoded = try await runtime.decodeWithSpectrum(values("latents"))
    retained["waveform"] = MLXArray(decoded.pcm, [1, 1, decoded.pcm.count])
    retained["spectrum"] = MLXArray(decoded.spectrum, [1, 3530, decoded.frames])
    rows.append(
      try Row(
        component: "waveform",
        difference: Difference(actual: decoded.pcm, expected: values("waveform"))))
    try await runtime.unload()
  } catch {
    try? await runtime.unload()
    throw error
  }
  let tensorDirectory = URL(fileURLWithPath: output.path + ".tensors", isDirectory: true)
  try FileManager.default.createDirectory(at: tensorDirectory, withIntermediateDirectories: true)
  let tensorURL = tensorDirectory.appending(path: "reference.safetensors")
  try save(arrays: retained, url: tensorURL)
  let tensorHash = SHA256.hash(data: try Data(contentsOf: tensorURL))
    .map { String(format: "%02x", $0) }.joined()
  let report = Report(
    purpose:
      "Numerical differences only; not a performance measurement or perceptual quality score.",
    referenceSHA256: reference.metadataSHA256, tensorSHA256: reference.tensorSHA256, rows: rows,
    nativeTensors: tensorURL.path, nativeTensorSHA256: tensorHash)
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
  let data = try encoder.encode(report)
  try data.write(to: output, options: .atomic)
  print(String(decoding: data, as: UTF8.self))
}
