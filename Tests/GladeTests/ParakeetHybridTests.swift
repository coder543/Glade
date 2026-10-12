import Foundation
import Testing

@testable import Glade

@Test func singleLayerParakeetPredictorUsesItsOwnHiddenState() throws {
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  var layout: [String: [String: Any]] = [:]
  var weights: [Float] = []
  func tensor(_ name: String, _ shape: [Int], nonzero: [Int: Float] = [:]) {
    let count = shape.reduce(1, *)
    var data = [Float](repeating: 0, count: count)
    for (index, value) in nonzero { data[index] = value }
    layout[name] = ["offset": weights.count, "count": count, "shape": shape]
    weights += data
  }
  // A single live cell must reach the projection; a missing/unused layer's
  // zero state would select blank instead. No checkpoint or Core AI involved.
  tensor("embedding_gates", [1025, 2560], nonzero: [1024 * 2560 + 1280: 1, 7 * 2560 + 1280: 1])
  tensor("hh0", [2560, 640])
  tensor("project", [640, 640], nonzero: [0: 1])
  tensor("project_bias", [640])
  tensor("head", [1030, 640], nonzero: [7 * 640: 1])
  tensor("head_bias", [1030], nonzero: [1024: 0.1, 1026: 5])
  try weights.withUnsafeBytes {
    try Data($0).write(to: directory.appendingPathComponent("decoder.f32"))
  }
  try JSONSerialization.data(withJSONObject: layout).write(
    to: directory.appendingPathComponent("decoder.json"))
  try JSONEncoder().encode((0..<1024).map { "▁word\($0)" }).write(
    to: directory.appendingPathComponent("vocabulary.json"))
  let decoder = try ParakeetCPUDecoder(directory: directory, layerCount: 1)
  let encoded = [Float](repeating: 0, count: 640 * 3)
  let scalar = try decoder.decode(encoded: encoded, frames: 3, capacity: 3)
  let batched = try decoder.decodeBatch([(encoded, 3, 3), (encoded, 2, 3)])
  #expect(scalar.tokens == [7, 7, 7])
  #expect(scalar.times == [0, 1, 2])
  #expect(scalar.durations == [1, 1, 1])
  #expect(batched[0].tokens == scalar.tokens)
  #expect(batched[1].tokens == [7, 7])
  #expect(throws: GraniteError.self) { try ParakeetCPUDecoder(directory: directory) }
}

@Test func hybridBundleRejectsIncompatibleArchitectureAndScheduling() throws {
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  for name in [
    "subsampling.aimodel", "encoder.aimodel", "decoder_batch.aimodel", "mel-filter.f32",
    "window.f32", "vocabulary.json", "decoder.json", "decoder.f32",
  ] {
    try Data().write(to: directory.appendingPathComponent(name))
  }
  var m: [String: Any] = [
    "format": "parakeet-hybrid-coreai-v1", "repository": "nvidia/parakeet-tdt_ctc-110m",
    "revision": "fixture", "precision": "w8a16",
    "frame_buckets": [192], "mel_bins": 80, "encoder_width": 512, "encoder_layers": 17,
    "decoder_layers": 1, "decoder_width": 640,
    "vocabulary_size": 1025, "blank_id": 1024, "maximum_symbols_per_frame": 10,
    "durations": [0, 1, 2, 3, 4], "decoder_batches": [16, 32, 64, 128], "frame_seconds": 0.08,
  ]
  var policy: [String: Any] = [
    "chunk_seconds": 15, "encoder_concurrency": 4, "decoder_batch_size": 128,
    "cpu_decoder_max_batch_size": 2, "mode": "tdt",
  ]
  func write() throws {
    try JSONSerialization.data(withJSONObject: m).write(
      to: directory.appendingPathComponent("metadata.json"))
    try JSONSerialization.data(withJSONObject: policy).write(
      to: directory.appendingPathComponent("runtime.json"))
  }
  try write()
  #expect(try ParakeetHybridModelBundle(directory: directory).maximumAudioSeconds == 15.35)
  policy["profile"] = "fast"
  try write()
  #expect(try ParakeetHybridModelBundle(directory: directory).profile == "fast")
  policy["profile"] = "unknown"
  try write()
  #expect(throws: GraniteError.self) { try ParakeetHybridModelBundle(directory: directory) }
  policy["profile"] = "quality"
  try write()
  m["mel_bins"] = 128
  try write()
  #expect(throws: GraniteError.self) { try ParakeetHybridModelBundle(directory: directory) }
  m["mel_bins"] = 80
  m["decoder_layers"] = 2
  try write()
  #expect(throws: GraniteError.self) { try ParakeetHybridModelBundle(directory: directory) }
  m["decoder_layers"] = 1
  policy["chunk_seconds"] = 16
  try write()
  #expect(throws: GraniteError.self) { try ParakeetHybridModelBundle(directory: directory) }
}
