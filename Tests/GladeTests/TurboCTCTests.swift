import Foundation
import Testing

@testable import Glade

@Test func turboCTCBatchedMelMatchesFramewiseSpectralReferenceIncludingTail() throws {
  let pcm = (0..<20800).map { index in
    Float(0.2 * sin(Double(index) * 0.071) + 0.13 * cos(Double(index * index) * 0.000013))
  }
  let spectral = STTFeatures()
  let reference = try spectral.logMel(pcm, frameCount: 130)
  let batched = try spectral.logMel(pcm, frameCount: 130, matrixBatch: 64)
  #expect(reference.count == batched.count)
  #expect(zip(reference, batched).map { abs($0 - $1) }.max()! < 3e-6)
}

@Test func turboCTCSilenceContainsStaticAndDeltaChannelsInEachStackedFrame() throws {
  // 11 mel frames need six stacked frames, rather than dropping the odd tail.
  let features = try TurboCTCFeatures().extract(try STTMono16kPCM(samples: Array(repeating: 0, count: 1760)))
  #expect(features.count == 6 * 320)
  for frame in 0..<12 {
    #expect(features[(frame * 160)..<(frame * 160 + 80)].allSatisfy { $0 == -1.5 })
    #expect(features[(frame * 160 + 80)..<(frame * 160 + 160)].allSatisfy { $0 == 0 })
  }
}

@Test func turboCTCRejectsNonfiniteAudioAndHandlesSubFrameInputs() throws {
  #expect(try TurboCTCFeatures().extract(try STTMono16kPCM(samples: [])).isEmpty)
  #expect(try TurboCTCFeatures().extract(try STTMono16kPCM(samples: Array(repeating: 0, count: 1000))).isEmpty)
  #expect(throws: STTError.self) { try TurboCTCFeatures().extract(try STTMono16kPCM(samples: [.nan])) }
  #expect(throws: STTError.self) { try TurboCTCFeatures().extract(try STTMono16kPCM(samples: [.infinity])) }
  // Seven mel frames are padded to eight, enough for one final CTC frame.
  #expect(try TurboCTCFeatures().extract(try STTMono16kPCM(samples: Array(repeating: 0, count: 1120))).count == 4 * 320)
}

@Test func turboCTCBundleRejectsIncompatibleShapesAndKeepsItsOwnModelContract() throws {
  let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: root) }
  var metadata: [String: Any] = [
    "format": "granite-turboctc-coreai-v1",
    "repository": TurboCTCModelBundle.repository, "revision": String(repeating: "a", count: 40),
    "languages": TurboCTCModelBundle.supportedLanguages,
    "text_decoder": "sentencepiece-bytefallback",
    "frame_buckets": [512, 1024, 3072], "stage_boundaries": [0, 1, 2, 8, 16],
    "input_channels": 320, "hidden_channels": 1024, "vocabulary_size": 16384,
    "blank_id": 0, "vocabulary_partition": 2048, "attention_window": 128,
    "weight_precision": "int8", "activation_precision": "fp16",
  ]
  func write() throws {
    try JSONSerialization.data(withJSONObject: metadata).write(
      to: root.appendingPathComponent("metadata.json"))
  }
  try write()
  #expect(throws: STTError.self) { try TurboCTCModelBundle(directory: root) }
  for index in 0..<4 {
    let dir = root.appendingPathComponent("stage_\(index).aimodel")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    for name in ["main.mlirb", "main.hash", "metadata.json"] {
      try Data().write(to: dir.appendingPathComponent(name))
    }
  }
  try Data().write(to: root.appendingPathComponent("tokenizer.json"))
  let bundle = try TurboCTCModelBundle(directory: root)
  #expect(bundle.maximumAudioSeconds == 61.44)
  #expect(bundle.revision == String(repeating: "a", count: 40))
  #expect(bundle.modelNames == ["stage_0", "stage_1", "stage_2", "stage_3"])
  for invalid in [[512, 513], [1024, 512], [512, 512], [], [4096]] {
    metadata["frame_buckets"] = invalid
    try write()
    #expect(throws: STTError.self) { try TurboCTCModelBundle(directory: root) }
  }
  metadata["frame_buckets"] = [512, 1024, 3072]
  for (key, value) in [
    ("revision", "not-a-revision" as Any),
    ("text_decoder", "bytelevel" as Any),
    ("languages", ["en"] as Any),
  ] {
    let saved = metadata[key]
    metadata[key] = value
    try write()
    #expect(throws: STTError.self) { try TurboCTCModelBundle(directory: root) }
    metadata[key] = saved
  }
}
