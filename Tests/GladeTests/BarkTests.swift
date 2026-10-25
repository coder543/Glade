import Foundation
import Testing

@testable import Glade

@Test func barkBF16DecoderStoragePreservesBitsIncludingUnalignedSignedZeroAndSmallValues() {
  let values: [UInt16] = [0x0000, 0x8000, 0x3F80, 0xBF80, 0x0001, 0x7F7F]
  var bytes: [UInt8] = [255]
  for value in values { bytes += [UInt8(value & 255), UInt8(value >> 8)] }
  let actual = bytes.withUnsafeBytes {
    ParakeetPackedDecoderWeights.unpackBFloat16($0.baseAddress! + 1, count: values.count)
  }
  #expect(actual.map(\.bitPattern) == values.map { UInt32($0) << 16 })
}

@Test func barkSilenceDoesNotDiscardSamplesOrTurnEmptyInputIntoSpeech() {
  let pcm: [Float] = [0.2, -0.3, 0.5]
  #expect(ParakeetAudioPadding.prepend(to: [], samples: 4000).isEmpty)
  #expect(ParakeetAudioPadding.prepend(to: pcm, samples: 0) == pcm)
  let padded = ParakeetAudioPadding.prepend(to: pcm, samples: 4000)
  #expect(padded.count == 4003)
  #expect(padded.prefix(4000).allSatisfy { $0 == 0 })
  #expect(Array(padded.suffix(3)) == pcm)
}

@Test func barkTimingsReferToTheOriginalRecordingAndClampBothEdges() {
  let padded: [STTTokenTiming] = [
    .init(tokenID: 1, startSeconds: 0.08, endSeconds: 0.16),
    .init(tokenID: 2, startSeconds: 0.24, endSeconds: 0.32),
    .init(tokenID: 3, startSeconds: 0.8, endSeconds: 1.28),
  ]
  #expect(ParakeetAudioPadding.remove(from: padded, samples: 0, audioSeconds: 1) == padded)
  let actual = ParakeetAudioPadding.remove(from: padded, samples: 4000, audioSeconds: 1)
  #expect(actual.map(\.tokenID) == [1, 2, 3])
  #expect(actual[0].startSeconds == 0 && actual[0].endSeconds == 0)
  #expect(actual[1].startSeconds == 0)
  #expect(abs(actual[1].endSeconds - 0.07) < 1e-10)
  #expect(abs(actual[2].startSeconds - 0.55) < 1e-10)
  #expect(actual[2].endSeconds == 1)
}

@Test(arguments: Array(ParakeetModelBundle.barkRepositories).sorted())
func barkBundlesRequireEvaluatedPaddingAndSubtractItFromCapacity(repository: String) throws {
  let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  for name in ["encoder.aimodel", "subsampling.aimodel"] {
    try FileManager.default.createDirectory(
      at: directory.appending(path: name), withIntermediateDirectories: true)
    try Data().write(to: directory.appending(path: name + "/main.mlirb"))
  }
  for name in ["decoder.f32", "decoder.json", "vocabulary.json", "mel-filter.f32", "window.f32"] {
    try Data().write(to: directory.appending(path: name))
  }
  var metadata: [String: Any] = [
    "format": "parakeet-tdt-coreai-v1", "repository": repository, "revision": "test",
    "precision": "fp16", "frame_buckets": [768], "blank_id": 8192, "vocabulary_size": 8193,
    "durations": [0, 1, 2, 3, 4], "maximum_symbols_per_frame": 10,
    "leading_silence_samples": 4000, "subsampling_valid_mask": true,
  ]
  func write() throws {
    try JSONSerialization.data(withJSONObject: metadata).write(
      to: directory.appending(path: "metadata.json"))
  }
  try write()
  let bundle = try ParakeetModelBundle(directory: directory)
  #expect(bundle.leadingSilenceSamples == 4000)
  #expect(abs(bundle.maximumAudioSeconds - 61.18) < 1e-10)
  metadata.removeValue(forKey: "leading_silence_samples")
  try write()
  #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
  metadata["leading_silence_samples"] = 4000
  metadata["subsampling_valid_mask"] = false
  try write()
  #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
  metadata["subsampling_valid_mask"] = true
  metadata["decoder_storage"] = "packed-v1"
  try write()
  #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
  for name in ["decoder.bin", "decoder-packed.json"] {
    try Data().write(to: directory.appending(path: name))
  }
  #expect(try ParakeetModelBundle(directory: directory).decoderStorage == "packed-v1")
}
