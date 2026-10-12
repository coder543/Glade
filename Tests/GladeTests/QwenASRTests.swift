import Foundation
import Testing

@testable import Glade

@Test func qwenASRBundleValidatesDecoderAndAudioConventions() throws {
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  var metadata: [String: Any] = [
    "format": "qwen3-asr-coreai-v1", "repository": "Qwen/Qwen3-ASR-1.7B", "revision": "fixture",
    "precision": "w8a16",
    "sample_rate": 16000, "minimum_audio_samples": 8000, "maximum_audio_seconds": 30,
    "mel_bins": 128, "fft_size": 400, "hop_samples": 160, "mel_chunk_frames": 100, "cnn_batch": 8,
    "cnn_positions_per_chunk": 13, "audio_window_positions": 104, "audio_capacity": 128,
    "hidden_size": 2048, "audio_hidden_size": 1024, "vocabulary_size": 151936,
    "text_stage_boundaries": [0, 7, 14, 21, 28], "prefill_capacity": 512, "context_capacity": 1024,
    "decoder_batches": [1, 8], "key_value_channels_per_layer": 1024, "head_dimension": 128,
    "rope_theta": 1_000_000, "eos_token_ids": [151643, 151645], "audio_token_id": 151676,
    "asr_text_token_id": 151704, "head_partition_size": 2048, "head_partitions": 75,
    "decoder_cache_layout": "layer_channels_lane_time",
  ]
  func write() throws {
    try JSONSerialization.data(withJSONObject: metadata).write(
      to: directory.appendingPathComponent("metadata.json"))
  }
  try write()
  #expect(throws: GraniteError.self) { try QwenASRModelBundle(directory: directory) }
  for name in [
    "subsampling.aimodel", "audio.aimodel", "text_0.aimodel", "text_1.aimodel", "text_2.aimodel",
    "text_3.aimodel", "head.aimodel", "embeddings.f16", "tokenizer.json", "prompts.json",
    "mel-filter.f32", "window.f32",
  ] {
    try Data().write(to: directory.appendingPathComponent(name))
  }
  let bundle = try QwenASRModelBundle(directory: directory)
  #expect(bundle.maximumAudioSeconds == 30)
  #expect(bundle.decoderBatches == [1, 8])
  #expect(bundle.decoderContextBuckets == [1024])
  #expect(bundle.modelNames.count == 7)
  metadata["text_decoder_assets"] = ["decoder_0", "decoder_1", "decoder_2", "decoder_3"]
  try write()
  #expect(throws: GraniteError.self) { try QwenASRModelBundle(directory: directory) }
  for index in 0..<4 {
    try Data().write(to: directory.appendingPathComponent("decoder_\(index).aimodel"))
  }
  #expect(try QwenASRModelBundle(directory: directory).modelNames.count == 11)
  for invalid in [
    ["decoder_0"], ["audio", "decoder_1", "decoder_2", "decoder_3"],
    ["../decoder_0", "decoder_1", "decoder_2", "decoder_3"],
    ["text_1", "text_0", "decoder_2", "decoder_3"],
    ["decoder_0", "decoder_0", "decoder_2", "decoder_3"],
  ] {
    metadata["text_decoder_assets"] = invalid
    try write()
    #expect(throws: GraniteError.self) { try QwenASRModelBundle(directory: directory) }
  }
  metadata.removeValue(forKey: "text_decoder_assets")
  metadata["decoder_context_buckets"] = [512, 1024]
  try write()
  #expect(throws: GraniteError.self) { try QwenASRModelBundle(directory: directory) }
  metadata["compact_cache"] = true
  try write()
  #expect(try QwenASRModelBundle(directory: directory).decoderContextBuckets == [512, 1024])
  for (key, bad) in [
    ("decoder_cache_layout", "lane_layer_time" as Any),
    ("text_stage_boundaries", [0, 14, 7, 28] as Any), ("decoder_batches", [8, 1] as Any),
    ("fft_size", 512 as Any), ("head_partition_size", 4096 as Any),
    ("asr_text_token_id", 151705 as Any), ("maximum_audio_seconds", 1201 as Any),
  ] {
    let original = metadata[key]
    metadata[key] = bad
    try write()
    #expect(throws: GraniteError.self) { try QwenASRModelBundle(directory: directory) }
    metadata[key] = original
  }
  metadata["prefill_capacity"] = 1024
  try write()
  #expect(throws: GraniteError.self) { try QwenASRModelBundle(directory: directory) }
  metadata["prefill_capacity"] = 4096
  metadata["context_capacity"] = 8192
  metadata["decoder_context_buckets"] = [4096, 8192]
  metadata["maximum_audio_seconds"] = 240
  metadata["decoder_batches"] = [1]
  try write()
  #expect(try QwenASRModelBundle(directory: directory).maximumAudioSeconds == 240)
  metadata["text_block_size"] = 64
  try write()
  let blocked = try QwenASRModelBundle(directory: directory)
  #expect(blocked.textBlockSize == 64)
  #expect(blocked.decodeEntry(batch: 1, context: 4096) == "context_4096")
  #expect(blocked.decodeEntry(batch: 1, context: 8192) == "context_8192")
  metadata["decoder_batches"] = [1, 5]
  try write()
  #expect(
    try QwenASRModelBundle(directory: directory).decodeEntry(batch: 5, context: 4096)
      == "decode_5_context_4096")
  #expect(
    try QwenASRModelBundle(directory: directory).decodeEntry(batch: 5, context: 8192) == "decode_5")
  for (key, bad) in [
    ("text_block_size", 0 as Any), ("text_block_size", 512 as Any),
    ("decoder_batches", [1, 128] as Any), ("compact_cache", false as Any),
    ("gpu_sdpa_decoder", true as Any),
    ("text_decoder_assets", ["text_0", "text_1", "text_2", "text_3"] as Any),
  ] {
    let original = metadata[key]
    metadata[key] = bad
    try write()
    #expect(throws: GraniteError.self) { try QwenASRModelBundle(directory: directory) }
    metadata[key] = original
  }
  metadata["maximum_audio_seconds"] = 400
  try write()
  #expect(throws: GraniteError.self) { try QwenASRModelBundle(directory: directory) }
}

#if canImport(CoreAI)
  import CoreAI

  @Test func qwenASRBlockedMaskRetainsHistoryAndExcludesFuturePositions() {
    for prefix in [0, 3, 7] {
      let array = QwenASRTranscriber.blockCausal(prefix: prefix, context: 7, block: 4)
      #expect(array.shape == [1, 11, 1, 4])
      array.view(as: Float16.self).withUnsafePointer { pointer, _, strides in
        for key in 0..<11 {
          for query in 0..<4 {
            let visible = key < prefix || (key >= 7 && key - 7 <= query)
            #expect(pointer[key * strides[1] + query * strides[3]] == (visible ? 0 : -40000))
          }
        }
      }
    }
  }

  @Test func qwenASRCacheGrowthPreservesEveryLaneAndZeroesNewPositions() {
    let input = NDArray(scalars: (0..<42).map(Float16.init), shape: [1, 3, 2, 7])
    let grown = QwenASRTranscriber.expanded(input, context: 11)
    #expect(grown.shape == [1, 3, 2, 11])
    let values = grown.view(as: Float16.self).withUnsafePointer { p, shape, strides in
      (0..<3).flatMap { channel in
        (0..<2).flatMap { lane in
          (0..<11).map { p[channel * strides[1] + lane * strides[2] + $0 * strides[3]] }
        }
      }
    }
    for row in 0..<6 {
      #expect(Array(values[row * 11..<row * 11 + 7]) == (row * 7..<row * 7 + 7).map(Float16.init))
      #expect(values[row * 11 + 7..<row * 11 + 11].allSatisfy { $0 == 0 })
    }
  }
#endif
