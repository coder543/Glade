import Foundation
import Testing

@testable import Glade

@Test func cohereRecordingUsesExportedDecoderWidthsAndAcceptsPublishedBundles() throws {
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  func config(
    _ widths: [Int], prefill: Int? = nil, scalarCaches: [Int]? = nil,
    sharedCaches: [Int]? = [64, 256, 512]
  ) throws
    -> CohereDecoderGraphConfiguration
  {
    var metadata: [String: Any] = [
      "batches": widths, "frames": 448, "cache": 512, "precision": "w8a16",
      "cache_layout": "time_contiguous",
      "self_cache_channels": 2048, "cross_cache_channels": 4096, "rope_theta": 10000,
    ]
    metadata["prefill_tokens"] = prefill
    metadata["scalar_cache_buckets"] = scalarCaches
    metadata["cache_buckets"] = sharedCaches
    try JSONSerialization.data(withJSONObject: metadata).write(
      to: directory.appendingPathComponent("decoder-graph.json"))
    return try CohereDecoderGraphConfiguration(
      directory: directory, layers: 4, maximumPositions: 512, isV2: true)
  }
  let published = try config([1, 4])
  #expect(published.prefillTokens == nil)
  #expect(published.recordingBatchSize(wideBatches: true) == 4)
  let wider = try config([1, 4, 16], prefill: 6)
  #expect(wider.recordingBatchSize(wideBatches: true) == 16)
  #expect(wider.recordingBatchSize(wideBatches: false) == 4)
  #expect(try config([1, 16]).recordingBatchSize(wideBatches: false) == 1)
  #expect(throws: STTError.self) { try config([4, 16]) }
  #expect(throws: STTError.self) { try config([1, 4], prefill: 64) }
  let extra = try config([1, 4, 16], prefill: 6, scalarCaches: [32, 64, 256, 512])
  #expect(extra.cacheBuckets(for: 1) == [32, 64, 256, 512])
  #expect(extra.cacheBuckets(for: 16) == [64, 256, 512])
  #expect(throws: STTError.self) { try config([1, 4], scalarCaches: [32, 512]) }
  #expect(throws: STTError.self) {
    try config([1, 4], scalarCaches: [64, 512], sharedCaches: nil)
  }
}

@Test func cohereV1GraphDecoderAcceptsPublishedCacheBuckets() throws {
  // Published V1 bundles declare cache=256 with buckets up to the
  // 1024-position maximum; the V2-era last==cache invariant must not
  // reject them, but the declared cache must still be a bucket.
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  func v1(cache: Int) throws -> CohereDecoderGraphConfiguration {
    let metadata: [String: Any] = [
      "batches": [1, 8], "frames": 448, "cache": cache, "precision": "w8a16",
      "cache_layout": "time_contiguous", "sdpa": false,
      "cache_buckets": [64, 128, 256, 512, 1024],
    ]
    try JSONSerialization.data(withJSONObject: metadata).write(
      to: directory.appendingPathComponent("decoder-graph.json"))
    return try CohereDecoderGraphConfiguration(
      directory: directory, layers: 8, maximumPositions: 1024, isV2: false)
  }
  let published = try v1(cache: 256)
  #expect(published.cacheBuckets(for: 8) == [64, 128, 256, 512, 1024])
  #expect(throws: STTError.self) { try v1(cache: 384) }
}

#if canImport(CoreAI)
  import CoreAI

  @Test func cohereCacheGrowthPreservesEveryLaneAndZerosNewPositions() throws {
    for old in [17, 64, 128, 256, 512] {
      let capacity = old == 17 ? 64 : old * 2
      var input = NDArray(shape: [1, 3, 2, old], scalarType: .float16)
      input.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, stride in
        for channel in 0..<3 {
          for lane in 0..<2 {
            for t in 0..<old {
              p[channel * stride[1] + lane * stride[2] + t * stride[3]] =
                Float16(channel * 700 + lane * 137 + t) / 512
            }
          }
        }
      }
      let result = try CohereGraphDecoder.growCache(input, to: capacity)
      result.view(as: Float16.self).withUnsafePointer { p, _, stride in
        for channel in 0..<3 {
          for lane in 0..<2 {
            for t in 0..<capacity {
              let expected: Float16 = t < old ? Float16(channel * 700 + lane * 137 + t) / 512 : 0
              #expect(
                p[channel * stride[1] + lane * stride[2] + t * stride[3]].bitPattern
                  == expected.bitPattern)
            }
          }
        }
      }
      #expect(throws: STTError.self) { try CohereGraphDecoder.growCache(input, to: old) }
    }
  }
#endif

@Test func cohereFrontendRejectsInvalidAudioAndDithersSilenceDeterministically() throws {
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  for (name, count) in [("mel-filter.f32", 128 * 257), ("window.f32", 400)] {
    let values = [Float](repeating: 1, count: count)
    try values.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent(name)) }
  }
  let frontend = try CohereFeatures(directory: directory)
  #expect(throws: STTError.self) { try frontend.extract(try STTMono16kPCM(samples: [])) }
  #expect(throws: STTError.self) {
    try frontend.extract(try STTMono16kPCM(samples: [Float](repeating: 0, count: 319)))
  }
  #expect(throws: STTError.self) {
    try frontend.extract(try STTMono16kPCM(samples: [Float](repeating: .nan, count: 320)))
  }
  let silence = [Float](repeating: 0, count: 3200)
  let silencePCM = try STTMono16kPCM(samples: silence)
  let actual = try frontend.extract(silencePCM)
  #expect(actual == (try frontend.extract(silencePCM)))
  #expect(actual.count == 21 * 128)
  #expect(actual.allSatisfy { $0.isFinite })
  #expect(actual.contains { $0 != 0 })
  #expect(actual.suffix(128).allSatisfy { $0 == 0 })
}

@Test func cohereBundleRequiresItsOwnConfigurationAndCompleteEncoderAssets() throws {
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  var metadata: [String: Any] = [
    "format": "cohere-transcribe-coreai-v1",
    "repository": CohereModelBundle.repository, "revision": CohereModelBundle.revision,
    "frame_buckets": [256, 448], "stage_boundaries": [0, 12, 24, 36, 48],
    "precision": "w8a16", "maximum_chunk_seconds": 35, "dither": 1e-5,
    "encoder_width": 1280, "decoder_width": 1024, "decoder_layers": 8,
    "vocabulary_size": 16384, "eos_id": 3, "decoder_max_positions": 1024,
  ]
  func write() throws {
    try JSONSerialization.data(withJSONObject: metadata).write(
      to: directory.appendingPathComponent("metadata.json"))
  }
  try write()
  #expect(throws: STTError.self) { try CohereModelBundle(directory: directory) }
  for name in [
    "subsampling.aimodel", "encoder_0.aimodel", "encoder_1.aimodel", "encoder_2.aimodel",
    "encoder_3.aimodel",
    "embeddings.f32", "embeddings.json", "vocabulary.json", "prompts.json", "mel-filter.f32",
    "window.f32",
  ] {
    try Data().write(to: directory.appendingPathComponent(name))
  }
  #expect(try CohereModelBundle(directory: directory).maximumAudioSeconds == 35)
  metadata["frame_buckets"] = [256]
  try write()
  #expect(try CohereModelBundle(directory: directory).maximumAudioSeconds == 20.47)
  for (key, bad) in [
    ("frame_buckets", [256, 256] as Any), ("stage_boundaries", [0, 24, 12, 48]),
    ("dither", 0), ("decoder_max_positions", 512), ("revision", "unpinned"),
  ] {
    let old = metadata[key]
    metadata[key] = bad
    try write()
    #expect(throws: STTError.self) { try CohereModelBundle(directory: directory) }
    metadata[key] = old
  }
}

@Test func cohereDitherMatchesIndependentTorchCPUFixtures() {
  // PyTorch 2.9 CPU, manual_seed(sample_count), randn(sample_count).
  // Cover the final overlapping block and the MT19937 state wrap.
  let cases: [(Int, [(Int, Float)])] = [
    (
      16,
      [
        (0, -0.339642197), (1, -0.770232797), (7, -0.828009963), (8, 0.489233911),
        (14, -0.760276973), (15, -1.1504848),
      ]
    ),
    (
      17,
      [
        (0, -1.04619145), (1, 0.117292427), (7, 0.0895440876), (8, 0.0068199751), (9, -0.537775636),
        (15, -0.215414822), (16, 0.658202052),
      ]
    ),
    (
      31,
      [
        (0, -0.181283697), (1, -0.324065417), (7, -0.609885395), (8, 0.69949466),
        (14, -0.619385064), (15, 2.02631378), (22, -1.24341261), (23, 2.05742812),
        (29, -0.48925221), (30, 0.373616546),
      ]
    ),
    (
      625,
      [
        (0, -0.636144936), (1, -1.74628925), (7, -0.544853687), (8, -0.236971021),
        (608, -1.59424937), (609, 0.0860125646), (616, 1.18371689), (617, -0.140100405),
        (623, 0.373667866), (624, -0.0383177735),
      ]
    ),
    (
      641,
      [
        (0, -0.244675606), (1, -0.836066067), (7, 0.5061391), (8, 0.912137032), (624, 0.114889443),
        (625, -0.987726986), (632, -0.57148248), (633, 2.82913685), (639, -1.16679347),
        (640, -0.102878861),
      ]
    ),
  ]
  for (count, fixtures) in cases {
    let actual = CohereFeatures.normal(count: count)
    for (index, expected) in fixtures { #expect(abs(actual[index] - expected) < 2e-6) }
  }
}

@Test func cohereCTCSeparatesRepeatedLabelsWithBlank() {
  let scores: [Float16] = [8, 0, 9, 0, 8, 0]
  #expect(
    CohereWordAligner.search(targets: [0, 0], blank: 1, scores: scores, frames: 3, split: 1)
      == [0..<1, 2..<3])
}

@Test func cohereCTCCanUseTwoPositionsPerFrame() {
  let scores: [Float16] = [9, 0, 8, 0, 0, 9, -10, -10]
  #expect(
    CohereWordAligner.search(targets: [0, 1, 2], blank: 3, scores: scores, frames: 2, split: 2)
      == [0..<1, 1..<2, 2..<4])
  let floatScores: [Float] = scores.map(Float.init)
  #expect(
    CohereWordAligner.search(
      targets: [0, 1, 2], blank: 3, scores: floatScores, frames: 2, split: 2)
      == [0..<1, 1..<2, 2..<4])
}

@Test func cohereV2FusedEncoderHostTimestampAndPerLaneConfigValidates() throws {
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  let metadata: [String: Any] = [
    "format": "cohere-transcribe-coreai-v2",
    "repository": "CohereLabs/cohere-transcribe-2.0-nano",
    "revision": "f99c59783033a47d6258fc658ed64b6e5be9c2de",
    "frame_buckets": [256, 448],
    "stage_boundaries": [0, 24],
    "precision": "w8a16",
    "maximum_chunk_seconds": 35,
    "dither": 1e-5,
    "encoder_width": 768,
    "decoder_width": 1024,
    "decoder_layers": 4,
    "vocabulary_size": 16384,
    "eos_id": 3,
    "decoder_max_positions": 512,
    "alignment": [
      "timestamp_stage": 0,
      "boundary_stage": 0,
      "timestamp_output": "timestamp_hidden",
      "boundary_output": "boundary_hidden",
      "timestamp_projection": "host_f16",
      "classes": 14965,
      "blank": 14964,
      "window": 48,
      "penalty": 0.05,
      "minimum_duration": 6,
    ],
  ]
  let decoderGraph: [String: Any] = [
    "batches": [1, 4, 16],
    "frames": 448,
    "cache": 512,
    "cache_buckets": [128, 512],
    "scalar_cache_buckets": [64, 128, 512],
    "frame_buckets": [256, 448],
    "frame_batches": ["256": [1], "448": [1, 4, 16]],
    "frame_cache_buckets": ["256": [64, 128, 512], "448": [128, 512]],
    "precision": "w8a16",
    "cache_layout": "time_contiguous",
    "prefill_tokens": 6,
    "per_lane_controls": true,
    "self_cache_channels": 2048,
    "cross_cache_channels": 4096,
    "rope_theta": 10000,
  ]
  try JSONSerialization.data(withJSONObject: metadata).write(
    to: directory.appendingPathComponent("metadata.json"))
  try JSONSerialization.data(withJSONObject: decoderGraph).write(
    to: directory.appendingPathComponent("decoder-graph.json"))
  for name in [
    "subsampling.aimodel", "encoder_0.aimodel", "word_boundary.aimodel",
    "decoder_cross.aimodel", "decoder_step.aimodel",
    "embeddings.f32", "embeddings.json", "vocabulary.json", "prompts.json",
    "mel-filter.f32", "window.f32", "tokenizer.json", "alignment-tokenizer.json",
    "word-timestamp.f16", "word-timestamp-bias.f32",
  ] {
    try Data().write(to: directory.appendingPathComponent(name))
  }
  let bundle = try CohereModelBundle(directory: directory)
  #expect(bundle.usesHostTimestampProjection)
  #expect(bundle.recordingBatchSize == 16)
  #expect(
    bundle.modelNames == [
      "subsampling", "encoder_0", "word_boundary", "decoder_cross", "decoder_step",
    ])
  #expect(bundle.alignmentModelNames == ["subsampling", "encoder_0", "word_boundary"])
  let catalog = try GladeModelCatalog.model("cohere-2-nano")
  let modelFiles = try catalog.speechModelFiles(at: directory)
  for name in ["word-timestamp.f16", "word-timestamp-bias.f32"] {
    #expect(catalog.includes(name))
    #expect(modelFiles.contains(name))
  }
  #expect(bundle.decoderGraph?.usesPerLaneControls == true)
  #expect(bundle.decoderGraph?.supportedFrameBuckets == [256, 448])
  #expect(bundle.decoderGraph?.batches(for: 256) == [1])
  #expect(bundle.decoderGraph?.batches(for: 448) == [1, 4, 16])
  #expect(bundle.decoderGraph?.entryPrefix(for: 256) == "frames_256_")
  #expect(bundle.decoderGraph?.entryPrefix(for: 448) == "")
  try FileManager.default.removeItem(at: directory.appendingPathComponent("word-timestamp.f16"))
  #expect(throws: STTError.self) { try catalog.speechModelFiles(at: directory) }
}
