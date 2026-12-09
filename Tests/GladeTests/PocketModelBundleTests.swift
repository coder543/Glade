import Foundation
import Testing

@testable import Glade

private func withPocketBundle(
  width: Int, heads: Int, kvHeads: Int, codecLayers: Int, sampler: String,
  mutate: (inout [String: Any]) -> Void = { _ in },
  body: (URL) throws -> Void
) throws {
  let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  var metadata: [String: Any] = [
    "schema_version": 3, "model_family": "pocket", "variant": "test", "sample_rate": 24000,
    "latent_dimension": 32, "hidden_size": width, "layers": 8, "heads": heads,
    "kv_heads": kvHeads, "head_dimension": 64, "vocabulary_size": 4001, "condition_size": 64,
    "context_capacity": 512, "prefill_positions": 32, "codec_positions": 16,
    "codec_context_capacity": 128, "codec_attention_context": 50,
    "codec_layers": codecLayers, "codec_heads": 4, "codec_head_dimension": 32,
    "samples_per_latent": 1920, "voice_prefix_positions": ["alba": 127],
    "language": "en", "flow_type": sampler, "voices": ["alba"],
    "preprocessing": [
      "pad_with_spaces_for_short_inputs": false, "remove_semicolons": false,
      "append_terminal_punctuation": true, "capitalize_first_letter": true,
      "replace_characters": [:],
    ],
    "sampler_decode_steps": 1, "minimum_frames_before_eos": 6,
    "maximum_tokens_per_chunk": 50, "temperature": 0.3, "eos_threshold": -1.0,
    "tokens_per_second_estimate": 3.0, "generation_seconds_padding": 2.0,
    "codec_state_layout": [["shape": [1, 128, 1, 16], "first": 0, "count": 2048]],
    "voice_encoder": [
      "samples_per_call": 15360, "positions_per_call": 128, "latents_per_call": 8,
      "layers": 2, "heads": 8, "head_dimension": 64, "context_capacity": 256,
      "attention_context": 250, "insert_bos": true,
      "state_layout": [["shape": [1, 1, 1, 6], "first": 0, "count": 6]],
    ],
    "compute_units": [
      "language": "neural_engine", "codec": "neural_engine", "voice_encoder": "neural_engine",
    ],
    "codec_batches": [1, 2, 4, 8],
  ]
  mutate(&metadata)
  try JSONSerialization.data(withJSONObject: metadata).write(
    to: directory.appending(path: "metadata.json"))
  for name in [
    "language.aimodel", "codec.aimodel", "voice_encoder.aimodel", "voice-bos.f16", "tokenizer.json",
    "embeddings.f16",
    "input-projection.f32", "bos.f32", "alba-keys.f16", "alba-values.f16",
  ] {
    try Data().write(to: directory.appending(path: name))
  }
  try body(directory)
}

@Test func pocketSmallProfilesKeepQueryAndCacheHeadCountsSeparate() throws {
  for (width, query, kv, codec, flow) in [
    (512, 8, 8, 12, "drifting"), (224, 8, 2, 12, "drifting"),
    (112, 3, 1, 4, "pointwise"),
  ] {
    try withPocketBundle(width: width, heads: query, kvHeads: kv, codecLayers: codec, sampler: flow)
    {
      let bundle = try PocketModelBundle(directory: $0)
      #expect(bundle.architecture.hidden_size == width)
      #expect(bundle.architecture.heads == query)
      #expect(bundle.architecture.kv_heads == kv)
      #expect(bundle.architecture.codec_head_dimension == 32)
      #expect(bundle.architecture.eos_threshold == -1)
      #expect(bundle.codecStateCount == 2048)
    }
  }
}

@Test func pocketRejectsInvalidGroupedAttentionAndCodecCapacity() throws {
  for mutation: (inout [String: Any]) -> Void in [
    { $0["kv_heads"] = 2 },
    { $0["codec_context_capacity"] = 64 },
    { $0["codec_head_dimension"] = 0 },
    { $0["model_recommended_frames_after_eos"] = -1 },
    { $0["flow_type"] = "unknown" },
  ] {
    try withPocketBundle(
      width: 112, heads: 3, kvHeads: 1, codecLayers: 4, sampler: "pointwise", mutate: mutation
    ) { directory in
      #expect(throws: (any Error).self) { try PocketModelBundle(directory: directory) }
    }
  }
}

#if canImport(CoreAI)
  import CoreAI

  private func withPocketPlanningBundle(_ body: (URL) async throws -> Void) async throws {
    let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(
      at: root.appending(path: "profiles"), withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let profiles: [(String, String, [String])] = [
      ("en", "english", ["alba", "anna", "example-reader"]),
      ("fr", "french", ["estelle", "example-reader"]),
    ]
    var inventory = [[String: Any]]()
    var groups = [ModelLanguageDownloads.Language]()
    var sizes = [String: Int64]()
    for (language, fixture, voices) in profiles {
      let relative = "profiles/" + language
      let directory = root.appending(path: relative)
      try withPocketBundle(width: 112, heads: 3, kvHeads: 1, codecLayers: 4, sampler: "pointwise") {
        source in
        try FileManager.default.copyItem(at: source, to: directory)
      }
      let metadataURL = directory.appending(path: "metadata.json")
      var metadata =
        try JSONSerialization.jsonObject(with: Data(contentsOf: metadataURL)) as! [String: Any]
      metadata["language"] = language
      metadata["voices"] = voices
      metadata["voice_prefix_positions"] = Dictionary(uniqueKeysWithValues: voices.map { ($0, 2) })
      try JSONSerialization.data(withJSONObject: metadata).write(to: metadataURL)
      let tokenizer = try #require(
        Bundle.module.url(forResource: "pocket-\(fixture)-tokenizer", withExtension: "json"))
      try Data(contentsOf: tokenizer).write(to: directory.appending(path: "tokenizer.json"))
      for (name, bytes) in [
        ("embeddings.f16", 4001 * 112 * 2), ("input-projection.f32", 112 * 32 * 4),
        ("bos.f32", 32 * 4),
      ] {
        try Data(count: bytes).write(to: directory.appending(path: name))
      }
      for voice in voices {
        for part in ["keys", "values"] {
          try Data(count: 8 * 2 * 64 * 2).write(
            to: directory.appending(path: "\(voice)-\(part).f16"))
        }
      }
      let files = try FileManager.default.contentsOfDirectory(
        at: directory, includingPropertiesForKeys: [.fileSizeKey])
      for file in files {
        sizes[relative + "/" + file.lastPathComponent] =
          Int64(try file.resourceValues(forKeys: [.fileSizeKey]).fileSize!)
      }
      groups.append(
        .init(
          id: language, name: fixture, files: files.map { relative + "/" + $0.lastPathComponent }))
      inventory.append(["id": language, "name": fixture, "directory": relative, "voices": voices])
    }
    let index = try JSONSerialization.data(withJSONObject: [
      "schema_version": 3, "model_family": "pocket", "default_language": "en",
      "language_profiles": inventory,
    ])
    try index.write(to: root.appending(path: "metadata.json"))
    sizes["metadata.json"] = Int64(index.count)
    let downloads = try ModelLanguageDownloads(
      defaultLanguage: "en", sharedFiles: ["metadata.json"], languages: groups, fileSizes: sizes)
    try JSONEncoder().encode(downloads).write(
      to: root.appending(path: ModelLanguageDownloads.filename))
    try await body(root)
  }

  @Test func pocketPlanningFreezesDefaultsWithoutSwitchingLanguageOrAnna() async throws {
    try await withPocketPlanningBundle { directory in
      let runtime = try PocketSynthesizer(
        bundle: PocketModelBundle(directory: directory), voice: "anna")
      var requests = [
        TTSRequest(.text("Hello.")),
        TTSRequest(.text("Bonjour."), language: GladeLanguage(identifier: "fr")!),
        TTSRequest(.text("Hello again.")),
      ]
      for index in requests.indices {
        requests[index].alignmentLanguage = try await runtime.resolvedLanguage(for: requests[index])
      }
      let units = try await runtime.planRequests(requests)
      #expect(units.map(\.request.language) == [.english, GladeLanguage(identifier: "fr")!, .english])
      #expect(units.map(\.request.voice) == ["anna", "estelle", "anna"])
      #expect(units.map(\.request.alignmentLanguage) == [.english, GladeLanguage(identifier: "fr")!, .english])
      let current = try await runtime.plannedRequest(TTSRequest(.text("Still English.")))
      #expect(current.language == .english)
      #expect(current.voice == "anna")
      #expect(await runtime.bundle.language == "en")
    }
  }

  @Test func pocketPlanningRetainsReferenceConditioningUnlessPresetIsExplicit() async throws {
    try await withPocketPlanningBundle { directory in
      let reference = try TTSVoiceReference(
        audioURL: directory.appending(path: "profiles/en/bos.f32"))
      let runtime = try PocketSynthesizer(
        bundle: PocketModelBundle(directory: directory), referenceVoice: reference)
      let units = try await runtime.planRequests([
        TTSRequest(.text("Hello.")),
        TTSRequest(.text("Bonjour."), language: GladeLanguage(identifier: "fr")!),
        TTSRequest(.text("Anna speaks."), voice: "anna"),
        TTSRequest(.text("The reference speaks.")),
      ])
      #expect(units.map(\.request.language) == [.english, GladeLanguage(identifier: "fr")!, .english, .english])
      #expect(units.map(\.request.voice) == [nil, nil, "anna", nil])
      let current = try await runtime.plannedRequest(TTSRequest(.text("Same reference.")))
      #expect(current.language == .english)
      #expect(current.voice == nil)
    }
  }

  @Test func pocketSharedVoiceDefaultsStayInTheSelectedLanguage() async throws {
    try await withPocketPlanningBundle { directory in
      let runtime = try PocketSynthesizer(
        bundle: PocketModelBundle(directory: directory), language: GladeLanguage(identifier: "fr")!, voice: "example-reader")
      let requests = [
        TTSRequest(.text("Bonjour.")),
        TTSRequest(.text("Hello."), voice: "anna", language: .english),
        TTSRequest(.text("Bonjour encore."), voice: "example-reader"),
      ]
      let units = try await runtime.planRequests(requests)
      #expect(units.map(\.request.language) == [GladeLanguage(identifier: "fr")!, .english, GladeLanguage(identifier: "fr")!])
      #expect(units.map(\.request.voice) == ["example-reader", "anna", "example-reader"])
      let implicitFrench = try await runtime.resolvedLanguage(for: requests[2])
      #expect(implicitFrench == GladeLanguage(identifier: "fr")!)
      #expect(await runtime.bundle.language == "fr")
    }
  }

  @Test func pocketRejectsAmbiguousInitialVoiceChoiceBeforeReadingWeights() throws {
    try withPocketBundle(width: 112, heads: 3, kvHeads: 1, codecLayers: 4, sampler: "pointwise") {
      let bundle = try PocketModelBundle(directory: $0)
      let reference = try TTSVoiceReference(audioURL: $0.appending(path: "bos.f32"))
      do {
        _ = try PocketSynthesizer(bundle: bundle, voice: "alba", referenceVoice: reference)
        Issue.record("Ambiguous preset/reference selection was accepted")
      } catch let error as TTSError {
        #expect(error.localizedDescription.contains("not both"))
      }
    }
  }

  @Test func pocketCodecCacheRetainsHeadOrderAcrossThirtyTwoWideEviction() {
    func tensor(_ positions: Int, start: Int) -> NDArray {
      var result = NDArray(shape: [2, 4, positions, 32], scalarType: .float16)
      var view = result.mutableView(as: Float16.self)
      let values = (0..<(2 * 4 * positions * 32)).map { index -> Float16 in
        let lane = index / (positions * 32)
        let position = (index / 32) % positions
        return Float16(lane * 200 + start + position)
      }
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return result
    }
    var cache = tensor(128, start: 0)
    PocketSynthesizer.advance(tensor(16, start: 128), cache: &cache, past: 128, count: 16)
    cache.view(as: Float16.self).withUnsafePointer { values, shape, strides in
      for layer in 0..<shape[0] {
        for head in 0..<shape[1] {
          for position in 0..<128 {
            for dimension in 0..<32 {
              #expect(
                values[
                  layer * strides[0] + head * strides[1] + position * strides[2] + dimension
                    * strides[3]]
                  == Float16((layer * 4 + head) * 200 + position + 16))
            }
          }
        }
      }
    }
  }
#endif
