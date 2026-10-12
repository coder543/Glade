import Foundation

public struct MOSSNanoModelBundle: Sendable {
  struct Metadata: Decodable, Sendable {
    let schema_version, sample_rate, channels, codebooks, hidden_size, layers, heads,
      head_dimension: Int
    let context_capacity, prefill_capacity, local_capacity: Int
    let maximum_generated_frames, maximum_text_tokens, maximum_reference_frames: Int
    let rope_theta: Double
    let do_sample: Bool
    let text_temperature, audio_temperature, audio_top_p, audio_repetition_penalty: Float
    let audio_top_k: Int
    let model_family, codec_revision: String
    let preferred_compute_unit_kind: MOSSCodecComputePolicy
  }
  struct Tensor: Decodable, Sendable {
    let offset, count: Int
    let shape: [Int]
  }
  public let directory: URL
  let metadata: Metadata
  let tensors: [String: Tensor]
  public var maximumAudioSeconds: Double { Double(metadata.maximum_generated_frames) / 12.5 }
  package func checkTokenizer(fixture: URL) throws -> Int {
    struct Item: Decodable {
      let text: String
      let ids: [Int]
    }
    let tokenizer = try SentencePieceBPETokenizer(
      data: Data(contentsOf: directory.appending(path: "tokenizer.json")))
    let items = try JSONDecoder().decode([Item].self, from: Data(contentsOf: fixture))
    for item in items {
      guard try tokenizer.encode(item.text) == item.ids else {
        throw TTSError.invalidRequest("Nano tokenizer differs from upstream for \(item.text)")
      }
    }
    return items.count
  }
  public init(directory: URL) throws {
    self.directory = directory
    metadata = try JSONDecoder().decode(
      Metadata.self, from: Data(contentsOf: directory.appending(path: "metadata.json")))
    let m = metadata
    guard m.schema_version == 1, m.model_family == "mossNano", m.sample_rate == 48000,
      m.channels == 2,
      m.codebooks == 16, m.hidden_size == 768, m.layers == 12, m.heads == 12,
      m.head_dimension == 64,
      m.context_capacity == 1024, m.prefill_capacity == 64, m.local_capacity == 17,
      m.rope_theta == 10000,
      (1...375).contains(m.maximum_generated_frames), (1...75).contains(m.maximum_text_tokens),
      (0...250).contains(m.maximum_reference_frames), m.text_temperature > 0,
      m.text_temperature.isFinite,
      m.audio_temperature > 0, m.audio_temperature.isFinite, (0...1).contains(m.audio_top_p),
      (1...1024).contains(m.audio_top_k), m.audio_repetition_penalty > 0,
      m.audio_repetition_penalty.isFinite
    else {
      throw TTSError.invalidRequest("Unsupported MOSS Nano configuration")
    }
    tensors = try JSONDecoder().decode(
      [String: Tensor].self, from: Data(contentsOf: directory.appending(path: "embeddings.json")))
    let count =
      try directory.appending(path: "embeddings.f32").resourceValues(forKeys: [.fileSizeKey])
      .fileSize ?? 0
    guard count % 4 == 0, tensors.count == 17,
      tensors.values.allSatisfy({
        $0.offset >= 0 && $0.count > 0 && $0.offset <= count / 4 - $0.count
          && $0.shape.count == 2 && (1...16384).contains($0.shape[0]) && $0.shape[1] == 768
          && $0.shape.reduce(1, *) == $0.count
      }),
      tensors["transformer.wte.weight"]?.shape == [16384, 768],
      (0..<16).allSatisfy({ tensors["audio_embeddings.\($0).weight"]?.shape == [1024, 768] })
    else {
      throw TTSError.invalidRequest("Invalid Nano embedding layout")
    }
    #if canImport(CoreAI)
      for name in ["global", "local"] {
        _ = try CoreAIModelAsset.required(in: directory, named: name)
      }
    #endif
    let tokenizer = try SentencePieceBPETokenizer(
      data: Data(contentsOf: directory.appending(path: "tokenizer.json")))
    guard tokenizer.vocabularyCount == 16384 else {
      throw TTSError.invalidRequest("Invalid Nano tokenizer vocabulary")
    }
    let codec =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: directory.appending(path: "codec/metadata.json"))) as? [String: Any]
    guard codec?["schema_version"] as? Int == 3, codec?["revision"] as? String == m.codec_revision,
      codec?["codebooks"] as? Int == 16
    else { throw TTSError.invalidRequest("Nano needs its matching sixteen-codebook codec") }
  }
}
