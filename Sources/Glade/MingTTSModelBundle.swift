import Foundation

/// Ming's dense language, flow-matching and audio VAE conversion.
public struct MingTTSModelBundle: Sendable {
  public let directory: URL
  public let languages: [String]
  public let voices: [Voice]
  public struct Voice: Decodable, Sendable, Identifiable {
    public let id, language: String
  }
  public var sampleRate: Int { metadata.sample_rate }
  public var batchSizes: [Int] { metadata.batch_sizes ?? [1] }
  let metadata: Metadata
  let tensors: [String: Tensor]

  struct Tensor: Decodable, Sendable {
    let offset, count: Int
    let shape: [Int]
  }
  struct Metadata: Decodable, Sendable {
    struct Asset: Decodable, Sendable {
      struct Function: Decodable, Sendable {
        let name: String
        let inputs: [String: [Int]]
        let outputs: [String]
      }
      let name: String
      let family: String?
      let layer_start, layers, cache_capacity, window: Int?
      let functions: [Function]
    }
    let schema_version, sample_rate, channels: Int
    let model_family, repository, revision, source_revision: String
    let languages: [String]
    let builtin_voices: [Voice]
    let hidden_size, layers, attention_heads, kv_heads, head_dimension: Int
    let rope_theta, rms_norm_epsilon: Double
    let language_hidden_scale: Double
    let language_normalization: String
    let context_capacity, prefill_capacity, latent_dimension: Int
    let latent_frame_rate: Double
    let audio_patch_size, history_patch_size: Int
    let codec_frame_capacity, codec_cache_capacity, codec_attention_window: Int
    let codec_upsample_factor, codec_hop_length, codec_fft_size, codec_padding: Int
    let codec_upsample_align_corners: Bool
    let flow_steps: Int
    let flow_cfg_scale, flow_sigma, flow_temperature, flow_sway_sampling_coefficient: Double
    let stop_probability: Double
    let stop_minimum_step, text_fragment_length: Int
    let silence_frame_seconds, silence_threshold, silence_tail_seconds: Double
    let language_group_layers, codec_group_layers: Int
    let preferred_compute_unit_kind: String
    let batch_sizes: [Int]?
    let assets: [Asset]
  }

  public init(directory: URL) throws {
    let m = try JSONDecoder().decode(
      Metadata.self, from: Data(contentsOf: directory.appending(path: "metadata.json")))
    guard m.schema_version == 1, m.model_family == "mingTTS",
      m.sample_rate == 44100, m.channels == 1,
      m.hidden_size == 896, m.layers == 24, m.attention_heads == 14,
      m.kv_heads == 2, m.head_dimension == 64,
      m.rope_theta == 1_000_000, m.rms_norm_epsilon == 1e-6,
      m.language_hidden_scale == 0.125,
      ["fp32", "bounded-fp16"].contains(m.language_normalization),
      m.context_capacity == 512, (1...64).contains(m.prefill_capacity),
      m.latent_dimension == 64, m.latent_frame_rate == 12.5,
      m.audio_patch_size == 1, m.history_patch_size == 1,
      m.codec_frame_capacity > 0, m.codec_frame_capacity <= 64,
      m.codec_cache_capacity == 64, m.codec_attention_window == 64,
      m.codec_upsample_factor == 4, m.codec_hop_length == 882,
      m.codec_fft_size == 3528, m.codec_padding == 1323,
      !m.codec_upsample_align_corners, m.flow_steps == 10,
      m.flow_cfg_scale == 2, m.flow_sigma == 0.25, m.flow_temperature == 0,
      m.flow_sway_sampling_coefficient == -1,
      m.stop_probability == 0.5, m.stop_minimum_step == 4,
      m.text_fragment_length == 50, m.silence_frame_seconds == 0.1,
      m.silence_threshold == 0.001, m.silence_tail_seconds == 0.3,
      m.language_group_layers > 0, 24.isMultiple(of: m.language_group_layers),
      m.codec_group_layers > 0, 24.isMultiple(of: m.codec_group_layers),
      Set(m.languages) == Set(["zh", "en", "de", "es", "fr", "ko", "ja"]),
      m.languages.count == 7, ["ane", "cpu", "gpu"].contains(m.preferred_compute_unit_kind),
      !m.builtin_voices.isEmpty,
      Set(m.builtin_voices.map(\.id)).count == m.builtin_voices.count,
      m.builtin_voices.allSatisfy({
        !$0.id.isEmpty && $0.id.count <= 128 && ["en", "zh"].contains($0.language)
      })
    else { throw TTSError.invalidRequest("Unsupported Ming TTS architecture or sampling metadata") }
    let names = m.assets.map(\.name)
    let batches = m.batch_sizes ?? [1]
    guard batches.first == 1, batches == Set(batches).sorted(),
      batches.allSatisfy({ [1, 2, 4, 8].contains($0) }), Set(names).count == names.count
    else {
      throw TTSError.invalidRequest("Duplicate Ming TTS assets")
    }
    var expectedNames: Set<String> = ["flow", "aggregator"]
    let hasEncoder = names.contains { $0.hasPrefix("encoder") }
    var groups = [
      ("language", 24, m.language_group_layers, m.context_capacity, m.prefill_capacity),
      ("codec", 24, m.codec_group_layers, m.codec_cache_capacity, m.codec_frame_capacity),
    ]
    if hasEncoder {
      groups += [
        ("encoder", 24, m.codec_group_layers, 64, 32),
        ("encoder-aggregator", 4, 4, 64, 40),
      ]
    }
    for (family, layers, group, capacity, positions) in groups {
      for (index, start) in stride(from: 0, to: layers, by: group).enumerated() {
        let name = "\(family)-\(index)"
        expectedNames.insert(name)
        guard let asset = m.assets.first(where: { $0.name == name }),
          asset.family == family, asset.layer_start == start,
          asset.layers == group, asset.cache_capacity == capacity,
          asset.window == (family == "language" ? nil : 64),
          Set(asset.functions.map(\.name))
            == (family == "language"
              ? Set(["prefill"] + batches.map { $0 == 1 ? "decode" : "decode_\($0)" })
              : Set(["main"])),
          asset.functions.count == (family == "language" ? batches.count + 1 : 1)
        else { throw TTSError.invalidRequest("Invalid Ming \(family) graph layout") }
        for entry in asset.functions {
          let lanes =
            entry.name.hasPrefix("decode_")
            ? Int(entry.name.dropFirst("decode_".count))! : 1
          let count = entry.name.hasPrefix("decode") ? 1 : positions
          let expectedInputs = [
            "hidden": [1, 896, lanes, count], "cos": [1, 64, lanes, count],
            "sin": [1, 64, lanes, count], "mask": [1, capacity + count, lanes, count],
            "keys": [1, group * 128, lanes, capacity], "values": [1, group * 128, lanes, capacity],
          ]
          var expectedOutputs = ["hidden", "next_keys", "next_values"]
          if start + group == layers && family == "language" {
            expectedOutputs.append("stop_logits")
          }
          if start + group == layers && family == "codec" { expectedOutputs.append("spectrum") }
          guard entry.inputs == expectedInputs, entry.outputs == expectedOutputs else {
            throw TTSError.invalidRequest(
              "Incorrect Ming \(name)/\(entry.name) input/output contract")
          }
        }
      }
    }
    guard Set(names) == expectedNames else {
      throw TTSError.invalidRequest("Missing or unexpected Ming graph assets")
    }
    for name in ["aggregator", "flow"] {
      let asset = m.assets.first { $0.name == name }!
      guard asset.family == nil, asset.functions.count == batches.count,
        Set(asset.functions.map(\.name)) == Set(batches.map { $0 == 1 ? "main" : "main_\($0)" })
      else {
        throw TTSError.invalidRequest("Incorrect Ming \(name) input/output contract")
      }
      for entry in asset.functions {
        let lanes = entry.name == "main" ? 1 : Int(entry.name.dropFirst("main_".count))!
        let inputs =
          name == "aggregator"
          ? ["latent": [1, 64, lanes, 1]]
          : [
            "noise": [1, 64, lanes, 1], "history": [1, 64, lanes, 1],
            "condition": [1, 896, lanes, 1], "time_features": [1, 1024, lanes, 1],
          ]
        guard entry.inputs == inputs,
          entry.outputs == [name == "aggregator" ? "hidden" : "velocity"]
        else {
          throw TTSError.invalidRequest("Incorrect Ming \(name) input/output contract")
        }
      }
    }
    for name in names { _ = try CoreAIModelAsset.required(in: directory, named: name) }
    let tensors = try JSONDecoder().decode(
      [String: Tensor].self,
      from: Data(contentsOf: directory.appending(path: "resources.json")))
    let resourceBytes =
      try directory.appending(path: "resources.f32").resourceValues(
        forKeys: [.fileSizeKey]).fileSize ?? -1
    var last = 0
    for tensor in tensors.values.sorted(by: { $0.offset < $1.offset }) {
      guard tensor.offset == last, tensor.count > 0,
        tensor.shape.allSatisfy({ (1...1_000_000).contains($0) }),
        tensor.shape.reduce(1.0, { $0 * Double($1) }) == Double(tensor.count),
        tensor.count <= resourceBytes / 4 - last
      else { throw TTSError.invalidRequest("Invalid Ming tensor resource layout") }
      last += tensor.count
    }
    guard last * 4 == resourceBytes,
      tensors["flow.time_features"]?.shape == [10, 1024],
      tensors["flow.timesteps"]?.shape == [11],
      tensors["audio.decoder.fc1.weight"]?.shape == [896, 64],
      tensors["audio.decoder.fc1.bias"]?.shape == [896],
      try directory.appending(path: "embeddings.f16").resourceValues(forKeys: [.fileSizeKey])
        .fileSize == 151936 * 896 * 2
    else { throw TTSError.invalidRequest("Missing or incorrectly sized Ming resources") }
    var requiredShapes = ["spk_head.weight": [896, 192], "spk_head.bias": [896]]
    if hasEncoder {
      requiredShapes.merge([
        "audio.encoder.fc1.weight": [896, 882],
        "audio.encoder.fc2.weight": [896, 896], "audio.encoder.fc2.bias": [896],
        "audio.encoder.fc3.weight": [128, 896], "audio.encoder.fc3.bias": [128],
        "audio.encoder.cls_embed": [1, 1, 896],
      ]) { _, value in value }
    }
    for (name, shape) in requiredShapes where tensors[name]?.shape != shape {
      throw TTSError.invalidRequest("Missing or incorrectly sized Ming resource: \(name)")
    }
    self.directory = directory
    self.metadata = m
    self.tensors = tensors
    languages = m.languages
    voices = m.builtin_voices
  }
}
