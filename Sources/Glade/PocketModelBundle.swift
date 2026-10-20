import Foundation

public struct PocketModelBundle: Sendable {
  public let directory: URL
  public let rootDirectory: URL
  public let language: String
  public let languages: [Language]
  public let voices: [String]
  public let voicePrefixes: [String: Int]
  public var defaultVoice: String { voices[0] }
  public var availableVoices: [String] { languages.flatMap(\.voices) }
  public let preprocessing: PocketTextConfiguration
  public let contextCapacity, prefillPositions, codecStateCount, voiceEncoderStateCount: Int
  public struct Language: Codable, Sendable, Identifiable {
    public let id, name, directory: String
    public let voices: [String]
  }
  private struct Index: Decodable {
    let schema_version: Int
    let model_family, default_language: String
    let language_profiles: [Language]
  }
  let architecture: Metadata
  public let codecBatches: [Int]
  public let computeUnits: [String: String]
  struct Metadata: Decodable {
    struct VoiceEncoder: Decodable {
      let samples_per_call, positions_per_call, latents_per_call: Int
      let layers, heads, head_dimension, context_capacity, attention_context: Int
      let insert_bos: Bool
      let state_layout: [State]
    }
    let voice_encoder: VoiceEncoder
    struct State: Decodable {
      let shape: [Int]
      let first, count: Int
    }
    let schema_version, sample_rate, latent_dimension, hidden_size, layers, heads,
      head_dimension, kv_heads, vocabulary_size, condition_size: Int
    let context_capacity, prefill_positions, codec_positions, codec_context_capacity,
      codec_attention_context: Int
    let codec_layers, codec_heads, codec_head_dimension, samples_per_latent: Int
    let flow_type, variant: String
    let model_recommended_frames_after_eos: Int?
    let voice_prefix_positions: [String: Int]
    let language: String
    let preprocessing: PocketTextConfiguration
    let sampler_decode_steps, minimum_frames_before_eos, maximum_tokens_per_chunk: Int
    let temperature, eos_threshold, tokens_per_second_estimate, generation_seconds_padding: Double
    let model_family: String
    let codec_state_layout: [State]
    let voices: [String]
    let compute_units: [String: String]
    let codec_batches: [Int]
  }
  public init(directory: URL) throws {
    let data = try Data(contentsOf: directory.appending(path: "metadata.json"))
    if (try JSONSerialization.jsonObject(with: data) as? [String: Any])?["language_profiles"] != nil
    {
      let index = try JSONDecoder().decode(Index.self, from: data)
      let manifest = try ModelLanguageDownloads.read(at: directory)
      guard index.schema_version == 3, index.model_family == "pocket",
        Set(index.language_profiles.map(\.id)) == Set(manifest.languages.map(\.id)),
        Set(index.language_profiles.map(\.id)).count == index.language_profiles.count,
        index.default_language == manifest.defaultLanguage,
        index.language_profiles.allSatisfy({
          ["en", "fr", "de", "pt", "it", "es", "nl"].contains($0.id)
            && $0.directory == "profiles/" + $0.id && !$0.voices.isEmpty
        })
      else {
        throw PocketError.invalidBundle("invalid language inventory")
      }
      let installed = manifest.installed(at: directory)
      let available = index.language_profiles.filter { installed.contains($0.id) }
      guard
        let selected = available.first(where: { $0.id == index.default_language })
          ?? available.first
      else {
        throw PocketError.invalidBundle("no complete language installed")
      }
      try self.init(
        directory: directory.appending(path: selected.directory), root: directory,
        languages: available)
    } else {
      try self.init(directory: directory, root: directory, languages: [])
    }
  }
  private init(directory: URL, root: URL, languages: [Language]) throws {
    let m = try JSONDecoder().decode(
      Metadata.self, from: Data(contentsOf: directory.appending(path: "metadata.json")))
    guard m.schema_version == 3, m.model_family == "pocket", m.sample_rate == 24000,
      m.latent_dimension == 32, (1...2048).contains(m.hidden_size), (1...24).contains(m.layers),
      (1...32).contains(m.heads), (1...m.heads).contains(m.kv_heads), m.heads % m.kv_heads == 0,
      m.head_dimension == 64, m.vocabulary_size == 4001,
      (1...m.hidden_size).contains(m.condition_size),
      ["lsd", "drifting", "pointwise"].contains(m.flow_type), !m.variant.isEmpty,
      (256...4096).contains(m.context_capacity), (1...64).contains(m.prefill_positions),
      m.codec_positions == 16, (64...512).contains(m.codec_context_capacity),
      (1...m.codec_context_capacity).contains(m.codec_attention_context),
      (1...24).contains(m.codec_layers), (1...16).contains(m.codec_heads),
      [32, 64].contains(m.codec_head_dimension), m.samples_per_latent == 1920,
      m.sampler_decode_steps == 1, m.minimum_frames_before_eos == 6,
      m.maximum_tokens_per_chunk == 50,
      m.temperature == 0.3, [-4.0, -1.0].contains(m.eos_threshold),
      m.tokens_per_second_estimate == 3,
      m.model_recommended_frames_after_eos.map({ (0...32).contains($0) }) ?? true,
      m.generation_seconds_padding == 2, !m.voice_prefix_positions.isEmpty,
      m.voice_prefix_positions.values.allSatisfy({ (1..<m.context_capacity).contains($0) }),
      Set(m.voices) == Set(m.voice_prefix_positions.keys), Set(m.voices).count == m.voices.count,
      m.voices.allSatisfy({
        !$0.isEmpty && $0.allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" }
      }),
      ["en", "fr", "de", "pt", "it", "es", "nl"].contains(m.language),
      Set(m.compute_units.keys) == Set(["language", "codec", "voice_encoder"]),
      m.compute_units.values.allSatisfy({ ["neural_engine", "gpu", "cpu"].contains($0) })
    else {
      throw PocketError.invalidBundle("unsupported architecture or sampling conventions")
    }
    let encoder = m.voice_encoder
    guard encoder.samples_per_call == 15360, encoder.positions_per_call == 128,
      encoder.latents_per_call == 8, encoder.layers == 2, encoder.heads == 8,
      encoder.head_dimension == 64, encoder.context_capacity == 256,
      encoder.attention_context == 250
    else { throw PocketError.invalidBundle("unsupported voice encoder geometry") }
    func stateCount(_ layout: [Metadata.State]) throws -> Int {
      var count = 0
      for state in layout {
        guard state.first == count, state.shape.count == 4, state.shape.allSatisfy({ $0 >= 0 }),
          state.count == state.shape.reduce(1, *)
        else { throw PocketError.invalidBundle("invalid codec state layout") }
        count += state.count
      }
      return count
    }
    let count = try stateCount(m.codec_state_layout)
    let voiceCount = try stateCount(encoder.state_layout)
    for name in ["language", "codec", "voice_encoder"] {
      _ = try CoreAIModelAsset.required(in: directory, named: name)
    }
    let files =
      ["tokenizer.json", "embeddings.f16", "input-projection.f32", "bos.f32"]
      + (encoder.insert_bos ? ["voice-bos.f16"] : [])
      + m.voices.flatMap { [$0 + "-keys.f16", $0 + "-values.f16"] }
    guard
      files.allSatisfy({
        FileManager.default.fileExists(atPath: directory.appending(path: $0).path)
      })
    else {
      throw PocketError.invalidBundle("missing text or voice resources")
    }
    if let profile = languages.first(where: { $0.id == m.language }) {
      guard profile.voices == m.voices else {
        throw PocketError.invalidBundle("language voice inventory differs from its profile")
      }
    } else if !languages.isEmpty {
      throw PocketError.invalidBundle("language metadata differs from its profile")
    }
    architecture = m
    rootDirectory = root
    language = m.language
    voices = m.voices
    voicePrefixes = m.voice_prefix_positions
    preprocessing = m.preprocessing
    self.languages =
      languages.isEmpty
      ? [.init(id: m.language, name: m.language, directory: "", voices: m.voices)] : languages
    self.directory = directory
    contextCapacity = m.context_capacity
    prefillPositions = m.prefill_positions
    codecStateCount = count
    voiceEncoderStateCount = voiceCount
    computeUnits = m.compute_units
    codecBatches = m.codec_batches
    guard codecBatches.contains(1), Set(codecBatches).count == codecBatches.count,
      codecBatches.allSatisfy({
        [1, 2, 4, 8].contains($0) && $0 * m.codec_positions <= m.codec_context_capacity
      })
    else { throw PocketError.invalidBundle("invalid codec batches") }
  }
  func selection(language requested: String?, voice: String?) throws -> (
    language: Language, voice: String
  ) {
    let identifier = requested.map(Self.identifier)
    let profile: Language?
    if let identifier {
      profile = languages.first(where: { $0.id == identifier })
    } else if let voice {
      profile = languages.first(where: { $0.voices.contains(voice) })
    } else {
      profile = languages.first(where: { $0.id == language })
    }
    guard let profile, voice == nil || profile.voices.contains(voice!) else {
      throw TTSError.invalidRequest("Choose a downloaded Pocket language and one of its voices")
    }
    return (profile, voice ?? profile.voices[0])
  }
  func selecting(_ profile: Language) throws -> Self {
    if profile.id == language { return self }
    return try Self(
      directory: rootDirectory.appending(path: profile.directory), root: rootDirectory,
      languages: languages)
  }
  private static func identifier(_ input: String) -> String {
    switch input.lowercased().replacingOccurrences(of: "_", with: "-").split(separator: "-").first
      .map(String.init) ?? input
    {
    case "en", "english": "en"
    case "fr", "french": "fr"
    case "de", "german": "de"
    case "pt", "portuguese": "pt"
    case "it", "italian": "it"
    case "es", "spanish": "es"
    case "nl", "dutch": "nl"
    default: input
    }
  }

}
