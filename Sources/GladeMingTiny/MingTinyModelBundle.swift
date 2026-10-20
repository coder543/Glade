import Foundation
import Glade

/// Ming Tiny's language backbone, native speaker encoder and audio networks.
/// The optional GladeMingTiny product adds the GPU language/speaker runtime.
public struct MingTinyModelBundle: Sendable {
  public let directory: URL
  public var languages: [String] { metadata.languages }
  public var voices: [Voice] { metadata.builtin_voices }
  public var sampleRate: Int { metadata.sample_rate }
  let metadata: Metadata
  package let audio: MingTinyAudioBundle
  package let languageDirectory, speakerDirectory: URL

  public struct Voice: Decodable, Sendable, Identifiable {
    public let id, language: String

    static func validate(_ voices: [Self]) throws {
      guard !voices.isEmpty, voices.count <= 4096,
        Set(voices.map(\.id)).count == voices.count,
        voices.allSatisfy({
          !$0.id.isEmpty && $0.id.count <= 256
            && $0.id == $0.id.trimmingCharacters(in: .whitespacesAndNewlines)
            && !$0.id.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains)
            && ["en", "zh"].contains($0.language)
        })
      else { throw TTSError.invalidRequest("Invalid Ming Tiny built-in voice catalog") }
    }
  }

  struct Metadata: Decodable, Sendable {
    struct Sampler: Decodable, Sendable {
      let kind, guidance_convention, decode_alignment: String
      let state_arithmetic, velocity_arithmetic, guidance_arithmetic, increment_arithmetic: String
      let initial_noise_reference_device, sde_noise_reference_device: String
      let steps, minimum_decode_steps, maximum_decode_steps: Int
      let guidance_scale, sigma, temperature, sway_sampling_coefficient, stop_threshold: Double
      let consume_sde_noise_at_zero_temperature, include_terminal_latent: Bool
    }
    struct WaveformPolicy: Decodable, Sendable {
      let silence_trim: Bool
      let delivery: String
    }
    struct VoiceConditioning: Decodable, Sendable {
      let speaker_dimension, reference_alignment_samples: Int
      let standard_requires_reference_audio, standard_requires_reference_transcript: Bool
      let speaker_encoder, reference_padding: String
    }
    let schema_version, sample_rate, channels, context_capacity: Int
    let model_family, repository, revision, source_repository, source_revision: String
    let languages: [String]
    let builtin_voices: [Voice]
    let tokenizer, tokenizer_config, special_tokens_map: String
    let language_configuration, language_source_configuration, audio_configuration: String
    let speaker_configuration: String
    let prompt_format, tokenizer_contract, protocol_version, task_contract, context_policy: String
    let default_seed, podcast_default_seed: UInt64
    let latent_dimension, patch_size, history_size: Int
    let latent_frame_rate: Double
    let sampler: Sampler
    let waveform_policy: WaveformPolicy
    let voice_conditioning: VoiceConditioning

    func validate() throws {
      try Voice.validate(builtin_voices)
      let s = sampler
      let v = voice_conditioning
      guard schema_version == 1, model_family == "mingTinyTTS",
        sample_rate == 44100, channels == 1, context_capacity == 4096,
        languages.count == 7, Set(languages) == Set(["zh", "en", "de", "es", "fr", "ko", "ja"]),
        !repository.isEmpty, !revision.isEmpty, !source_repository.isEmpty,
        !source_revision.isEmpty,
        prompt_format == "base_v1", tokenizer_contract == "base_v1",
        protocol_version == "thinking_v1", task_contract == "lingv3_sft_multitask_v1",
        context_policy == "prompt_and_generated_latent_positions",
        default_seed == 1234, podcast_default_seed == 1235,
        latent_dimension == 64, latent_frame_rate == 12.5, patch_size == 1, history_size == 1,
        s.kind == "epss_euler", s.steps == 10, s.guidance_scale == 2,
        s.guidance_convention == "unconditional_plus_scale_times_conditional_minus_unconditional",
        s.sigma == 0.25, s.temperature == 0, s.sway_sampling_coefficient == -1,
        s.state_arithmetic == "float32", s.velocity_arithmetic == "bfloat16",
        s.guidance_arithmetic == "bfloat16", s.increment_arithmetic == "bfloat16",
        s.initial_noise_reference_device == "cpu",
        s.sde_noise_reference_device == "cuda", s.consume_sde_noise_at_zero_temperature,
        s.decode_alignment == "old_shift", s.minimum_decode_steps == 13,
        s.maximum_decode_steps == 250, s.stop_threshold == 0.5, s.include_terminal_latent,
        !waveform_policy.silence_trim, waveform_policy.delivery == "complete_upstream_utterance",
        v.speaker_dimension == 192, v.reference_alignment_samples == 3528,
        v.standard_requires_reference_audio, v.standard_requires_reference_transcript,
        v.speaker_encoder == "campplus", v.reference_padding == "trailing_zeros_to_latent_boundary"
      else { throw TTSError.invalidRequest("Unsupported Ming Tiny runtime contract") }
    }
  }

  public init(directory: URL) throws {
    let metadata = try JSONDecoder().decode(
      Metadata.self, from: Data(contentsOf: Self.file("metadata.json", in: directory)))
    try metadata.validate()
    for path in [
      metadata.tokenizer, metadata.tokenizer_config, metadata.special_tokens_map,
      metadata.language_source_configuration,
    ] { _ = try Self.file(path, in: directory) }
    let language = try Self.file(metadata.language_configuration, in: directory)
    let speaker = try Self.file(metadata.speaker_configuration, in: directory)
    let audio = try Self.file(metadata.audio_configuration, in: directory)
    let languageContract = try JSONDecoder().decode(
      MingTinyLanguageConfiguration.self, from: Data(contentsOf: language))
    try languageContract.validate()
    guard languageContract.maximumPositions == metadata.context_capacity,
      languageContract.activationDType == "bfloat16"
    else {
      throw TTSError.invalidRequest("Ming Tiny language and prompt capacities do not match")
    }
    try JSONDecoder().decode(MingTinySpeakerConfiguration.self, from: Data(contentsOf: speaker))
      .validate()
    // Each subsystem resolves its own resource paths under this validated root.
    self.languageDirectory = language.deletingLastPathComponent()
    self.speakerDirectory = speaker.deletingLastPathComponent()
    try Self.validateLanguageFiles(in: languageDirectory)
    try Self.validateSpeakerFiles(in: speakerDirectory)
    guard language.lastPathComponent == "language.json",
      speaker.lastPathComponent == "metadata.json",
      audio.lastPathComponent == "metadata.json"
    else { throw TTSError.invalidRequest("Invalid Ming Tiny subsystem metadata filenames") }
    self.audio = try MingTinyAudioBundle(directory: audio.deletingLastPathComponent())
    self.directory = directory
    self.metadata = metadata
  }

  static func validateLanguageFiles(in directory: URL) throws {
    _ = try file("mapped-weights.json", in: directory)
    let mapped = try MingTinyMappedWeights(directory: directory)
    let weights = try file(mapped.manifest.file, in: directory)
    let size = try weights.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1
    try mapped.manifest.validateLayout(fileSize: size)
  }

  static func validateSpeakerFiles(in directory: URL) throws {
    let network = try JSONDecoder().decode(
      MingTinySpeaker.Manifest.self,
      from: Data(contentsOf: file("speaker-network.json", in: directory)))
    try network.validate()
    let weights = try file(network.weights, in: directory)
    try MingTinySpeaker.validateWeightsFile(weights, shapes: network.weightShapes)
  }

  static func file(_ path: String, in directory: URL) throws -> URL {
    guard !path.isEmpty, !path.hasPrefix("/"), !path.contains("\\"),
      path.split(separator: "/", omittingEmptySubsequences: false).allSatisfy({
        !$0.isEmpty && $0 != "." && $0 != ".."
      })
    else { throw TTSError.invalidRequest("Invalid Ming Tiny resource path") }
    let root = directory.resolvingSymlinksInPath().standardizedFileURL.path
    let result = directory.appending(path: path).resolvingSymlinksInPath().standardizedFileURL
    guard result.path.hasPrefix(root + "/"),
      try result.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true
    else { throw TTSError.invalidRequest("Missing or escaped Ming Tiny resource: \(path)") }
    return result
  }
}
