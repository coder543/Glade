import Foundation

/// Single-voice Paradee layout with version-specific waveform reconstruction.
/// Runtime shapes and signal conventions are supplied by the model bundle.
public struct ParadeeModelBundle: Sendable {
  public enum Architecture: String, Decodable, Sendable {
    case istftPhaseCorrected = "istft_phase_corrected"
    case sourceFilterV2 = "source_filter_v2"

    var modelVersion: String {
      switch self {
      case .istftPhaseCorrected: "1.0"
      case .sourceFilterV2: "1.1"
      }
    }
    var modelNames: [String] {
      ["text", "prosody", "acoustic", self == .istftPhaseCorrected ? "vocoder" : "head"]
    }
  }
  public let directory: URL
  public let architecture: Architecture
  public var modelVersion: String { architecture.modelVersion }
  public let tokenCapacity: Int
  public let frameCapacity: Int
  public let vocabulary: [String: Int]
  public let computeUnits: [String: String]
  public let cpuFloat16Storage: Bool
  public let frontendDirectory: URL
  public var modelNames: [String] { architecture.modelNames }
  var spectrumCapacity: Int { (frameCapacity * 120 + 32) / 32 * 32 }

  private struct PhaseLock: Decodable {
    let fft_size, hop_size, smoothing_frames, lower_bin, upper_bin_exclusive, voiced_threshold: Int

    var isSupported: Bool {
      fft_size == 1024 && hop_size == 256 && smoothing_frames == 33 && lower_bin == 86
        && upper_bin_exclusive == 342 && voiced_threshold == 60
    }
  }
  private struct ISTFTHead: Decodable {
    let source_hop, fft_size, hop_size: Int
    let phase_lock: PhaseLock

    var isSupported: Bool {
      source_hop == 300 && fft_size == 20 && hop_size == 5 && phase_lock.isSupported
    }
  }
  private struct SourceFilterHead: Decodable {
    let architecture, resource_layout, resource_data: String
    let channels, blocks, kernel_size, expansion, parameter_channels, burst_channels: Int
    let parameter_groups, burst_groups, components, harmonics, noise_modulations, source_hop: Int
    let fft_size, hop_size, burst_fft_size, burst_hop_size, harmonic_cutoff_hz,
      voiced_threshold: Int
    let gain_log_max, phase_norm_floor, pitch_floor, pulse_shift_scale: Double

    var isSupported: Bool {
      architecture == "source_filter_v2" && channels == 160 && blocks == 4 && kernel_size == 7
        && expansion == 3 && parameter_channels == 1282 && burst_channels == 96
        && parameter_groups == 80 && burst_groups == 24 && components == 8 && harmonics == 64
        && noise_modulations == 2 && source_hop == 300 && fft_size == 600 && hop_size == 150
        && burst_fft_size == 150 && burst_hop_size == 75 && harmonic_cutoff_hz == 11000
        && voiced_threshold == 10 && gain_log_max == 6 && phase_norm_floor == 0.0001
        && pitch_floor == 60 && pulse_shift_scale == 0.5
        && resource_layout == "signal.json" && resource_data == "signal.f32"
    }
  }
  private struct Head: Decodable {
    let architecture: Architecture

    init(from decoder: any Decoder) throws {
      struct Identity: Decodable { let architecture: Architecture }
      let container = try decoder.singleValueContainer()
      architecture = try container.decode(Identity.self).architecture
      let isSupported: Bool
      switch architecture {
      case .istftPhaseCorrected:
        isSupported = try container.decode(ISTFTHead.self).isSupported
      case .sourceFilterV2:
        isSupported = try container.decode(SourceFilterHead.self).isSupported
      }
      guard isSupported else {
        throw KokoroError.invalidBundle("unsupported Paradee waveform head")
      }
    }
  }
  private struct Metadata: Decodable {
    let schema_version, sample_rate, token_capacity, frame_capacity: Int
    let text_width, text_style_width, decoder_style_width, acoustic_channels: Int
    let model_family, model_version, normalization: String
    let cpu_storage: String
    let vocabulary: [String: Int]
    let compute_units: [String: String]
    let model_names: [String]
    let head: Head
    let frontend: MisakiFrontendReference
  }
  public init(directory: URL) throws {
    let m = try JSONDecoder().decode(
      Metadata.self, from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
    let modelNames = m.head.architecture.modelNames
    guard m.schema_version == 2, m.model_family == "paradee",
      m.model_version == m.head.architecture.modelVersion,
      m.sample_rate == 24000,
      m.normalization == "masked_full_utterance", (4...512).contains(m.token_capacity),
      (16...4096).contains(m.frame_capacity), m.text_width == 192, m.text_style_width == 32,
      m.decoder_style_width == 16, m.acoustic_channels == 128, m.model_names == modelNames,
      ["float16", "float32"].contains(m.cpu_storage), m.frontend.languages == ["en-US"],
      m.vocabulary.values.allSatisfy({ (1..<178).contains($0) }),
      Set(m.compute_units.keys) == Set(modelNames),
      m.compute_units.values.allSatisfy({ ["neural_engine", "gpu", "cpu"].contains($0) })
    else {
      throw KokoroError.invalidBundle("unsupported Paradee architecture or metadata")
    }
    for name in modelNames { _ = try CoreAIModelAsset.required(in: directory, named: name) }
    for name in [m.cpu_storage == "float16" ? "cpu.f16" : "cpu.f32", "cpu.json"] {
      guard FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path)
      else {
        throw KokoroError.invalidBundle("missing \(name)")
      }
    }
    if m.head.architecture == .sourceFilterV2 {
      try ParadeeSignal.validateResources(in: directory)
    }
    self.directory = directory
    architecture = m.head.architecture
    tokenCapacity = m.token_capacity
    frameCapacity = m.frame_capacity
    vocabulary = m.vocabulary
    computeUnits = m.compute_units
    cpuFloat16Storage = m.cpu_storage == "float16"
    guard try m.frontend.availableLanguages(in: directory).contains(.americanEnglish) else {
      throw KokoroError.invalidBundle("missing American English frontend")
    }
    frontendDirectory = try m.frontend.resolve(in: directory)
  }
  public func tokens(for phonemes: String) throws -> [Int32] {
    guard !phonemes.isEmpty, phonemes.unicodeScalars.count + 2 <= tokenCapacity else {
      throw KokoroError.inputTooLong
    }
    return [0]
      + (try phonemes.unicodeScalars.map { scalar in
        guard let value = vocabulary[String(scalar)] else {
          throw KokoroError.unsupportedPhoneme(String(scalar))
        }
        return Int32(value)
      }) + [0]
  }
}
