import Foundation

/// Separate model contract: no editor, embeddings, or NAR shape assumptions.
public struct TurboCTCModelBundle: Sendable {
  public static let repository = "ibm-granite/granite-speech-5.0-470m-turboctc"
  public static let supportedLanguages = ["en", "fr", "de", "es", "pt", "it", "ja"]
  public let revision: String
  public let directory: URL
  public let frameBuckets: [Int]
  public let stageBoundaries: [Int]
  public let weightPrecision: String
  public let activationPrecision: String
  public var modelNames: [String] { (0..<(stageBoundaries.count - 1)).map { "stage_\($0)" } }
  public var maximumAudioSeconds: Double { Double(frameBuckets.last!) / 50 }

  public init(directory: URL) throws {
    struct Metadata: Decodable {
      let format: String
      let repository: String
      let revision: String
      let languages: [String]
      let text_decoder: String
      let frame_buckets: [Int]
      let stage_boundaries: [Int]
      let input_channels: Int
      let hidden_channels: Int
      let vocabulary_size: Int
      let blank_id: Int
      let vocabulary_partition: Int
      let attention_window: Int
      let weight_precision: String
      let activation_precision: String
    }
    let m = try JSONDecoder().decode(
      Metadata.self, from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
    guard m.format == "granite-turboctc-coreai-v1", m.repository == Self.repository,
      m.revision.count == 40,
      m.revision.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }),
      m.languages == Self.supportedLanguages, m.text_decoder == "sentencepiece-bytefallback",
      m.input_channels == 320, m.hidden_channels == 1024, m.vocabulary_size == 16384,
      m.blank_id == 0, m.vocabulary_partition == 2048, m.attention_window == 128,
      ["int8", "fp16"].contains(m.weight_precision), m.activation_precision == "fp16",
      !m.frame_buckets.isEmpty, m.frame_buckets == Array(Set(m.frame_buckets)).sorted(),
      m.frame_buckets.allSatisfy({ $0 > 0 && $0 <= 3072 && $0 % 512 == 0 }),
      m.stage_boundaries.first == 0, m.stage_boundaries.last == 16,
      m.stage_boundaries == Array(Set(m.stage_boundaries)).sorted()
    else {
      throw GraniteError.invalidBundle("unsupported TurboCTC configuration")
    }
    self.directory = directory
    revision = m.revision
    frameBuckets = m.frame_buckets
    stageBoundaries = m.stage_boundaries
    weightPrecision = m.weight_precision
    activationPrecision = m.activation_precision
    for name in modelNames {
      let asset = try CoreAIModelAsset.required(in: directory, named: name)
      let files =
        asset.pathExtension == "aimodelc"
        ? ["main.hash", "metadata.json"] : ["main.mlirb", "main.hash", "metadata.json"]
      for file in files {
        guard FileManager.default.fileExists(atPath: asset.appendingPathComponent(file).path) else {
          throw GraniteError.invalidBundle("missing TurboCTC \(name)/\(file)")
        }
      }
    }
    guard
      FileManager.default.fileExists(
        atPath: directory.appendingPathComponent("tokenizer.json").path)
    else {
      throw GraniteError.invalidBundle("missing TurboCTC tokenizer")
    }
  }

  public func makeTranscriber(
    encoderConcurrency: Int = 2,
    preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil
  ) throws -> any GraniteTranscribing {
    #if canImport(CoreAI)
      return try TurboCTCTranscriber(
        bundle: self, encoderConcurrency: encoderConcurrency,
        preparationProgress: preparationProgress)
    #else
      throw GraniteError.unsupportedPlatform
    #endif
  }
}
