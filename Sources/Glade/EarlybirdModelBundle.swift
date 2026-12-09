import Foundation

/// Runtime contract for the original packed Earlybird checkpoint. Loading does
/// not alter its trained quantization; the backend expands the recorded values.
public struct EarlybirdModelBundle: Sendable {
  public let directory: URL
  public let revision: String
  public let maximumAudioSamples: Int
  public let sampleRate: Int
  public let stepSamples: Int
  public let prefersANEEncoder: Bool
  package let vocabularySize: Int

  public init(directory: URL) throws {
    struct Spec: Decodable {
      let schemaVersion, sampleRate, stepSamples, hiddenSize, layers, heads: Int
      let vocabularySize, audioPositions, frameSamples, encoderStride: Int
      let modelFamily, repository, revision, weights, precision, preferredEncoder: String
      let defaultGuesses, tokenBudgetMargin: Int
      let minimumDecodeSeconds, tokensPerSecondBudget: Double
      let sampler, finalFramePolicy: String
      let slidingWindows: [[Int]]
    }
    let spec = try JSONDecoder().decode(
      Spec.self, from: Data(contentsOf: directory.appending(path: "metadata.json")))
    guard spec.schemaVersion == 1, spec.modelFamily == "earlybird",
      spec.repository == "sahilmahendrakar/Earlybird-29M",
      spec.revision.count == 40, spec.revision.allSatisfy(\.isHexDigit),
      spec.weights == "earlybird.safetensors", spec.precision == "original-packed-4bit",
      spec.sampleRate == 16000, spec.stepSamples == 1280, spec.frameSamples == 80,
      spec.encoderStride == 4, spec.hiddenSize == 320, spec.layers == 6, spec.heads == 8,
      spec.defaultGuesses == 0, spec.minimumDecodeSeconds == 0.24,
      spec.tokensPerSecondBudget == 6.5, spec.tokenBudgetMargin == 4,
      spec.sampler == "greedy", spec.finalFramePolicy == "zero-pad-incomplete-5ms-frame",
      ["ane", "mlx"].contains(spec.preferredEncoder),
      spec.vocabularySize == 19007, spec.audioPositions == 4096,
      spec.slidingWindows == [[16, 4], [16, 4], [16, 0], [16, 0], [16, 4], [16, 4]]
    else { throw STTError.unsupportedConfiguration("unsupported Earlybird configuration") }
    for name in [spec.weights, "vocabulary.json", "LICENSE", "NOTICE"] {
      guard FileManager.default.fileExists(atPath: directory.appending(path: name).path) else {
        throw STTError.invalidBundle("missing Earlybird \(name)")
      }
    }
    self.directory = directory
    revision = spec.revision
    sampleRate = spec.sampleRate
    stepSamples = spec.stepSamples
    vocabularySize = spec.vocabularySize
    prefersANEEncoder = spec.preferredEncoder == "ane"
    if prefersANEEncoder { _ = try CoreAIModelAsset.required(in: directory, named: "encoder") }
    // Reserve the three provisional convolution frames. Never roll learned
    // positional embeddings or silently drop audio at this limit.
    maximumAudioSamples = (spec.audioPositions - 3) * spec.frameSamples * spec.encoderStride
  }
}

public struct EarlybirdWord: Sendable, Codable, Equatable {
  public let text: String
  public let confidence: Float
  package init(text: String, confidence: Float) {
    self.text = text
    self.confidence = confidence
  }
}

/// Provisional recognition may revise earlier words. Guesses after EOS are
/// separate from recognized text and are disabled by default.
public struct EarlybirdStreamingUpdate: Sendable, Codable {
  public let audioSeconds: Double
  public let text: String
  public let tokenIDs: [Int]
  public let tokenProbabilities: [Float]
  public let words: [EarlybirdWord]
  public let guesses: [EarlybirdWord]
  package init(
    audioSeconds: Double, text: String, tokenIDs: [Int], tokenProbabilities: [Float],
    words: [EarlybirdWord], guesses: [EarlybirdWord]
  ) {
    self.audioSeconds = audioSeconds
    self.text = text
    self.tokenIDs = tokenIDs
    self.tokenProbabilities = tokenProbabilities
    self.words = words
    self.guesses = guesses
  }
}
