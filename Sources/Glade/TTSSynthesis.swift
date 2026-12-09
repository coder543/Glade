import Foundation

/// Every synthesizer accepts text. Explicit phonemes are also available for
/// Kokoro/Paradee diagnostics and externally controlled pronunciation.
public enum TTSInput: Sendable, Equatable {
  case text(String)
  case phonemes(String)
}

public struct TTSRequest: Sendable {
  public var input: TTSInput
  public var voice: String?
  /// Nil uses the voice's language, or the backend's default language.
  public var language: GladeLanguage?
  public var speed: Float
  public var seed: UInt64
  /// Original words for phoneme input, used for optional acoustic word timings.
  /// Text inputs use their own source text unless this is explicitly supplied.
  public var spokenText: String?
  /// Resolved for alignment independently of the model's optional target-language
  /// control. An automatic model prompt must not acquire a forced English token.
  package var alignmentLanguage: GladeLanguage?
  /// Optional source-scoped timings can be unavailable even when audio synthesis succeeds.
  package var sourceAlignmentUnavailableReason: String?
  package var preparedPhonemes: String?
  public init(
    _ input: TTSInput, voice: String? = nil, language: GladeLanguage? = nil,
    speed: Float = 1, seed: UInt64 = 42, spokenText: String? = nil
  ) {
    switch input {
    case .text(let text): self.input = .text(text.replacingOccurrences(of: "\r\n", with: "\n"))
    case .phonemes: self.input = input
    }
    self.voice = voice
    self.language = language
    self.speed = speed
    self.seed = seed
    self.spokenText = spokenText
  }
  var alignmentText: String? {
    if let spokenText { return spokenText }
    if case .text(let text) = input { return text }
    return nil
  }
}

public struct TTSAudio: Sendable {
  /// Frame-major, interleaved floating-point PCM. Mono uses one value per frame.
  public let pcm: [Float]
  public let sampleRate: Int
  public let channels: Int
  public var frameCount: Int { channels > 0 ? pcm.count / channels : 0 }
  public var audioSeconds: Double { Double(frameCount) / Double(sampleRate) }
  public init(pcm: [Float], sampleRate: Int, channels: Int = 1) throws {
    guard sampleRate > 0, (1...2).contains(channels),
      pcm.count.isMultiple(of: channels), pcm.allSatisfy(\.isFinite)
    else {
      throw TTSError.invalidRequest("invalid synthesized PCM")
    }
    self.pcm = pcm
    self.sampleRate = sampleRate
    self.channels = channels
  }

  /// Channel-mean mono mixdown of the full waveform.
  public var monoSamples: [Float] { downmixedMono(range: 0..<frameCount) }

  /// Channel-mean mono mixdown of one frame range (half-open, clamped
  /// to the waveform). Mono audio returns the slice unchanged.
  public func downmixedMono(range: Range<Int>) -> [Float] {
    let lower = max(0, range.lowerBound)
    let upper = min(frameCount, range.upperBound)
    guard lower < upper, channels > 0 else { return [] }
    if channels == 1 {
      return Array(pcm[lower..<upper])
    }
    var output: [Float] = []
    output.reserveCapacity(upper - lower)
    for frame in lower..<upper {
      var value: Float = 0
      for channel in 0..<channels {
        value += pcm[frame * channels + channel]
      }
      output.append(value / Float(channels))
    }
    return output
  }
}

public enum TTSError: Error, LocalizedError, Sendable {
  case unsupportedInput(String)
  case invalidRequest(String)
  case busy
  case missingFunction(String)
  public var errorDescription: String? {
    switch self {
    case .unsupportedInput(let detail), .invalidRequest(let detail): detail
    case .busy: "Speech synthesis is already running."
    case .missingFunction(let name): "Speech synthesis function \(name) was not loaded."
    }
  }
}

/// One speech synthesizer runtime. `prepare()` loads weights;
/// `unload()` releases them and the synthesizer may be prepared again.
/// Concurrent `synthesize` calls throw `TTSError.busy` on shipped actors.
public protocol TTSSynthesizing: Actor {
  func prepare() async throws
  func unload() async throws
  func synthesize(_ request: TTSRequest) async throws -> TTSAudio
}

package protocol TTSLanguageResolving: Actor {
  func resolvedLanguage(for request: TTSRequest) throws -> GladeLanguage
}

/// Validate model-specific controls before aligning the written source to PCM.
package protocol TTSAlignmentValidating: Actor {
  func validateAlignmentRequests(_ requests: [TTSRequest]) throws
}

/// Detect frontend changes that cannot honestly retain the supplied source ranges.
/// A returned reason disables only optional timings, not synthesis.
package protocol TTSSourceAlignmentResolving: Actor {
  func sourceAlignmentUnavailableReason(for request: TTSRequest) throws -> String?
}

#if canImport(CoreAI)
  extension KokoroSynthesizer {
    func requestVoice(_ request: TTSRequest) throws -> String {
      let language = try request.language.map(MisakiLanguage.init(gladeLanguage:))
      if let voice = request.voice {
        guard bundle.voices.contains(voice),
          language == nil || bundle.voiceLanguages[voice] == language
        else {
          throw TTSError.invalidRequest(
            "Choose an installed Kokoro voice in the requested language")
        }
        return voice
      }
      if let language {
        guard let voice = bundle.voices.first(where: { bundle.voiceLanguages[$0] == language })
        else {
          throw TTSError.invalidRequest("Download \(language.name) before synthesizing it")
        }
        return voice
      }
      return bundle.defaultVoice
    }
    func requestLanguage(_ request: TTSRequest) throws -> MisakiLanguage {
      bundle.voiceLanguages[try requestVoice(request)]!
    }
    package func resolvedLanguage(for request: TTSRequest) throws -> GladeLanguage {
      try requestLanguage(request).gladeLanguage
    }
    public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
      let frontend = try ensureTextFrontend(language: requestLanguage(request))
      var normalized = request
      normalized.language = frontend.language.gladeLanguage
      return try await TTSBoundedRenderer.render(normalized) { [self] piece in
        let phonemes = try MisakiTTSInput.phonemes(piece, frontend: frontend)
        let result = try await synthesize(
          phonemes: phonemes, voice: try requestVoice(piece), speed: piece.speed, seed: piece.seed)
        return try TTSAudio(pcm: result.pcm, sampleRate: result.sampleRate)
      }
    }
  }
  extension ParadeeSynthesizer {
    public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
      guard request.voice == nil || request.voice == "af_heart" else {
        throw TTSError.invalidRequest("Paradee supports its built-in voice only.")
      }
      if case .text = request.input, request.preparedPhonemes == nil {
        var pcm: [Float] = []
        for unit in try planRequests([request]) {
          try Task.checkCancellation()
          pcm += try await synthesize(unit.request).pcm
        }
        return try TTSAudio(pcm: pcm, sampleRate: 24000)
      }
      let frontend = try ensureTextFrontend()
      return try await TTSBoundedRenderer.render(request) { [self] piece in
        let phonemes = try MisakiTTSInput.phonemes(piece, frontend: frontend)
        let result = try await synthesize(phonemes: phonemes, speed: piece.speed, seed: piece.seed)
        return try TTSAudio(pcm: result.pcm, sampleRate: result.sampleRate)
      }
    }
  }
  extension PocketSynthesizer {
    package func resolvedLanguage(for request: TTSRequest) throws -> GladeLanguage {
      try requestLanguage(request)
    }
    public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
      guard case .text(let text) = request.input else {
        throw TTSError.unsupportedInput("Pocket requires text.")
      }
      guard request.speed == 1 else {
        throw TTSError.invalidRequest("Pocket supports native speed.")
      }
      let result = try await synthesize(
        text: text, language: request.language, voice: request.voice, seed: request.seed)
      return try TTSAudio(pcm: result.pcm, sampleRate: 24000)
    }
  }
#endif
