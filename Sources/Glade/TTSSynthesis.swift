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
    public var language: String?
    public var speed: Float
    public var seed: UInt64
    /// Original words for phoneme input, used for optional acoustic word timings.
    /// Text inputs use their own source text unless this is explicitly supplied.
    public var spokenText: String?
    package var preparedPhonemes: String?
    public init(_ input: TTSInput, voice: String? = nil, language: String? = nil,
                speed: Float = 1, seed: UInt64 = 42, spokenText: String? = nil) {
        self.input = input; self.voice = voice; self.language = language
        self.speed = speed; self.seed = seed
        self.spokenText = spokenText
    }
    var alignmentText: String? {
        if let spokenText { return spokenText }
        if case .text(let text) = input { return text }
        return nil
    }
}

public struct TTSAudio: Sendable {
    public let pcm: [Float]
    public let sampleRate: Int
    public var audioSeconds: Double { Double(pcm.count) / Double(sampleRate) }
    public init(pcm: [Float], sampleRate: Int) { self.pcm = pcm; self.sampleRate = sampleRate }
}

public enum TTSError: Error, LocalizedError, Sendable {
    case unsupportedInput(String), invalidRequest(String), busy
    public var errorDescription: String? {
        switch self {
        case .unsupportedInput(let detail), .invalidRequest(let detail): detail
        case .busy: "Speech synthesis is already running."
        }
    }
}

public protocol TTSSynthesizing: Actor {
    func prepare() async throws
    func unload() async throws
    func synthesize(_ request: TTSRequest) async throws -> TTSAudio
}

package protocol TTSLanguageResolving: Actor {
    func resolvedLanguage(for request: TTSRequest) throws -> String
}

#if canImport(CoreAI)
extension KokoroSynthesizer: TTSSynthesizing, TTSLanguageResolving {
    func requestLanguage(_ request: TTSRequest) throws -> MisakiLanguage {
        if let language = request.language { return try MisakiLanguage(identifier: language) }
        guard let language = bundle.voiceLanguages[request.voice ?? "af_heart"] else { throw TTSError.invalidRequest("Unknown Kokoro voice") }
        return language
    }
    package func resolvedLanguage(for request: TTSRequest) throws -> String { try requestLanguage(request).rawValue }
    public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
        let frontend = try ensureTextFrontend(language: requestLanguage(request))
        var normalized = request; normalized.language = frontend.language.rawValue
        return try await TTSBoundedRenderer.render(normalized) { [self] piece in
            let phonemes = try MisakiTTSInput.phonemes(piece,frontend:frontend)
            let result = try await synthesize(phonemes: phonemes, voice: piece.voice ?? "af_heart", speed: piece.speed, seed: piece.seed)
            return TTSAudio(pcm: result.pcm, sampleRate: result.sampleRate)
        }
    }
}
extension ParadeeSynthesizer: TTSSynthesizing {
    public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
        guard request.voice == nil || request.voice == "af_heart" else {
            throw TTSError.invalidRequest("Paradee supports its built-in voice only.")
        }
        let frontend = try ensureTextFrontend()
        return try await TTSBoundedRenderer.render(request) { [self] piece in
            let phonemes = try MisakiTTSInput.phonemes(piece,frontend:frontend)
            let result = try await synthesize(phonemes: phonemes, speed: piece.speed, seed: piece.seed)
            return TTSAudio(pcm: result.pcm, sampleRate: result.sampleRate)
        }
    }
}
extension PocketSynthesizer: TTSSynthesizing {
    public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
        guard case .text(let text) = request.input else {
            throw TTSError.unsupportedInput("Pocket requires text.")
        }
        guard request.speed == 1, request.voice == nil || request.voice == "alba" else {
            throw TTSError.invalidRequest("This Pocket bundle supports the Alba voice at native speed.")
        }
        let result = try await synthesize(text: text, seed: request.seed)
        return TTSAudio(pcm: result.pcm, sampleRate: 24000)
    }
}
#endif
