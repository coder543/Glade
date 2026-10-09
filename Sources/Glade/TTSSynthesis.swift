import Foundation

/// Text and phonemes are distinct inputs: Kokoro/Paradee take their native
/// phonemes, while Pocket and MOSS include text tokenization in the runtime.
public enum TTSInput: Sendable, Equatable {
    case text(String)
    case phonemes(String)
}

public struct TTSRequest: Sendable {
    public var input: TTSInput
    public var voice: String?
    public var language: String
    public var speed: Float
    public var seed: UInt64
    /// Original words for phoneme input, used for optional acoustic word timings.
    /// Text inputs use their own source text unless this is explicitly supplied.
    public var spokenText: String?
    public init(_ input: TTSInput, voice: String? = nil, language: String = "English",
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

#if canImport(CoreAI)
extension KokoroSynthesizer: TTSSynthesizing {
    public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
        guard case .phonemes(let phonemes) = request.input else {
            throw TTSError.unsupportedInput("Kokoro requires phonemes from a compatible phonemizer.")
        }
        let result = try await synthesize(phonemes: phonemes, voice: request.voice ?? "af_heart",
                                          speed: request.speed, seed: request.seed)
        return TTSAudio(pcm: result.pcm, sampleRate: result.sampleRate)
    }
}
extension ParadeeSynthesizer: TTSSynthesizing {
    public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
        guard case .phonemes(let phonemes) = request.input else {
            throw TTSError.unsupportedInput("Paradee requires phonemes from a compatible phonemizer.")
        }
        guard request.voice == nil || request.voice == "af_heart" else {
            throw TTSError.invalidRequest("Paradee supports its built-in voice only.")
        }
        let result = try await synthesize(phonemes: phonemes, speed: request.speed, seed: request.seed)
        return TTSAudio(pcm: result.pcm, sampleRate: result.sampleRate)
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
