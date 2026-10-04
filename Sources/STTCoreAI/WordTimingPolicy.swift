import Foundation

/// Additional work the caller authorizes to obtain acoustic word boundaries.
public enum STTWordTimingPolicy: String, Sendable, Codable, CaseIterable {
    /// Never run another model. Native timings may still be returned for free.
    case notRequested
    /// Use native timings when available; otherwise run the supplied Qwen aligner.
    case requested
    /// Prefer Qwen forced alignment offline. Outside its qualified languages,
    /// retain native timings when available and otherwise attempt alignment.
    case highQuality

    func needsAlignment(native: [STTWordTiming]?, text: String, languageIsQualified: Bool = true) -> Bool {
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        if !languageIsQualified, let native, !native.isEmpty { return false }
        return self == .highQuality || (self == .requested && (native?.isEmpty ?? true))
    }
}

/// An independently loaded alignment pass. Tests can supply a model-free fake.
public protocol STTForcedAligning: Sendable {
    /// Qualification coverage, not a restriction on best-effort alignment.
    func isLanguageQualified(_ language: String) async -> Bool
    func prepare() async throws
    func unload() async throws
    func wordTimings(pcm: [Float], transcript: String, language: String) async throws -> [STTWordTiming]
}

extension STTForcedAligning {
    public func isLanguageQualified(_ language: String) async -> Bool { true }
}

/// Lazy construction avoids loading alignment weights for text-only or native-timing requests.
public struct STTForcedAlignment: Sendable {
    public let language: String
    let makeAligner: @Sendable () async throws -> any STTForcedAligning

    public init(language: String = "en", makeAligner: @escaping @Sendable () async throws -> any STTForcedAligning) {
        self.language = language; self.makeAligner = makeAligner
    }
}

extension GraniteTranscribing {
    /// Shared by every offline recognizer. The original PCM-only overload does
    /// not request extra work. For recordings, use STTRecordingTranscriber so
    /// recognition and alignment weights do not have to coexist in memory.
    public func transcribe(pcm: [Float], wordTimings: STTWordTimingPolicy,
                           alignment: STTForcedAlignment? = nil) async throws -> GraniteTranscript {
        let result = try await transcribe(pcm: pcm)
        guard wordTimings.needsAlignment(native: result.wordTimings, text: result.text) else { return result }
        guard let alignment else { throw GraniteError.invalidBundle("requested word timings require a Qwen forced-aligner bundle") }
        let aligner = try await alignment.makeAligner()
        do {
            let qualified = await aligner.isLanguageQualified(alignment.language)
            guard wordTimings.needsAlignment(native: result.wordTimings, text: result.text, languageIsQualified: qualified) else {
                try await aligner.unload()
                return result
            }
            let words = try await aligner.wordTimings(pcm: pcm, transcript: result.text, language: alignment.language)
            try await aligner.unload()
            return GraniteTranscript(text: result.text, draft: result.draft, tokenIDs: result.tokenIDs,
                audioSeconds: result.audioSeconds, wordTimings: words, tokenTimings: result.tokenTimings)
        } catch {
            try? await aligner.unload()
            throw error
        }
    }
}

/// Retains text and chunk bounds, never a recording's audio. The original file
/// is resampled again in order after recognition weights have been unloaded.
actor STTRecordingAlignment {
    private var segments: [STTTranscriptSegment] = []
    func append(_ segment: STTTranscriptSegment) { segments.append(segment) }

    func finish(fileURL: URL, policy: STTWordTimingPolicy, configuration: STTForcedAlignment?,
                onProgress: @Sendable (STTRecordingProgress) async -> Void,
                onSegment: @Sendable (STTTranscriptSegment) async throws -> Void) async throws {
        let needed = segments.contains { policy.needsAlignment(native: $0.wordTimings, text: $0.text) }
        guard needed else {
            for segment in segments { try Task.checkCancellation(); try await onSegment(segment) }
            return
        }
        guard let configuration else { throw GraniteError.invalidBundle("requested word timings require a Qwen forced-aligner bundle") }
        let aligner = try await configuration.makeAligner()
        do {
            let qualified = await aligner.isLanguageQualified(configuration.language)
            guard segments.contains(where: { policy.needsAlignment(native: $0.wordTimings, text: $0.text, languageIsQualified: qualified) }) else {
                try await aligner.unload()
                for segment in segments { try Task.checkCancellation(); try await onSegment(segment) }
                return
            }
            await onProgress(.init(phase: .aligning, completedChunks: 0, totalChunks: segments.count,
                fractionCompleted: 0.8, passFractionCompleted: 0))
            try await aligner.prepare()
            let reader = try STTAudioFileReader(url: fileURL)
            var buffer: [Float] = [], start: Int64 = 0
            for (index, segment) in segments.enumerated() {
                try Task.checkCancellation()
                guard segment.startSample >= start, segment.sampleCount >= 0 else {
                    throw GraniteError.invalidBundle("alignment segments must be in recording order")
                }
                let end = segment.startSample + Int64(segment.sampleCount)
                // Skip gaps without retaining them; preserve the converter's state.
                while start + Int64(buffer.count) < end {
                    guard let part = try reader.read() else { throw GraniteError.invalidBundle("audio ended before its transcription segment") }
                    buffer += part
                    let skip = min(buffer.count, Int(segment.startSample - start))
                    if skip > 0 { buffer.removeFirst(skip); start += Int64(skip) }
                }
                let first = Int(segment.startSample - start)
                var words = segment.wordTimings
                if policy.needsAlignment(native: words, text: segment.text, languageIsQualified: qualified) {
                    words = try await aligner.wordTimings(pcm: Array(buffer[first..<(first + segment.sampleCount)]),
                        transcript: segment.text, language: configuration.language)
                }
                try await onSegment(STTTranscriptSegment(text: segment.text, startSample: segment.startSample,
                    sampleCount: segment.sampleCount, draft: segment.draft, tokenIDs: segment.tokenIDs,
                    wordTimings: words, tokenTimings: segment.tokenTimings))
                buffer.removeFirst(first + segment.sampleCount); start = end
                await onProgress(.init(phase: .aligning, completedChunks: index + 1, totalChunks: segments.count,
                    fractionCompleted: 0.8 + 0.2 * Double(index + 1) / Double(segments.count),
                    passFractionCompleted: Double(index + 1) / Double(segments.count)))
            }
            await onProgress(.init(phase: .finalizing, completedChunks: segments.count, totalChunks: segments.count,
                fractionCompleted: 1))
            try await aligner.unload()
        } catch {
            try? await aligner.unload()
            throw error
        }
    }
}
