import Foundation

/// Additional work the caller authorizes to obtain acoustic word boundaries.
public enum STTWordTimingPolicy: String, Sendable, Codable, CaseIterable {
    /// Never run another model. Native timings may still be returned for free.
    case notRequested
    /// Use native timings when available; otherwise run the supplied aligner.
    case requested
    /// Prefer the supplied forced aligner offline. Outside its qualified languages,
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
    var maximumAudioSeconds: Double { get async }
    func prepare() async throws
    func unload() async throws
    func wordTimings(pcm: [Float], transcript: String, language: String) async throws -> [STTWordTiming]
    /// Native bounds are available for window selection or a failure fallback.
    func boundedWordTimings(pcm: [Float], transcript: String, native: [STTWordTiming]?,
                           language: String) async throws -> [STTWordTiming]
}

extension STTForcedAligning {
    public func isLanguageQualified(_ language: String) async -> Bool { true }
    public var maximumAudioSeconds: Double { get async { .infinity } }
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
        guard let alignment else { throw GraniteError.invalidBundle("requested word timings require a forced-aligner bundle") }
        let aligner = try await alignment.makeAligner()
        do {
            let qualified = await aligner.isLanguageQualified(alignment.language)
            guard wordTimings.needsAlignment(native: result.wordTimings, text: result.text, languageIsQualified: qualified) else {
                try await aligner.unload()
                return result
            }
            let words = try await aligner.boundedWordTimings(pcm: pcm, transcript: result.text, native: result.wordTimings, language: alignment.language)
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
        guard let configuration else { throw GraniteError.invalidBundle("requested word timings require a forced-aligner bundle") }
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
                    words = try await aligner.boundedWordTimings(pcm: Array(buffer[first..<(first + segment.sampleCount)]),
                        transcript: segment.text, native: words, language: configuration.language)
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

/// Use coarse native word bounds only to select bounded alignment windows.
/// Recognition context, original transcript and recording offsets are preserved.
extension STTForcedAligning {
    /// Align an existing recording transcript without repeating recognition.
    /// Returns recording-relative timings. Long native-timed segments are split
    /// into bounded windows; no other aligner's timings substitute for this pass.
    public func wordTimings(fileURL: URL, segments: [STTTranscriptSegment], language: String,
                            onProgress: @Sendable (Double) async -> Void = { _ in }) async throws -> [STTWordTiming] {
        try Task.checkCancellation()
        let maximum = await maximumAudioSeconds
        var windows: [(samples: Range<Int64>, text: String)] = []
        var previousEnd: Int64 = 0
        for segment in segments {
            guard segment.startSample >= previousEnd, segment.sampleCount >= 0,
                  segment.startSample <= Int64.max - Int64(segment.sampleCount) else {
                throw GraniteError.invalidBundle("alignment segments must be in recording order")
            }
            previousEnd = segment.startSample + Int64(segment.sampleCount)
            guard !segment.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { continue }
            if Double(segment.sampleCount) / 16000 <= maximum {
                windows.append((segment.startSample..<previousEnd, segment.text))
            } else {
                for window in try STTAlignmentWindow.make(words: segment.wordTimings ?? [],
                        sampleCount: segment.sampleCount, maximumSeconds: maximum) {
                    let first = segment.startSample + Int64(window.samples.lowerBound)
                    let last = segment.startSample + Int64(window.samples.upperBound)
                    windows.append((first..<last, window.text))
                }
            }
        }
        guard !windows.isEmpty else { return [] }
        do {
            try await prepare()
            let reader = try STTAudioFileReader(url: fileURL)
            var buffer: [Float] = [], start: Int64 = 0
            var result: [STTWordTiming] = []
            for (index, window) in windows.enumerated() {
                try Task.checkCancellation()
                guard window.samples.lowerBound >= start else {
                    throw GraniteError.invalidBundle("alignment windows must be in recording order")
                }
                while start + Int64(buffer.count) < window.samples.upperBound {
                    try Task.checkCancellation()
                    guard let part = try reader.read() else {
                        throw GraniteError.invalidBundle("audio ended before its transcription segment")
                    }
                    buffer += part
                    let skip = min(buffer.count, Int(window.samples.lowerBound - start))
                    buffer.removeFirst(skip); start += Int64(skip)
                }
                let first = Int(window.samples.lowerBound - start), last = Int(window.samples.upperBound - start)
                let words = try await wordTimings(pcm: Array(buffer[first..<last]), transcript: window.text, language: language)
                let offset = Double(window.samples.lowerBound) / 16000
                result += words.map { .init(text: $0.text, startSeconds: offset + $0.startSeconds, endSeconds: offset + $0.endSeconds) }
                // Adjacent bounded windows can overlap by their context padding.
                let nextStart = index + 1 < windows.count ? windows[index + 1].samples.lowerBound : window.samples.upperBound
                let discard = min(buffer.count, Int(nextStart - start))
                buffer.removeFirst(discard); start += Int64(discard)
                await onProgress(Double(index + 1) / Double(windows.count))
            }
            try await unload()
            return result
        } catch {
            try? await unload()
            throw error
        }
    }

    public func boundedWordTimings(pcm: [Float], transcript: String, native: [STTWordTiming]?,
                           language: String) async throws -> [STTWordTiming] {
        let maximum = await maximumAudioSeconds
        let duration = Double(pcm.count) / 16000
        if duration <= maximum {
            return try await wordTimings(pcm: pcm, transcript: transcript, language: language)
        }
        let windows = try STTAlignmentWindow.make(words: native ?? [], sampleCount: pcm.count, maximumSeconds: maximum)
        var result: [STTWordTiming] = []
        for window in windows {
            try Task.checkCancellation()
            let offset = Double(window.samples.lowerBound) / 16000
            let words = try await wordTimings(pcm: Array(pcm[window.samples]), transcript: window.text, language: language)
            result += words.map { STTWordTiming(text: $0.text, startSeconds: offset + $0.startSeconds,
                                               endSeconds: offset + $0.endSeconds) }
        }
        return result
    }
}

struct STTAlignmentWindow {
    let samples: Range<Int>
    let text: String
    let words: [STTWordTiming]
    static func make(words: [STTWordTiming], sampleCount: Int, maximumSeconds: Double) throws -> [Self] {
        let duration = Double(sampleCount) / 16000
        guard maximumSeconds.isFinite, maximumSeconds > 1, !words.isEmpty,
              words.allSatisfy({ !$0.text.isEmpty && $0.startSeconds.isFinite && $0.endSeconds.isFinite &&
                $0.startSeconds >= 0 && $0.endSeconds >= $0.startSeconds && $0.endSeconds <= duration }),
              zip(words, words.dropFirst()).allSatisfy({ $0.startSeconds <= $1.startSeconds }) else {
            throw GraniteError.invalidBundle("long alignment segments require valid native word bounds")
        }
        var result: [Self] = [], first = 0
        while first < words.count {
            var last = first + 1
            while last < words.count, words[last].endSeconds - words[first].startSeconds <= maximumSeconds - 1 { last += 1 }
            let begin = max(0, Int(floor((words[first].startSeconds - 0.5) * 16000)))
            let end = min(sampleCount, begin + Int(maximumSeconds * 16000), Int(ceil((words[last-1].endSeconds + 0.5) * 16000)))
            guard end > begin, Double(end) / 16000 >= words[last-1].endSeconds else {
                throw GraniteError.invalidBundle("word exceeds the bounded alignment window")
            }
            let offset = Double(begin) / 16000
            result.append(.init(samples: begin..<end, text: words[first..<last].map(\.text).joined(separator: " "),
                words: words[first..<last].map { .init(text: $0.text, startSeconds: $0.startSeconds - offset,
                    endSeconds: $0.endSeconds - offset) }))
            first = last
        }
        return result
    }
}
