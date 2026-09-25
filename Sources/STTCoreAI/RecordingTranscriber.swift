import Foundation

public struct STTTranscriptSegment: Sendable, Codable {
    public let text: String
    public let startSample: Int64
    public let sampleCount: Int
    public var startSeconds: Double { Double(startSample) / 16_000 }
    public var endSeconds: Double { Double(startSample + Int64(sampleCount)) / 16_000 }
}

/// A bounded final-transcription session. VAD selects boundaries only; no audio
/// is discarded and each Granite chunk receives its full bidirectional context.
public actor STTRecordingTranscriber {
    private let runtime: any GraniteTranscribing
    private let vad: (any VoiceActivityDetecting)?
    private let maximum: Double
    private var busy = false

    public init(runtime: any GraniteTranscribing, vad: (any VoiceActivityDetecting)? = nil,
                maximumChunkSeconds: Double = 60) throws {
        _ = try GraniteChunker(maximumSeconds: maximumChunkSeconds)
        self.runtime = runtime; self.vad = vad; self.maximum = maximumChunkSeconds
    }

    /// Emits segments in recording order. The callback can persist them without
    /// retaining the full transcript. Preparation is included in this operation.
    public func transcribe(fileURL: URL,
                           onPrepared: @Sendable () async -> Void = {},
                           onSegment: @Sendable (STTTranscriptSegment) async throws -> Void) async throws {
        guard !busy else { throw GraniteError.invalidBundle("a recording is already being transcribed") }
        busy = true
        defer { busy = false }
        let reader = try STTAudioFileReader(url: fileURL)
        var chunker = try GraniteChunker(maximumSeconds: min(maximum, await runtime.maximumChunkSeconds))
        do {
            try await runtime.prepare()
            try await vad?.prepare()
            await vad?.reset()
            await onPrepared()
            while let samples = try reader.read() {
                try Task.checkCancellation()
                chunker.append(samples)
                if let vad { chunker.appendSpeech(try await vad.analyze(samples, final: false)) }
                while let chunk = chunker.next() { try await emit(chunk, to: onSegment) }
            }
            if let vad { chunker.appendSpeech(try await vad.analyze([], final: true)) }
            while let chunk = chunker.next(final: true) { try await emit(chunk, to: onSegment) }
            await runtime.unload()
            await vad?.unload()
        } catch {
            await runtime.unload()
            await vad?.unload()
            throw error
        }
    }

    private func emit(_ chunk: GraniteAudioChunk,
                      to callback: @Sendable (STTTranscriptSegment) async throws -> Void) async throws {
        try Task.checkCancellation()
        let result = try await GraniteChunkInference.transcribe(chunk, runtime: runtime)
        for segment in result.segments {
            try Task.checkCancellation()
            try await callback(STTTranscriptSegment(text: segment.transcript.text, startSample: segment.startSample,
                                                   sampleCount: segment.sampleCount))
        }
    }
}
