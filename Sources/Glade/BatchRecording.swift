import Foundation

/// Bounded chunk batching is a runtime capability, not a shared model graph.
public protocol STTBatchTranscribing: GraniteTranscribing {
    var recordingFixedChunks: Bool { get async }
    var recordingBatchSize: Int { get async }
    func transcribeBatch(pcm: [[Float]]) async throws -> [GraniteTranscript]
    func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)?
}

public extension STTBatchTranscribing {
    var recordingFixedChunks: Bool { false }
    func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)? { nil }
}

public protocol STTModelChunking: Sendable {
    func append(_ samples: [Float], final: Bool) async throws -> [GraniteAudioChunk]
}

enum STTBatchRecording {
    static func transcribe(fileURL: URL, runtime: any STTBatchTranscribing,
                          vad: (any VoiceActivityDetecting)?, maximum: Double,
                          onPrepared: @Sendable () async -> Void,
                          onProgress: @Sendable (STTRecordingProgress) async -> Void,
                          onSegment: @Sendable (STTTranscriptSegment) async throws -> Void) async throws {
        let batchSize = await runtime.recordingBatchSize
        guard (1...128).contains(batchSize) else { throw GraniteError.invalidBundle("invalid recording batch size") }
        let reader = try STTAudioFileReader(url: fileURL)
        var chunker = try GraniteChunker(maximumSeconds: maximum, fixedLength: await runtime.recordingFixedChunks)
        let modelChunker = try await (vad == nil ? runtime.makeRecordingChunker(maximumSeconds:maximum) : nil)
        var pending: [GraniteAudioChunk] = []
        var completed = 0
        let duration = max(reader.duration, 0.001)
        try await runtime.prepare()
        try await vad?.prepare()
        await vad?.reset()
        await onPrepared()
        func flush() async throws {
            guard !pending.isEmpty else { return }
            try Task.checkCancellation()
            let results = try await runtime.transcribeBatch(pcm: pending.map(\.samples))
            guard results.count == pending.count else { throw GraniteError.invalidBundle("incomplete batch output") }
            for (chunk, transcript) in zip(pending, results) {
                try Task.checkCancellation()
                try await onSegment(.init(text: transcript.text, startSample: chunk.startSample,
                    sampleCount: chunk.samples.count, draft: transcript.draft, tokenIDs: transcript.tokenIDs,
                    wordTimings: transcript.wordTimings, tokenTimings: transcript.tokenTimings))
                completed += 1
                await onProgress(.init(phase: .transcribing, completedChunks: completed, totalChunks: nil,
                    fractionCompleted: min(1, Double(chunk.startSample+Int64(chunk.samples.count))/16000/duration)))
            }
            pending.removeAll(keepingCapacity: true)
        }
        while let samples = try reader.read() {
            try Task.checkCancellation()
            if let modelChunker {
                for chunk in try await modelChunker.append(samples,final:false) {
                    pending.append(chunk)
                    if pending.count == batchSize { try await flush() }
                }
                continue
            }
            chunker.append(samples)
            if let vad { chunker.appendSpeech(try await vad.analyze(samples, final: false)) }
            while let chunk = chunker.next() {
                pending.append(chunk)
                if pending.count == batchSize { try await flush() }
            }
        }
        if let vad { chunker.appendSpeech(try await vad.analyze([], final: true)) }
        if let modelChunker {
            for chunk in try await modelChunker.append([],final:true) {
                pending.append(chunk)
                if pending.count == batchSize { try await flush() }
            }
        }
        while let chunk = chunker.next(final: true) {
            pending.append(chunk)
            if pending.count == batchSize { try await flush() }
        }
        try await flush()
        await onProgress(.init(phase: .transcribing, completedChunks: completed, totalChunks: completed, fractionCompleted: 1))
    }
}
