import Foundation

struct GraniteChunkResult: Sendable {
    let transcript: GraniteTranscript
    let startSample: Int64
    let sampleCount: Int
    let seconds: Double
}

/// Shared by the file-transcription API and explicit benchmarks. A capacity
/// miss retries the audio, never truncates the draft or the attention context.
enum GraniteChunkInference {
    static func transcribe(_ chunk: GraniteAudioChunk, runtime: any GraniteTranscribing) async throws
        -> (segments: [GraniteChunkResult], capacityRetries: Int) {
        try Task.checkCancellation()
        let begin = ProcessInfo.processInfo.systemUptime
        do {
            let transcript = try await runtime.transcribe(pcm: chunk.samples)
            try Task.checkCancellation()
            return ([GraniteChunkResult(transcript: transcript, startSample: chunk.startSample,
                                        sampleCount: chunk.samples.count,
                                        seconds: ProcessInfo.processInfo.systemUptime - begin)], 0)
        } catch GraniteError.editorCapacityExceeded(let required, let capacity) {
            try Task.checkCancellation()
            let parts = try split(chunk, required: required, capacity: capacity)
            var segments: [GraniteChunkResult] = []
            var retries = 1
            for part in parts {
                let result = try await transcribe(part, runtime: runtime)
                segments.append(contentsOf: result.segments)
                retries += result.capacityRetries
            }
            return (segments, retries)
        }
    }

    /// Shared by interleaved and two-pass retries, including the original VAD
    /// probabilities. Retry only after a real capacity miss, without truncation.
    static func split(_ chunk: GraniteAudioChunk, required: Int, capacity: Int) throws -> [GraniteAudioChunk] {
        // Splitting shrinks both children even when a dense draft does not
        // scale with duration. A 200-ms chunk can make two 100-ms parts.
        guard chunk.samples.count >= 3200 else {
            throw GraniteError.editorCapacityExceeded(required: required, capacity: capacity)
        }
        var splitter = try GraniteChunker(maximumSeconds: min(60, Double(chunk.samples.count) / 32_000),
                                          startSample: chunk.startSample)
        splitter.append(chunk.samples)
        splitter.appendSpeech(chunk.speech)
        guard let first = splitter.next(final: true) else {
            throw GraniteError.editorCapacityExceeded(required: required, capacity: capacity)
        }
        let remainderStart = first.startSample + Int64(first.samples.count)
        let remainder = GraniteAudioChunk(samples: Array(chunk.samples.dropFirst(first.samples.count)), startSample: remainderStart,
                                           speech: chunk.speech.filter { $0.startSample + Int64($0.sampleCount) > remainderStart })
        // Try the whole remainder even if it exceeds the nominal half.
        // Only another actual capacity miss justifies another boundary.
        return [first, remainder]
    }
}
