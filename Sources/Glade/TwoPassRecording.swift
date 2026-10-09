import Foundation

/// Only completed value tensors cross the stage boundary. The default keeps
/// them in memory (~41 KB per second of audio); disk storage is explicit.
enum GraniteTwoPassRecording {
    private struct PlannedChunk {
        let start: Int64
        let count: Int
        let speech: [SpeechProbability]
    }
    private enum StoredChunk: Sendable {
        case memory(Int64, GraniteEncodedChunk)
        case disk(GraniteEncodedChunkSpool.Record)
    }
    private struct Handoff: Sendable {
        var records: [StoredChunk?] = []
        let disk: GraniteEncodedChunkSpool?
        init(_ storage: STTHandoffStorage) throws {
            disk = storage == .disk ? try GraniteEncodedChunkSpool() : nil
        }
        mutating func append(_ chunk: GraniteEncodedChunk, start: Int64) throws {
            if let disk { records.append(.disk(try disk.append(chunk, startSample: start, index: records.count))) }
            else { records.append(.memory(start, chunk)) }
        }
        mutating func take(_ index: Int) throws -> (Int64, GraniteEncodedChunk) {
            guard let record = records[index] else { throw GraniteError.invalidBundle("handoff was already consumed") }
            records[index] = nil
            switch record {
            case .memory(let start, let chunk): return (start, chunk)
            case .disk(let record):
                guard let disk else { throw GraniteError.invalidBundle("missing disk handoff") }
                return (record.startSample, try disk.read(record))
            }
        }
    }

    static func transcribe(fileURL: URL, runtime: any GraniteStagedTranscribing,
                           vad: (any VoiceActivityDetecting)?, maximum: Double, storage: STTHandoffStorage,
                           onPrepared: @Sendable () async -> Void,
                           onProgress: @Sendable (STTRecordingProgress) async -> Void,
                           onSegment: @Sendable (STTTranscriptSegment) async throws -> Void) async throws {
        try Task.checkCancellation()
        var handoff = try Handoff(storage)
        defer { try? handoff.disk?.remove() }
        let reader = try STTAudioFileReader(url: fileURL)
        var chunker = try GraniteChunker(maximumSeconds: maximum)
        var plan: [PlannedChunk] = []
        await onProgress(.init(phase: .planning, completedChunks: 0, totalChunks: nil, fractionCompleted: 0))
        try await vad?.prepare()
        await vad?.reset()
        while let samples = try reader.read() {
            try Task.checkCancellation()
            chunker.append(samples)
            if let vad { chunker.appendSpeech(try await vad.analyze(samples, final: false)) }
            while let chunk = chunker.next() { plan.append(.init(start: chunk.startSample, count: chunk.samples.count, speech: chunk.speech)) }
        }
        if let vad { chunker.appendSpeech(try await vad.analyze([], final: true)) }
        while let chunk = chunker.next(final: true) { plan.append(.init(start: chunk.startSample, count: chunk.samples.count, speech: chunk.speech)) }
        await vad?.unload()
        try Task.checkCancellation()
        let total = chunker.consumedSamples
        guard total > 0 else { await onPrepared(); return }

        await onProgress(.init(phase: .loading, completedChunks: 0, totalChunks: plan.count, fractionCompleted: 0))
        try await runtime.prepare(stage: .acoustic)
        await onPrepared()
        await onProgress(.init(phase: .encoding, completedChunks: 0, totalChunks: plan.count, fractionCompleted: 0))
        // Reuse the stateful reader's complete decoding/resampling path. Input
        // PCM remains bounded to one planned chunk plus one 15-second read.
        let acousticReader = try STTAudioFileReader(url: fileURL)
        var pending: [Float] = []
        var index = 0
        var readSamples: Int64 = 0
        while let samples = try acousticReader.read() {
            try Task.checkCancellation()
            readSamples += Int64(samples.count)
            pending.append(contentsOf: samples)
            while index < plan.count && pending.count >= plan[index].count {
                let item = plan[index]
                let chunk = GraniteAudioChunk(samples: Array(pending.prefix(item.count)), startSample: item.start, speech: item.speech)
                pending.removeFirst(item.count)
                try await encode(chunk, runtime: runtime, handoff: &handoff)
                index += 1
                await onProgress(.init(phase: .encoding, completedChunks: index, totalChunks: plan.count,
                    fractionCompleted: 0.5 * Double(item.start + Int64(item.count)) / Double(total)))
            }
        }
        guard index == plan.count, pending.isEmpty, readSamples == total else {
            throw GraniteError.invalidBundle("audio changed between planning and encoding")
        }
        plan.removeAll()
        await onProgress(.init(phase: .finalizing, completedChunks: index, totalChunks: index, fractionCompleted: 0.5))
        await runtime.unload()
        try Task.checkCancellation()
        await onProgress(.init(phase: .loading, completedChunks: 0, totalChunks: handoff.records.count, fractionCompleted: 0.5))
        try await runtime.prepare(stage: .editor)
        let count = handoff.records.count
        await onProgress(.init(phase: .editing, completedChunks: 0, totalChunks: count, fractionCompleted: 0.5))
        var end: Int64 = 0
        for index in 0..<count {
            try Task.checkCancellation()
            let (start, encoded) = try handoff.take(index)
            guard start == end else { throw GraniteError.invalidBundle("noncontiguous acoustic handoff") }
            let transcript = try await runtime.editChunk(encoded)
            try Task.checkCancellation()
            end += Int64(encoded.sampleCount)
            try await onSegment(.init(text: transcript.text, startSample: start, sampleCount: encoded.sampleCount,
                                      draft: transcript.draft, tokenIDs: transcript.tokenIDs,
                                      wordTimings: transcript.wordTimings, tokenTimings: transcript.tokenTimings))
            await onProgress(.init(phase: .editing, completedChunks: index + 1, totalChunks: count,
                fractionCompleted: 0.5 + 0.5 * Double(end) / Double(total)))
        }
        guard end == total else { throw GraniteError.invalidBundle("editor omitted input samples") }
    }

    private static func encode(_ chunk: GraniteAudioChunk, runtime: any GraniteStagedTranscribing,
                               handoff: inout Handoff) async throws {
        try Task.checkCancellation()
        do {
            let result = try await runtime.encodeChunk(pcm: chunk.samples)
            try Task.checkCancellation()
            try handoff.append(result, start: chunk.startSample)
        } catch GraniteError.editorCapacityExceeded(let required, let capacity) {
            for part in try GraniteChunkInference.split(chunk, required: required, capacity: capacity) {
                try await encode(part, runtime: runtime, handoff: &handoff)
            }
        }
    }
}
