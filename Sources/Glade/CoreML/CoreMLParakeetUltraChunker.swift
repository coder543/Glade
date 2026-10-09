import Foundation

/// Ultra's native VAD is a Core ML graph. Both Apple backends use the same
/// source normalization and contiguous, pause-based chunk planner.
public actor CoreMLParakeetUltraChunker: STTModelChunking {
    private let capacity: Int
    private let graph: CoreMLTDTGraph
    private let features: ParakeetFeatures
    private var planner: ParakeetUltraAudioPlanner
    private var busy = false

    init(directory: URL, capacity: Int, graph: CoreMLTDTGraph, maximumSeconds: Double) throws {
        guard capacity >= 384 else { throw GraniteError.invalidBundle("Ultra VAD tile is too small") }
        self.capacity = capacity; self.graph = graph
        features = try ParakeetFeatures(directory: directory)
        planner = try ParakeetUltraAudioPlanner(maximumSeconds: maximumSeconds)
    }

    public func append(_ samples: [Float], final: Bool) async throws -> [GraniteAudioChunk] {
        guard !busy, samples.allSatisfy(\.isFinite) else {
            throw GraniteError.invalidBundle("invalid Ultra audio or concurrent chunk planning")
        }
        busy = true; defer { busy = false }
        planner.append(samples)
        if final, let short = planner.finishShortRecording() { return short }
        var chunks: [GraniteAudioChunk] = []
        while let block = planner.nextBlock(final: final) {
            try Task.checkCancellation()
            let probabilities = block.count < 320 ? [] : try await head(block)
            chunks += planner.accept(block, probabilities: probabilities)
        }
        if final { chunks += planner.finish() }
        return chunks
    }

    /// Complete source-block probabilities for explicit numerical qualification.
    public func probabilities(_ pcm: [Float]) async throws -> [Float] {
        guard !busy else { throw GraniteError.invalidBundle("Ultra chunker is busy") }
        busy = true; defer { busy = false }
        return try await head(pcm)
    }

    private func head(_ pcm: [Float]) async throws -> [Float] {
        guard (320...120*16000).contains(pcm.count), pcm.allSatisfy(\.isFinite) else {
            throw GraniteError.invalidBundle("Ultra VAD requires 20 ms to 120 s")
        }
        let mel = try features.extract(pcm), physical = mel.count/128, valid = pcm.count/160
        let frames = (valid+7)/8, physicalFrames = (physical+7)/8
        // Eight-frame halos cover the source subsampler and five-position head.
        // Tile offsets preserve the source's global stride-eight phase.
        let core = capacity-16
        var probabilities = [Float](repeating: 0, count: frames)
        for first in stride(from: 0, to: frames, by: core) {
            try Task.checkCancellation()
            let startFrame = max(0, first-8), startMel = startFrame*8
            let count = min(core, frames-first), offset = first-startFrame
            let endMel = min(startMel+capacity*8, physical)
            let input = Array(mel[(startMel*128)..<(endMel*128)])
            let result = try await graph.speechProbabilities(mel: input, validMelFrames: valid-startMel,
                physicalFrames: min(capacity, physicalFrames-startFrame), capacity: capacity)
            for i in 0..<count { probabilities[first+i] = result[offset+i] }
        }
        return probabilities
    }
}
