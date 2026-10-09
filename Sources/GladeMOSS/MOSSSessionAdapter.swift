import Foundation
import Glade

extension MOSSSynthesizer: TTSNativeSessionBackend {
    package var synthesisCapabilities: TTSSynthesisCapabilities {
        TTSSynthesisCapabilities(maximumBatchSize: maximumBatchSize, incrementalAudio: true,
            overlapsGenerationAndRendering: true, phaseBoundary: .codecBlock)
    }
    private struct RequestGroup {
        let start: Int
        var texts: [String]
        let language: String
        let seed: UInt64
    }
    private func groups(_ requests: [TTSRequest]) throws -> [RequestGroup] {
        var groups: [RequestGroup] = []
        for (index, request) in requests.enumerated() {
            guard case .text(let text) = request.input else { throw TTSError.unsupportedInput("MOSS requires text") }
            guard request.voice == nil, request.speed == 1 else {
                throw TTSError.invalidRequest("Choose a MOSS reference voice when constructing the synthesizer; speed control is not supported.")
            }
            let language = request.language ?? "English"
            if let last = groups.last, last.language == language, last.seed == request.seed {
                groups[groups.count-1].texts.append(text)
            } else { groups.append(RequestGroup(start: index, texts: [text], language: language, seed: request.seed)) }
        }
        return groups
    }
    private func configure(_ execution: TTSExecutionPolicy) throws {
        guard !busy else { throw TTSError.busy }
        switch execution {
        case .overlapped: weightResidency = .resident; renderingPolicy = .overlap
        case .phased(let seconds):
            weightResidency = .releaseForCodec; renderingPolicy = .serial
            minimumPhaseFrames = max(1, Int(ceil(seconds*12.5)))
        }
    }
    package func runOffline(_ requests: [TTSRequest], execution: TTSExecutionPolicy, delivery: TTSAudioDelivery,
                            receive: @escaping @Sendable (TTSOutputChunk) async throws -> Void) async throws {
        let groups = try groups(requests)
        let old = (weightResidency, renderingPolicy, minimumPhaseFrames)
        try configure(execution)
        lastSessionStatistics = []
        defer { (weightResidency, renderingPolicy, minimumPhaseFrames) = old }
        for group in groups {
            let statistics = try await synthesizeStreaming(texts: group.texts, language: group.language, seed: group.seed,
                delivery: delivery == .sourceOrder ? .sourceOrder : .completionOrder) { chunk in
                var order = chunk.order; order[0] += group.start
                try await receive(TTSOutputChunk(order: order, input: .text(chunk.text), audio: chunk.audio))
            }
            lastSessionStatistics.append(statistics)
        }
    }
    package func runOnline(_ requests: [TTSRequest], execution: TTSExecutionPolicy, options: TTSOnlineOptions,
                           buffer: TTSPlaybackBuffer,
                           receive: @escaping @Sendable (TTSStreamPacket) async throws -> Void) async throws {
        let groups = try groups(requests)
        let old = (weightResidency, renderingPolicy, minimumPhaseFrames)
        try configure(execution)
        lastSessionStatistics = []
        defer { (weightResidency, renderingPolicy, minimumPhaseFrames) = old }
        let frames = min(await decoder.maximumFramesPerChunk, max(1, Int(ceil(options.blockAudioSeconds*12.5))))
        let streaming = try MOSSStreamingOptions(codeFramesPerBlock: frames, retainedAudioSeconds: options.retainedAudioSeconds)
        for group in groups {
            if !(await buffer.canAdmit) { try await buffer.waitForDemand() }
            let statistics = try await synthesizeAudioStream(texts: group.texts, language: group.language, seed: group.seed,
                options: streaming, playbackBuffer: buffer) { packet in
                try await receive(TTSStreamPacket(requestIndex: packet.requestIndex+group.start, audio: packet.audio))
            }
            lastSessionStatistics.append(statistics)
        }
    }
}
