import Foundation
import Glade

extension MOSSLocalSynthesizer: TTSNativeSessionBackend {
    private func configure(_ execution:TTSExecutionPolicy, options:TTSOnlineOptions? = nil) async throws {
        guard !busy, !sessionActive else { throw TTSError.busy }
        sessionActive = true
        if let options {
            streamBlockFrames = min(await decoder.maximumFramesPerChunk,max(1,Int(ceil(options.blockAudioSeconds*12.5))))
            retainedAudioSeconds = options.retainedAudioSeconds
        }
        switch execution {
        case .overlapped:
            weightResidency = .resident; minimumPhaseFrames = streamBlockFrames
        case .phased(let seconds):
            weightResidency = .releaseForCodec; minimumPhaseFrames = max(streamBlockFrames,Int(ceil(seconds*12.5)))
        }
        lastMaximumBatchSize = 0; lastMaximumKVCacheBytes = 0; lastStageSeconds = [:]
    }
    package func runOffline(_ requests:[TTSRequest],execution:TTSExecutionPolicy,delivery:TTSAudioDelivery,
        receive:@escaping @Sendable(TTSOutputChunk) async throws -> Void) async throws {
        let units = try planRequests(requests)
        let old = (weightResidency,minimumPhaseFrames,streamBlockFrames,retainedAudioSeconds)
        try await configure(execution)
        defer { (weightResidency,minimumPhaseFrames,streamBlockFrames,retainedAudioSeconds) = old; sessionActive = false }
        var index = 0
        while index < units.count {
            try Task.checkCancellation()
            let count = batchCount(for:units[index...])
            for chunk in try await renderBatch(Array(units[index..<index+count])) { try await receive(chunk) }
            index += count
        }
    }
    package func runOnline(_ requests:[TTSRequest],execution:TTSExecutionPolicy,options:TTSOnlineOptions,
        buffer:TTSPlaybackBuffer,receive:@escaping @Sendable(TTSStreamPacket) async throws -> Void) async throws {
        let units = try planRequests(requests)
        let old = (weightResidency,minimumPhaseFrames,streamBlockFrames,retainedAudioSeconds)
        try await configure(execution,options:options)
        defer { (weightResidency,minimumPhaseFrames,streamBlockFrames,retainedAudioSeconds) = old; sessionActive = false }
        try await prepareForSession()
        var index = 0
        while index < units.count {
            try Task.checkCancellation()
            if !(await buffer.canAdmit) { try await buffer.waitForDemand() }
            await buffer.productionStarted()
            // Offline batching is supported, but batched incremental codec
            // delivery is not. Keep online admission incremental instead of
            // withholding the first audio until two long units both finish.
            let unit = units[index]
            try await streamUnit(unit.request) { audio in
                try await receive(TTSStreamPacket(requestIndex:unit.order[0],audio:audio))
            }
            await buffer.completedUnit(); index += 1
        }
    }
}
