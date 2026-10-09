import Foundation
import MLX
import Glade

extension MOSSSynthesizer {
    private final class IncrementalUnit {
        let unit: MOSSTextUnit
        let limit: Int
        var codes: [Int32] = []
        var nextCodeFrame = 0
        var audio = MOSSStreamingAudio()
        var stream: MOSSCodecStreamID?
        var generated: MOSSLanguage.Generated?
        var codecSeconds = 0.0
        init(_ unit: MOSSTextUnit, limit: Int) { self.unit = unit; self.limit = limit }
    }
    private final class OnlineGeneration {
        var session: MOSSLanguage.Session?
        var paused: MOSSLanguage.Session.SavedState?
        init(model: MOSSLanguage, seed: UInt64) { session = MOSSLanguage.Session(model: model, seed: seed) }
        var activeCount: Int {
            if let session { return session.activeCount }
            if let paused { return paused.lanes.count }
            return 0
        }
        func position(of id: Int) -> Int? {
            if let session { for lane in session.lanes where lane.id == id { return lane.state.rows.count } }
            if let paused { for lane in paused.lanes where lane.id == id { return lane.state.rows.count } }
            return nil
        }
    }

    private func resumeOnlineGeneration(_ generation: OnlineGeneration) throws -> Double {
        guard generation.session == nil, let saved = generation.paused else { return 0 }
        Memory.clearCache()
        let start = ProcessInfo.processInfo.systemUptime
        try loadLanguage()
        generation.session = MOSSLanguage.Session(model: language!, saved: saved)
        generation.paused = nil
        return ProcessInfo.processInfo.systemUptime-start
    }

    private struct IncrementalBlock: Sendable {
        let pcm: [Float]
        let start, end: Double
    }

    /// Delivers PCM before a text unit finishes, always in original source order.
    /// The library withholds a recoverable tail; callbacks receive irrevocable
    /// audio. Awaiting the callback provides playback/writer backpressure.
    /// Only the current source unit owns codec history (83 MiB in this bundle).
    package func synthesizeAudioStream(
        texts: [String], language languageName: String = "English", seed: UInt64 = 42,
        options: MOSSStreamingOptions = .standard,
        playbackBuffer: TTSPlaybackBuffer? = nil,
        progress: (@Sendable (MOSSProgress) -> Void)? = nil,
        audio: @escaping @Sendable (TTSStreamPacket) async throws -> Void
    ) async throws -> MOSSSynthesisStatistics {
        guard !busy else { throw TTSError.busy }; busy = true; defer { busy = false }
        guard !texts.isEmpty, texts.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }),
              options.codeFramesPerBlock <= (await decoder.maximumFramesPerChunk) else {
            throw TTSError.invalidRequest("Invalid MOSS streaming input or codec block size")
        }
        // Execution policy was configured before load. Exclude only the first
        // preparation; loading another language/seed group is recurring work.
        let measureLoading = await playbackBuffer?.hasStartedProduction ?? false
        if measureLoading { await playbackBuffer?.productionStarted() }
        try await load()
        if !measureLoading { await playbackBuffer?.productionStarted() }
        var plan = MOSSSynthesisPlan(texts: texts, budget: budget)
        let generation = OnlineGeneration(model: language!, seed: seed)
        var resumedPhase: (index: Int, start: Double)?
        var states: [Int: IncrementalUnit] = [:], nextID = 0, steps = 0
        var job: (id: Int, task: MOSSRenderTask<IncrementalBlock>, liveLanes: Int, releasedBytes: UInt64, unloadSeconds: Double)?
        var intervals: [(Double, Double)] = []
        var units: [MOSSUnitMeasurement] = [], batches: [MOSSBatchMeasurement] = [], phases: [MOSSPhaseMeasurement] = []
        var histogram: [Int: (steps: Int, seconds: Double)] = [:]
        var firstAudio: Double?
        let begin = ProcessInfo.processInfo.systemUptime
        let englishRecovery = ["en", "english"].contains(languageName.lowercased()) ? recovery : nil

        func emit(_ state: IncrementalUnit, retaining samples: Int, isolatedTo: isolated MOSSSynthesizer) async throws {
            let pcm = state.audio.pending(keeping: samples)
            guard !pcm.isEmpty else { return }
            if firstAudio == nil { firstAudio = ProcessInfo.processInfo.systemUptime-begin }
            try await audio(TTSStreamPacket(requestIndex: state.unit.order[0], audio: TTSAudio(pcm: pcm, sampleRate: 24000)))
            state.audio.commit(pcm.count)
        }


        do {
            while !plan.pending.isEmpty {
                try Task.checkCancellation()
                if let pending = job, let block = try pending.task.completedValue() {
                    let state = states[pending.id]!
                    state.audio.append(block.pcm); state.codecSeconds += block.end-block.start
                    var phase = MOSSPhaseMeasurement(queuedUnits: 1, liveLanes: pending.liveLanes,
                        releasedGPUBytes: pending.releasedBytes, unloadSeconds: pending.unloadSeconds,
                        reloadSeconds: 0, renderSeconds: block.end-block.start)
                    phase.overlappedLanguageSeconds = intervals.reduce(0) {
                        $0 + max(0, min($1.1, block.end)-max($1.0, block.start))
                    }
                    phases.append(phase); job = nil
                    // A known runout cannot release more audio before alignment.
                    if state.generated?.completed != false {
                        let position = state.generated?.positions
                            ?? generation.position(of: pending.id)!
                        try await emit(state, retaining: options.retainedSamples(
                            generatedPositions: position, limit: state.limit), isolatedTo: self)
                    }
                }

                let earliest = plan.pending.map(\.order).min { $0.lexicographicallyPrecedes($1) }
                if let head = states.first(where: { $0.value.unit.order == earliest }), job == nil {
                    let state = head.value
                    if let result = state.generated, state.nextCodeFrame*32 == state.codes.count {
                        guard !result.codes.isEmpty else { throw MOSSError.numericalFailure }
                        var savedUnit = state.unit, retained = false
                        if !result.completed, let englishRecovery {
                            progress?(MOSSProgress(stage: .recovering, completedUnits: plan.completed.count,
                                pendingUnits: plan.pending.count, activeLanes: generation.activeCount, generatedPositions: result.positions))
                            let prefix: TTSPreservedPrefix?
                            do {
                                prefix = try await englishRecovery.recover(
                                    audio: TTSAudio(pcm: state.audio.pcm, sampleRate: 24000), transcript: state.unit.text,
                                    minimumAudioSeconds: Double(state.audio.deliveredSamples)/24000, allowsWordBoundary: true)
                            } catch is CancellationError { throw CancellationError() }
                            catch { prefix = nil }
                            if weightResidency == .releaseForCodec { await englishRecovery.unload() }
                            if let prefix {
                                try state.audio.trim(to: prefix.audio.pcm.count)
                                savedUnit = try plan.recordRecovered(state.unit, sourceEndUTF16: prefix.sourceEndUTF16,
                                    retainedPositions: min(result.positions, Int(ceil(prefix.audio.audioSeconds*12.5))+34))
                                retained = true
                            }
                        }
                        if result.completed || retained {
                            try await emit(state, retaining: 0, isolatedTo: self)
                            await playbackBuffer?.completedUnit()
                            units.append(MOSSUnitMeasurement(order: savedUnit.order, characters: savedUnit.text.unicodeScalars.count,
                                generatedPositions: result.positions, audioSeconds: Double(state.audio.pcm.count)/24000,
                                codecSeconds: state.codecSeconds, estimate: MOSSSpeechEstimate(text: savedUnit.text), recovered: retained))
                        } else if state.audio.deliveredSamples > 0 {
                            // Never replay an already delivered prefix to hide a failed recovery.
                            throw MOSSError.streamingRecoveryUnavailable
                        }
                        if !retained { try plan.record(state.unit, generatedPositions: result.positions, finished: result.completed) }
                        if let stream = state.stream { try await decoder.endStream(stream) }
                        states.removeValue(forKey: head.key)
                        continue
                    }
                    let available = state.codes.count/32-state.nextCodeFrame
                    let target = weightResidency == .releaseForCodec
                        ? max(options.codeFramesPerBlock, minimumPhaseFrames) : options.codeFramesPerBlock
                    if available >= target || (state.generated != nil && available > 0) {
                        if state.stream == nil { state.stream = try await decoder.beginStream() }
                        let count = weightResidency == .releaseForCodec && state.generated != nil
                            ? available : min(target, available)
                        let first = state.nextCodeFrame*32
                        let codes = Array(state.codes[first..<first+count*32])
                        state.nextCodeFrame += count
                        let lanes = generation.activeCount
                        var released: UInt64 = 0, unloading = 0.0
                        if weightResidency == .releaseForCodec, generation.session != nil {
                            let start = ProcessInfo.processInfo.systemUptime, before = Memory.activeMemory
                            generation.paused = generation.session!.savedState(); savedPrompt = language!.savedPrompt()
                            generation.session = nil; language = nil; Memory.clearCache()
                            released = UInt64(max(0, before-Memory.activeMemory))
                            unloading = ProcessInfo.processInfo.systemUptime-start
                        }
                        let decoder = self.decoder, stream = state.stream!
                        let maximum = await decoder.maximumFramesPerChunk
                        job = (head.key, MOSSRenderTask {
                            let start = ProcessInfo.processInfo.systemUptime
                            var pcm: [Float] = []
                            for first in stride(from: 0, to: codes.count, by: maximum*32) {
                                pcm += try await decoder.append(codes: Array(codes[first..<min(codes.count, first+maximum*32)]), to: stream)
                            }
                            return IncrementalBlock(pcm: pcm, start: start, end: ProcessInfo.processInfo.systemUptime)
                        }, lanes, released, unloading)
                        intervals.removeAll(keepingCapacity: true)
                    }
        }
                if let job, weightResidency == .releaseForCodec {
                    await job.task.wait(); continue
                }
                while generation.activeCount < maximumBatchSize {
                    if let playbackBuffer, !MOSSOnlineAdmission.permits(canAdmit: await playbackBuffer.canAdmit,
                        earliest: earliest, outstanding: states.values.map { $0.unit.order }) { break }
                    guard let unit = try plan.nextBatch(maximumCount: 1, excludingOrders: Set(states.values.map { $0.unit.order })).first else { break }
                    if states.count >= 3*maximumBatchSize, unit.order != earliest { break }
                    if generation.session == nil {
                        try await decoder.releaseWeights()
                        progress?(MOSSProgress(stage: .loadingTransformer, completedUnits: plan.completed.count,
                            pendingUnits: plan.pending.count, activeLanes: generation.activeCount, generatedPositions: steps))
                        let elapsed = try resumeOnlineGeneration(generation)
                        if let index = phases.indices.last {
                            phases[index].reloadSeconds += elapsed
                            resumedPhase = (index, ProcessInfo.processInfo.systemUptime)
                        }
                    }
                    let prompt = try processor.prompt(text: unit.text, language: languageName, referenceCodes: voice?.audioCodes ?? [])
                    let limit = min(budget.limit(for: unit.text), nextID == 0 ? firstGenerationTestLimit ?? Int.max : Int.max)
                    if prompt.positions + limit > language!.configuration.language_config.max_position_embeddings {
                        try plan.split(unit); continue
                    }
                    let positions = generation.session!.contextPositions + [prompt.positions]
                    let limits = generation.session!.remainingPositions + [limit]
                    let bytes = try budget.cacheBytes(promptPositions: positions, generationLimits: limits)
                    if bytes > maximumKVCacheBytes {
                        if generation.activeCount > 0 { break }
                        try plan.split(unit); continue
                    }
                    let start = ProcessInfo.processInfo.systemUptime
                    try generation.session!.admit(id: nextID, prompt: prompt, limit: limit)
                    states[nextID] = IncrementalUnit(unit, limit: limit); nextID += 1
                    batches.append(MOSSBatchMeasurement(lanes: generation.activeCount, promptPositions: positions,
                        generationLimits: limits, cacheUpperBoundBytes: bytes, seconds: ProcessInfo.processInfo.systemUptime-start))
                }
                if let job, renderingPolicy == .serial || generation.activeCount == 0 {
                    await job.task.wait(); continue
                }
                guard generation.activeCount > 0 else {
                    guard states.isEmpty else {
                        throw TTSError.invalidRequest("Cannot suspend MOSS with undelivered admitted units")
                    }
                    if let playbackBuffer, !(await playbackBuffer.canAdmit) {
                        if weightResidency == .releaseForCodec { try await decoder.releaseWeights() }
                        try await playbackBuffer.waitForDemand(); continue
                    }
                    throw TTSError.invalidRequest("MOSS streaming has no runnable work")
                }
                if generation.session == nil {
                        try await decoder.releaseWeights()
                        progress?(MOSSProgress(stage: .loadingTransformer, completedUnits: plan.completed.count,
                            pendingUnits: plan.pending.count, activeLanes: generation.activeCount, generatedPositions: steps))
                        let elapsed = try resumeOnlineGeneration(generation)
                        if let index = phases.indices.last {
                            phases[index].reloadSeconds += elapsed
                            resumedPhase = (index, ProcessInfo.processInfo.systemUptime)
                        }
                    }
                let lanes = generation.activeCount, start = ProcessInfo.processInfo.systemUptime
                let finished = try generation.session!.step(emitAudio: true)
                let end = ProcessInfo.processInfo.systemUptime
                if let resumed = resumedPhase {
                    phases[resumed.index].resumeToFirstStepSeconds = end-resumed.start; resumedPhase = nil
                }
                if job != nil { intervals.append((start, end)) }
                let previous = histogram[lanes] ?? (0, 0)
                histogram[lanes] = (previous.steps+1, previous.seconds+end-start); steps += 1
                for update in generation.session!.takeAudioUpdates() { states[update.id]!.codes.append(contentsOf: update.codes) }
                for (id, result) in finished {
                    let state = states[id]!
                    guard state.codes == result.codes else { throw MOSSError.numericalFailure }
                    state.generated = result
                    try generationCapture?(id, state.unit, result.codes, result.positions, result.completed)
                }
                if steps.isMultiple(of: 100) {
                    progress?(MOSSProgress(stage: .generating, completedUnits: plan.completed.count,
                        pendingUnits: plan.pending.count, activeLanes: generation.activeCount, generatedPositions: steps))
                }
                await Task.yield()
            }
        } catch {
            if let job { await job.task.cancelAndWait() }
            try? await decoder.unload()
            if weightResidency == .releaseForCodec { generation.session = nil; language = nil; Memory.clearCache() }
            throw error
        }
        guard plan.completed.sorted(by: { $0.order.lexicographicallyPrecedes($1.order) }).map(\.text).joined() == texts.joined() else {
            let error = TTSError.invalidRequest("MOSS streaming lost source text")
            throw error
        }
        if weightResidency == .releaseForCodec { try await decoder.releaseWeights(); Memory.clearCache() }
        units.sort { $0.order.lexicographicallyPrecedes($1.order) }
        return MOSSSynthesisStatistics(units: units, batches: batches,
            decode: histogram.keys.sorted().map { MOSSDecodeMeasurement(lanes: $0, steps: histogram[$0]!.steps, seconds: histogram[$0]!.seconds) },
            phases: phases, synthesisSeconds: ProcessInfo.processInfo.systemUptime-begin, firstAudioSeconds: firstAudio)
    }

}
