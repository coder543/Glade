import Foundation
import MLX
import Glade

extension MOSSSynthesizer {
    private struct RenderedGeneration: Sendable {
        let unit: MOSSTextUnit
        let generated: MOSSLanguage.Generated
        let pcm: [Float]?
        let recovered: TTSPreservedPrefix?
        let codecSeconds, startedAt, finishedAt: Double
    }

    private nonisolated static func renderGeneration(
        unit: MOSSTextUnit, generated: MOSSLanguage.Generated,
        decoder: MOSSAudioDecoder, recovery: MFATTSPrefixRecovery?,
        progress: (@Sendable (MOSSProgress) -> Void)?, snapshot: MOSSProgress
    ) async throws -> RenderedGeneration {
        let start = ProcessInfo.processInfo.systemUptime
        guard generated.completed || (recovery != nil && !generated.codes.isEmpty) else {
            return RenderedGeneration(unit: unit, generated: generated, pcm: nil, recovered: nil,
                                      codecSeconds: 0, startedAt: start, finishedAt: start)
        }
        progress?(snapshot)
        let pcm = try await decoder.decode(codes: generated.codes)
        let codecSeconds = ProcessInfo.processInfo.systemUptime-start
        var recovered: TTSPreservedPrefix?
        if !generated.completed, let recovery {
            progress?(MOSSProgress(stage: .recovering, completedUnits: snapshot.completedUnits,
                pendingUnits: snapshot.pendingUnits, activeLanes: snapshot.activeLanes,
                generatedPositions: generated.positions))
            do { recovered = try await recovery.recover(audio: TTSAudio(pcm: pcm, sampleRate: 24000), transcript: unit.text) }
            catch is CancellationError { throw CancellationError() }
            catch { /* Unverified prefixes follow the regeneration path. */ }
        }
        return RenderedGeneration(unit: unit, generated: generated, pcm: pcm, recovered: recovered,
                                  codecSeconds: codecSeconds, startedAt: start,
                                  finishedAt: ProcessInfo.processInfo.systemUptime)
    }

    func run(texts: [String], language languageName: String, seed: UInt64, delivery: MOSSAudioDelivery,
                     collectingAudio: Bool, progress: (@Sendable (MOSSProgress) -> Void)?,
                     audioChunk: (@Sendable (MOSSAudioChunk) async throws -> Void)?) async throws -> MOSSSynthesis {
        guard !busy else { throw TTSError.busy }; busy = true; defer { busy = false }
        guard !texts.isEmpty, texts.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            throw TTSError.invalidRequest("MOSS requires nonempty text units")
        }
        progress?(MOSSProgress(stage: .preparing, completedUnits: 0, pendingUnits: texts.count, activeLanes: 0, generatedPositions: 0))
        try await load()
        let contextLimit = language!.configuration.language_config.max_position_embeddings
        var plan = MOSSSynthesisPlan(texts: texts, budget: budget)
        var rendered: [[Int]: MOSSAudioChunk] = [:], collected: [[Int]: [Float]] = [:], emitted: Set<[Int]> = []
        var units: [MOSSUnitMeasurement] = [], batches: [MOSSBatchMeasurement] = [], phases: [MOSSPhaseMeasurement] = []
        var histogram: [Int: (steps: Int, seconds: Double)] = [:]
        var active: [Int: MOSSTextUnit] = [:], nextID = 0, steps = 0
        var waiting: [(unit: MOSSTextUnit, result: MOSSLanguage.Generated)] = []
        var firstAudio: Double?
        var resumedPhase: (index: Int, start: Double)?
        var session: MOSSLanguage.Session? = MOSSLanguage.Session(model: language!, seed: seed)
        let begin = ProcessInfo.processInfo.systemUptime
        let englishRecovery = ["en", "english"].contains(languageName.lowercased()) ? recovery : nil
        var background: (unit: MOSSTextUnit, task: MOSSRenderTask<RenderedGeneration>, liveLanes: Int)?
        var languageIntervals: [(Double, Double)] = []

        func accept(_ output: RenderedGeneration, isolatedTo _: isolated MOSSSynthesizer) async throws {
            let unit = output.unit, result = output.generated
            var savedUnit = unit, savedPCM = output.pcm, retained = false
            if let prefix = output.recovered {
                savedUnit = try plan.recordRecovered(unit, sourceEndUTF16: prefix.sourceEndUTF16,
                    retainedPositions: min(result.positions, Int(ceil(prefix.audio.audioSeconds*12.5))+34))
                savedPCM = prefix.audio.pcm; retained = true
            }
            if let savedPCM, result.completed || retained {
                units.append(MOSSUnitMeasurement(order: savedUnit.order, characters: savedUnit.text.unicodeScalars.count,
                    generatedPositions: result.positions, audioSeconds: Double(savedPCM.count)/24000,
                    codecSeconds: output.codecSeconds, estimate: MOSSSpeechEstimate(text: savedUnit.text), recovered: retained))
                let chunk = MOSSAudioChunk(order: savedUnit.order, text: savedUnit.text, audio: TTSAudio(pcm: savedPCM, sampleRate: 24000))
                if collectingAudio { collected[savedUnit.order] = savedPCM }
                if delivery == .completionOrder {
                    if firstAudio == nil { firstAudio = ProcessInfo.processInfo.systemUptime-begin }
                    try await audioChunk?(chunk); emitted.insert(savedUnit.order)
                } else { rendered[savedUnit.order] = chunk }
            }
            if !retained { try plan.record(unit, generatedPositions: result.positions, finished: result.completed) }
            if delivery == .sourceOrder {
                let remaining = (plan.pending + plan.completed).filter { !emitted.contains($0.order) }
                    .sorted { $0.order.lexicographicallyPrecedes($1.order) }
                for source in remaining {
                    guard let chunk = rendered.removeValue(forKey: source.order) else { break }
                    if firstAudio == nil { firstAudio = ProcessInfo.processInfo.systemUptime-begin }
                    try await audioChunk?(chunk); emitted.insert(source.order)
                }
            }
        }

        func startBackgroundIfPossible() {
            guard renderingPolicy == .overlap, background == nil, !waiting.isEmpty else { return }
            let index = delivery == .sourceOrder
                ? waiting.indices.min { waiting[$0].unit.order.lexicographicallyPrecedes(waiting[$1].unit.order) }! : 0
            let earliest = plan.pending.map(\.order).min { $0.lexicographicallyPrecedes($1) }
            // Always let the missing earliest chunk through: otherwise a full
            // reorder buffer could prevent the very result that would drain it.
            guard rendered.count < maximumBufferedAudioChunks || waiting[index].unit.order == earliest else { return }
            let (unit, generated) = waiting.remove(at: index)
            let snapshot = MOSSProgress(stage: .decoding, completedUnits: plan.completed.count,
                pendingUnits: plan.pending.count, activeLanes: session!.activeCount, generatedPositions: generated.positions)
            let decoder = self.decoder
            background = (unit, MOSSRenderTask {
                try await Self.renderGeneration(unit: unit, generated: generated, decoder: decoder,
                    recovery: englishRecovery, progress: progress, snapshot: snapshot)
            }, session!.activeCount)
            languageIntervals.removeAll(keepingCapacity: true)
        }

        do {
            while !plan.pending.isEmpty {
                try Task.checkCancellation()
                if let job = background, let output = try job.task.completedValue() {
                    var phase = MOSSPhaseMeasurement(queuedUnits: 1, liveLanes: job.liveLanes,
                        releasedGPUBytes: 0, unloadSeconds: 0, reloadSeconds: 0,
                        renderSeconds: output.finishedAt-output.startedAt)
                    phase.overlappedLanguageSeconds = languageIntervals.reduce(0) {
                        $0 + max(0, min($1.1, output.finishedAt)-max($1.0, output.startedAt))
                    }
                    phases.append(phase); background = nil
                    try await accept(output, isolatedTo: self)
                }
                startBackgroundIfPossible()
                if plan.pending.isEmpty { break }
                while session!.activeCount < maximumBatchSize {
                    let excluded = Set(active.values.map(\.order) + waiting.map { $0.unit.order }
                        + (background.map { [$0.unit.order] } ?? []))
                    guard let unit = try plan.nextBatch(maximumCount: 1, excludingOrders: excluded).first else { break }
                    if renderingPolicy == .overlap,
                       waiting.count + rendered.count + (background == nil ? 0 : 1) >= max(2*maximumBatchSize, maximumBufferedAudioChunks) {
                        let earliest = plan.pending.map(\.order).min { $0.lexicographicallyPrecedes($1) }
                        if unit.order != earliest { break }
                    }
                    let prompt = try processor.prompt(text: unit.text, language: languageName, referenceCodes: voice?.audioCodes ?? [])
                    let limit = budget.limit(for: unit.text)
                    if prompt.positions + limit > contextLimit { try plan.split(unit); continue }
                    let positions = session!.contextPositions + [prompt.positions]
                    let remaining = session!.remainingPositions + [limit]
                    let bytes = try budget.cacheBytes(promptPositions: positions, generationLimits: remaining)
                    if bytes > maximumKVCacheBytes {
                        if session!.activeCount > 0 { break }
                        try plan.split(unit); continue
                    }
                    let start = ProcessInfo.processInfo.systemUptime
                    try session!.admit(id: nextID, prompt: prompt, limit: limit)
                    active[nextID] = unit; nextID += 1
                    batches.append(MOSSBatchMeasurement(lanes: session!.activeCount, promptPositions: positions, generationLimits: remaining,
                        cacheUpperBoundBytes: bytes, seconds: ProcessInfo.processInfo.systemUptime - start))
                }
                guard session!.activeCount > 0 else {
                    if let background { await background.task.wait(); continue }
                    throw TTSError.invalidRequest("MOSS has pending work but no active stream")
                }
                let lanes = session!.activeCount, start = ProcessInfo.processInfo.systemUptime
                let finished = try session!.step()
                if let resumed = resumedPhase {
                    phases[resumed.index].resumeToFirstStepSeconds = ProcessInfo.processInfo.systemUptime-resumed.start
                    resumedPhase = nil
                }
                let elapsed = ProcessInfo.processInfo.systemUptime - start
                if background != nil { languageIntervals.append((start, start+elapsed)) }
                let previous = histogram[lanes] ?? (steps: 0, seconds: 0)
                histogram[lanes] = (previous.steps + 1, previous.seconds + elapsed); steps += 1
                if steps.isMultiple(of: 100) {
                    progress?(MOSSProgress(stage: .generating, completedUnits: plan.completed.count, pendingUnits: plan.pending.count,
                                           activeLanes: session!.activeCount, generatedPositions: steps))
                }
                for (id, result) in finished {
                    let unit = active.removeValue(forKey: id)!
                    try generationCapture?(id, unit, result.codes, result.positions, result.completed)
                    waiting.append((unit, result))
                }
                if renderingPolicy == .overlap {
                    startBackgroundIfPossible()
                    await Task.yield(); continue
                }
                // Later completions remain compact code sequences until the
                // earliest outstanding source unit is ready for playback.
                let earliest = plan.pending.map(\.order).min { $0.lexicographicallyPrecedes($1) }
                if let earliest, waiting.contains(where: { $0.unit.order == earliest }) {
                    let liveLanes = session!.activeCount
                    var paused: MOSSLanguage.Session.SavedState?
                    var released: UInt64 = 0, unloadSeconds = 0.0, reloadSeconds = 0.0
                    if weightResidency == .releaseForCodec {
                        let before = Memory.activeMemory, start = ProcessInfo.processInfo.systemUptime
                        paused = session!.savedState(); savedPrompt = language!.savedPrompt()
                        session = nil; language = nil; Memory.clearCache()
                        released = UInt64(max(0, before-Memory.activeMemory))
                        unloadSeconds = ProcessInfo.processInfo.systemUptime-start
                    }
                    let ready = delivery == .sourceOrder
                        ? waiting.sorted { $0.unit.order.lexicographicallyPrecedes($1.unit.order) } : waiting
                    waiting.removeAll()
                    let renderStart = ProcessInfo.processInfo.systemUptime
                    for (unit, result) in ready {
                        let snapshot = MOSSProgress(stage: .decoding, completedUnits: plan.completed.count,
                            pendingUnits: plan.pending.count, activeLanes: liveLanes, generatedPositions: result.positions)
                        let output = try await Self.renderGeneration(unit: unit, generated: result, decoder: decoder,
                            recovery: englishRecovery, progress: progress, snapshot: snapshot)
                        try await accept(output, isolatedTo: self)
                    }
                    let renderSeconds = ProcessInfo.processInfo.systemUptime-renderStart
                    if weightResidency == .releaseForCodec {
                        try await decoder.unload(); await englishRecovery?.unload(); Memory.clearCache()
                        if !plan.pending.isEmpty, let paused {
                            progress?(MOSSProgress(stage: .loadingTransformer, completedUnits: plan.completed.count,
                                                   pendingUnits: plan.pending.count, activeLanes: liveLanes, generatedPositions: steps))
                            let start = ProcessInfo.processInfo.systemUptime
                            try loadLanguage(); session = MOSSLanguage.Session(model: language!, saved: paused)
                            reloadSeconds = ProcessInfo.processInfo.systemUptime-start
                        }
                    }
                    phases.append(MOSSPhaseMeasurement(queuedUnits: ready.count, liveLanes: liveLanes, releasedGPUBytes: released,
                        unloadSeconds: unloadSeconds, reloadSeconds: reloadSeconds, renderSeconds: renderSeconds))
                    if weightResidency == .releaseForCodec, !plan.pending.isEmpty {
                        resumedPhase = (phases.count-1, ProcessInfo.processInfo.systemUptime)
                    }
                    Memory.clearCache()
                }
                await Task.yield()
            }
        } catch {
            if let background { await background.task.cancelAndWait() }
            session = nil
            if weightResidency == .releaseForCodec { language = nil; try? await decoder.unload(); Memory.clearCache() }
            throw error
        }
        let completed = plan.completed.sorted { $0.order.lexicographicallyPrecedes($1.order) }
        guard completed.map(\.text).joined() == texts.joined(), emitted.count == completed.count else {
            let error = TTSError.invalidRequest("MOSS lost source text or ordered output while partitioning")
            throw error
        }
        units.sort { $0.order.lexicographicallyPrecedes($1.order) }
        return MOSSSynthesis(audio: TTSAudio(pcm: completed.flatMap { collected[$0.order] ?? [] }, sampleRate: 24000), units: units, batches: batches,
            synthesisSeconds: ProcessInfo.processInfo.systemUptime-begin, firstAudioSeconds: firstAudio,
            decode: histogram.keys.sorted().map { MOSSDecodeMeasurement(lanes: $0, steps: histogram[$0]!.steps, seconds: histogram[$0]!.seconds) }, phases: phases)
    }
}
