import Foundation
import Testing
@testable import Glade

private final class AdaptiveBufferClock: @unchecked Sendable {
    private let lock = NSLock()
    private var seconds = 0.0
    func now() -> Double { lock.withLock { seconds } }
    func advance(_ amount: Double) { lock.withLock { seconds += amount } }
}

private actor AdaptiveBatchBackend: TTSBatchSessionBackend {
    let clock: AdaptiveBufferClock
    var prepares = 0
    var loaded = false
    let planningSeconds: Double
    init(_ clock: AdaptiveBufferClock, planningSeconds: Double = 0) {
        self.clock = clock; self.planningSeconds = planningSeconds
    }
    var synthesisCapabilities: TTSSynthesisCapabilities { TTSSynthesisCapabilities(maximumBatchSize: 2) }
    func prepare() { prepares += 1; clock.advance(120); loaded = true }
    func unload() { loaded = false; clock.advance(0.5) }
    func synthesize(_ request: TTSRequest) -> TTSAudio { TTSAudio(pcm: [0, 0, 0, 0], sampleRate: 1) }
    func planRequests(_ requests: [TTSRequest]) -> [TTSWorkUnit] {
        clock.advance(planningSeconds)
        return requests.enumerated().map { TTSWorkUnit(order: [$0.offset], request: $0.element) }
    }
    func batchCount(for units: ArraySlice<TTSWorkUnit>) -> Int { min(2, units.count) }
    func renderBatch(_ units: [TTSWorkUnit]) -> [TTSOutputChunk] {
        if !loaded { clock.advance(3); loaded = true }
        clock.advance(2)
        return units.reversed().map { TTSOutputChunk(order: $0.order, input: $0.request.input, audio: synthesize($0.request)) }
    }
}

struct TTSAdaptiveBufferTests {
    @Test func generationTimingIncludesTextFrontendAndPlanning() async throws {
        let clock = AdaptiveBufferClock(), backend = AdaptiveBatchBackend(clock, planningSeconds: 3)
        let buffer = TTSPlaybackBuffer(adaptive: .standard, now: { clock.now() })
        let result = try await TTSSynthesisSession(backend).online([TTSRequest(.text("A gentle breeze."))], buffer: buffer) { _ in }
        #expect(result.generationSeconds == 5)
        #expect(await backend.prepares == 1)
    }

    @Test func generationTimingExcludesInitialPreparationAndPlaybackWaits() async throws {
        let clock = AdaptiveBufferClock()
        let policy = try TTSAdaptiveBufferPolicy(startupSeconds:0.5...1,lowWaterSeconds:1...1,highWaterSeconds:2...2)
        let buffer = TTSPlaybackBuffer(adaptive:policy,now:{ clock.now() })
        try await buffer.attach(); clock.advance(120)
        #expect(await buffer.activeGenerationSeconds == nil)
        await buffer.productionStarted(); clock.advance(2)
        await buffer.receivedAudio(seconds:3)
        let waiting = Task { try await buffer.waitForDemand() }
        for _ in 0..<100 {
            if await buffer.status.state == .waitingForPlayback { break }
            await Task.yield()
        }
        #expect(await buffer.status.state == .waitingForPlayback)
        clock.advance(60)
        #expect(await buffer.activeGenerationSeconds == 2)
        try await buffer.updatePlaybackPosition(seconds:3); try await waiting.value
        clock.advance(3); await buffer.finish(); clock.advance(90)
        #expect(await buffer.activeGenerationSeconds == 5)
    }

    @Test func startupWaitsForEvidenceAndFasterGenerationUsesSmallerTargets() async throws {
        let clock = AdaptiveBufferClock(), buffer = TTSPlaybackBuffer(adaptive: .standard, now: { clock.now() })
        try await buffer.attach()
        #expect(await buffer.status.observedPlayableRTFx == nil)
        #expect(await buffer.status.recommendedStartupSeconds == 4)
        await buffer.productionStarted()
        clock.advance(1); await buffer.receivedAudio(seconds: 2, requestIndex: 0)
        let first = await buffer.status
        #expect(first.observedPlayableRTFx == 2)
        #expect(first.recommendedStartupSeconds == 2)
        #expect(!first.startupReady)
        clock.advance(1); await buffer.receivedAudio(seconds: 2, requestIndex: 0)
        let second = await buffer.status
        #expect(second.startupReady)
        #expect(second.lowWaterSeconds == 5)
        #expect(second.highWaterSeconds == 20)
    }

    @Test func slowdownsRaiseTargetsAndFasterSamplesRelaxThemGraduallyWithinBounds() async throws {
        let clock = AdaptiveBufferClock(), buffer = TTSPlaybackBuffer(adaptive: .standard, now: { clock.now() })
        try await buffer.attach(); await buffer.productionStarted()
        clock.advance(4); await buffer.receivedAudio(seconds: 2)
        let slow = await buffer.status
        #expect(slow.observedPlayableRTFx == 0.5)
        #expect(slow.recommendedStartupSeconds == 8)
        #expect(slow.lowWaterSeconds == 20)
        #expect(slow.highWaterSeconds == 80)
        clock.advance(1); await buffer.receivedAudio(seconds: 8)
        let faster = await buffer.status
        #expect(faster.recommendedStartupSeconds < slow.recommendedStartupSeconds)
        #expect(faster.recommendedStartupSeconds > 2)
        clock.advance(100); await buffer.receivedAudio(seconds: 0.25)
        let worst = await buffer.status
        #expect(worst.recommendedStartupSeconds == 20)
        #expect(worst.lowWaterSeconds == 60)
        #expect(worst.highWaterSeconds == 180)
    }

    @Test func laterSourceBurstsDoNotBecomeAggregateBatchThroughput() async throws {
        let clock = AdaptiveBufferClock(), buffer = TTSPlaybackBuffer(adaptive: .standard, now: { clock.now() })
        try await buffer.attach(); await buffer.productionStarted()
        clock.advance(1); await buffer.receivedAudio(seconds: 2, requestIndex: 0)
        await buffer.completedUnit()
        // The next lane finished early and is ready in full. It has not suddenly
        // made the playing sequence 100× faster.
        await buffer.receivedAudio(seconds: 10, requestIndex: 1)
        #expect(await buffer.status.observedPlayableRTFx == 2)
        clock.advance(2); await buffer.receivedAudio(seconds: 1, requestIndex: 1)
        let rate = try #require(await buffer.status.observedPlayableRTFx)
        #expect(rate < 2)
    }

    @Test func changingSourceWithoutCompletionAlsoPrimesRatherThanCountingQueuedAudio() async throws {
        let clock = AdaptiveBufferClock(), buffer = TTSPlaybackBuffer(adaptive: .standard, now: { clock.now() })
        try await buffer.attach(); await buffer.productionStarted()
        clock.advance(1); await buffer.receivedAudio(seconds: 2, requestIndex: 0)
        clock.advance(1); await buffer.receivedAudio(seconds: 10, requestIndex: 1)
        #expect(await buffer.status.observedPlayableRTFx == 2)
        clock.advance(2); await buffer.receivedAudio(seconds: 1, requestIndex: 1)
        let rate = try #require(await buffer.status.observedPlayableRTFx)
        #expect(rate < 2)
    }

    @Test func fullBufferIdleDoesNotReduceObservedGenerationRate() async throws {
        let clock = AdaptiveBufferClock()
        let policy = try TTSAdaptiveBufferPolicy(startupSeconds: 0.5...1, lowWaterSeconds: 1...1,
            highWaterSeconds: 2...2, initialRTFx: 2)
        let buffer = TTSPlaybackBuffer(adaptive: policy, now: { clock.now() })
        try await buffer.attach(); await buffer.productionStarted()
        clock.advance(2); await buffer.receivedAudio(seconds: 2)
        let events = await buffer.updates()
        let waiter = Task { try await buffer.waitForDemand() }
        for await status in events { if status.state == .waitingForPlayback { break } }
        clock.advance(100)
        try await buffer.updatePlaybackPosition(seconds: 2)
        try await waiter.value
        clock.advance(1); await buffer.receivedAudio(seconds: 1)
        #expect(await buffer.status.observedPlayableRTFx == 1)
        #expect(await buffer.status.state == .generating)
        await buffer.finish()
    }

    @Test func highTargetReleasesStartupBeforeAdmissionWouldDeadlock() async throws {
        let clock = AdaptiveBufferClock()
        let policy = try TTSAdaptiveBufferPolicy(startupSeconds: 1...2, lowWaterSeconds: 1...1,
            highWaterSeconds: 3...3, startupObservationCount: 3)
        let buffer = TTSPlaybackBuffer(adaptive: policy, now: { clock.now() })
        try await buffer.attach(); await buffer.productionStarted()
        clock.advance(1); await buffer.receivedAudio(seconds: 3)
        #expect(!(await buffer.canAdmit))
        #expect(await buffer.status.startupReady)
        #expect(await buffer.status.state == .finishingBatch)
    }

    @Test func shortFinishedRunIsPlayableWithoutEnoughRateSamples() async throws {
        let clock = AdaptiveBufferClock(), buffer = TTSPlaybackBuffer(adaptive: .standard, now: { clock.now() })
        try await buffer.attach(); await buffer.productionStarted()
        clock.advance(0.01); await buffer.receivedAudio(seconds: 0.5)
        #expect(await buffer.status.observedPlayableRTFx == nil)
        #expect(!(await buffer.status.startupReady))
        await buffer.completedUnit(); await buffer.finish()
        #expect(await buffer.status.startupReady)
        #expect(await buffer.status.completedThroughSeconds == 0.5)
        clock.advance(100); await buffer.receivedAudio(seconds: 99)
        #expect(await buffer.status.observedPlayableRTFx == nil)
        #expect(await buffer.status.bufferedRange == 0..<0.5)
    }

    @Test func sessionExcludesInitialPreparationAndCountsOnlyFirstLane() async throws {
        let clock = AdaptiveBufferClock(), backend = AdaptiveBatchBackend(clock)
        let buffer = TTSPlaybackBuffer(adaptive: .standard, now: { clock.now() })
        let requests = (0..<4).map { TTSRequest(.text("Sentence \($0).")) }
        _ = try await TTSSynthesisSession(backend).online(requests, buffer: buffer) { _ in }
        let status = await buffer.status
        #expect(await backend.prepares == 1)
        #expect(status.observedPlayableRTFx == 2)
        #expect(status.bufferedRange == 0..<16)
        #expect(status.startupReady)
    }

    @Test func completeUtteranceMeasurementsCanBeFasterThanTheIncrementalWindow() async throws {
        let clock = AdaptiveBufferClock(), buffer = TTSPlaybackBuffer(adaptive: .standard, now: { clock.now() })
        try await buffer.attach(); await buffer.productionStarted()
        clock.advance(0.01)
        await buffer.producedBatch(firstSourceAudioSeconds: 4)
        await buffer.receivedAudio(seconds: 4, measureProduction: false); await buffer.completedUnit()
        #expect(await buffer.status.observedPlayableRTFx == 400)
        #expect(!(await buffer.status.startupReady))
        await buffer.productionStarted(); clock.advance(0.02)
        await buffer.producedBatch(firstSourceAudioSeconds: 4)
        await buffer.receivedAudio(seconds: 4, measureProduction: false); await buffer.completedUnit()
        #expect(await buffer.status.startupReady)
        #expect(await buffer.status.recommendedStartupSeconds == 2)
    }

    @Test func phaseReloadAndReleaseTimeStayInsidePlayableRate() async throws {
        let clock = AdaptiveBufferClock(), backend = AdaptiveBatchBackend(clock)
        let buffer = TTSPlaybackBuffer(adaptive: .standard, now: { clock.now() })
        let requests = (0..<4).map { TTSRequest(.text("Sentence \($0).")) }
        _ = try await TTSSynthesisSession(backend).online(requests, buffer: buffer,
            execution: .phased(minimumAudioSeconds: 1)) { _ in }
        let rate = try #require(await buffer.status.observedPlayableRTFx)
        #expect(rate < 1.6) // First render: 4 / (2 + .5), then reload + render + release.
        #expect(await backend.prepares == 1)
    }

    @Test func recurringNativeGroupLoadRemainsTimedAfterTheInitialLoadWasExcluded() async throws {
        let clock = AdaptiveBufferClock(), buffer = TTSPlaybackBuffer(adaptive: .standard, now: { clock.now() })
        try await buffer.attach()
        #expect(!(await buffer.hasStartedProduction))
        clock.advance(120) // Initial native load precedes its observation hook.
        await buffer.productionStarted()
        clock.advance(2); await buffer.receivedAudio(seconds: 4, requestIndex: 0)
        await buffer.completedUnit()
        #expect(await buffer.hasStartedProduction)
        await buffer.productionStarted() // Next native group starts before load.
        clock.advance(3) // Recurring load.
        clock.advance(2); await buffer.receivedAudio(seconds: 4, requestIndex: 1)
        let rate = try #require(await buffer.status.observedPlayableRTFx)
        #expect(rate < 2)
    }

    @Test func fixedPolicyDoesNotAddPreparationOrRateMeasurement() async throws {
        let clock = AdaptiveBufferClock(), backend = AdaptiveBatchBackend(clock)
        let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 5, highWaterSeconds: 20)
        _ = try await TTSSynthesisSession(backend).online([TTSRequest(.text("Sentence."))], buffer: buffer) { _ in }
        #expect(await backend.prepares == 0)
        #expect(await buffer.status.observedPlayableRTFx == nil)
        #expect(await buffer.status.lowWaterSeconds == 5)
        #expect(await buffer.status.highWaterSeconds == 20)
    }

    @Test func defaultConstructorStillSelectsFixedWatermarks() async throws {
        let buffer = try TTSPlaybackBuffer()
        let status = await buffer.status
        #expect(status.lowWaterSeconds == 60)
        #expect(status.highWaterSeconds == 300)
        #expect(status.recommendedStartupSeconds == 0)
        #expect(status.observedPlayableRTFx == nil)
        #expect(!(await buffer.usesAdaptivePolicy))
    }

    @Test func adaptiveWaitCancellationStillJoinsWithoutPolling() async throws {
        let clock = AdaptiveBufferClock()
        let policy = try TTSAdaptiveBufferPolicy(startupSeconds: 1...2, lowWaterSeconds: 1...1, highWaterSeconds: 3...3)
        let buffer = TTSPlaybackBuffer(adaptive: policy, now: { clock.now() })
        try await buffer.attach(); await buffer.productionStarted()
        clock.advance(1); await buffer.receivedAudio(seconds: 3)
        let events = await buffer.updates(), waiter = Task { try await buffer.waitForDemand() }
        for await status in events { if status.state == .waitingForPlayback { break } }
        waiter.cancel()
        await #expect(throws: CancellationError.self) { try await waiter.value }
        await buffer.finish(error: CancellationError())
        #expect(!(await buffer.canAdmit))
    }

    @Test func invalidAdaptiveBoundsAndRatesAreRejected() throws {
        #expect(throws: TTSError.self) { try TTSAdaptiveBufferPolicy(initialRTFx: .nan) }
        #expect(throws: TTSError.self) { try TTSAdaptiveBufferPolicy(initialRTFx: 0) }
        #expect(throws: TTSError.self) { try TTSAdaptiveBufferPolicy(safetyFactor: 0.5) }
        #expect(throws: TTSError.self) { try TTSAdaptiveBufferPolicy(minimumObservationSeconds: 0) }
        #expect(throws: TTSError.self) { try TTSAdaptiveBufferPolicy(startupObservationCount: 0) }
        #expect(throws: TTSError.self) { try TTSAdaptiveBufferPolicy(startupSeconds: 2...200) }
        #expect(throws: TTSError.self) { try TTSAdaptiveBufferPolicy(lowWaterSeconds: 5...200) }
        #expect(throws: TTSError.self) { try TTSAdaptiveBufferPolicy(startupSeconds: 0...Double.infinity) }
    }
}
