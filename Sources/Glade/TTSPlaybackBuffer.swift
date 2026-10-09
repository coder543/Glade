import Foundation

/// Bounds for an optional throughput-aware playback cushion. Slower generation
/// raises the targets; faster generation lowers them. Below 1×, a finite cushion
/// cannot guarantee uninterrupted playback without knowing the remaining length.
public struct TTSAdaptiveBufferPolicy: Sendable, Equatable {
    public let startupSeconds, lowWaterSeconds, highWaterSeconds: ClosedRange<Double>
    public let initialRTFx, safetyFactor: Double
    /// Incremental packets are combined until this active time has elapsed.
    /// A timed complete utterance is already a full measurement and may be faster.
    public let minimumObservationSeconds: Double
    public let startupObservationCount: Int
    public static let standard = try! TTSAdaptiveBufferPolicy()

    public init(startupSeconds: ClosedRange<Double> = 2...20,
                lowWaterSeconds: ClosedRange<Double> = 5...60,
                highWaterSeconds: ClosedRange<Double> = 20...180,
                initialRTFx: Double = 1, safetyFactor: Double = 2,
                minimumObservationSeconds: Double = 0.1,
                startupObservationCount: Int = 2) throws {
        let ranges = [startupSeconds, lowWaterSeconds, highWaterSeconds]
        guard ranges.allSatisfy({ $0.lowerBound.isFinite && $0.upperBound.isFinite && $0.lowerBound >= 0 }),
              highWaterSeconds.lowerBound > lowWaterSeconds.lowerBound,
              highWaterSeconds.upperBound > lowWaterSeconds.upperBound,
              startupSeconds.lowerBound <= highWaterSeconds.lowerBound,
              startupSeconds.upperBound <= highWaterSeconds.upperBound,
              initialRTFx.isFinite, initialRTFx > 0,
              safetyFactor.isFinite, safetyFactor >= 1,
              minimumObservationSeconds.isFinite, minimumObservationSeconds > 0,
              (1...32).contains(startupObservationCount) else {
            throw TTSError.invalidRequest("Invalid adaptive playback buffer policy")
        }
        self.startupSeconds = startupSeconds; self.lowWaterSeconds = lowWaterSeconds
        self.highWaterSeconds = highWaterSeconds; self.initialRTFx = initialRTFx
        self.safetyFactor = safetyFactor; self.minimumObservationSeconds = minimumObservationSeconds
        self.startupObservationCount = startupObservationCount
    }

    func targets(cost: Double, gap: Double) -> (startup: Double, low: Double, high: Double) {
        let scale = max(1, safetyFactor * cost)
        func clamp(_ value: Double, to range: ClosedRange<Double>) -> Double {
            min(range.upperBound, max(range.lowerBound, value))
        }
        let startup = clamp(max(startupSeconds.lowerBound * scale, gap * 1.25), to: startupSeconds)
        let low = clamp(max(lowWaterSeconds.lowerBound * scale, gap * 1.5), to: lowWaterSeconds)
        let high = clamp(max(highWaterSeconds.lowerBound * scale, low * 2), to: highWaterSeconds)
        return (startup, low, high)
    }
}

public struct TTSBufferStatus: Sendable, Equatable {
    public enum State: Sendable, Equatable {
        case idle, generating, finishingBatch, waitingForPlayback, finished, failed(String)
    }
    /// Contiguous audio already delivered to the client. The client owns its
    /// storage and player; the synthesizer's recoverable tail is excluded.
    public let bufferedRange: Range<Double>
    public let completedThroughSeconds: Double
    public let playbackSeconds: Double
    public let state: State
    public let lowWaterSeconds, highWaterSeconds: Double
    /// The player may use these recommendations; the controller does not start,
    /// pause or seek playback itself. Finished audio is always ready to play.
    public let recommendedStartupSeconds: Double
    public let startupReady: Bool
    /// Source-contiguous audio per active generation second, including phase
    /// reloads and codec interference, excluding preparation and demand waits.
    /// This is the current sequence's rate, not aggregate batch throughput.
    public let observedPlayableRTFx: Double?
    public var secondsAhead: Double { max(0, bufferedRange.upperBound-playbackSeconds) }
}

/// Demand controller for one synthesis request. Clients promptly accept/store
/// audio callbacks, report the player's position separately, and observe status
/// through an AsyncSequence. The controller never polls a playback clock.
public actor TTSPlaybackBuffer {
    /// Initial targets. Adaptive runs publish their current targets in status.
    public let lowWaterSeconds, highWaterSeconds: Double
    private let policy: TTSAdaptiveBufferPolicy?
    private let now: @Sendable () -> Double
    private var low, high, startup: Double
    private var productionStart: Double?, productionAudio = 0.0, source: Int?
    private var productionHasStarted = false
    private var waitingSince: Double?, observedCost: Double?, longestGap = 0.0, observations = 0
    private var end = 0.0, completed = 0.0, position = 0.0
    private var accepting = true, attached = false, closed = false
    private var state = TTSBufferStatus.State.idle
    private var observers: [UUID: AsyncStream<TTSBufferStatus>.Continuation] = [:]
    private var waiters: [UUID: CheckedContinuation<Void, any Error>] = [:]

    /// Fixed watermarks retain the original demand behavior.
    public init(lowWaterSeconds: Double = 60, highWaterSeconds: Double = 300) throws {
        guard lowWaterSeconds.isFinite, highWaterSeconds.isFinite,
              lowWaterSeconds >= 0, highWaterSeconds > lowWaterSeconds else {
            throw TTSError.invalidRequest("Invalid playback buffer watermarks")
        }
        self.lowWaterSeconds = lowWaterSeconds; self.highWaterSeconds = highWaterSeconds
        low = lowWaterSeconds; high = highWaterSeconds; startup = 0; policy = nil
        now = { ProcessInfo.processInfo.systemUptime }
    }

    public init(adaptive policy: TTSAdaptiveBufferPolicy) {
        self.init(adaptive: policy, now: { ProcessInfo.processInfo.systemUptime })
    }

    init(adaptive policy: TTSAdaptiveBufferPolicy, now: @escaping @Sendable () -> Double) {
        self.policy = policy; self.now = now
        let targets = policy.targets(cost: 1 / policy.initialRTFx, gap: 0)
        lowWaterSeconds = targets.low; highWaterSeconds = targets.high
        low = targets.low; high = targets.high; startup = targets.startup
    }

    public var status: TTSBufferStatus {
        let ahead = max(0, end-position)
        // Reaching the bounded high target also releases startup. Otherwise a
        // single large packet could stop admission before a second sample and
        // leave both synthesis and a waiting player stalled indefinitely.
        let ready = state == .finished || (end > 0 && ahead >= startup &&
            (policy == nil || observations >= policy!.startupObservationCount || ahead >= high))
        return TTSBufferStatus(bufferedRange: 0..<end, completedThroughSeconds: completed,
            playbackSeconds: position, state: state, lowWaterSeconds: low, highWaterSeconds: high,
            recommendedStartupSeconds: startup, startupReady: ready,
            observedPlayableRTFx: observedCost.map { 1 / $0 })
    }

    public func updates() -> AsyncStream<TTSBufferStatus> {
        let (stream, continuation) = AsyncStream<TTSBufferStatus>.makeStream(bufferingPolicy: .bufferingNewest(1))
        let id = UUID()
        continuation.yield(status)
        if closed { continuation.finish() }
        else {
            observers[id] = continuation
            continuation.onTermination = { [weak self] _ in Task { await self?.removeObserver(id) } }
        }
        return stream
    }
    private func removeObserver(_ id: UUID) { observers.removeValue(forKey: id) }
    private func publish() { for observer in observers.values { observer.yield(status) } }

    /// Seeking is the player's responsibility. UI should constrain seeks to
    /// bufferedRange; a reported position beyond it requests immediate refill.
    public func updatePlaybackPosition(seconds: Double) throws {
        guard seconds.isFinite, seconds >= 0 else { throw TTSError.invalidRequest("Invalid playback position") }
        position = seconds
        if attached && !closed { updateDemand() }
        publish()
    }

    package func attach() throws {
        guard !attached, !closed else { throw TTSError.invalidRequest("A playback buffer belongs to one synthesis request") }
        attached = true; state = .generating; publish()
    }
    package var canAdmit: Bool { accepting && !closed }
    package var usesAdaptivePolicy: Bool { policy != nil }
    package var hasStartedProduction: Bool { productionHasStarted }
    private var generationStart: Double?
    private var generationElapsed = 0.0
    /// Initial preparation and deliberate full-buffer waits are excluded.
    package var activeGenerationSeconds: Double? {
        guard productionHasStarted else { return nil }
        return generationElapsed + (generationStart.map { max(0,now()-$0) } ?? 0)
    }

    /// Called after initial model preparation, never before a native backend has
    /// configured its execution policy. Subsequent phase loading stays timed.
    package func productionStarted() {
        guard policy != nil, attached, !closed else { return }
        if generationStart == nil { generationStart = now() }
        productionHasStarted = true
        productionStart = now(); productionAudio = 0; source = nil
    }

    /// Whole-utterance batches count only their first source result. The other
    /// lanes improve efficiency, but cannot increase the playing sequence's rate.
    package func producedBatch(firstSourceAudioSeconds: Double) {
        guard let start = productionStart else { return }
        observe(audio: firstSourceAudioSeconds, elapsed: now()-start, complete: true)
        productionStart = nil; productionAudio = 0; source = nil
    }

    package func receivedAudio(seconds: Double, requestIndex: Int? = nil, measureProduction: Bool = true) {
        guard attached, !closed, seconds.isFinite, seconds > 0 else { return }
        if measureProduction, policy != nil {
            let instant = now()
            if let current = source, let requestIndex, current != requestIndex {
                // A new sequence may already have been decoded in another lane.
                // Its first packet primes the clock instead of counting a burst.
                productionStart = nil; productionAudio = 0
            }
            source = requestIndex
            if let start = productionStart {
                productionAudio += seconds
                if observe(audio: productionAudio, elapsed: instant-start) {
                    productionStart = instant; productionAudio = 0
                }
            } else { productionStart = instant; productionAudio = 0 }
        }
        end += seconds; updateDemand(); publish()
    }

    @discardableResult private func observe(audio: Double, elapsed: Double, complete: Bool = false) -> Bool {
        guard let policy, !closed, audio.isFinite, audio > 0,
              elapsed.isFinite, elapsed > 0,
              complete || elapsed >= policy.minimumObservationSeconds else { return false }
        let cost = elapsed/audio
        // Respond promptly to a slowdown; relax a larger cushion gradually.
        let alpha = observedCost.map { cost > $0 ? 0.65 : 0.2 } ?? 1
        observedCost = observedCost.map { $0 + alpha*(cost-$0) } ?? cost
        longestGap = max(elapsed, longestGap * 0.9); observations += 1
        let targets = policy.targets(cost: observedCost!, gap: longestGap)
        low = targets.low; high = targets.high; startup = targets.startup
        updateDemand()
        return true
    }

    package func completedUnit() {
        guard attached, !closed else { return }
        completed = end
        // Later sequences can arrive immediately after draining an admitted
        // batch. Their queued audio must not masquerade as faster generation.
        productionStart = nil; productionAudio = 0; source = nil
        publish()
    }
    private func updateDemand() {
        let ahead = max(0, end-position)
        if accepting && ahead >= high {
            accepting = false; state = .finishingBatch
        } else if !accepting && ahead <= low {
            accepting = true; state = .generating
            resumeProductionClock()
            let pending = waiters.values; waiters.removeAll()
            for waiter in pending { waiter.resume() }
        }
    }
    private func resumeProductionClock() {
        if let waitingSince, let start = productionStart { productionStart = start + max(0, now()-waitingSince) }
        waitingSince = nil
        if productionHasStarted && generationStart == nil { generationStart = now() }
    }

    package func waitForDemand() async throws {
        try Task.checkCancellation()
        guard !closed else { throw CancellationError() }
        if accepting { return }
        pauseGenerationClock()
        state = .waitingForPlayback
        if policy != nil, waitingSince == nil { waitingSince = now() }
        publish()
        let id = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                if Task.isCancelled || closed { continuation.resume(throwing: CancellationError()) }
                else if accepting { continuation.resume() }
                else { waiters[id] = continuation }
            }
        } onCancel: {
            Task { await self.cancelWaiter(id) }
        }
    }
    private func cancelWaiter(_ id: UUID) { waiters.removeValue(forKey: id)?.resume(throwing: CancellationError()) }

    package func finish(error: (any Error)? = nil) {
        guard !closed else { return }
        pauseGenerationClock()
        closed = true; accepting = false
        state = error.map { .failed($0.localizedDescription) } ?? .finished
        publish()
        for observer in observers.values { observer.finish() }; observers.removeAll()
        let pending = waiters.values; waiters.removeAll()
        for waiter in pending { waiter.resume(throwing: CancellationError()) }
    }
    private func pauseGenerationClock() {
        if let generationStart { generationElapsed += max(0,now()-generationStart) }
        generationStart = nil
    }
}
