import Foundation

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
    public var secondsAhead: Double { max(0, bufferedRange.upperBound-playbackSeconds) }
}

/// Demand controller for one synthesis request. Clients promptly accept/store
/// audio callbacks, report the player's position separately, and observe status
/// through an AsyncSequence. The controller never polls a playback clock.
public actor TTSPlaybackBuffer {
    public let lowWaterSeconds, highWaterSeconds: Double
    private var end = 0.0, completed = 0.0, position = 0.0
    private var accepting = true, attached = false, closed = false
    private var state = TTSBufferStatus.State.idle
    private var observers: [UUID: AsyncStream<TTSBufferStatus>.Continuation] = [:]
    private var waiters: [UUID: CheckedContinuation<Void, any Error>] = [:]

    public init(lowWaterSeconds: Double = 60, highWaterSeconds: Double = 300) throws {
        guard lowWaterSeconds.isFinite, highWaterSeconds.isFinite,
              lowWaterSeconds >= 0, highWaterSeconds > lowWaterSeconds else {
            throw TTSError.invalidRequest("Invalid playback buffer watermarks")
        }
        self.lowWaterSeconds = lowWaterSeconds; self.highWaterSeconds = highWaterSeconds
    }

    public var status: TTSBufferStatus {
        TTSBufferStatus(bufferedRange: 0..<end, completedThroughSeconds: completed,
                         playbackSeconds: position, state: state)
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
    package func receivedAudio(seconds: Double) {
        guard attached, !closed else { return }
        end += seconds; updateDemand(); publish()
    }
    package func completedUnit() { guard attached, !closed else { return }; completed = end; publish() }
    private func updateDemand() {
        let ahead = max(0, end-position)
        if accepting && ahead >= highWaterSeconds {
            accepting = false; state = .finishingBatch
        } else if !accepting && ahead <= lowWaterSeconds {
            accepting = true; state = .generating
            let pending = waiters.values; waiters.removeAll()
            for waiter in pending { waiter.resume() }
        }
    }

    package func waitForDemand() async throws {
        try Task.checkCancellation()
        guard !closed else { throw CancellationError() }
        if accepting { return }
        state = .waitingForPlayback; publish()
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
        closed = true; accepting = false
        state = error.map { .failed($0.localizedDescription) } ?? .finished
        publish()
        for observer in observers.values { observer.finish() }; observers.removeAll()
        let pending = waiters.values; waiters.removeAll()
        for waiter in pending { waiter.resume(throwing: CancellationError()) }
    }
}
