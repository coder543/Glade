import Testing
@testable import Glade

struct TTSPlaybackBufferTests {
    @Test func watermarkHysteresisAndSeekingDoNotRestartAtEveryAudioUpdate() async throws {
        let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 3, highWaterSeconds: 10)
        try await buffer.attach()
        await buffer.receivedAudio(seconds: 9.5)
        #expect(await buffer.canAdmit)
        await buffer.receivedAudio(seconds: 0.5)
        #expect(!(await buffer.canAdmit))
        try await buffer.updatePlaybackPosition(seconds: 6.99)
        #expect(!(await buffer.canAdmit))
        try await buffer.updatePlaybackPosition(seconds: 7)
        #expect(await buffer.canAdmit)
        try await buffer.updatePlaybackPosition(seconds: 0)
        #expect(!(await buffer.canAdmit))
        try await buffer.updatePlaybackPosition(seconds: 100)
        #expect(await buffer.canAdmit)
        #expect(await buffer.status.secondsAhead == 0)
        await buffer.finish()
    }
    @Test func finishedBufferRejectsReuseAndIgnoresStaleAccounting() async throws {
        let buffer = try TTSPlaybackBuffer()
        try await buffer.attach(); await buffer.receivedAudio(seconds: 4)
        await buffer.completedUnit(); await buffer.finish()
        await #expect(throws: TTSError.self) { try await buffer.attach() }
        await buffer.receivedAudio(seconds: 99); await buffer.completedUnit()
        await buffer.finish(error: CancellationError())
        #expect(await buffer.status.bufferedRange == 0..<4)
        #expect(await buffer.status.state == .finished)
    }
    @Test func multipleObserversFinishAndLateObserverReceivesFinalStatus() async throws {
        let buffer = try TTSPlaybackBuffer()
        let first = await buffer.updates(), second = await buffer.updates()
        try await buffer.attach(); await buffer.receivedAudio(seconds: 2)
        await buffer.completedUnit(); await buffer.finish()
        for events in [first, second, await buffer.updates()] {
            var statuses: [TTSBufferStatus] = []
            for await status in events { statuses.append(status) }
            #expect(statuses.last?.state == .finished)
            #expect(statuses.last?.completedThroughSeconds == 2)
        }
    }
    @Test func invalidPlaybackPositionsAndWatermarksAreRejected() async throws {
        for seconds in [Double.nan, .infinity, -1] {
            #expect(throws: TTSError.self) { try TTSPlaybackBuffer(lowWaterSeconds: seconds, highWaterSeconds: 10) }
            let buffer = try TTSPlaybackBuffer()
            await #expect(throws: TTSError.self) { try await buffer.updatePlaybackPosition(seconds: seconds) }
        }
        #expect(throws: TTSError.self) { try TTSPlaybackBuffer(lowWaterSeconds: 2, highWaterSeconds: 2) }
    }
    @Test func drainsThenWaitsUntilPlaybackCrossesTheLowWatermark() async throws {
        let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 3, highWaterSeconds: 10)
        try await buffer.attach()
        await buffer.receivedAudio(seconds: 10)
        #expect(!(await buffer.canAdmit))
        #expect(await buffer.status.state == .finishingBatch)
        #expect(await buffer.status.completedThroughSeconds == 0)
        await buffer.completedUnit()
        let events = await buffer.updates()
        let waiter = Task { try await buffer.waitForDemand() }
        for await status in events { if status.state == .waitingForPlayback { break } }
        try await buffer.updatePlaybackPosition(seconds: 5)
        #expect(!(await buffer.canAdmit))
        try await buffer.updatePlaybackPosition(seconds: 8)
        try await waiter.value
        #expect(await buffer.canAdmit)
        #expect(await buffer.status.bufferedRange == 0..<10)
        #expect(await buffer.status.completedThroughSeconds == 10)
        await buffer.finish()
    }

    @Test func cancellationUnblocksDemandWaitWithoutPolling() async throws {
        let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 1, highWaterSeconds: 2)
        try await buffer.attach(); await buffer.receivedAudio(seconds: 2)
        let events = await buffer.updates()
        let waiter = Task { try await buffer.waitForDemand() }
        for await status in events { if status.state == .waitingForPlayback { break } }
        waiter.cancel()
        await #expect(throws: CancellationError.self) { try await waiter.value }
        await buffer.finish()
    }

    @Test func finishedBufferRetainsItsSeekRange() async throws {
        let buffer = try TTSPlaybackBuffer()
        try await buffer.attach(); await buffer.receivedAudio(seconds: 12)
        await buffer.completedUnit(); await buffer.finish()
        try await buffer.updatePlaybackPosition(seconds: 4)
        #expect(await buffer.status.state == .finished)
        #expect(await buffer.status.bufferedRange == 0..<12)
        #expect(!(await buffer.canAdmit))
    }
}
