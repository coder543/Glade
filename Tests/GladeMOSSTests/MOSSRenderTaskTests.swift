import Testing
@testable import GladeMOSS

struct MOSSRenderTaskTests {
    private enum Failure: Error { case codec }

    @Test func completedValueAndFailureArePreserved() async throws {
        let success = MOSSRenderTask { 42 }
        await success.wait()
        #expect(try success.completedValue() == 42)
        let failure = MOSSRenderTask<Int> { throw Failure.codec }
        await failure.wait()
        #expect(throws: Failure.self) { try failure.completedValue() }
    }

    @Test func cancellationJoinsTheRunningWorker() async throws {
        let (started, signal) = AsyncStream<Void>.makeStream()
        let worker = MOSSRenderTask<Int> {
            signal.yield()
            defer { signal.finish() }
            try await Task.sleep(for: .seconds(10))
            return 7
        }
        var events = started.makeAsyncIterator()
        await events.next()
        #expect(try worker.completedValue() == nil)
        await worker.cancelAndWait()
        #expect(throws: CancellationError.self) { try worker.completedValue() }
        #expect(await events.next() == nil)
    }
}
