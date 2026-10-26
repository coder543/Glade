import Testing

@testable import Glade

private actor EncoderActivity {
  var active = 0
  var peak = 0
  var calls = 0
  func begin() {
    active += 1
    calls += 1
    peak = max(peak, active)
  }
  func end() { active -= 1 }
}

private actor EncoderSignal {
  private var opened = false
  private var waiters: [CheckedContinuation<Void, Never>] = []
  func wait() async {
    if !opened { await withCheckedContinuation { waiters.append($0) } }
  }
  func open() {
    opened = true
    for waiter in waiters { waiter.resume() }
    waiters.removeAll()
  }
}

@Test func parakeetExecutionLanePreventsReentryAcrossSuspendingCalls() async throws {
  let lane = ParakeetExecutionLane()
  let activity = EncoderActivity()
  try await withThrowingTaskGroup(of: Void.self) { group in
    for _ in 0..<32 {
      group.addTask {
        try await lane.perform {
          await activity.begin()
          for _ in 0..<16 { await Task.yield() }
          await activity.end()
        }
      }
    }
    try await group.waitForAll()
  }
  #expect(await activity.peak == 1)
  #expect(await activity.calls == 32)
  #expect(await activity.active == 0)
}

@Test func parakeetExecutionLanesAllowDifferentStagesToOverlap() async throws {
  let started = EncoderSignal()
  let release = EncoderSignal()
  let first = ParakeetExecutionLane()
  let second = ParakeetExecutionLane()
  let pending = Task {
    try await first.perform {
      await started.open()
      await release.wait()
    }
  }
  await started.wait()
  #expect(try await second.perform { 42 } == 42)
  await release.open()
  try await pending.value
}

@Test func parakeetExecutionLaneJoinsCancelledWorkAndHandsOffAfterErrors() async throws {
  let lane = ParakeetExecutionLane()
  let started = EncoderSignal()
  let release = EncoderSignal()
  let activity = EncoderActivity()
  let first = Task {
    try await lane.perform {
      await started.open()
      await release.wait()
      throw GraniteError.nonfiniteOutput
    }
  }
  await started.wait()
  first.cancel()
  let cancelled = Task {
    try await lane.perform { await activity.begin() }
  }
  cancelled.cancel()
  // The cancelled active operation is still suspended and owns the lane.
  let next = Task {
    try await lane.perform {
      await activity.begin()
      return 42
    }
  }
  for _ in 0..<16 { await Task.yield() }
  #expect(await activity.calls == 0)
  await release.open()
  do {
    try await first.value
    Issue.record("Expected the first operation to throw")
  } catch GraniteError.nonfiniteOutput {} catch { throw error }
  do {
    try await cancelled.value
    Issue.record("Expected cancellation before the operation ran")
  } catch is CancellationError {} catch { throw error }
  #expect(try await next.value == 42)
  #expect(await activity.calls == 1)
}
