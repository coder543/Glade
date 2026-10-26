/// Keeps calls to one prepared encoder stage from overlapping across chunks.
/// Core AI supports concurrent inference, but GPU-preferred Bark controls can
/// return another invocation's output when the same stage runs concurrently.
/// Separate stages retain their independent lanes and can still overlap.
actor ParakeetExecutionLane {
  private var busy = false
  private var waiters: [CheckedContinuation<Void, Never>] = []

  func perform<Value: Sendable>(
    _ operation: @Sendable () async throws -> Value
  ) async throws -> Value {
    if busy {
      await withCheckedContinuation { waiters.append($0) }
    } else {
      busy = true
    }
    defer {
      if waiters.isEmpty {
        busy = false
      } else {
        waiters.removeFirst().resume()
      }
    }
    // A cancelled waiter still joins its predecessor before releasing the lane.
    // Cancellation of an active call must not admit another call prematurely.
    try Task.checkCancellation()
    return try await operation()
  }
}
