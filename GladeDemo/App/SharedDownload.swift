/// Await a shared transfer without tying its lifetime to a synthesis request.
/// Cancellation stops an owned transfer and only detaches a borrowed waiter.
enum SharedDownload {
  static func wait(for task: Task<Void, Never>, owned: Bool) async throws {
    if Task.isCancelled {
      if owned { task.cancel() }
      throw CancellationError()
    }
    let completion = AsyncStream<Void> { continuation in
      let observer = Task {
        await task.value
        continuation.finish()
      }
      continuation.onTermination = { reason in
        observer.cancel()
        if case .cancelled = reason, owned { task.cancel() }
      }
    }
    for await _ in completion {}
    try Task.checkCancellation()
  }
}
