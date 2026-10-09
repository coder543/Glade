import Foundation
import Synchronization

/// One codec operation in flight. The generator checks completion between real
/// decode steps and awaits the worker when it needs backpressure or cancellation.
final class MOSSRenderTask<Value: Sendable>: Sendable {
    private final class Storage: Sendable {
        let result = Mutex<Result<Value, any Error>?>(nil)
    }
    private let storage: Storage
    private let task: Task<Void, Never>

    init(operation: @escaping @Sendable () async throws -> Value) {
        let storage = Storage(); self.storage = storage
        task = Task.detached {
            let completed: Result<Value, any Error>
            do { completed = .success(try await operation()) }
            catch { completed = .failure(error) }
            storage.result.withLock { $0 = completed }
        }
    }

    func completedValue() throws -> Value? { try storage.result.withLock { $0 }?.get() }
    func wait() async { await task.value }
    func cancelAndWait() async { task.cancel(); await task.value }
}
