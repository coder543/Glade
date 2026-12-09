import Darwin
import Foundation

/// Lifetime owner for a read-only file mapping handed to MLX's
/// pointer-backed initializer. That initializer can silently copy if
/// Metal cannot wrap the mapping, invoking its finalizer during
/// construction rather than at array destruction; `isReleased` lets
/// callers detect the copy and fail loudly instead of silently keeping
/// both the mapping and an eager copy.
package final class MappingLifetime: @unchecked Sendable {
  private let lock = NSLock()
  private let pointer: UnsafeMutableRawPointer
  private let length: Int
  private var released = false

  package init(pointer: UnsafeMutableRawPointer, length: Int) {
    self.pointer = pointer
    self.length = length
  }

  package var isReleased: Bool { lock.withLock { released } }

  package func release() {
    lock.withLock {
      guard !released else { return }
      released = true
      _ = munmap(pointer, length)
    }
  }

  deinit { release() }
}
