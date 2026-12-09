import Foundation

/// Shared busy-guard primitive for runtime actors. Replaces the repeated
/// `guard !busy else { throw … }; busy = true; defer { busy = false }`
/// triple: callers keep their own `defer` (exit paths differ per type)
/// and pass the error their family throws.
package func requireIdle(_ busy: inout Bool, _ error: @autoclosure () -> Error) throws {
  guard !busy else { throw error() }
  busy = true
}
