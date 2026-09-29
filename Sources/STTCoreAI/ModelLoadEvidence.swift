import Foundation

/// Process-local evidence only. A new load supersedes old evidence immediately;
/// a late completion cannot restore the result of a cancelled or replaced load.
struct ModelLoadEvidence<Key: Hashable & Sendable>: Sendable {
    private var entries: [Key: (generation: UUID, bookmark: Data?)] = [:]
    mutating func begin(_ key: Key) -> UUID {
        let generation = UUID()
        entries[key] = (generation, nil)
        return generation
    }
    mutating func complete(_ key: Key, generation: UUID, bookmark: Data) {
        guard entries[key]?.generation == generation else { return }
        entries[key]?.bookmark = bookmark
    }
    func bookmark(for key: Key) -> Data? { entries[key]?.bookmark }
    var keys: [Key] { entries.compactMap { $0.value.bookmark == nil ? nil : $0.key } }
    mutating func remove(where predicate: (Key) -> Bool) { entries = entries.filter { !predicate($0.key) } }
}
