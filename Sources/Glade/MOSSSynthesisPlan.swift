import Foundation

/// Limits are generation positions; all 32 audio codebooks share a position.
/// The input prompt is additional and must be included in cache allocation.
public struct MOSSGenerationBudget: Codable, Sendable, Equatable {
    public let maximumGeneratedPositions: Int
    public let targetSpeechSeconds: Double
    public static let standard = try! MOSSGenerationBudget()
    public init(maximumGeneratedPositions: Int = 5000, targetSpeechSeconds: Double = 300) throws {
        guard (128...40000).contains(maximumGeneratedPositions), targetSpeechSeconds.isFinite,
              targetSpeechSeconds > 0, targetSpeechSeconds * 12.5 + 34 < Double(maximumGeneratedPositions) else {
            throw TTSError.invalidRequest("The speech target must leave headroom below the generation limit.")
        }
        self.maximumGeneratedPositions = maximumGeneratedPositions; self.targetSpeechSeconds = targetSpeechSeconds
    }
    public var targetPositions: Int { Int(ceil(targetSpeechSeconds * 12.5)) + 34 }
    public var proactiveSplitPositions: Int { min(Int(Double(maximumGeneratedPositions) * 0.9), Int(ceil(Double(targetPositions) * 1.2))) }
    public func limit(for text: String) -> Int {
        let estimate = MOSSSpeechEstimate(text: text)
        return min(maximumGeneratedPositions, max(128, 25 * estimate.spokenWords))
    }

    /// Upper bound for FP16 Qwen3 KV storage; includes rectangular batch padding.
    public func cacheBytes(promptPositions: [Int], generationLimits: [Int], bytesPerPosition: Int = 147456) throws -> Int {
        guard !promptPositions.isEmpty, promptPositions.count == generationLimits.count,
              promptPositions.allSatisfy({ (1...40960).contains($0) }),
              generationLimits.allSatisfy({ (1...maximumGeneratedPositions).contains($0) }),
              bytesPerPosition > 0 else { throw TTSError.invalidRequest("Invalid MOSS cache allocation") }
        // A finished lane is removed immediately. Evaluate the upper envelope
        // before each retirement, rather than reserving dead lanes indefinitely.
        var maximum = 0
        for time in Set(generationLimits) {
            let alive = generationLimits.indices.filter { generationLimits[$0] >= time }
            let length = alive.map { promptPositions[$0] }.max()! + time
            let product = ((length + 255) / 256 * 256).multipliedReportingOverflow(by: alive.count)
            let bytes = product.partialValue.multipliedReportingOverflow(by: bytesPerPosition)
            guard !product.overflow, !bytes.overflow else { throw TTSError.invalidRequest("MOSS cache size overflow") }
            maximum = max(maximum, bytes.partialValue)
        }
        return maximum
    }
}

public struct MOSSTextUnit: Sendable, Equatable {
    public let order: [Int]
    public let text: String
    public fileprivate(set) var retries = 0
    fileprivate var recovery: UUID?
}

/// Adaptive, source-preserving text units. Completed units are never regenerated
/// to recover a failed neighbor. Estimates update only from completed speech.
public struct MOSSSynthesisPlan: Sendable {
    public let budget: MOSSGenerationBudget
    public private(set) var pending: [MOSSTextUnit]
    public private(set) var completed: [MOSSTextUnit] = []
    public private(set) var targetCharacters: Int
    public private(set) var splitCharacters: Int
    private var longestSafeSuccess = 0
    private struct Observation: Sendable { let characters, positions: Int; let strong: Bool }
    private struct Recovery: Sendable { let characters, limit: Int; var pending = 1; var positions = 0 }
    private var observations: [Observation] = []
    private var recoveries: [UUID: Recovery] = [:]

    public init(texts: [String], budget: MOSSGenerationBudget = .standard) {
        self.budget = budget
        pending = texts.enumerated().compactMap { index, text in
            text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : MOSSTextUnit(order: [index], text: text)
        }
        targetCharacters = Int(Double(budget.targetPositions) / 0.75)
        splitCharacters = Int(Double(budget.proactiveSplitPositions) / 0.75)
    }

    public mutating func nextBatch(maximumCount: Int, excludingOrders: Set<[Int]> = []) throws -> [MOSSTextUnit] {
        guard maximumCount > 0 else { throw TTSError.invalidRequest("Batch size must be positive") }
        while true {
            let available = pending.filter { !excludingOrders.contains($0.order) }
                .sorted { $0.order.lexicographicallyPrecedes($1.order) }
            guard !available.isEmpty else { return [] }
            let batch = Array(available.prefix(maximumCount))
            var changed = false
            for unit in batch {
                let estimate = MOSSSpeechEstimate(text: unit.text)
                let length = unit.text.unicodeScalars.count
                guard length > splitCharacters || estimate.expectedPositions > budget.proactiveSplitPositions
                    || estimate.upperPositions > Int(Double(budget.maximumGeneratedPositions) * 0.9) else { continue }
                let count = max(2, (length + splitCharacters - 1) / splitCharacters,
                                Int(ceil(Double(estimate.expectedPositions) / Double(budget.targetPositions))))
                try replace(unit, with: Self.partition(unit.text, count: count)); changed = true
            }
            if !changed { return batch }
        }
    }

    public mutating func split(_ unit: MOSSTextUnit) throws { try replace(unit, with: Self.partition(unit.text, count: 2)) }

    public mutating func record(_ unit: MOSSTextUnit, generatedPositions: Int, finished: Bool) throws {
        guard let index = pending.firstIndex(where: { $0.order == unit.order }), generatedPositions > 0,
              generatedPositions <= budget.limit(for: unit.text) else { throw TTSError.invalidRequest("Invalid MOSS generation result") }
        if !finished {
            if budget.limit(for: unit.text) < budget.maximumGeneratedPositions {
                pending[index].retries += 1
                guard pending[index].retries <= 2 else { throw TTSError.invalidRequest("MOSS repeatedly exhausted the short-input budget.") }
                return
            }
            if pending[index].recovery == nil {
                let id = UUID(); pending[index].recovery = id
                recoveries[id] = Recovery(characters: unit.text.unicodeScalars.count, limit: budget.limit(for: unit.text))
            }
            try split(pending[index]); return
        }
        finish(index, generatedPositions: generatedPositions)
    }

    /// Commit only the aligned source prefix; the original suffix remains a
    /// pending unit and is never inferred from generated text.
    public mutating func recordRecovered(_ unit: MOSSTextUnit, sourceEndUTF16: Int,
                                         retainedPositions: Int) throws -> MOSSTextUnit {
        let source = unit.text as NSString
        guard sourceEndUTF16 > 0, sourceEndUTF16 <= source.length,
              Range(NSRange(location: 0, length: sourceEndUTF16), in: unit.text) != nil,
              (1...budget.maximumGeneratedPositions).contains(retainedPositions),
              let index = pending.firstIndex(where: { $0.order == unit.order }) else {
            throw TTSError.invalidRequest("Invalid recovered MOSS prefix")
        }
        if sourceEndUTF16 < source.length {
            try replace(unit, with: [source.substring(to: sourceEndUTF16), source.substring(from: sourceEndUTF16)])
        }
        let retained = pending[index]
        finish(index, generatedPositions: retainedPositions)
        return retained
    }

    private mutating func finish(_ index: Int, generatedPositions: Int) {
        let unit = pending[index]
        let completedUnit = pending.remove(at: index); completed.append(completedUnit)
        if generatedPositions < budget.proactiveSplitPositions { longestSafeSuccess = max(longestSafeSuccess, unit.text.unicodeScalars.count) }
        if let id = completedUnit.recovery, var recovery = recoveries[id] {
            recovery.positions += generatedPositions; recovery.pending -= 1
            recoveries[id] = recovery
            if recovery.pending == 0 {
                if recovery.positions >= recovery.limit { observe(characters: recovery.characters, positions: recovery.positions, strong: true) }
                recoveries.removeValue(forKey: id)
            }
        } else { observe(characters: unit.text.unicodeScalars.count, positions: generatedPositions, strong: false) }
    }

    private mutating func replace(_ unit: MOSSTextUnit, with parts: [String]) throws {
        guard parts.count > 1, parts.joined() == unit.text,
              let index = pending.firstIndex(where: { $0.order == unit.order }) else {
            throw TTSError.invalidRequest("MOSS cannot split this unit at a paragraph or sentence boundary.")
        }
        if let id = unit.recovery { recoveries[id]!.pending += parts.count - 1 }
        pending.replaceSubrange(index...index, with: parts.enumerated().map {
            MOSSTextUnit(order: unit.order + [$0.offset], text: $0.element, recovery: unit.recovery)
        })
    }

    private mutating func observe(characters: Int, positions: Int, strong: Bool) {
        guard characters > 0, positions > 0, strong || positions >= 1000 else { return }
        observations.append(Observation(characters: characters, positions: positions, strong: strong))
        observations = Array(observations.suffix(24))
        if !observations.contains(where: \.strong) {
            guard observations.count >= 3, observations.map(\.positions).max()! >= min(5000, max(1000, budget.targetPositions / 3)) else { return }
        }
        let longest = observations.map(\.characters).max()!
        let nearby = Array(observations.filter { $0.characters * 2 >= longest }.suffix(5))
        guard nearby.count >= 2 || nearby.contains(where: \.strong) else { return }
        let ratios = nearby.map { Double($0.positions) / Double($0.characters) }.sorted()
        let ratio = ratios[ratios.count / 2]
        targetCharacters = max(1, Int(Double(budget.targetPositions) / ratio))
        splitCharacters = max(targetCharacters, longestSafeSuccess, Int(Double(budget.proactiveSplitPositions) / ratio))
    }

    static func partition(_ text: String, count: Int, excluding protected:[NSRange] = []) throws -> [String] {
        let string = text as NSString, length = string.length
        func boundaries(_ pattern: String) throws -> [Int] {
            try NSRegularExpression(pattern: pattern).matches(in: text, range: NSRange(location: 0, length: length))
                .map { $0.range.location + $0.range.length }.filter { boundary in
                    boundary > 0 && boundary < length && !protected.contains { $0.location < boundary && boundary < NSMaxRange($0) }
                }
        }
        let paragraphs = try boundaries(#"\n[ \t]*\n+"#)
        let sentences = try boundaries(#"[.!?。！？]["'”’)]*(?:\s+|(?=[\u3400-\u9fff]))"#)
        let clauses = try boundaries(#"[,;:][ \t]+"#)
        let words = try boundaries(#"\s+"#)
        let preferred = paragraphs.count >= count - 1 ? paragraphs : paragraphs + sentences
        let candidates = Array(Set(preferred.count >= count - 1 ? preferred
                                  : (preferred + clauses).count >= count - 1 ? preferred + clauses : preferred + clauses + words)).sorted()
        guard !candidates.isEmpty else { return [text] }
        var cuts: [Int] = []
        for i in 1..<count {
            let remaining = candidates.filter { $0 > (cuts.last ?? 0) }
            guard let best = remaining.min(by: { abs(Double($0) - Double(length * i) / Double(count)) < abs(Double($1) - Double(length * i) / Double(count)) }) else { break }
            cuts.append(best)
        }
        let offsets = [0] + cuts + [length]
        return zip(offsets, offsets.dropFirst()).map { string.substring(with: NSRange(location: $0, length: $1 - $0)) }
    }
}
