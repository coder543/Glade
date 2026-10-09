import XCTest
@testable import Glade

final class MOSSPlanTests: XCTestCase {
    func testLimitsAndCacheAllocationIncludePrompt() throws {
        let policy = MOSSGenerationBudget.standard
        XCTAssertEqual(policy.maximumGeneratedPositions, 5000)
        XCTAssertEqual(policy.targetPositions - 34, 3750)
        XCTAssertEqual(try policy.cacheBytes(promptPositions: [1000,1300], generationLimits: [5000,4500]), 2*5888*147456)
        XCTAssertThrowsError(try MOSSGenerationBudget(maximumGeneratedPositions: 3750))
    }
    func testPartitionPreservesEveryCharacter() throws {
        let text = String(repeating: "Some words in a sentence.\n\nAnother sentence!  最后一段。结束。\n\n", count: 400)
        var plan = MOSSSynthesisPlan(texts: [text])
        let batch = try plan.nextBatch(maximumCount: 2)
        XCTAssertFalse(batch.isEmpty)
        XCTAssertGreaterThan(plan.pending.count, 1)
        XCTAssertEqual(plan.pending.sorted { $0.order.lexicographicallyPrecedes($1.order) }.map(\.text).joined(), text)
        XCTAssertTrue(batch.allSatisfy { $0.text.unicodeScalars.count <= plan.splitCharacters })
    }
    func testFailureDoesNotDiscardSuccessfulNeighbor() throws {
        var plan = MOSSSynthesisPlan(texts: [String(repeating: "First complete sentence with several words. ", count: 80),
                                           String(repeating: "Second complete sentence with several words. ", count: 80)])
        let first = plan.pending[0], second = plan.pending[1]
        try plan.record(first, generatedPositions: 1800, finished: true)
        try plan.record(second, generatedPositions: 5000, finished: false)
        XCTAssertEqual(plan.completed, [first])
        XCTAssertEqual(plan.pending.map(\.text).joined(), second.text)
        XCTAssertTrue(plan.pending.allSatisfy { $0.order[0] == 1 })
    }
    func testPathologicalFailureDoesNotTrainLengthEstimate() throws {
        var plan = MOSSSynthesisPlan(texts: [String(repeating: "A complete sentence with several words. ", count: 100)])
        let original = plan.targetCharacters
        try plan.record(plan.pending[0], generatedPositions: 5000, finished: false)
        for child in plan.pending { try plan.record(child, generatedPositions: 1000, finished: true) }
        XCTAssertEqual(plan.targetCharacters, original)
        XCTAssertTrue(plan.pending.isEmpty)
    }
    func testShortFailureCannotBecomeTruncatedSuccess() throws {
        var plan = MOSSSynthesisPlan(texts: ["Hello world."])
        for _ in 0..<2 { try plan.record(plan.pending[0], generatedPositions: 128, finished: false) }
        XCTAssertThrowsError(try plan.record(plan.pending[0], generatedPositions: 128, finished: false))
        XCTAssertTrue(plan.completed.isEmpty)
    }
    func testInitialEstimateAccountsForNumbersAndInitialisms() {
        let ordinary = MOSSSpeechEstimate(text: "The cat sat on the mat.")
        let expanded = MOSSSpeechEstimate(text: "The CPU ID is 123456789012.")
        XCTAssertGreaterThan(expanded.spokenWords, expanded.writtenWords * 2)
        XCTAssertGreaterThan(expanded.expectedPositions, ordinary.expectedPositions)
        XCTAssertGreaterThan(expanded.upperPositions, expanded.expectedPositions)
    }
    func testContinuousAdmissionExcludesActiveUnit() throws {
        var plan = MOSSSynthesisPlan(texts: ["The first sentence.", "Another one follows."])
        let first = try XCTUnwrap(plan.nextBatch(maximumCount: 1).first)
        let next = try plan.nextBatch(maximumCount: 1, excludingOrders: [first.order])
        XCTAssertEqual(next.first?.order, [1])
        XCTAssertEqual(plan.pending.count, 2)
    }
    func testLongInputSplitsWithoutLosingCharacters() throws {
        let text = String(repeating: "A carefully chosen word ", count: 900) + "."
        var plan = MOSSSynthesisPlan(texts: [text], budget: .standard)
        let batch = try plan.nextBatch(maximumCount: 64)
        XCTAssertGreaterThan(batch.count, 1)
        XCTAssertEqual(batch.map(\.text).joined(), text)
        XCTAssertTrue(batch.allSatisfy { MOSSSpeechEstimate(text: $0.text).expectedPositions <= MOSSGenerationBudget.standard.proactiveSplitPositions })
    }
    func testRetirementBoundDoesNotReserveDeadLanes() throws {
        let bytes = try MOSSGenerationBudget.standard.cacheBytes(promptPositions: [100,400], generationLimits: [5000,128])
        XCTAssertEqual(bytes, 5120 * 147456)
    }
    func testRecoveredPrefixKeepsTheExactUnspokenSuffixPending() throws {
        let prefix = "A complete first sentence.  \n"
        let suffix = "The rest still needs to be spoken."
        var plan = MOSSSynthesisPlan(texts: [prefix + suffix, "A separate request."])
        let saved = try plan.recordRecovered(plan.pending[0], sourceEndUTF16: prefix.utf16.count, retainedPositions: 100)
        XCTAssertEqual(saved.text, prefix)
        XCTAssertEqual(plan.completed.map(\.text), [prefix])
        XCTAssertEqual(plan.pending.map(\.text), [suffix, "A separate request."])
        XCTAssertEqual(saved.order, [0,0])
        XCTAssertEqual(plan.pending[0].order, [0,1])
    }
    func testNativeNormalizationFixtures() throws {
        struct Example: Decodable { let text, normalized: String }
        let url = try XCTUnwrap(Bundle.module.url(forResource: "normalization", withExtension: "json", subdirectory: "MOSS")
            ?? Bundle.module.url(forResource: "normalization", withExtension: "json"))
        let examples = try JSONDecoder().decode([Example].self, from: Data(contentsOf: url))
        for example in examples { XCTAssertEqual(try MOSSTextNormalization.normalize(example.text), example.normalized, example.text) }
    }
}
