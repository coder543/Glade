import XCTest

@testable import Glade

final class MOSSNanoTextTests: XCTestCase {
  private func tokenizer(lowercaseA: Bool = false) throws -> SentencePieceBPETokenizer {
    var pieces: [[String: Any]] = [
      ["text": "<unk>", "score": 0, "type": 2], ["text": "<s>", "score": 0, "type": 3],
      ["text": "</s>", "score": 0, "type": 3], ["text": "<pad>", "score": 0, "type": 3],
      ["text": "<user>", "score": 0, "type": 4],
    ]
    for value in ["▁", "a", "b", "c", "A", ".", "!"] {
      pieces.append(["text": value, "score": -1000, "type": 1])
    }
    pieces += [["text": "ab", "score": -10, "type": 1], ["text": "bc", "score": -5, "type": 1]]
    for value in 0..<256 {
      pieces.append(["text": String(format: "<0x%02X>", value), "score": 0, "type": 6])
    }
    var words = [UInt32](repeating: 0, count: 256)
    words[0] = 1024
    if lowercaseA {
      words[64] = 65 | 0x100 | (128 << 10)
      words[192] = 0x8000_0000
    }
    var map = Data()
    for value in [UInt32(1024)] + words {
      var little = value.littleEndian
      withUnsafeBytes(of: &little) { map.append(contentsOf: $0) }
    }
    map.append(contentsOf: lowercaseA ? [97, 0] : [0])
    let raw: [String: Any] = [
      "format": "sentencepiece-bpe-v1", "pieces": pieces, "charsmap": map.base64EncodedString(),
      "added_special_tokens": ["<unk>", "<s>", "</s>", "<pad>"],
    ]
    return try SentencePieceBPETokenizer(data: JSONSerialization.data(withJSONObject: raw))
  }
  func testRankedMergesAndWhitespaceNormalization() throws {
    let t = try tokenizer()
    XCTAssertEqual(try t.encode("  abc  "), [5, 6, 13])
    XCTAssertEqual(try t.encode("a   b"), [5, 6, 5, 7])
    XCTAssertEqual(try t.encode("   "), [])
  }
  func testCompiledNormalizationAndProtectedPieces() throws {
    let t = try tokenizer(lowercaseA: true)
    XCTAssertEqual(try t.encode("A"), try t.encode("a"))
    XCTAssertEqual(try t.encode("<user>"), [5, 4])
    XCTAssertEqual(try t.encode("a<s>b"), [5, 6, 1, 5, 7])
  }
  func testUnknownScalarsUseAllTheirUTF8Bytes() throws {
    let t = try tokenizer()
    XCTAssertEqual(try t.encode("🙂"), [5] + "🙂".utf8.map { 14 + Int($0) })
  }
  func testTokenPlanningPreservesTextAndTerminatesOnLongWhitespace() throws {
    let t = try tokenizer()
    let processor = MOSSNanoTextProcessor(tokenizer: t)
    let text = "abc. " + String(repeating: " ", count: 10000) + "abc! abc."
    let units = try processor.units(text, maximumTokens: 8)
    XCTAssertEqual(units.joined(), text)
    XCTAssertTrue(try units.allSatisfy { try t.encode($0).count <= 8 })
    XCTAssertTrue(units.allSatisfy { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })
    XCTAssertThrowsError(try processor.units("abc", maximumTokens: 0))
  }
  func testOversizedWordAfterWhitespaceDoesNotCreateSilentUnit() throws {
    let t = try tokenizer()
    let processor = MOSSNanoTextProcessor(tokenizer: t)
    let text =
      "abc. " + String(repeating: " ", count: 30) + String(repeating: "A", count: 30) + "   "
    let units = try processor.units(text, maximumTokens: 8)
    XCTAssertEqual(units.joined(), text)
    XCTAssertTrue(units.allSatisfy { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })
    XCTAssertTrue(try units.allSatisfy { try t.encode($0).count <= 8 })
    XCTAssertThrowsError(try processor.units("  ", maximumTokens: 8))
    XCTAssertThrowsError(try processor.units("      🙂", maximumTokens: 2))
  }
  func testSessionLanguageHintIsAcceptedAndUnsupportedControlsAreRejected() throws {
    let processor = MOSSNanoTextProcessor(tokenizer: try tokenizer())
    XCTAssertEqual(try processor.validate(TTSRequest(.text("abc"), language: .english)), "abc")
    XCTAssertEqual(try processor.validate(TTSRequest(.text("abc"), language: GladeLanguage(identifier: "fr")!)), "abc")
    XCTAssertThrowsError(try processor.validate(TTSRequest(.phonemes("abc"))))
    XCTAssertThrowsError(try processor.validate(TTSRequest(.text("abc"), voice: "unknown")))
    XCTAssertThrowsError(try processor.validate(TTSRequest(.text("abc"), speed: 2)))
  }
}
