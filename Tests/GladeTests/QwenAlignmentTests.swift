import Foundation
import Testing

@testable import Glade

@Test func qwenDisplayUnitsKeepPunctuationWithoutChangingAlignmentInput() {
  #expect(
    QwenAlignmentText.displayWords("“Hello,” well-known friend! 你好。") == [
      "“Hello,”", "well-known", "friend!", "你", "好。",
    ])
  #expect(
    QwenAlignmentText.words("“Hello,” well-known friend! 你好。") == [
      "Hello", "wellknown", "friend", "你", "好",
    ])
}

@Test func qwenTokenizerMatchesIndependentUnicodeAndContractionFixtures() throws {
  struct Fixture: Decodable {
    struct Case: Decodable {
      let text: String
      let ids: [Int]
    }
    let cases: [Case]
  }
  let url = try #require(Bundle.module.url(forResource: "QwenTokenizer", withExtension: "json"))
  let data = try Data(contentsOf: url)
  let tokenizer = try ByteLevelBPETokenizer(
    data: data, pattern: ByteLevelBPETokenizer.qwenPattern)
  for sample in try JSONDecoder().decode(Fixture.self, from: data).cases {
    #expect(try tokenizer.encode(sample.text) == sample.ids)
  }
}

@Test func qwenWordsPreserveSourcePunctuationAndCJKConventions() {
  #expect(
    QwenAlignmentText.words("Hello, world! Don't split-here. 你好") == [
      "Hello", "world", "Don't", "splithere", "你", "好",
    ])
  // The source removes combining marks before its BPE normalizer runs.
  #expect(QwenAlignmentText.words("café cafe\u{301}") == ["café", "cafe"])
  #expect(QwenAlignmentText.words(" ... \n ").isEmpty)
}

@Test func qwenTimestampRepairRetainsTiesAndUsesSourceInterpolation() {
  #expect(QwenAlignmentText.repairedMilliseconds([]).isEmpty)
  #expect(QwenAlignmentText.repairedMilliseconds([0, 80, 80, 160]) == [0, 80, 80, 160])
  #expect(QwenAlignmentText.repairedMilliseconds([0, 400, 80, 160]) == [0, 0, 80, 160])
  #expect(
    QwenAlignmentText.repairedMilliseconds([0, 900, 800, 700, 400, 480, 560, 640]) == [
      0, 100, 200, 300, 400, 480, 560, 640,
    ])
  #expect(QwenAlignmentText.repairedMilliseconds([900, 800, 0, 80, 160]) == [0, 0, 0, 80, 160])
}
