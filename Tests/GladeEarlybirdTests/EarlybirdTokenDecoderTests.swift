import Foundation
import Glade
import Testing

struct EarlybirdTokenDecoderTests {
  private func decoder() throws -> EarlybirdTokenDecoder {
    let pieces = ["<unk>", "<s>", "</s>", "▁Hello", ",", "▁world", "<0xC3>", "<0xA9>", "▁"]
    return try EarlybirdTokenDecoder(
      data: JSONEncoder().encode(pieces), vocabularySize: pieces.count)
  }

  @Test func punctuationAndSpecialTokens() throws {
    let d = try decoder()
    #expect(d.decode([1, 3, 4, 5, 2]) == "Hello, world")
    #expect(d.decode([]) == "")
  }

  @Test func byteFallbackAssemblesUnicodeBeforeDecoding() throws {
    let d = try decoder()
    #expect(d.decode([8, 6, 7]) == "é")
    #expect(d.decode([6, 6]) == "��")
    #expect(d.decode([6, 3]) == "� Hello")
  }

  @Test func wordConfidenceIncludesAttachedPunctuation() throws {
    let d = try decoder()
    let words = d.words([3, 4, 5], probabilities: [0.9, 0.8, 0.7])
    #expect(words.count == 2)
    #expect(words[0].text == "Hello,")
    #expect(abs(words[0].confidence - 0.72) < 1e-6)
    #expect(words[1].text == "world")
    #expect(d.words([], probabilities: []).isEmpty)
  }

  @Test func rejectsSparseVocabulary() throws {
    let object: [String: Any] = ["model": ["type": "BPE", "vocab": ["a": 2]], "added_tokens": []]
    #expect(throws: (any Error).self) {
      try EarlybirdTokenDecoder(
        data: JSONSerialization.data(withJSONObject: object), vocabularySize: 1)
    }
  }

  @Test func canonicallyEquivalentVocabularyEntriesKeepTheirIDs() throws {
    let pieces = ["<unk>", "<s>", "</s>", "▁é", "▁e\u{301}"]
    let d = try EarlybirdTokenDecoder(
      data: JSONEncoder().encode(pieces), vocabularySize: pieces.count)
    #expect(Array(d.decode([3]).utf8) == Array("é".utf8))
    #expect(Array(d.decode([4]).utf8) == Array("e\u{301}".utf8))
  }
}
