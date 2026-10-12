import Testing

@testable import Glade

@Test func cohereDecodesMultibyteFallbackBetweenVocabularyPieces() {
  #expect(
    CohereText.decode([
      "<|startoftranscript|>", "▁阳光", "<0xE7>", "<0xA9>", "<0xBF>", "过", "<0xE6>", "<0xA0>",
      "<0x91>", "林", "<|endoftext|>",
    ]) == "阳光穿过树林")
  #expect(
    CohereText.decode(["▁caf", "<0xC3>", "<0xA9>", "▁au", "▁lait", "<pad>"]) == "café au lait")
}

@Test func cohereRetainsReadableTextAndHandlesIncompleteByteFallback() {
  #expect(CohereText.decode(["▁Hello", ",", "▁world", "!"]) == "Hello, world!")
  #expect(CohereText.decode(["<0xE7>", "<0xA9>"]) == "�")
}
