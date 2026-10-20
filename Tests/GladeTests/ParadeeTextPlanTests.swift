import Foundation
import Testing

@testable import Glade

private func paradeePlanningTokens(_ input: String) throws -> [ParadeeTextPlan.Token] {
  let string = input as NSString
  let expression = try NSRegularExpression(pattern: #"\S+"#)
  let words = expression.matches(in: input, range: NSRange(location: 0, length: string.length))
  return words.enumerated().map { index, word in
    let end = NSMaxRange(word.range)
    let next = index + 1 < words.count ? words[index + 1].range.location : string.length
    return .init(
      phonemes: string.substring(with: word.range),
      whitespace: string.substring(with: NSRange(location: end, length: next - end)),
      sourceRangeUTF16: word.range.location..<end)
  }
}

@Test func paradeePlanningPhonemizesEverySentenceIndependentlyWithoutLosingWhitespace() throws {
  let text = "  First.  Second!\tThird? \nLast…\n\nTail  "
  var calls: [String] = []
  let result = try ParadeeTextPlan.plan(text, capacity: 510) { input in
    calls.append(input)
    return try paradeePlanningTokens(input)
  }
  #expect(calls == ["First.", "Second!", "Third?", "Last…", "Tail"])
  #expect(result.map(\.phonemes) == calls)
  #expect(result.map(\.text).joined() == text)
}

@Test func paradeePlanningUsesOnlyTheReleasedSentenceDelimiters() throws {
  let text = "One,two;three:four—five.6!7?8…9\nNext line"
  var calls: [String] = []
  let result = try ParadeeTextPlan.plan(text, capacity: 510) {
    calls.append($0)
    return try paradeePlanningTokens($0)
  }
  #expect(calls == ["One,two;three:four—five.6!7?8…9", "Next line"])
  #expect(result.map(\.text).joined() == text)
}

@Test func paradeePlanningBoundsAnOversizedSentenceAfterItsSingleG2PPass() throws {
  let text = "alpha beta gamma delta"
  var calls = 0
  let result = try ParadeeTextPlan.plan(text, capacity: 11) {
    calls += 1
    return try paradeePlanningTokens($0)
  }
  #expect(calls == 1)
  #expect(result.map(\.phonemes) == ["alpha beta", "gamma delta"])
  #expect(result.map(\.text) == ["alpha beta", " gamma delta"])
  #expect(result.map(\.text).joined() == text)
}

@Test func paradeePlanningKeepsTheFull510PhonemeBudgetAndHardCutsOnlyWhenNecessary() throws {
  for count in [510, 511, 1031] {
    let text = String(repeating: "a", count: count)
    let result = try ParadeeTextPlan.plan(text, capacity: 510, phonemize: paradeePlanningTokens)
    #expect(result.map(\.phonemes).joined() == text)
    #expect(result.map(\.text).joined() == text)
    #expect(result.allSatisfy { $0.phonemes.unicodeScalars.count <= 510 })
    #expect(result.count == (count + 509) / 510)
  }
}

@Test func paradeePlanningHardCutsRetainEveryOriginalUnicodeGraphemeExactlyOnce() throws {
  let text = String(repeating: "é🙂a\u{301}", count: 8)
  let phonemes = String(repeating: "a\u{301}", count: 30)
  let result = try ParadeeTextPlan.plan(text, capacity: 7) { input in
    [.init(phonemes: phonemes, whitespace: "", sourceRangeUTF16: 0..<input.utf16.count)]
  }
  #expect(result.map(\.text).joined() == text)
  #expect(result.map(\.phonemes).joined() == phonemes)
  #expect(result.allSatisfy { $0.phonemes.unicodeScalars.count <= 7 })
  let sourceCharacters = Array(text)
  var consumed = 0
  for part in result {
    #expect(Array(part.text) == Array(sourceCharacters.dropFirst(consumed).prefix(part.text.count)))
    consumed += part.text.count
  }
  #expect(consumed == text.count)
}

@Test func paradeePlanningKeepsAnnotationsInSourceWhileUsingTheirResolvedPronunciation() throws {
  let text = " Read [gently](0.5) now. "
  let result = try ParadeeTextPlan.plan(text, capacity: 10) { input in
    let source = input as NSString
    return [("Read", "Read"), ("[gently](0.5)", "gently"), ("now.", "now.")]
      .enumerated().map { index, entry in
        let range = source.range(of: entry.0)
        return .init(
          phonemes: entry.1, whitespace: index < 2 ? " " : "",
          sourceRangeUTF16: range.location..<NSMaxRange(range))
      }
  }
  #expect(result.map(\.phonemes) == ["Read", "gently", "now."])
  #expect(result.map(\.text) == [" Read", " [gently](0.5)", " now. "])
  #expect(result.map(\.text).joined() == text)
}

@Test func paradeePlanningRetainsSilentSentencesWithoutCreatingEmptyAudioUnits() throws {
  let text = "😀.\nSpeech.\n🤫."
  let result = try ParadeeTextPlan.plan(text, capacity: 510) { input in
    [
      .init(
        phonemes: input == "Speech." ? "spˈiʧ." : "", whitespace: "",
        sourceRangeUTF16: 0..<input.utf16.count)
    ]
  }
  #expect(result.count == 1)
  #expect(result[0].phonemes == "spˈiʧ.")
  #expect(result[0].text == text)
}

@Test func paradeePlanningRejectsEmptySpeechInvalidBudgetsAndBrokenSourceRanges() throws {
  #expect(throws: TTSError.self) {
    try ParadeeTextPlan.plan(" \n ", capacity: 510, phonemize: paradeePlanningTokens)
  }
  #expect(throws: TTSError.self) {
    try ParadeeTextPlan.plan("Speech", capacity: 0, phonemize: paradeePlanningTokens)
  }
  #expect(throws: TTSError.self) {
    try ParadeeTextPlan.plan("Speech", capacity: 510) { _ in
      [.init(phonemes: "speech", whitespace: "", sourceRangeUTF16: 0..<100)]
    }
  }
}

@Test func paradeePlanningRetainsPreparedPhonemesWhenAWordHasMorePhonesThanSourceCharacters() throws
{
  let phonemes = String(repeating: "a", count: 1200)
  let planned = try ParadeeTextPlan.plan("X", capacity: 510) { _ in
    [.init(phonemes: phonemes, whitespace: "", sourceRangeUTF16: 0..<1)]
  }
  let requests = try TTSPhonemePlan.units(
    [TTSRequest(.text("X"))], capacity: 510, model: "Paradee",
    phonemize: { _, _ in planned }, validate: { _ in })
  #expect(planned.map(\.text).joined() == "X")
  #expect(planned.contains { $0.text.isEmpty })
  #expect(requests.compactMap { $0.request.preparedPhonemes }.joined() == phonemes)
  #expect(requests.map(\.order) == [[0, 0], [0, 1], [0, 2]])
}

@Test func paradeePlanningDoesNotEmitAnEmptyContinuationForTrailingG2PWhitespace() throws {
  for length in [1, 510, 1200] {
    let result = try ParadeeTextPlan.plan("Speech. ", capacity: 510) { input in
      [
        .init(
          phonemes: "spˈiʧ.", whitespace: String(repeating: " ", count: length),
          sourceRangeUTF16: 0..<input.utf16.count)
      ]
    }
    #expect(result.count == 1)
    #expect(result.map(\.text).joined() == "Speech. ")
    #expect(result[0].phonemes.trimmingCharacters(in: .whitespacesAndNewlines) == "spˈiʧ.")
    #expect(result[0].phonemes.unicodeScalars.count <= 510)
  }
}

@Test func paradeePlanningOffsetsUseTheExactTrimmedSourceAndKeepOriginalGraphemeBoundaries() throws
{
  for text in [" \u{301}alpha 😀 beta", "Alpha. \u{301}beta 😀 gamma"] {
    for capacity in [1, 7] {
      let result = try ParadeeTextPlan.plan(
        text, capacity: capacity, phonemize: paradeePlanningTokens)
      #expect(result.map(\.text).joined() == text)
      #expect(result.flatMap { Array($0.text) } == Array(text))
      #expect(result.allSatisfy { $0.phonemes.unicodeScalars.count <= capacity })
      if capacity == 7 && text.hasPrefix(" ") {
        #expect(result.first?.text == " \u{301}alpha")
      }
    }
  }
}
