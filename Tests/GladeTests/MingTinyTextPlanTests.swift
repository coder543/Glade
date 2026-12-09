import Foundation
import Testing

@testable import Glade

private func tinyPlanningPrompt() throws -> MingTinyPrompt {
  let url = try #require(
    Bundle.module.url(forResource: "ming-tiny-tokenizer", withExtension: "json"))
  return try MingTinyPrompt(tokenizerData: Data(contentsOf: url))
}

private func tinySpeech(_ text: String) throws -> MingTinyResolvedTask {
  try MingTinyResolvedTask.resolve(
    task: .speech, text: text, targetLanguage: .english, referenceCount: 1,
    referenceTranscripts: ["A quiet path leads through the trees."])
}

@Test func importedTextLineEndingsNormalizeToLFAtTheRequestBoundary() {
  let imported = "First paragraph.\r\n\r\nSecond paragraph."
  #expect(TTSRequest(.text(imported)).input == .text("First paragraph.\n\nSecond paragraph."))
}

@Test func tinySemanticGroupingCountsAccentsContractionsAndCJKWithoutRewritingText() {
  #expect(MingTinyTextPlan.semanticLength("中文 don't mañana") == 4)
  #expect(MingTinyTextPlan.semanticLength("cafe\u{301} isn't café") == 3)
  #expect(MingTinyTextPlan.semanticLength("かな 한글") == 4)
}

@Test func tinyShortSentencePrefixesStayWithTheirFollowingClauses() throws {
  let first = String(repeating: "previous ", count: 20) + "sentence."
  let plan = try MingTinyTextPlan(prompt: tinyPlanningPrompt(), referenceFrames: 1, capacity: 4096)
  for next in [
    "The vehicle, by the way, was recorded with its usual identification number.",
    "If so, there was considerably more to discuss.",
  ] {
    let source = first + " " + next
    let units = try plan.units(for: tinySpeech(source))
    #expect(units.map(\.source).joined() == source)
    #expect(units.first?.request.text == first)
    #expect(units.dropFirst().map(\.request.text).joined(separator: " ") == next)
  }
}

@Test func tinyLongQuotedParagraphKeepsClosingQuotesWithTheirSentences() throws {
  let sentence = "\"" + String(repeating: "spoken ", count: 23) + "words.\""
  let source = sentence + " " + sentence
  let plan = try MingTinyTextPlan(prompt: tinyPlanningPrompt(), referenceFrames: 1, capacity: 4096)
  let units = try plan.units(for: tinySpeech(source))
  #expect(units.count == 2)
  #expect(units.map(\.source).joined() == source)
  #expect(units.map(\.request.text) == [sentence, sentence])
}

@Test func tinyFullTextPlanRetainsParagraphsDialogueAndEverySourceCharacter() throws {
  let source = """
      Opening words on their own line.

    Another paragraph with numbers 2,143 and $123.45.

    "A question?" she asked. "Of course!"

    \(String(repeating: "The next paragraph contains ordinary spoken words. ", count: 40))
    Last words. \n
    """
  let prompt = try tinyPlanningPrompt()
  let plan = try MingTinyTextPlan(prompt: prompt, referenceFrames: 75, capacity: 4096)
  let units = try plan.units(for: tinySpeech(source))
  #expect(units.count > 1)
  #expect(units.map(\.source).joined() == source)
  for unit in units {
    #expect(
      unit.request.text == unit.source.split(whereSeparator: \.isWhitespace).joined(separator: " "))
    #expect(!unit.request.text.contains("\n"))
    #expect(!unit.request.text.isEmpty)
    #expect(unit.request.minimumDecodeSteps == 13)
    #expect(unit.request.maximumDecodeSteps == 250)
    #expect(unit.request.referenceTranscript == "A quiet path leads through the trees.")
    #expect(try prompt.input(unit.request, referenceFrames: 75).ids.count + 250 <= 4096)
  }
}

@Test func tinyLongClauseIsNotCutAtAnArbitraryWordCount() throws {
  let source = String(repeating: "unbroken ", count: 65) + "clause, followed by a shorter clause."
  let plan = try MingTinyTextPlan(prompt: tinyPlanningPrompt(), referenceFrames: 1, capacity: 4096)
  let units = try plan.units(for: tinySpeech(source))
  #expect(units.count == 2)
  #expect(units.first?.source == String(repeating: "unbroken ", count: 65) + "clause,")
  #expect(units.map(\.source).joined() == source)
  // A length cap, rather than the grouping estimate, permits a balanced retry.
  let retry = try plan.subdivide(#require(units.first))
  #expect(retry.count == 2)
  #expect(retry.map(\.source).joined() == units.first?.source)
  #expect(
    retry.allSatisfy { $0.request.minimumDecodeSteps == 13 && $0.request.maximumDecodeSteps == 250 }
  )
}

@Test func tinyTextPlanAccountsForTheActualPromptAndReferenceAtTheContextEdge() throws {
  let prompt = try tinyPlanningPrompt()
  let source = String(repeating: "ordinary ", count: 40) + "speech."
  let request = try tinySpeech(source)
  let count = try prompt.input(request, referenceFrames: 12).ids.count
  let exact = try MingTinyTextPlan(prompt: prompt, referenceFrames: 12, capacity: count + 250)
  #expect(try exact.units(for: request).count == 1)
  let tight = try MingTinyTextPlan(prompt: prompt, referenceFrames: 12, capacity: count + 249)
  let units = try tight.units(for: request)
  #expect(units.count > 1)
  #expect(units.map(\.source).joined() == source)
  for unit in units {
    #expect(try prompt.input(unit.request, referenceFrames: 12).ids.count + 250 <= count + 249)
  }
}

@Test func tinyChunkPlanningPreservesNumeralsInitialismsAndDeliveryControls() throws {
  let phrase = "In 2143, 2,143 people paid $123.45 each to NASA and the C.E. office. "
  let source = String(repeating: phrase, count: 10) + "[a quiet sigh] Then they left."
  let plan = try MingTinyTextPlan(prompt: tinyPlanningPrompt(), referenceFrames: 1, capacity: 4096)
  let units = try plan.units(for: tinySpeech(source))
  #expect(units.map(\.source).joined() == source)
  for needle in ["2,143", "$123.45", "C.E.", "[a quiet sigh]"] {
    #expect(
      units.reduce(0) { $0 + $1.request.text.components(separatedBy: needle).count - 1 }
        == source.components(separatedBy: needle).count - 1)
  }
}

@Test func tinyNoSpaceLanguagesAndUnpunctuatedProseCanFitSmallerContexts() throws {
  let prompt = try tinyPlanningPrompt()
  let plan = try MingTinyTextPlan(prompt: prompt, referenceFrames: 1, capacity: 400)
  for source in [
    String(repeating: "风吹过树林阳光洒在小路上", count: 30),
    String(repeating: "Das ist eine schöne Straße ", count: 60),
    String(repeating: "ordinary English words without punctuation ", count: 70),
  ] {
    let units = try plan.units(for: tinySpeech(source))
    #expect(units.count > 1)
    #expect(units.map(\.source).joined() == source)
    for unit in units {
      #expect(try prompt.input(unit.request, referenceFrames: 1).ids.count + 250 <= 400)
    }
  }
}

@Test func tinyPlannerDoesNotRewriteStructuredPodcastTurnsOrNativeBounds() throws {
  let prompt = try tinyPlanningPrompt()
  let request = try MingTinyResolvedTask.resolve(
    task: .podcast, text: "speaker_1: Hello.\nspeaker_2: Good morning.", targetLanguage: nil,
    referenceCount: 2, referenceTranscripts: ["First voice.", "Second voice."])
  let plan = try MingTinyTextPlan(prompt: prompt, referenceFrames: 20, capacity: 4096)
  let units = try plan.units(for: request)
  #expect(units.count == 1)
  let unit = try #require(units.first)
  #expect(unit.request.text == request.text)
  #expect(unit.request.minimumDecodeSteps == request.minimumDecodeSteps)
  #expect(unit.request.maximumDecodeSteps == request.maximumDecodeSteps)
  #expect(throws: (any Error).self) { try plan.subdivide(unit) }
}

@Test func tinyUnsplittableRunoutAndImpossibleReferenceFailWithoutReturningPartialSpeech() throws {
  let prompt = try tinyPlanningPrompt()
  let plan = try MingTinyTextPlan(prompt: prompt, referenceFrames: 1, capacity: 4096)
  let unit = try #require(plan.units(for: tinySpeech("Hello")).first)
  #expect(throws: (any Error).self) { try plan.subdivide(unit) }
  let full = try MingTinyTextPlan(prompt: prompt, referenceFrames: 3900, capacity: 4096)
  #expect(throws: (any Error).self) { try full.units(for: tinySpeech("Hello")) }
  #expect(throws: (any Error).self) {
    try MingTinyTextPlan(prompt: prompt, referenceFrames: 4096, capacity: 4096)
  }
}

@Test func tinyParagraphPausesSurviveContextSplitsAndCappedRetriesExactlyOnce() throws {
  let source = "First paragraph.\n\n" + String(repeating: "another ", count: 70) + "paragraph."
  let prompt = try tinyPlanningPrompt()
  let plan = try MingTinyTextPlan(prompt: prompt, referenceFrames: 1, capacity: 400)
  let units = try plan.units(for: tinySpeech(source))
  #expect(units.map(\.source).joined() == source)
  #expect(units.first?.pauseBeforeSeconds == 0)
  #expect(units.filter { $0.pauseBeforeSeconds > 0 }.count == 1)
  let firstAfterBreak = try #require(units.first { $0.pauseBeforeSeconds > 0 })
  #expect(firstAfterBreak.pauseBeforeSeconds == 0.6)
  let retry = try plan.subdivide(firstAfterBreak)
  #expect(retry.first?.pauseBeforeSeconds == 0.6)
  #expect(retry.dropFirst().allSatisfy { $0.pauseBeforeSeconds == 0 })
}

@Test func tinyWrappedLinesDoNotCreateParagraphPausesAndBlankLinesDoNotDisappear() throws {
  let plan = try MingTinyTextPlan(prompt: tinyPlanningPrompt(), referenceFrames: 1, capacity: 4096)
  for separator in ["\n\n", "\n \t\n", "\u{2029}"] {
    let source = "  First wrapped\nline." + separator + "Second paragraph.\n\n"
    let units = try plan.units(for: tinySpeech(source))
    #expect(units.map(\.source).joined() == source)
    #expect(units.count == 2)
    #expect(units.map(\.pauseBeforeSeconds) == [0, 0.6])
    #expect(units.first?.request.text == "First wrapped line.")
  }
}
