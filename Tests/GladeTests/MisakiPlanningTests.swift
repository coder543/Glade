import Foundation
import Testing

@testable import Glade

@Test func misakiPlanningPreservesAlreadyResolvedPronunciationsAndAllSourceWords() throws {
  let sentence: [(String, String)] = [
    ("A", "ɐ"), ("gentle", "ʤˈɛntəl"), ("breeze", "bɹˈiz"), (".", "."),
  ]
  let tokens = (0..<30).flatMap { _ in
    sentence.enumerated().map { index, pair in
      MisakiToken(
        text: pair.0, whitespace: index < 2 || index == 3 ? " " : "", startUTF16: 0,
        phonemes: pair.1)
    }
  }
  let units = try MisakiPhonemizer.plan(tokens: tokens, capacity: 94)
  #expect(units.count > 1)
  #expect(
    units.map(\.text).joined(separator: " ")
      == Array(repeating: "A gentle breeze.", count: 30).joined(separator: " "))
  #expect(units.allSatisfy { $0.phonemes.unicodeScalars.count <= 94 })
  #expect(units.allSatisfy { !$0.phonemes.contains("ˈA") })
}

@Test func explicitPhonemePlanningPreservesEverySymbol() throws {
  let value = "həlˈO. ɐ ʤˈɛntəl bɹˈiz."
  let parts = try TTSPhonemePlan.split(value, capacity: 12)
  #expect(parts.joined() == value)
  #expect(parts.allSatisfy { $0.unicodeScalars.count <= 12 })
}

@Test func misakiPlanningCountsSpacesAfterKeepingASentenceTail() throws {
  let tokens = [
    ("One", "aaaa", " "), (".", ".", " "),
    ("Two", "bbbb", " "), ("Three", "cccc", " "),
    ("Four", "dddd", " "), ("Five", "eeee", ""),
  ].map {
    MisakiToken(text: $0.0, whitespace: $0.2, startUTF16: 0, phonemes: $0.1)
  }
  let units = try MisakiPhonemizer.plan(tokens: tokens, capacity: 14)
  #expect(units.map(\.text).joined(separator: " ") == "One . Two Three Four Five")
  #expect(units.allSatisfy { $0.phonemes.unicodeScalars.count <= 14 })
  #expect(units.map(\.phonemes).joined(separator: " ") == "aaaa . bbbb cccc dddd eeee")
}

@Test func misakiNumberWordConventionsCoverOrdinalsYearsAndLargeNumerals() {
  #expect(
    MisakiNumbers.cardinal("1234") == [
      "one", "thousand", "two", "hundred", "and", "thirty", "four",
    ])
  #expect(MisakiNumbers.ordinal("21") == ["twenty", "first"])
  #expect(MisakiNumbers.year("2001") == ["two", "thousand", "and", "one"])
  #expect(MisakiNumbers.year("2026") == ["twenty", "twenty", "six"])
  #expect(MisakiNumbers.cardinal("1000000000000000000000000000000") == ["one", "nonillion"])
}

@Test func multilingualPlanningPreservesWordsAtTheSourceWindowBoundary() throws {
  let text = Array(repeating: "palabra", count: 90).joined(separator: " ")
  let units = try MisakiPhonemizer.planNonEnglish(text, language: .spanish, capacity: 510) { $0 }
  #expect(units.map(\.text).joined() == text)
  #expect(
    units.flatMap { $0.text.split(whereSeparator: \.isWhitespace) }
      == text.split(whereSeparator: \.isWhitespace))
}

@Test func japanesePlanningRetainsUnspokenPunctuationWithoutEmptyAudioUnits() throws {
  let text = "話" + String(repeating: "。", count: 420)
  let units = try MisakiPhonemizer.planNonEnglish(text, language: .japanese, capacity: 10) {
    $0.contains("話") ? "a" : ""
  }
  #expect(units.count == 1)
  #expect(units.first?.text == text)
  #expect(units.first?.phonemes == "a")
}

@Test func multilingualPlanningDoesNotCutDecimalNumbersAtSentenceBoundaries() throws {
  for prefix in [
    String(repeating: "hola ", count: 78), String(repeating: "hola ", count: 79) + "la ",
  ] {
    let text = prefix + "3.14159 " + String(repeating: "mundo ", count: 20)
    let units = try MisakiPhonemizer.planNonEnglish(text, language: .spanish, capacity: 510) { $0 }
    #expect(units.map(\.text).joined() == text)
    #expect(units.contains { $0.text.contains("3.14159") })
  }
}
