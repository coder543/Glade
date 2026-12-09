import Foundation
import Testing

@testable import Glade

@Test func gladeLanguageNormalizesIdentifiersAndAliases() {
  #expect(GladeLanguage(identifier: "en_US")?.identifier == "en-US")
  #expect(GladeLanguage(identifier: "EN-us")?.identifier == "en-US")
  #expect(GladeLanguage(identifier: "zh_hant_tw")?.identifier == "zh-Hant-TW")
  #expect(GladeLanguage(identifier: "nb_NO")?.code == "no")
  #expect(GladeLanguage(identifier: "nb-NO")?.identifier == "no-NO")
  #expect(GladeLanguage(identifier: "fil")?.code == "tl")
  #expect(GladeLanguage(identifier: "cmn")?.code == "zh")
  #expect(GladeLanguage(identifier: "jv")?.code == "jw")
  #expect(GladeLanguage(identifier: "sw-KE")?.code == "sw")
  #expect(GladeLanguage(identifier: "sw-KE")?.region == "KE")
  #expect(GladeLanguage(identifier: "zh-Hant-TW")?.region == "TW")
  #expect(GladeLanguage(identifier: "en")?.region == nil)
}

@Test func gladeLanguageRejectsMalformedIdentifiers() {
  #expect(GladeLanguage(identifier: "") == nil)
  #expect(GladeLanguage(identifier: "   ") == nil)
  #expect(GladeLanguage(identifier: "english") == nil)
  #expect(GladeLanguage(identifier: "e") == nil)
  #expect(GladeLanguage(identifier: "en--US") == nil)
  #expect(GladeLanguage(identifier: "-en") == nil)
}

@Test func gladeLanguageAutomaticSentinelAndLocaleInit() {
  #expect(GladeLanguage.automatic.isAutomatic)
  #expect(GladeLanguage(identifier: "auto")?.isAutomatic == true)
  #expect(GladeLanguage.english.code == "en")
  #expect(GladeLanguage(locale: Locale(identifier: "pt_BR"))?.identifier == "pt-BR")
  #expect(GladeLanguage(locale: Locale(identifier: "nb_NO"))?.code == "no")
  // ICU-canonical primaries: deprecated in -> id, extlang zh-min-nan -> nan.
  #expect(GladeLanguage(locale: Locale(identifier: "in_ID"))?.code == "id")
  #expect(GladeLanguage(locale: Locale(identifier: "zh-min-nan"))?.code == "nan")
}

@Test func gladeLanguageMatchesCodesAndNames() {
  #expect(GladeLanguage(identifier: "en-US")!.matches(code: "en"))
  #expect(GladeLanguage(identifier: "nb")!.matches(code: "no"))
  #expect(!GladeLanguage(identifier: "fr")!.matches(code: "en"))
  #expect(GladeLanguage(identifier: "es")!.englishName == "Spanish")
  #expect(GladeLanguage(identifier: "zh")!.englishName == "Chinese")
  #expect(GladeLanguage.english.englishName == "English")
}

@Test func gladeLanguageCodableRoundTripsIdentifier() throws {
  let language = GladeLanguage(identifier: "pt-BR")!
  let data = try JSONEncoder().encode(language)
  #expect(try JSONDecoder().decode(GladeLanguage.self, from: data) == language)
  #expect(String(data: data, encoding: .utf8) == "\"pt-BR\"")
}
