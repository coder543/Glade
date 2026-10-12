import Foundation
import Testing

@testable import Glade

#if os(macOS)
  private let qualifyMultilingual =
    ProcessInfo.processInfo.environment["GLADE_RUN_MISAKI_MULTILINGUAL_REFERENCE_TESTS"] == "1"

  @Test(.enabled(if: qualifyMultilingual, "Explicit original-model qualification"))
  func misakiJapaneseMatchesOriginalCutletAndUniDic() throws {
    let directory = URL(
      filePath: try #require(ProcessInfo.processInfo.environment["GLADE_MISAKI_DIRECTORY"]))
    struct Reference: Decodable { let text, phonemes: String }
    let references = try JSONDecoder().decode(
      [Reference].self, from: Data(contentsOf: directory.appending(path: "japanese-fixtures.json")))
    let frontend = try MisakiJapanese(directory: directory.appending(path: "japanese"))
    for reference in references {
      let actual = try frontend.phonemize(reference.text)
      #expect(actual == reference.phonemes, "Japanese: \(reference.text)")
    }
  }

  @Test(.enabled(if: qualifyMultilingual, "Explicit original-model qualification"))
  func misakiMandarinMatchesOriginalJiebaPinyinAndNormalization() throws {
    let directory = URL(
      filePath: try #require(ProcessInfo.processInfo.environment["GLADE_MISAKI_DIRECTORY"]))
    struct Reference: Decodable { let text, normalized, phonemes: String }
    let references = try JSONDecoder().decode(
      [Reference].self, from: Data(contentsOf: directory.appending(path: "chinese-fixtures.json")))
    let frontend = try MisakiChinese(directory: directory.appending(path: "chinese"))
    for reference in references {
      #expect(
        MisakiChineseNumbers.normalize(reference.text) == reference.normalized,
        "Mandarin normalization: \(reference.text)")
      #expect(
        frontend.phonemize(reference.text) == reference.phonemes, "Mandarin: \(reference.text)")
    }
  }

  @Test(.enabled(if: qualifyMultilingual, "Explicit original-model qualification"))
  func misakiPermissiveMultilingualNetworkMatchesOriginalCharsiu() throws {
    let directory = URL(
      filePath: try #require(ProcessInfo.processInfo.environment["GLADE_MISAKI_DIRECTORY"]))
    struct Reference: Decodable {
      let language, word, phonemes: String
      let ids: [Int]
      let encoder, first_logits: [Float]
    }
    let references = try JSONDecoder().decode(
      [Reference].self,
      from: Data(contentsOf: directory.appending(path: "multilingual-fixtures.json")))
    let model = try MisakiByT5(directory: directory.appending(path: "multilingual"))
    for reference in references {
      let actual = try model.generate(reference.word, language: reference.language) {
        stage, values in
        let expected = stage == "encoder" ? reference.encoder : reference.first_logits
        #expect(values.count == expected.count)
        let error = zip(values, expected).reduce(0.0) { $0 + pow(Double($1.0) - Double($1.1), 2) }
        let power = expected.reduce(0.0) { $0 + pow(Double($1), 2) }
        #expect(
          sqrt(error / max(1e-30, power)) < 1e-4,
          "\(reference.language): \(reference.word) · \(stage)")
      }
      #expect(actual.ids == reference.ids, "Pronunciation tokens: \(reference.word)")
      #expect(actual.phonemes == reference.phonemes, "Pronunciation: \(reference.word)")
    }
  }
#endif

@Test func misakiLanguageProfilesMatchAllKokoroVoicePrefixes() throws {
  #expect(MisakiLanguage.allCases.count == 9)
  for language in MisakiLanguage.allCases {
    #expect(try MisakiLanguage(identifier: language.rawValue) == language)
    #expect(try MisakiLanguage.language(forVoice: "\(language.voicePrefix)f_example") == language)
  }
  #expect(try MisakiLanguage(identifier: "en_UK") == .britishEnglish)
  #expect(throws: TTSError.self) { try MisakiLanguage(identifier: "de") }
}

@Test func misakiJapaneseNumbersPreserveNativeCounterReadings() {
  #expect(MisakiJapaneseNumbers.convert("0") == "ゼロ")
  #expect(MisakiJapaneseNumbers.convert("2026") == "にせんにじゅうろく")
  #expect(MisakiJapaneseNumbers.convert("1234") == "せんにひゃくさんじゅうよん")
  #expect(MisakiJapaneseNumbers.convert("10000000") == "いっせんまん")
}

@Test func misakiMandarinNumbersHandleDatesFractionsRangesAndPrecision() {
  #expect(MisakiChineseNumbers.normalize("2026年10月9日") == "二零二六年十月九日")
  #expect(MisakiChineseNumbers.normalize("1/3和-3.5%") == "三分之一和百分之负三点五")
  #expect(MisakiChineseNumbers.normalize("3-5小时和25℃") == "三到五小时和二十五摄氏度")
  #expect(MisakiChineseNumbers.number("100010001") == "一亿零一万零一")
}
