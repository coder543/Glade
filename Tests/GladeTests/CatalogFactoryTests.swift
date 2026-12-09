import Foundation
import Testing
@testable import Glade

struct CatalogFactoryTests {
  @Test func speechTranscriberOptionsDefaultToCleanStyle() {
    let options = STTSpeechTranscriberOptions()
    #expect(options.style == .clean)
    #expect(options.locale == nil)
    #expect(options.includeWordTimings)
    #expect(options.encoderConcurrency == nil)
    #expect(options.hybridDecodingMode == nil)
    #expect(options.preparationProgress == nil)
  }

  @Test func makeSpeechTranscriberRejectsUnsupportedLocaleBeforeTouchingTheBundle() throws {
    // Nemotron English declares English only; French must be refused by
    // the factory's language gate without needing a bundle on disk.
    let model = try GladeModelCatalog.model("nemotron-en")
    #expect(throws: STTError.self) {
      try model.makeSpeechTranscriber(
        at: URL(fileURLWithPath: "/nonexistent"),
        options: .init(locale: Locale(identifier: "fr")))
    }
  }

  @Test func makeLiveTranscriberRejectsOfflineModels() throws {
    let model = try GladeModelCatalog.model("cohere-2")
    #expect(throws: STTError.self) {
      #if canImport(CoreAI)
        try model.makeLiveTranscriber(at: URL(fileURLWithPath: "/nonexistent"))
      #else
        throw STTError.unsupportedPlatform
      #endif
    }
  }

  @Test func liveLanguageHintResolvesExactRegionalAndLanguageMatches() {
    let supported = ["en", "es", "sw-KE"]
    #expect(liveLanguageHint(for: Locale(identifier: "es_ES"), supported: supported) == "es")
    #expect(liveLanguageHint(for: Locale(identifier: "sw"), supported: supported) == "sw-KE")
    #expect(liveLanguageHint(for: Locale(identifier: "en_GB"), supported: supported) == "en")
    #expect(liveLanguageHint(for: Locale(identifier: "de"), supported: supported) == nil)
  }
}
