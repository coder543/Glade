import Foundation
import Testing
@testable import Glade

struct CatalogFactoryTests {
  @Test func speechTranscriberOptionsDefaultToFamilyDefaults() {
    let options = STTSpeechTranscriberOptions()
    #expect(options.style == nil)
    #expect(options.language == nil)
    #expect(options.includeWordTimings == nil)
    #expect(options.encoderConcurrency == nil)
    #expect(options.hybridDecodingMode == nil)
    #expect(options.retainAllShapes == nil)
    #expect(options.preparationProgress == nil)
  }

  @Test func makeSpeechTranscriberRejectsUnsupportedExplicitOptions() throws {
    let model = try GladeModelCatalog.model("parakeet-v2-fast")
    #expect(throws: STTError.self) {
      try model.makeSpeechTranscriber(
        at: URL(fileURLWithPath: "/nonexistent"), options: .init(style: .verbatim))
    }
    #expect(throws: STTError.self) {
      try model.makeSpeechTranscriber(
        at: URL(fileURLWithPath: "/nonexistent"), options: .init(includeWordTimings: false))
    }
    #expect(throws: STTError.self) {
      try model.makeSpeechTranscriber(
        at: URL(fileURLWithPath: "/nonexistent"), options: .init(retainAllShapes: true))
    }
  }

  @Test func makeSpeechTranscriberRejectsUnsupportedLanguageBeforeTouchingTheBundle() throws {
    // Nemotron English declares English only; French must be refused by
    // the factory's language gate without needing a bundle on disk.
    let model = try GladeModelCatalog.model("nemotron-en")
    #expect(throws: STTError.self) {
      try model.makeSpeechTranscriber(
        at: URL(fileURLWithPath: "/nonexistent"),
        options: .init(language: GladeLanguage(identifier: "fr")!))
    }
  }

  @Test func makeSpeechTranscriberAcceptsAutomaticLanguageBeforeTouchingTheBundle() throws {
    // Automatic is "no preference", not an unsupported language: the
    // factory gate passes it (families map it to their auto-detect
    // prompt or ignore it) and failure comes from the missing bundle.
    let model = try GladeModelCatalog.model("qwen-asr")
    do {
      _ = try model.makeSpeechTranscriber(
        at: URL(fileURLWithPath: "/nonexistent"),
        options: .init(language: .automatic))
      Issue.record("expected missing-bundle failure")
    } catch STTError.unsupportedLanguage {
      Issue.record("automatic language must not be rejected by the factory gate")
    } catch is STTError {
      // Expected: missing bundle files.
    }
  }

  @Test func sileroPreparationInventoryHasSingleCPUComponent() throws {
    let model = try GladeModelCatalog.model("silero")
    let components = try model.preparationComponents(at: URL(fileURLWithPath: "/tmp/anything"))
    #expect(components.count == 1)
    #expect(components.first?.assetName == "silero.aimodel")
    #expect(components.first?.configuration == .cpu)
    #expect(components.first?.preparesAllFunctions == true)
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

  @Test func segmentWordTimingsValidateAndShift() {
    let segment = STTTranscriptSegment(
      text: "hello world", startSample: 16_000, sampleCount: 32_000,
      wordTimings: [
        .init(text: "hello", startSeconds: 0, endSeconds: 0.5),
        .init(text: "world", startSeconds: 0.5, endSeconds: 1.25),
      ])
    #expect(segment.durationSeconds == 2)
    #expect(segment.validatedWordTimings?.count == 2)
    let absolute = segment.absoluteWordTimings(offsetBy: 10)
    #expect(absolute?.map(\.startSeconds) == [11, 11.5])
    #expect(absolute?.map(\.endSeconds) == [11.5, 12.25])

    let outOfBounds = STTTranscriptSegment(
      text: "late", startSample: 0, sampleCount: 16_000,
      wordTimings: [.init(text: "late", startSeconds: 0.5, endSeconds: 1.5)])
    #expect(outOfBounds.validatedWordTimings == nil)

    let unordered = STTTranscriptSegment(
      text: "b a", startSample: 0, sampleCount: 32_000,
      wordTimings: [
        .init(text: "b", startSeconds: 1, endSeconds: 1.5),
        .init(text: "a", startSeconds: 0.5, endSeconds: 1),
      ])
    #expect(unordered.validatedWordTimings == nil)

    let untimed = STTTranscriptSegment(text: "plain", startSample: 0, sampleCount: 16_000)
    #expect(untimed.validatedWordTimings == nil)
    #expect(untimed.absoluteWordTimings() == nil)
  }

  @Test func wordFragmentsMatchSequentiallyWithWhitespaceGaps() {
    let words = [
      STTWordTiming(text: "hello", startSeconds: 0, endSeconds: 0.5),
      STTWordTiming(text: "world", startSeconds: 0.5, endSeconds: 1),
    ]
    let fragments = STTWordTiming.fragments(in: " hello world ", words: words)
    #expect(fragments?.map(\.text) == [" hello", " world"])
    #expect(fragments?.map(\.timing) == words)
    #expect(STTWordTiming.fragments(in: "hello brave world", words: words) == nil)
    #expect(STTWordTiming.fragments(in: "hello world!", words: words) == nil)
    #expect(STTWordTiming.fragments(in: "hello world", words: []) == nil)
  }

  @Test func speechModelStoreUsesStorageDirectories() throws {
    let store = SpeechModelStore(root: URL(fileURLWithPath: "/tmp/store-root"))
    let silero = try GladeModelCatalog.model("silero")
    #expect(store.directory(for: silero).path == "/tmp/store-root/SileroVADCoreAI")
    let nemotron = try GladeModelCatalog.model("nemotron-en")
    #expect(store.directory(for: nemotron).path.hasSuffix("NemotronCoreAI/nemotronEnglish"))
    #expect(!store.isInstalled(silero))
    #expect(throws: STTError.self) { try silero.validate(at: store.directory(for: silero)) }
  }

  @Test func liveLanguageHintResolvesExactRegionalAndLanguageMatches() {
    let supported = ["en", "es", "sw-KE"]
    #expect(liveLanguageHint(for: GladeLanguage(identifier: "es-ES")!, supported: supported) == "es")
    #expect(liveLanguageHint(for: GladeLanguage(identifier: "sw")!, supported: supported) == "sw-KE")
    #expect(liveLanguageHint(for: GladeLanguage(identifier: "en-GB")!, supported: supported) == "en")
    #expect(liveLanguageHint(for: GladeLanguage(identifier: "de")!, supported: supported) == nil)
  }

  @Test func liveLanguageHintPrefersMaximalDefaultRegionForBareCodes() {
    // Dual-regional prompt sets: a bare code resolves to the maximal
    // default region (en-US, fr-FR), not the lexicographically first.
    #expect(
      liveLanguageHint(for: GladeLanguage(identifier: "en")!, supported: ["en-GB", "en-US"])
        == "en-US")
    #expect(
      liveLanguageHint(for: GladeLanguage(identifier: "fr")!, supported: ["fr-CA", "fr-FR"])
        == "fr-FR")
    #expect(
      liveLanguageHint(for: GladeLanguage(identifier: "zh-Hant")!, supported: ["zh-CN", "zh-TW"])
        == "zh-TW")
  }

  @Test func liveLanguageHintNormalizesCatalogAliases() {
    // Catalog codes and bundle prompt tags disagree on nb/no, cmn/zh,
    // and fil/tl; both directions must resolve.
    #expect(liveLanguageHint(for: GladeLanguage(identifier: "no")!, supported: ["nb-NO"]) == "nb-NO")
    #expect(liveLanguageHint(for: GladeLanguage(identifier: "nb-NO")!, supported: ["no"]) == "no")
    #expect(liveLanguageHint(for: GladeLanguage(identifier: "cmn")!, supported: ["zh-CN"]) == "zh-CN")
    #expect(liveLanguageHint(for: GladeLanguage(identifier: "fil")!, supported: ["tl-PH"]) == "tl-PH")
  }
}
