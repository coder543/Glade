import Foundation
import Glade
import GladeTools
import Testing

@testable import GladeDemoCore

@MainActor @Test func mingTinyUsesOneReferenceDefaultAcrossLanguagesAndKeepsExplicitChoices() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let examples = ExampleVoices.forModel(.mingTiny).map(\.id)
  let languages = ["en", "zh", "de", "es", "fr", "ko", "ja"]
  let store = PlaygroundStore(
    root: root,
    ttsModels: modelChoices(languages.map { .init(id: $0, name: $0, voices: examples) }))
  store.installed = ["ming-tts-tiny"]
  store.ttsModelID = "ming-tts-tiny"
  store.changeTTSModel()
  #expect(store.ttsVoice == "example-kokoro-heart")
  for language in languages {
    store.selectSynthesisLanguage(language)
    #expect(store.ttsVoice == "example-kokoro-heart")
    #expect(store.synthesisOptions().voice == "example-kokoro-heart")
    #expect(store.languageVoices == examples)
  }
  store.ttsVoice = "example-kokoro-heart"
  store.selectSynthesisLanguage("de")
  store.reconcileModelSelections()
  #expect(store.ttsVoice == "example-kokoro-heart")
  #expect(store.synthesisOptions().language == GladeLanguage(identifier: "de"))
}

@MainActor @Test func mingTinyInstructionCanBeUnconditionedWithoutLosingOtherVoiceChoices() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let examples = ExampleVoices.forModel(.mingTiny).map(\.id)
  let store = PlaygroundStore(
    root: root,
    ttsModels: modelChoices([
      .init(id: "en", name: "English", voices: ["US_Stella"] + examples)
    ]))
  store.installed = ["ming-tts-tiny"]
  store.ttsModelID = "ming-tts-tiny"
  store.changeTTSModel()
  store.ttsVoice = "US_Stella"
  #expect(!store.allowsUnconditionedVoice)
  store.mingMode = .instruction
  store.mingInstruction = "Speak warmly."
  store.changeMingMode()
  #expect(store.allowsUnconditionedVoice)
  #expect(store.ttsVoice.isEmpty)
  #expect(store.synthesisOptions().voice == nil)
  #expect(store.synthesisOptions().mingTinyTask == .instruction("Speak warmly."))
  store.reconcileModelSelections()
  #expect(store.ttsVoice.isEmpty)
  store.mingMode = .emotion
  store.changeMingMode()
  #expect(!store.allowsUnconditionedVoice)
  #expect(store.ttsVoice == "example-kokoro-heart")
  store.ttsVoice = "example-kokoro-heart"
  store.mingMode = .instruction
  store.changeMingMode()
  #expect(store.ttsVoice.isEmpty)
  store.ttsVoice = "example-reader-a"
  store.mingMode = .standard
  store.changeMingMode()
  #expect(store.ttsVoice == "US_Stella")
  #expect(!store.allowsUnconditionedVoice)
  store.mingMode = .instruction
  store.changeMingMode()
  #expect(store.ttsVoice == "example-reader-a")
  store.mingMode = .emotion
  store.changeMingMode()
  #expect(store.ttsVoice == "example-kokoro-heart")
}

@MainActor @Test func mingTinyPresetsAreFilteredForControlsAndRestoredAfterwards() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let examples = ExampleVoices.forModel(.mingTiny).map(\.id)
  let store = PlaygroundStore(
    root: root,
    ttsModels: modelChoices([
      .init(id: "zh", name: "Chinese", voices: ["灵小柔", "灵信远_中性"] + examples),
      .init(id: "en", name: "English", voices: ["US_James", "US_Stella"] + examples),
      .init(id: "fr", name: "French", voices: examples),
    ]))
  store.installed = ["ming-tts-tiny"]
  store.ttsModelID = "ming-tts-tiny"
  store.changeTTSModel()
  store.ttsVoice = "US_Stella"
  #expect(store.languageVoices.contains("US_Stella"))
  #expect(store.voiceName("US_Stella") == "Stella · US")
  #expect(store.voiceName("灵信远_中性") == "灵信远 · 中性")
  store.mingMode = .emotion
  store.changeMingMode()
  #expect(store.languageVoices == examples)
  #expect(store.ttsVoice == "example-kokoro-heart")
  store.ttsVoice = "example-kokoro-heart"
  store.mingMode = .dialect
  store.changeMingMode()
  #expect(store.ttsVoice == "example-kokoro-heart")
  #expect(store.languageVoices == examples)
  store.mingMode = .standard
  store.changeMingMode()
  #expect(store.ttsVoice == "US_Stella")
  #expect(store.synthesisLanguage == "en")
  store.mingMode = .delivery
  store.changeMingMode()
  #expect(store.ttsVoice == "example-kokoro-heart")
  store.mingMode = .voiceDesign
  store.changeMingMode()
  #expect(!store.showsVoicePicker)
  #expect(store.synthesisOptions().voice == nil)
  store.mingMode = .standard
  store.changeMingMode()
  #expect(store.ttsVoice == "US_Stella")
  store.selectSynthesisLanguage("fr")
  #expect(!store.languageVoices.contains("US_Stella"))
  #expect(examples.contains(store.ttsVoice))
  store.mingMode = .emotion
  store.changeMingMode()
  store.mingMode = .standard
  store.changeMingMode()
  #expect(examples.contains(store.ttsVoice))
  #expect(store.synthesisLanguage == "fr")
}

@MainActor @Test func mingTinyControlsRetainReferencesUntilVoiceDesignIsSelected() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let examples = ExampleVoices.forModel(.mingTiny).map(\.id)
  let store = PlaygroundStore(
    root: root,
    ttsModels: modelChoices([
      .init(id: "zh", name: "Chinese", voices: examples),
      .init(id: "en", name: "English", voices: examples),
      .init(id: "fr", name: "French", voices: examples),
    ]))
  store.installed = ["ming-tts-tiny"]
  store.ttsModelID = "ming-tts-tiny"
  store.changeTTSModel()
  #expect(store.ttsVoice == "example-kokoro-heart")
  #expect(store.synthesisLanguage == "en")
  #expect(store.synthesisOptions().seed == 1234)
  store.selectSynthesisLanguage("fr")
  #expect(store.synthesisOptions().language == GladeLanguage(identifier: "fr"))
  store.mingMode = .emotion
  store.mingEmotion = .happy
  #expect(store.showsVoicePicker)
  #expect(!store.showsLanguagePicker)
  #expect(store.synthesisOptions().voice == "example-kokoro-heart")
  #expect(store.synthesisOptions().language == nil)
  #expect(store.synthesisOptions().mingTinyTask == .emotion(.happy))
  store.mingMode = .dialect
  store.mingDialect = .sichuanese
  #expect(store.synthesisOptions().mingTinyTask == .dialect(.sichuanese))
  store.mingDialect = .cantonese
  #expect(store.synthesisOptions().mingTinyTask == .dialect(.cantonese))
  store.mingMode = .voiceDesign
  store.mingInstruction = "A warm narrator."
  #expect(!store.showsVoicePicker)
  #expect(store.synthesisOptions().voice == nil)
  #expect(store.synthesisOptions().mingTinyTask == .voiceDesign("A warm narrator."))
  store.mingMode = .standard
  store.changeMingMode()
  #expect(store.showsVoicePicker)
  #expect(store.ttsVoice == "example-kokoro-heart")
}

private func modelChoices(_ languages: [TTSRuntime.Language]) -> DemoTTSModelServices {
  var seen = Set<String>()
  let voices = languages.flatMap(\.voices).filter { seen.insert($0).inserted }
  return DemoTTSModelServices(voices: { _ in voices }, languages: { _ in languages })
}

private func mingChoices() -> DemoTTSModelServices {
  let examples = ExampleVoices.forModel(.mingTTS).map(\.id)
  return modelChoices([
    .init(id: "zh", name: "Chinese", voices: ["灵小安"] + examples),
    .init(id: "en", name: "English", voices: ["US_Emma", "UK_George"] + examples),
    .init(id: "fr", name: "French", voices: examples),
    .init(id: "ja", name: "Japanese", voices: examples),
  ])
}

@MainActor @Test func mingDefaultsToHeartAndKeepsLanguagesSelected() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = PlaygroundStore(root: root, ttsModels: mingChoices())
  store.installed = ["ming-tts-0.5b"]
  store.ttsModelID = "ming-tts-0.5b"
  store.changeTTSModel()
  #expect(store.synthesisLanguage == "en")
  #expect(store.ttsVoice == "example-kokoro-heart")
  #expect(store.voiceName("US_Emma") == "Emma · US")
  store.selectSynthesisLanguage("fr")
  #expect(store.ttsVoice == "example-kokoro-heart")
  #expect(store.synthesisLanguage == "fr")
  #expect(store.synthesisOptions().language == GladeLanguage(identifier: "fr"))
  #expect(store.synthesisOptions().voice == "example-kokoro-heart")
  #expect(store.languageVoices == ExampleVoices.all.map(\.id))
  store.reconcileModelSelections()
  #expect(store.ttsVoice == "example-kokoro-heart")
  #expect(store.synthesisLanguage == "fr")
  store.ttsVoice = "example-kokoro-heart"
  store.selectSynthesisLanguage("ja")
  store.reconcileModelSelections()
  #expect(store.ttsVoice == "example-kokoro-heart")
  #expect(store.synthesisOptions().language == GladeLanguage(identifier: "ja"))
}

@MainActor @Test func pocketSampleVoiceKeepsItsExplicitLanguageProfile() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let examples = ExampleVoices.all.map(\.id)
  let store = PlaygroundStore(
    root: root,
    ttsModels: modelChoices([
      .init(id: "en", name: "English", voices: ["alba", "anna"] + examples),
      .init(id: "fr", name: "French", voices: ["estelle"] + examples),
    ]))
  store.installed = ["pocket"]
  store.ttsModelID = "pocket"
  store.changeTTSModel()
  store.selectSynthesisLanguage("fr")
  store.ttsVoice = "example-reader-b"
  store.reconcileModelSelections()
  #expect(store.synthesisLanguage == "fr")
  #expect(store.synthesisOptions().language == GladeLanguage(identifier: "fr"))
  #expect(store.synthesisOptions().voice == "example-reader-b")
  store.selectSynthesisLanguage("en")
  #expect(store.ttsVoice == "example-reader-b")
  #expect(store.synthesisOptions().language == GladeLanguage(identifier: "en"))
}

@MainActor @Test func mingControlsDoNotSilentlyApplyTheSelectedNativeVoice() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = PlaygroundStore(root: root, ttsModels: mingChoices())
  store.installed = ["ming-tts-0.5b"]
  store.ttsModelID = "ming-tts-0.5b"
  store.changeTTSModel()
  store.mingMode = .emotion
  store.mingEmotion = .happy
  #expect(!store.showsVoicePicker)
  #expect(store.synthesisOptions().voice == nil)
  #expect(store.synthesisOptions().mingTask == .emotion(.happy))
  store.mingMode = .dialect
  store.mingDialect = .cantonese
  store.alignTTS = true
  store.changeMingMode()
  #expect(!store.showsLanguagePicker)
  #expect(store.synthesisLanguage == "zh")
  #expect(!store.supportsTTSWordTimings)
  #expect(store.synthesisOptions().language == nil)
  #expect(store.synthesisOptions().mingTask == .dialect(.cantonese))
  store.reconcileModelSelections()
  #expect(store.ttsVoice == "example-kokoro-heart")
  store.mingMode = .voiceDesign
  store.mingInstruction = " \n"
  #expect(!store.synthesisOptionsComplete)
  store.mingInstruction = "A warm, clear narrator."
  #expect(store.synthesisOptionsComplete)
  #expect(store.synthesisOptions().mingTask == .voiceDesign(store.mingInstruction))
  store.mingMode = .standard
  store.changeMingMode()
  #expect(store.showsVoicePicker)
  #expect(store.ttsVoice == "example-kokoro-heart")
  #expect(store.synthesisOptions().voice == "example-kokoro-heart")
  #expect(store.synthesisOptions().mingTask == .speech)
}

@MainActor @Test func aDifferentBenchmarkModelDoesNotInheritMingTaskControls() throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let ming = mingChoices()
  let choices = DemoTTSModelServices(
    voices: { directory in
      if directory.lastPathComponent.hasPrefix("pocket") { return ["alba", "anna"] }
      return try ming.voices(directory)
    },
    languages: { directory in
      if directory.lastPathComponent.hasPrefix("pocket") {
        return [.init(id: "en", name: "English", voices: ["alba", "anna"])]
      }
      return try ming.languages(directory)
    })
  let store = PlaygroundStore(root: root, ttsModels: choices)
  store.ttsModelID = "ming-tts-0.5b"
  store.changeTTSModel()
  store.mingMode = .instruction
  store.mingInstruction = "Speak calmly."
  let other = try GladeModelCatalog.model("pocket-2m")
  let options = store.benchmarkSynthesisOptions(for: other)
  #expect(options.mingTask == .speech)
  #expect(options.mingSpeaker == nil)
  #expect(options.language == GladeLanguage(identifier: "en"))
  #expect(options.voice == "alba")
}

@MainActor @Test func switchingMingFamiliesClearsThePreviousTaskAndVoice() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let dense = mingChoices()
  let examples = ExampleVoices.forModel(.mingTiny).map(\.id)
  let choices = DemoTTSModelServices(
    voices: { directory in
      if directory.lastPathComponent == "ming-tts-tiny" { return examples }
      return try dense.voices(directory)
    },
    languages: { directory in
      if directory.lastPathComponent == "ming-tts-tiny" {
        return [.init(id: "en", name: "English", voices: examples)]
      }
      return try dense.languages(directory)
    })
  let store = PlaygroundStore(root: root, ttsModels: choices)
  store.installed = ["ming-tts-0.5b", "ming-tts-tiny"]
  store.ttsModelID = "ming-tts-0.5b"
  store.changeTTSModel()
  store.mingMode = .instruction
  store.mingInstruction = "Speak calmly."
  store.ttsModelID = "ming-tts-tiny"
  store.changeTTSModel()
  #expect(store.mingMode == .standard)
  #expect(store.synthesisOptions().mingTinyTask == .speech)
  #expect(store.synthesisOptions().mingTask == .speech)
  #expect(store.synthesisOptions().voice == "example-kokoro-heart")
  store.mingMode = .voiceDesign
  store.mingInstruction = "A bright narrator."
  store.ttsModelID = "ming-tts-0.5b"
  store.changeTTSModel()
  #expect(store.mingMode == .standard)
  #expect(store.synthesisOptions().mingTinyTask == .speech)
  #expect(store.synthesisOptions().mingTask == .speech)
  #expect(store.synthesisOptions().voice == "example-kokoro-heart")
}
