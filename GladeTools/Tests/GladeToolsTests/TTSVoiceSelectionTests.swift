import AVFoundation
import CryptoKit
import Foundation
import Glade
import Testing

@testable import GladeTools

@Test func mingHeartUsesTheQualifiedShortReferenceAndExactTranscript() throws {
  let expected =
    "A quiet path leads through the trees. The air is fresh, and the morning light rests on the leaves."
  var options = SynthesisOptions()
  options.voice = "example-kokoro-heart"
  let dense = try #require(try TTSRuntime.mingReferenceInput(options: options))
  let tiny = try #require(try TTSRuntime.tinyReferences(options).first)
  #expect(dense.audio == tiny.audio.audioURL)
  #expect(dense.transcript == expected)
  #expect(tiny.transcript == expected)
  let fingerprint = SHA256.hash(data: try Data(contentsOf: dense.audio))
    .map { String(format: "%02x", $0) }.joined()
  #expect(fingerprint == "625af9d5df33a61e9f300bd24c4332f8fe339fcbb782b0d10b6e07f05705b175")
  let audio = try AVAudioFile(forReading: dense.audio)
  #expect(abs(Double(audio.length) / audio.fileFormat.sampleRate - 5.975) < 1e-6)
  for family: ModelFamily in [.moss, .mossLocal, .mossNano] {
    let original = try #require(ExampleVoices.forModel(family).first { $0.id == options.voice })
    #expect(original.audioURL != dense.audio)
    #expect(original.codesURL(for: family) != nil)
    #expect(original.transcript?.hasSuffix("We pause for a moment to listen.") == true)
  }
}

@Test func mingTinyNamedPresetsResolveWithoutReferenceAudioOrLanguagePrompt() throws {
  let inventory = ["US_James": "en", "US_Stella": "en", "灵小柔": "zh"]
  var options = SynthesisOptions()
  options.voice = "US_Stella"
  options.language = .english
  let resolved = try TTSRuntime.tinyOptions(options, builtinVoices: inventory)
  #expect(resolved.mingTinyTask == .voice("US_Stella"))
  #expect(resolved.voice == nil)
  #expect(resolved.language == nil)
  #expect(try TTSRuntime.tinyReferences(resolved).isEmpty)
  let request = TTSRuntime.requests(["Hello."], options: options, family: .mingTiny)[0]
  #expect(request.voice == nil)
  #expect(request.language == nil)
  options.language = GladeLanguage(identifier: "fr")!
  #expect(throws: GladeCatalogError.self) {
    try TTSRuntime.tinyOptions(options, builtinVoices: inventory)
  }
  options.language = GladeLanguage(identifier: "zh")!
  options.voice = "灵小柔"
  #expect(
    try TTSRuntime.tinyOptions(options, builtinVoices: inventory).mingTinyTask == .voice("灵小柔"))
  options.mingTinyTask = .emotion(.happy)
  #expect(throws: GladeCatalogError.self) {
    try TTSRuntime.tinyOptions(options, builtinVoices: inventory)
  }
  options.mingTinyTask = .speech
  options.voice = "unknown-preset"
  #expect(throws: GladeCatalogError.self) {
    try TTSRuntime.tinyOptions(options, builtinVoices: inventory)
  }
  options.voice = "example-kokoro-heart"
  let reference = try TTSRuntime.tinyOptions(options, builtinVoices: inventory)
  #expect(reference.mingTinyTask == .speech)
  #expect(reference.voice == options.voice)
  #expect(reference.language == GladeLanguage(identifier: "zh")!)
  #expect(TTSRuntime.requests(["你好。"], options: reference, family: .mingTiny)[0].language == GladeLanguage(identifier: "zh")!)
  options.voice = nil
  options.language = nil
  options.mingTinyTask = .voice("US_James")
  #expect(
    try TTSRuntime.tinyOptions(options, builtinVoices: inventory).mingTinyTask
      == options.mingTinyTask)
  options.mingTinyTask = .voice("unknown-preset")
  #expect(throws: GladeCatalogError.self) {
    try TTSRuntime.tinyOptions(options, builtinVoices: inventory)
  }
}

@Test func mingTinyReferenceRoutingKeepsTranscriptsAndRejectsUnconditionedSpeech() throws {
  #expect(ModelFamily.mingTiny.acceptsReferenceAudio)
  #expect(!ModelFamily.mingTiny.supportsUnconditionedVoice)
  var options = SynthesisOptions()
  let automatic = try TTSRuntime.tinyReferences(options)
  #expect(automatic.count == 1)
  #expect(
    automatic[0].audio.audioURL
      == ExampleVoices.all.first { $0.id == "example-reader-b" }?.audioURL)
  for language in ["en", "zh", "de", "es", "fr", "ko", "ja"] {
    options.language = GladeLanguage(identifier: language)!
    let reference = try TTSRuntime.tinyReferences(options)
    #expect(reference[0].audio.audioURL == automatic[0].audio.audioURL)
    #expect(reference[0].transcript == automatic[0].transcript)
  }
  for example in ExampleVoices.forModel(.mingTiny) {
    options.voice = example.id
    try options.validateInput(for: .mingTiny)
    let references = try TTSRuntime.tinyReferences(options)
    #expect(references.count == 1)
    #expect(references[0].transcript == example.transcript)
    #expect(references[0].audio.audioURL == example.audioURL)
    #expect(TTSRuntime.requests(["Hello."], options: options, family: .mingTiny)[0].voice == nil)
  }
  options.mingTinyTask = .voiceDesign("A warm voice.")
  #expect(throws: GladeCatalogError.self) { try TTSRuntime.tinyReferences(options) }
  options.voice = nil
  #expect(try TTSRuntime.tinyReferences(options).isEmpty)
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .pocket) }
  options.mingTinyTask = .podcast
  #expect(throws: GladeCatalogError.self) { try TTSRuntime.tinyReferences(options) }
  options.mingTinyTask = .instruction("Speak warmly.")
  #expect(try TTSRuntime.tinyReferences(options).isEmpty)
}

@Test func mingTinyMetadataTakesPrecedenceOverLanguageDirectoryHeuristic() throws {
  let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(
    at: directory.appending(path: "language"), withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  try Data(#"{"model_family":"mingTinyTTS"}"#.utf8).write(
    to: directory.appending(path: "metadata.json"))
  #expect(try TTSRuntime.family(at: directory) == .mingTiny)
  #expect(try ModelPreparation.family(at: directory) == .mingTiny)
  let model = try GladeModelCatalog.model("ming-tts-tiny")
  #expect(model.includes("language/weights.bin"))
  #expect(model.includes("audio/encoder-0.aimodel/main.mlirb"))
  #expect(model.includes("speaker/speaker-weights.safetensors"))
  #expect(!model.includes("reference/fixture.f32"))
}

@Test func nativeVoicesReachPocketAndMingRequests() {
  var options = SynthesisOptions()
  options.voice = "US_Emma"
  #expect(TTSRuntime.requests(["Hello."], options: options, family: .mingTTS)[0].voice == "US_Emma")
  options.voice = "alba"
  #expect(TTSRuntime.requests(["Hello."], options: options, family: .pocket)[0].voice == "alba")
  options.voice = "reader-a"
  for family: ModelFamily in [.moss, .mossLocal, .mossNano] {
    #expect(TTSRuntime.requests(["Hello."], options: options, family: family)[0].voice == nil)
  }
}

@Test func mingCuratedVoicesCarryTheirExactTranscriptWithoutBecomingNativeVoiceIDs() throws {
  let choices = ExampleVoices.forModel(.mingTTS)
  #expect(choices.map(\.id) == ExampleVoices.all.map(\.id))
  #expect(choices.count == 4)
  for voice in choices {
    var options = SynthesisOptions()
    options.voice = voice.id
    try options.validateInput(for: .mingTTS)
    let reference = try #require(try TTSRuntime.mingReferenceInput(options: options))
    #expect(reference.audio == voice.audioURL)
    #expect(reference.transcript == voice.transcript)
    #expect(!reference.transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    #expect(TTSRuntime.requests(["Hello."], options: options, family: .mingTTS)[0].voice == nil)
  }
  var native = SynthesisOptions()
  native.voice = "US_Emma"
  #expect(try TTSRuntime.mingReferenceInput(options: native) == nil)
  #expect(TTSRuntime.requests(["Hello."], options: native, family: .mingTTS)[0].voice == "US_Emma")
}

@Test func mingReferenceInputsAndTaskConflictsFailBeforeOpeningAWeightFile() throws {
  var options = SynthesisOptions()
  options.referenceAudio = URL(filePath: "/unused/reference.wav")
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .mingTTS) }
  options.referenceTranscript = " \n"
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .mingTTS) }
  options.referenceTranscript = "The words in the recording."
  try options.validateInput(for: .mingTTS)
  options.referenceAudio = nil
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .mingTTS) }
  options.referenceTranscript = nil
  options.voice = "US_Emma"
  options.mingTask = .emotion(.happy)
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .mingTTS) }
  options.voice = "example-reader-a"
  try options.validateInput(for: .mingTTS)
  #expect(TTSRuntime.requests(["Hello."], options: options, family: .mingTTS)[0].voice == nil)
  options.voice = nil
  options.mingTask = .instruction(" ")
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .mingTTS) }
  options.mingTask = .speech
  options.mingSpeaker = .zero
  try options.validateInput(for: .mingTTS)
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .pocket) }
}

@Test func newTTSProfilesSelectOnlyTheirOwnDistribution() throws {
  for variant in ["18m", "18m-refl", "7m", "7m-refl", "2m", "2m-refl"] {
    let model = try GladeModelCatalog.model("pocket-" + variant)
    #expect(model.prefix == "small/" + variant + "/")
    #expect(model.family == .pocket)
    #expect(model.includes("language.aimodel/main.mlirb"))
    #expect(model.includes("voice_encoder.aimodel/main.mlirb"))
    #expect(!model.includes("small/2m/metadata.json"))
  }
  let original = try GladeModelCatalog.model("pocket")
  #expect(original.includes("profiles/en/metadata.json"))
  #expect(!original.includes("small/18m/metadata.json"))
  let ming = try GladeModelCatalog.model("ming-tts-0.5b")
  #expect(ming.includes("encoder-0.aimodel/main.mlirb"))
  #expect(ming.includes("frontend/zh_tn_tagger.fst"))
  #expect(ming.includes("CODE-LICENSE"))
  #expect(!ming.includes("fixture/flow-main-noise.f16"))
}

@Test func mingZeroSpeakerRejectsAcousticReferencesBeforeLoadingModels() throws {
  var options = SynthesisOptions()
  options.mingSpeaker = .zero
  options.voice = "US_James"
  try options.validateInput(for: .mingTTS)
  options.voice = "example-reader-a"
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .mingTTS) }
  options.voice = nil
  options.referenceAudio = URL(filePath: "/unused/reference.wav")
  options.referenceTranscript = "The words in the recording."
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .mingTTS) }
  options.mingSpeaker = try .init(embedding: [Float](repeating: 0, count: 192))
  try options.validateInput(for: .mingTTS)
}

@Test func mingMetadataRoutesPreparationWithoutOpeningWeights() throws {
  let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  try Data(#"{"model_family":"mingTTS"}"#.utf8).write(
    to: directory.appending(path: "metadata.json"))
  #expect(try TTSRuntime.family(at: directory) == .mingTTS)
  #expect(try ModelPreparation.family(at: directory) == .mingTTS)
  #expect(ModelFamily.mingTTS.acceptsReferenceAudio)
  #expect(ModelFamily.mingTTS.supportsUnconditionedVoice)
}

@Test func ordinarySynthesisLeavesBatchSchedulingToTheModel() {
  #expect(SynthesisOptions().benchmarkBatchSize == nil)
}
