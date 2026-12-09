import Foundation
import Glade
import Testing

@testable import GladeTools

@Test func catalogHasUniqueIDsAndSafeProfiles() {
  let models = GladeModelCatalog.models
  #expect(Set(models.map(\.id)).count == models.count)
  #expect(models.allSatisfy { $0.prefix.isEmpty || $0.prefix.hasSuffix("/") })
}

@Test(arguments: ["bark-plus", "bark-pro"])
func barkCatalogUsesSharedParakeetASRAndIncludesNativePackedWeights(id: String) throws {
  let model = try GladeModelCatalog.model(id)
  #expect(model.family == .parakeet && model.task == .asr)
  #expect(model.prefix.isEmpty)
  #expect(model.includes("decoder.bin"))
  #expect(model.includes("decoder-packed.json"))
  #expect(model.includes("encoder_5.aimodel/main.mlirb"))
  #expect(!model.includes("coreml/encoder.mlpackage/weights.bin"))
}
@Test func streamingFileOptionsNeverSilentlyIgnoreAlignmentOrScheduling() throws {
  var options = ASROptions()
  options.wordTimings = .requested
  try options.validateStreamingFileOptions()
  options.wordTimings = .highQuality
  #expect(throws: GladeCatalogError.self) { try options.validateStreamingFileOptions() }
  options.wordTimings = .requested
  options.vadDirectory = URL(filePath: "/unused/fake-vad")
  #expect(throws: GladeCatalogError.self) { try options.validateStreamingFileOptions() }
  options.vadDirectory = nil
  options.encoderConcurrency = 4
  #expect(throws: GladeCatalogError.self) { try options.validateStreamingFileOptions() }
}
@Test func synthesisInputRejectsUnsupportedOrAmbiguousControlsBeforeLoading() throws {
  var options = SynthesisOptions()
  options.referenceAudio = URL(filePath: "/unused/voice.wav")
  options.referenceEncoder = URL(filePath: "/unused/encoder")
  try options.validateInput(for: .moss)
  try options.validateInput(for: .mossNano)
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .kokoro) }
  options.voice = "example-reader-a"
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .moss) }
  options.voice = nil
  options.referenceAudio = nil
  options.referenceEncoder = nil
  options.phonemes = true
  #expect(throws: GladeCatalogError.self) { try options.validateInput(for: .pocket) }
  try options.validateInput(for: .paradee)
}
@Test func nanoMetadataRoutesSynthesisAndPreparationWithoutOpeningWeights() throws {
  let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  try Data(#"{"model_family":"mossNano"}"#.utf8).write(
    to: directory.appending(path: "metadata.json"))
  #expect(try TTSRuntime.family(at: directory) == .mossNano)
  #expect(try ModelPreparation.family(at: directory) == .mossNano)
  let model = GladeCatalogModel("nano", "Nano", "unused/nano", task: .tts, family: .mossNano)
  #expect(model.includes("global.aimodel/main.mlirb"))
  #expect(model.includes("codec/codec-1-0.aimodel/main.mlirb"))
  #expect(!model.includes("voice-encoder/projections.safetensors"))
}
@Test func emptySynthesisDoesNotOpenAModel() async {
  await #expect(throws: GladeCatalogError.self) {
    try await TTSRuntime.synthesize(
      directory: URL(filePath: "/unused/model"), texts: [], receive: { _ in })
  }
}
@Test func distributionSelectionExcludesOtherProfiles() throws {
  let kokoro = try GladeModelCatalog.model("kokoro")
  #expect(kokoro.includes("text.aimodel/main.mlirb"))
  #expect(kokoro.includes("af_heart.f32"))
  #expect(!kokoro.includes("coreml-watch/bundle.tar"))
  #expect(!kokoro.includes("fast/encoder.aimodel/main.mlirb"))
  let moss = try GladeModelCatalog.model("moss")
  #expect(moss.includes("language/mapped-weights.bin"))
  #expect(moss.includes("codec/stage0.aimodel/main.mlirb"))
  #expect(!moss.includes("voice-encoder/model.safetensors"))
  let local = try GladeModelCatalog.model("moss-local")
  #expect(local.family == .mossLocal)
  #expect(local.includes("language/weights.bin"))
  #expect(local.includes("codec/codec-0-0.aimodel/main.mlirb"))
  #expect(!local.includes("voice-encoder/encoder-1-0.safetensors"))
}
@Test func publicationReplacesOnlyOneModel() throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let destination = root.appending(path: "model")
  let sibling = root.appending(path: "other")
  let stage = root.appending(path: "stage")
  for d in [destination, sibling, stage] {
    try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
  }
  try Data("old".utf8).write(to: destination.appending(path: "weights"))
  try Data("new".utf8).write(to: stage.appending(path: "weights"))
  try Data("unrelated".utf8).write(to: sibling.appending(path: "weights"))
  try GladeModelStore.publish(stage, at: destination)
  #expect(try String(contentsOf: destination.appending(path: "weights"), encoding: .utf8) == "new")
  #expect(
    try String(contentsOf: sibling.appending(path: "weights"), encoding: .utf8) == "unrelated")
}

@Test func parserRejectsMissingRepeatedAndUnknownOptions() throws {
  #expect(throws: GladeCatalogError.self) { try CommandArguments(["--model"], values: ["--model"]) }
  #expect(throws: GladeCatalogError.self) {
    try CommandArguments(["--model", "one", "--model", "two"], values: ["--model"])
  }
  #expect(throws: GladeCatalogError.self) { try CommandArguments(["--typo"], values: []) }
  let parsed = try CommandArguments(["--model", "bundle", "--", "-audio.wav"], values: ["--model"])
  #expect(parsed.positionals == ["-audio.wav"])
  #expect(try parsed.require("--model") == "bundle")
  #expect(throws: GladeCatalogError.self) {
    try CommandArguments(["--batch", "0"], values: ["--batch"]).integer(
      "--batch", default: 1, range: 1...64)
  }
}
@Test func medianRetainsTheMatchingPassRatherThanAveragingOtherFields() throws {
  struct Sample {
    let seconds: Double
    let audio: Double
  }
  let result = try BenchmarkSelection.median(
    [Sample(seconds: 3, audio: 30), Sample(seconds: 1, audio: 10), Sample(seconds: 2, audio: 20)],
    duration: \.seconds)
  #expect(result.seconds == 2)
  #expect(result.audio == 20)
  #expect(throws: GladeCatalogError.self) { try BenchmarkSelection.median([Double.nan], duration: { $0 }) }
  #expect(throws: GladeCatalogError.self) { try BenchmarkSelection.batches([1, 4], capacity: 2) }
}

@Test func curatedVoicesHaveMatchingEncodedResources() throws {
  let voices = ExampleVoices.all
  #expect(voices.count == 4)
  #expect(Set(voices.map(\.id)).count == 4)
  for voice in voices {
    let audio = try #require(voice.audioURL)
    for (family, schema, books) in [
      (ModelFamily.moss, 1, 32), (.mossLocal, 2, 12), (.mossNano, 3, 16),
    ] {
      let codes = try #require(voice.codesURL(for: family))
      let payload =
        try JSONSerialization.jsonObject(with: Data(contentsOf: codes)) as! [String: Any]
      #expect(payload["schemaVersion"] as? Int == schema)
      #expect(
        payload["audioFingerprint"] as? String
          == (try Glade.TTSVoiceReference(audioURL: audio).audioFingerprint()))
      let values = try #require(payload["codes"] as? [Int])
      #expect(!values.isEmpty && values.count.isMultiple(of: books))
      #expect(values.allSatisfy { (0..<1024).contains($0) })
    }
    #expect(!voice.attribution.isEmpty && !voice.license.isEmpty)
  }
}

@Test func exampleVoiceChoicesAreAvailableToEveryReferenceConditionedModel() throws {
  let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  let expected = ExampleVoices.all.map(\.id)
  for family in [ModelFamily.moss, .mossLocal, .mossNano] {
    if family == .mossNano {
      try FileManager.default.removeItem(at: directory.appending(path: "language"))
      try Data(#"{"model_family":"mossNano"}"#.utf8).write(
        to: directory.appending(path: "metadata.json"))
    } else {
      try FileManager.default.createDirectory(
        at: directory.appending(path: "language"), withIntermediateDirectories: true)
      try JSONSerialization.data(withJSONObject: [
        "model_type": family == .mossLocal ? "moss_tts_local" : "moss_tts"
      ]).write(to: directory.appending(path: "language/config.json"))
    }
    #expect(try TTSRuntime.voices(at: directory) == expected)
    #expect(family.supportsUnconditionedVoice)
    #expect(family.acceptsReferenceAudio)
  }
  #expect(ExampleVoices.forModel(.pocket).map(\.id) == ExampleVoices.all.map(\.id))
  #expect(!ModelFamily.pocket.supportsUnconditionedVoice)
  for family in [ModelFamily.kokoro, .paradee] {
    #expect(!family.supportsUnconditionedVoice)
    #expect(ExampleVoices.forModel(family).isEmpty)
  }
}

@Test func namedReferencesAreConsumedBeforeSubmittingText() {
  var options = SynthesisOptions()
  options.voice = "example-reader-a"
  #expect(TTSRuntime.requests(["Hello"], options: options, family: .mossNano).first?.voice == nil)
  #expect(
    TTSRuntime.requests(["Hello"], options: options, family: .pocket).first?.voice
      == "example-reader-a")
  options.voice = nil
  #expect(TTSRuntime.requests(["Hello"], options: options, family: .mossNano).first?.voice == nil)
  options.voice = "af_heart"
  #expect(
    TTSRuntime.requests(["Hello"], options: options, family: .kokoro).first?.voice == "af_heart")
}

@Test func referenceCodesRejectWrongCodecAudioAndMalformedDataWithoutLoadingModels() throws {
  let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  for family in [ModelFamily.mossLocal, .mossNano] {
    for voice in ExampleVoices.forModel(family) {
      let audio = try #require(voice.audioURL)
      let codes = try #require(voice.codesURL(for: family))
      let payload =
        try JSONSerialization.jsonObject(with: Data(contentsOf: codes)) as! [String: Any]
      let metadata = [
        "schema_version": payload["schemaVersion"]!, "revision": payload["codecRevision"]!,
      ]
      try JSONSerialization.data(withJSONObject: metadata).write(
        to: directory.appending(path: "metadata.json"))
      let loaded = try TTSRuntime.loadFrameCodes(
        audio: audio, codes: codes, codec: directory, family: family)
      #expect(loaded.map(Int.init) == payload["codes"] as? [Int])
      let other = try #require(ExampleVoices.all.first { $0.id != voice.id }?.audioURL)
      #expect(throws: GladeCatalogError.self) {
        try TTSRuntime.loadFrameCodes(audio: other, codes: codes, codec: directory, family: family)
      }
      for change: [String: Any] in [
        ["codecRevision": String(repeating: "0", count: 40)],
        ["schemaVersion": 99], ["codes": [1024]], ["codes": []], ["audioSeconds": 601.0],
      ] {
        var invalid = payload
        invalid.merge(change) { _, changed in changed }
        let path = directory.appending(path: "invalid.json")
        try JSONSerialization.data(withJSONObject: invalid).write(to: path)
        #expect(throws: GladeCatalogError.self) {
          try TTSRuntime.loadFrameCodes(audio: audio, codes: path, codec: directory, family: family)
        }
      }
      let otherFamily: ModelFamily = family == .mossLocal ? .mossNano : .mossLocal
      #expect(throws: GladeCatalogError.self) {
        try TTSRuntime.loadFrameCodes(
          audio: audio, codes: codes, codec: directory, family: otherFamily)
      }
    }
  }
}
@Test func failedPublicationRestoresPreviousBundle() throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let destination = root.appending(path: "model")
  try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
  try Data("original".utf8).write(to: destination.appending(path: "weights"))
  #expect(throws: (any Error).self) {
    try GladeModelStore.publish(root.appending(path: "missing"), at: destination)
  }
  #expect(
    try String(contentsOf: destination.appending(path: "weights"), encoding: .utf8) == "original")
}

@Test func coreMLSelectionIncludesCompiledGraphsOnly() throws {
  let model = try GladeModelCatalog.model("parakeet-110-coreml")
  #expect(model.includes("encoder.mlmodelc/metadata.json"))
  #expect(model.includes("encoder.mlmodelc/weights/weight.bin"))
  #expect(!model.includes("encoder.mlpackage/Manifest.json"))
  #expect(!model.includes("encoder.mlpackage/Data/com.apple.CoreML/weights/weight.bin"))
  #expect(!model.includes("coreml-watch/bundle.tar"))
  #if os(iOS)
    #expect(model.prefix == "coreml-ios/")
  #else
    #expect(model.prefix == "coreml-macos/")
  #endif
}

@Test func removingLanguageKeepsSharedFrontendAndUnrelatedModel() async throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = GladeModelStore(root: root)
  let model = try GladeModelCatalog.model("kokoro")
  let directory = store.directory(for: model)
  let names = ["text", "prosody", "acoustic", "vocoder"]
  let frontend = MisakiFrontendReference.requiredFiles(for: .americanEnglish).map {
    "frontend/" + $0
  }
  let british = MisakiFrontendReference.requiredFiles(for: .britishEnglish).map { "frontend/" + $0 }
  let common = ["metadata.json", "cpu.f32", "cpu.json"] + names.map { $0 + ".aimodel/main.mlirb" }
  for path in Set(common + frontend + british + ["af_test.f32", "bf_test.f32"]) {
    let file = directory.appending(path: path)
    try FileManager.default.createDirectory(
      at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data().write(to: file)
  }
  let metadata: [String: Any] = [
    "schema_version": 1, "model_family": "kokoro", "sample_rate": 24000,
    "token_capacity": 512, "frame_capacity": 1280, "style_dimension": 256,
    "vocoder_batch_capacity": 1,
    "voices": ["af_test", "bf_test"], "voice_languages": ["af_test": "en-US", "bf_test": "en-GB"],
    "model_names": names, "normalization": "masked_full_utterance", "vocabulary": ["a": 1],
    "compute_units": Dictionary(uniqueKeysWithValues: names.map { ($0, "neural_engine") }),
    "frontend": ["format": "misaki-v1", "directory": "frontend", "languages": ["en-US", "en-GB"]],
  ]
  try JSONSerialization.data(withJSONObject: metadata).write(
    to: directory.appending(path: "metadata.json"))
  let all = Set(common + frontend + british + ["af_test.f32", "bf_test.f32"])
  let manifest = try ModelLanguageDownloads(
    defaultLanguage: "en-US", sharedFiles: common,
    languages: [
      .init(id: "en-US", name: "English US", files: frontend + ["af_test.f32"]),
      .init(id: "en-GB", name: "English UK", files: british + ["bf_test.f32"]),
    ], fileSizes: Dictionary(uniqueKeysWithValues: all.map { ($0, Int64(0)) }))
  try JSONEncoder().encode(manifest).write(
    to: directory.appending(path: ModelLanguageDownloads.filename))
  let sibling = root.appending(path: "pocket/user-data")
  try FileManager.default.createDirectory(
    at: sibling.deletingLastPathComponent(), withIntermediateDirectories: true)
  try Data("untouched".utf8).write(to: sibling)
  try await store.removeLanguage("en-GB", from: model)
  #expect(try await store.installedLanguages(model) == ["en-US"])
  #expect(try KokoroModelBundle(directory: directory).voices == ["af_test"])
  #expect(
    FileManager.default.fileExists(atPath: directory.appending(path: "frontend/weights.f32").path))
  #expect(
    !FileManager.default.fileExists(
      atPath: directory.appending(path: "frontend/multilingual/weights.f32").path))
  #expect(try String(contentsOf: sibling, encoding: .utf8) == "untouched")
}
