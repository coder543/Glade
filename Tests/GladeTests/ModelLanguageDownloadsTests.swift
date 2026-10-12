import Foundation
import Testing

@testable import Glade

@Test func languageDownloadsDeduplicateSharedAssetsAndRejectUnsafeSelections() throws {
  let catalog = try ModelLanguageDownloads(
    defaultLanguage: "en", sharedFiles: ["weights.bin"],
    languages: [
      .init(id: "en", name: "English", files: ["english.bin", "fallback.bin"]),
      .init(id: "fr", name: "French", files: ["french.bin", "fallback.bin"]),
    ], fileSizes: ["weights.bin": 100, "english.bin": 20, "french.bin": 30, "fallback.bin": 5])
  #expect(try catalog.bytes(for: ["en", "fr"]) == 155)
  #expect(try catalog.files(for: ["fr"]) == ["weights.bin", "french.bin", "fallback.bin"])
  #expect(throws: TTSError.self) { try catalog.files(for: []) }
  #expect(throws: TTSError.self) { try catalog.files(for: ["de"]) }
  #expect(throws: TTSError.self) {
    try ModelLanguageDownloads(
      defaultLanguage: "en", sharedFiles: ["../other/weights"],
      languages: [
        .init(id: "en", name: "English", files: ["english.bin"])
      ], fileSizes: ["../other/weights": 100, "english.bin": 20])
  }
}

@Test func onlyCompleteLanguageDownloadsAreAvailable() throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  let catalog = try ModelLanguageDownloads(
    defaultLanguage: "en", sharedFiles: ["weights.bin"],
    languages: [
      .init(id: "en", name: "English", files: ["english.bin"]),
      .init(id: "fr", name: "French", files: ["french.bin"]),
    ], fileSizes: ["weights.bin": 0, "english.bin": 0, "french.bin": 0])
  try Data().write(to: root.appending(path: "english.bin"))
  #expect(catalog.installed(at: root).isEmpty)
  try Data().write(to: root.appending(path: "weights.bin"))
  #expect(catalog.installed(at: root) == ["en"])
  try FileManager.default.createDirectory(
    at: root.appending(path: "french.bin"), withIntermediateDirectories: true)
  #expect(catalog.installed(at: root) == ["en"])
}

@Test func kokoroCanInstallFrenchWithoutEnglishOrJapanese() throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let names = ["text", "prosody", "acoustic", "vocoder"]
  for name in names {
    try FileManager.default.createDirectory(
      at: root.appending(path: name + ".aimodel"), withIntermediateDirectories: true)
  }
  for path in ["cpu.f32", "cpu.json", "ff_test.f32"]
    + MisakiFrontendReference.requiredFiles(for: .french).map({ "frontend/" + $0 })
  {
    let file = root.appending(path: path)
    try FileManager.default.createDirectory(
      at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data().write(to: file)
  }
  let metadata: [String: Any] = [
    "schema_version": 1, "model_family": "kokoro", "sample_rate": 24000,
    "token_capacity": 512, "frame_capacity": 4096, "style_dimension": 256,
    "voices": ["af_test", "ff_test", "jf_test"],
    "vocoder_batch_capacity": 1,
    "voice_languages": ["af_test": "en-US", "ff_test": "fr-FR", "jf_test": "ja"],
    "model_names": names, "normalization": "masked_full_utterance", "vocabulary": ["a": 1],
    "compute_units": Dictionary(uniqueKeysWithValues: names.map { ($0, "neural_engine") }),
    "frontend": [
      "format": "misaki-v1", "directory": "frontend", "languages": ["en-US", "fr-FR", "ja"],
    ],
  ]
  try JSONSerialization.data(withJSONObject: metadata).write(
    to: root.appending(path: "metadata.json"))
  let bundle = try KokoroModelBundle(directory: root)
  #expect(bundle.languages == [.french])
  #expect(bundle.supportedLanguages == [.americanEnglish, .french, .japanese])
  #expect(bundle.voices == ["ff_test"])
  #expect(bundle.defaultVoice == "ff_test")
  try FileManager.default.removeItem(at: root.appending(path: "frontend/multilingual/weights.f32"))
  #expect(throws: KokoroError.self) { try KokoroModelBundle(directory: root) }
}
