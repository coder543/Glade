import Foundation
import Testing

@testable import Glade

@Test func fluidSpeechRequiresCompleteFrameCleanerMetadata() throws {
  let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  for name in [
    "encoder.aimodel", "subsampling.aimodel", "decoder.f32", "decoder.json",
    "vocabulary.json", "mel-filter.f32", "window.f32",
  ] {
    try Data().write(to: directory.appending(path: name))
  }
  let base: [String: Any] = [
    "format": "parakeet-tdt-coreai-v1", "repository": "FluidVoice-Labs/fluid-speech-pro",
    "revision": "test", "precision": "w8a16", "frame_buckets": [192],
    "blank_id": 8192, "vocabulary_size": 8193, "durations": [0, 1, 2, 3, 4],
    "maximum_symbols_per_frame": 10, "subsampling_valid_mask": true,
    "transcription_style": "verbatim",
    "frame_cleaner": [
      "width": 1024, "hidden_size": 1024, "kernel_size": 15, "padded_mel_frames": 1,
    ],
  ]
  func bundle(_ metadata: [String: Any]) throws -> ParakeetModelBundle {
    try JSONSerialization.data(withJSONObject: metadata).write(
      to: directory.appending(path: "metadata.json"))
    return try ParakeetModelBundle(directory: directory)
  }
  let complete = try bundle(base)
  #expect(complete.hasFrameCleaner)
  #expect(complete.transcriptionStyle == "verbatim")
  #expect(abs(complete.maximumAudioSeconds - 15.35) < 0.00001)
  for (key, value) in [
    (
      "frame_cleaner",
      ["width": 1024, "hidden_size": 1024, "kernel_size": 15, "padded_mel_frames": 0] as Any
    ),
    (
      "frame_cleaner",
      ["width": 1024, "hidden_size": 1024, "kernel_size": 7, "padded_mel_frames": 1] as Any
    ),
    ("subsampling_valid_mask", false), ("encoder_batch_size", 2),
    ("fused_subsampling", true), ("transcription_style", "unknown"),
  ] {
    var metadata = base
    metadata[key] = value
    #expect(throws: GraniteError.self) { try bundle(metadata) }
  }
  var missing = base
  missing.removeValue(forKey: "frame_cleaner")
  #expect(throws: GraniteError.self) { try bundle(missing) }
  missing = base
  missing.removeValue(forKey: "transcription_style")
  #expect(throws: GraniteError.self) { try bundle(missing) }
  var clean = base
  clean["transcription_style"] = "clean"
  #expect(try bundle(clean).transcriptionStyle == "clean")
  var other = base
  other["repository"] = "nvidia/parakeet-tdt-0.6b-v3"
  #expect(throws: GraniteError.self) { try bundle(other) }

  for style in [SpeechTranscriptionStyle.clean, .verbatim] {
    let catalog = try GladeModelCatalog.model("fluid-speech-pro-" + style.rawValue)
    #expect(catalog.transcriptionStyle == style)
    #expect(catalog.prefix == style.rawValue + "/")
    #expect(catalog.languageCodes?.count == 25)
    #expect(catalog.supports(Locale(identifier: "fr_FR")))
    #expect(!catalog.supports(Locale(identifier: "ja_JP")))
    #expect(catalog.speechDownloadFiles.contains("NOTICE"))
    #expect(catalog.includes("subsampling.aimodel/main.mlirb"))
    #expect(!catalog.includes("clean/metadata.json"))
    var metadata = base
    metadata["transcription_style"] = style.rawValue
    _ = try bundle(metadata)
    #expect(try catalog.speechModelNames(at: directory).contains("subsampling"))
    metadata["transcription_style"] = style == .clean ? "verbatim" : "clean"
    _ = try bundle(metadata)
    #expect(throws: GraniteError.self) { try catalog.speechModelNames(at: directory) }
  }
  #expect(
    try GladeModelCatalog.model("fluid-speech-pro-clean").speechStorageDirectory
      != GladeModelCatalog.model("fluid-speech-pro-verbatim").speechStorageDirectory)
}
