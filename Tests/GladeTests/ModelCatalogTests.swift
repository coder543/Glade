import Foundation
import Testing

@testable import Glade

@Test func speechCatalogMetadataIsCompleteAndStorageIsDistinct() throws {
  let models = GladeModelCatalog.models.filter(\.isCoreAISpeechModel)
  #expect(Set(models.map(\.id)).count == models.count)
  #expect(Set(models.map(\.speechStorageDirectory)).count == models.count)
  #expect(models.allSatisfy { $0.languageCodes?.isEmpty == false })
  #expect(models.allSatisfy { $0.speechDownloadFiles.contains("metadata.json") })
  #expect(try GladeModelCatalog.model("qwen-asr").supports(GladeLanguage(identifier: "fil-PH")!))
  for id in ["bark-plus", "bark-pro"] {
    let model = try GladeModelCatalog.model(id)
    #expect(model.languageCodes == ["en"])
    #expect(model.supports(GladeLanguage(identifier: "en-AU")!))
    #expect(!model.supports(GladeLanguage(identifier: "fr-FR")!))
    #expect(model.speechDownloadFiles.contains("decoder.bin"))
    #expect(!model.speechDownloadFiles.contains("decoder.f32"))
  }
}

@Test func cohere2CatalogDisablesRecordingVADForBothSizes() throws {
  for id in ["cohere-2", "cohere-2-nano"] {
    let model = try GladeModelCatalog.model(id)
    #expect(!model.supportsRecordingVAD)
    #expect(!model.trimsLongRecordingPauses)
  }
  for id in ["cohere", "qwen-asr"] {
    let model = try GladeModelCatalog.model(id)
    #expect(model.supportsRecordingVAD)
    #expect(model.trimsLongRecordingPauses)
  }
}

@Test func coreAISpeechCatalogSelectsRuntimeFilesAndExcludesUnrelatedSidecars() throws {
  let granite = try GladeModelCatalog.model("granite-4.1")
  let nano = try GladeModelCatalog.model("cohere-2-nano")
  #expect(granite.includes("embeddings.f16"))
  #expect(nano.includes("word-timestamp.f16"))
  #expect(nano.includes("word-timestamp-bias.f32"))
  #expect(!granite.includes("word-timestamp.f16"))
  #expect(!nano.includes("unrelated.bin"))
  #expect(!nano.includes("coreml-watch/model.bin"))
}

@Test(arguments: ["bark-plus", "bark-pro"])
func barkCatalogAcceptsPublishedPrecisionsAndPackedDecoderWithoutAppAssumptions(id: String) throws {
  let model = try GladeModelCatalog.model(id)
  let root = URL.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: root) }
  let source = "ConwayResearch/Underdog-Bark-3.0-" + (id == "bark-plus" ? "Plus" : "Pro")
  let metadata: [String: Any] = [
    "format": "parakeet-tdt-coreai-v1", "repository": source, "revision": "fixture",
    "precision": id == "bark-plus" ? "lut6a16" : "fp16", "frame_buckets": [768],
    "blank_id": 8192, "vocabulary_size": 8193, "durations": [0, 1, 2, 3, 4],
    "maximum_symbols_per_frame": 10, "leading_silence_samples": 4000,
    "subsampling_valid_mask": true, "decoder_storage": "packed-v1",
    "decoder_graph_layout": "batched-only", "encoder_stage_boundaries": [0, 4, 8, 12, 16, 20, 24],
  ]
  try JSONSerialization.data(withJSONObject: metadata).write(
    to: root.appending(path: "metadata.json"))
  let policy: [String: Any] = [
    "profile": "fast", "chunk_policy": "quiet", "chunk_seconds": 60,
    "encoder_concurrency": 2, "decoder": "ane", "decoder_batch_size": 64,
    "decoder_reuse_outputs": true, "decoder_cache_features": true,
  ]
  try JSONSerialization.data(withJSONObject: policy).write(to: root.appending(path: "runtime.json"))
  for file in model.speechDownloadFiles where !["metadata.json", "runtime.json"].contains(file) {
    try Data([1]).write(to: root.appending(path: file))
  }
  for name in ["subsampling", "decoder_batch"] + (0..<6).map({ "encoder_\($0)" }) {
    let graph = root.appending(path: name + ".aimodel")
    try FileManager.default.createDirectory(at: graph, withIntermediateDirectories: true)
    for file in ["main.mlirb", "main.hash", "metadata.json"] {
      try Data([1]).write(to: graph.appending(path: file))
    }
  }
  let files = try model.speechModelFiles(at: root)
  #expect(files.contains("decoder.bin"))
  #expect(files.contains("encoder_5.aimodel/main.mlirb"))
  #expect(
    files.allSatisfy { FileManager.default.fileExists(atPath: root.appending(path: $0).path) })
  let other = try GladeModelCatalog.model(id == "bark-plus" ? "bark-pro" : "bark-plus")
  #expect(throws: STTError.self) { try other.speechModelFiles(at: root) }
}
