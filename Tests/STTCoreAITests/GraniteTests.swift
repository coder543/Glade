import Foundation
import Testing
@testable import STTCoreAI

#if canImport(CoreAI)
@Test func directTilePackingPreservesPaddingAndValues() {
    let input = GraniteTileTensor((0..<91).map { Float16($0) / 100 }, 7, 13)
    for start in [-40, -13, -4, 0, 5, 12, 13, 20] {
        for width in [1, 7, 16, 32] {
            #expect(GraniteTileTensor(input.arrayTile(start, width)).values == input.tile(start, width).values)
        }
    }
    #expect(GraniteTileTensor(input.array()).values == input.values)
}

#endif

@Test func vectorPackingPreservesAllFiniteHalfValuesAndRounding() {
    let halves = (0...UInt16.max).map(Float16.init(bitPattern:)).filter { !$0.isNaN }
    let floats = GraniteFloatPacking.promote(halves)
    #expect(zip(floats, halves).allSatisfy { $0.bitPattern == Float($1).bitPattern })
    let probes = floats + (0..<100_000).map { sin(Float($0)) * 100 }
    let rounded = GraniteFloatPacking.demote(probes)
    #expect(zip(rounded, probes).allSatisfy { $0.bitPattern == Float16($1).bitPattern })
    #expect(GraniteFloatPacking.promote([]).isEmpty)
    #expect(GraniteFloatPacking.demote([]).isEmpty)
    GraniteAttentionMerger.selfTest()
}

@Test func ctcKeepsRepeatedTokensSeparatedByBlank() {
    #expect(GraniteCTC.collapse([3, 3, 0, 3, 4, 4, 0], blank: 0) == [3, 3, 4])
    #expect(GraniteCTC.editSlots([], blank: 0) == Array(repeating: 0, count: 8))
    #expect(GraniteCTC.editSlots([3, 4], blank: 0, minimum: 1) == [0, 3, 0, 4, 0])
}

@Test func partitionTiesKeepFirstAndInvalidIndicesFail() throws {
    #expect(try GraniteCTC.winners(scores: [2, 1, 2, 3], indices: [4, 5, 6, 7],
                                  positions: 2, partitionSize: 2048, vocabularySize: 4096) == [4, 2055])
    #expect(throws: GraniteError.self) {
        try GraniteCTC.winners(scores: [1], indices: [2048], positions: 1,
                              partitionSize: 2048, vocabularySize: 4096)
    }
}

@Test func byteLevelDecodeJoinsBytesAcrossTokens() throws {
    let data = Data(#"{"model":{"type":"BPE","vocab":{"Ġcaf":0,"Ã":1,"©":2,"<blank>":3}},"decoder":{"type":"ByteLevel"},"added_tokens":[{"id":3,"special":true}]}"#.utf8)
    let decoder = try GraniteTokenDecoder(data: data)
    #expect(try decoder.decode([0, 1, 2, 3]) == " café")
}

@Test func silenceFeaturesHaveReferenceFloorAndStackedFrameCount() throws {
    let features = try GraniteFeatures().extract(Array(repeating: 0, count: 1600))
    #expect(features.count == 5 * 160)
    #expect(features.allSatisfy { $0 == -1.5 })
}

@Test func shapeSelectionUsesSmallestWholeContextCapacity() throws {
    let buckets = [256, 512, 1024, 2048]
    #expect(try GraniteModelBundle.capacity(for: 256, buckets: buckets) == 256)
    #expect(try GraniteModelBundle.capacity(for: 257, buckets: buckets) == 512)
    #expect(try GraniteModelBundle.capacity(for: 1600, buckets: buckets) == 2048)
    #expect(throws: GraniteError.self) { try GraniteModelBundle.capacity(for: 2049, buckets: buckets) }
    #expect(throws: GraniteError.self) { try GraniteModelBundle.capacity(for: -1, buckets: buckets) }
}

@Test func shapeMetadataRejectsDuplicatesAndUnorderedCapacities() {
    #expect(GraniteModelBundle.validBuckets([600, 1200, 3000], multiple: 200, maximum: 60_000))
    #expect(!GraniteModelBundle.validBuckets([1200, 600], multiple: 200, maximum: 60_000))
    #expect(!GraniteModelBundle.validBuckets([600, 600], multiple: 200, maximum: 60_000))
    #expect(!GraniteModelBundle.validBuckets([601], multiple: 200, maximum: 60_000))
}

@Test func oversizedExportCannotExtendLearnedEditorContext() throws {
    for (positions, configured) in [(8192, 4096), (512, 8192)] {
        let url = try metadataFixture(frames: 1200, positions: positions, configured: configured)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: GraniteError.self) { try GraniteModelBundle(directory: url) }
    }
}

@Test func audioPreflightAccountsForMinimumEditorSlots() throws {
    let url = try metadataFixture(frames: 60_000, positions: 4096, configured: 4096)
    defer { try? FileManager.default.removeItem(at: url) }
    let bundle = try GraniteModelBundle(directory: url)
    #expect(bundle.maximumAudioSeconds == 408.8)
}

@Test func chunkerPreservesEverySampleAndChoosesQuietBoundary() throws {
    var audio = (0..<(131 * 16000 + 17)).map { Float($0 % 97) / 97 }
    for i in (51 * 16000)..<(52 * 16000) { audio[i] = 0 }
    var chunker = try GraniteChunker()
    var recovered: [Float] = []
    var starts: [Int64] = []
    for left in stride(from: 0, to: audio.count, by: 15 * 16000) {
        chunker.append(Array(audio[left..<min(audio.count, left + 15 * 16000)]))
        #expect(chunker.bufferedSamples <= 75 * 16000)
        while let chunk = chunker.next() {
            starts.append(chunk.startSample)
            #expect(chunk.startSample == recovered.count)
            #expect(chunk.samples.count <= 60 * 16000)
            recovered += chunk.samples
        }
    }
    while let chunk = chunker.next(final: true) {
        #expect(chunk.startSample == recovered.count)
        recovered += chunk.samples
    }
    #expect(recovered == audio)
    #expect(starts.count >= 2)
    #expect(starts[1] >= 51 * 16000 && starts[1] <= 52 * 16000)
    #expect(chunker.bufferedSamples == 0)
}

@Test func exactCapacityRecordingAndShortTailAreRetained() throws {
    var chunker = try GraniteChunker(maximumSeconds: 1)
    chunker.append(Array(repeating: 1, count: 16000))
    #expect(chunker.next() == nil)
    #expect(chunker.next(final: true)?.samples.count == 16000)
    chunker.append([0.5, 0.25])
    let next = chunker.next(final: true)
    let tail = try #require(next)
    #expect(tail.startSample == 16000)
    #expect(tail.samples == [0.5, 0.25])
}

@Test func fixedExportChunkLimitAccountsForWorstCaseDraft() throws {
    let url = try metadataFixture(frames: 1200, positions: 512, configured: 4096)
    defer { try? FileManager.default.removeItem(at: url) }
    let bundle = try GraniteModelBundle(directory: url)
    let frames = Int(bundle.maximumChunkSeconds * 50)
    #expect(frames / 5 + 2 * ((frames + 3) / 4) + 1 <= 512)
    #expect(bundle.maximumChunkSeconds < bundle.maximumAudioSeconds)
}

@Test func experimentalFusedBundleValidatesItsDeclaredFallbackAssets() throws {
    let url = try metadataFixture(frames: 1200, positions: 512, configured: 4096)
    defer { try? FileManager.default.removeItem(at: url) }
    let metadataURL = url.appendingPathComponent("metadata.json")
    var metadata = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: metadataURL)) as? [String: Any])
    metadata.merge(["layout": "tiled-v1", "encoder_tile": 1200, "encoder_halo": 200,
                    "query_tile": 1024, "key_tile": 1024, "editor_layers_per_stage": 1,
                    "fused_editor": true, "split_editor_assets": true]) { _, new in new }
    try JSONSerialization.data(withJSONObject: metadata).write(to: metadataURL)
    let names = (0..<16).map { "encoder_\($0)" } + ["attention"]
        + (0..<40).flatMap { ["editor_\($0)", "editor_\($0)_project", "editor_\($0)_finish"] }
    for name in names {
        let model = url.appendingPathComponent(name + ".aimodel")
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        for file in ["main.mlirb", "main.hash", "metadata.json"] { try Data().write(to: model.appendingPathComponent(file)) }
    }
    let bundle = try GraniteModelBundle(directory: url)
    #expect(bundle.editorPositions == 4096)
    #expect(bundle.maximumChunkSeconds == 60)
    #expect(bundle.tiles?.fusedEditor == true)
    try FileManager.default.removeItem(at: url.appendingPathComponent("editor_39_finish.aimodel"))
    #expect(throws: GraniteError.self) { try GraniteModelBundle(directory: url) }
}

@Test func fusedOnlyBundleNeedsNoFallbackGraphsAndHonorsItsCapacity() throws {
    let url = try metadataFixture(frames: 1200, positions: 1024, configured: 4096)
    defer { try? FileManager.default.removeItem(at: url) }
    let metadataURL = url.appendingPathComponent("metadata.json")
    var metadata = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: metadataURL)) as? [String: Any])
    metadata.merge(["layout": "tiled-v1", "encoder_tile": 1200, "encoder_halo": 200,
                    "query_tile": 1024, "key_tile": 1024, "editor_layers_per_stage": 1,
                    "fused_editor": true, "fused_editor_only": true, "split_editor_assets": false]) { _, new in new }
    try JSONSerialization.data(withJSONObject: metadata).write(to: metadataURL)
    for name in (0..<16).map({ "encoder_\($0)" }) + (0..<40).map({ "editor_\($0)" }) {
        let model = url.appendingPathComponent(name + ".aimodel")
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        for file in ["main.mlirb", "main.hash", "metadata.json"] { try Data().write(to: model.appendingPathComponent(file)) }
    }
    let bundle = try GraniteModelBundle(directory: url)
    #expect(bundle.editorPositions == 1024)
    #expect(bundle.maximumChunkSeconds == 60)
    #expect(bundle.modelNames.count == 59)
    #expect(!bundle.modelNames.contains("attention"))
    #expect(bundle.preparationFunctions.values.allSatisfy { $0 == "main" })
    for invalid in [["editor_positions": 2048], ["split_editor_assets": true], ["fused_editor": false]] as [[String: Any]] {
        let bad = metadata.merging(invalid) { _, value in value }
        try JSONSerialization.data(withJSONObject: bad).write(to: metadataURL)
        #expect(throws: GraniteError.self) { try GraniteModelBundle(directory: url) }
    }
    let shared = metadata.merging(["editor_position_buckets": [288, 704, 832, 928, 1024]]) { _, value in value }
    try JSONSerialization.data(withJSONObject: shared).write(to: metadataURL)
    let shaped = try GraniteModelBundle(directory: url)
    #expect(shaped.modelNames == bundle.modelNames)
    #expect(shaped.editorPositions == 1024)
    #expect(shaped.preparationFunctions["editor_39"] == "main_positions_288")
    #expect(shaped.preparationFunctions["editor_head"] == "main")
    #expect(shaped.entrypoint(for: "editor_0", capacity: 832) == "main_positions_832")
    for invalid in [["editor_position_buckets": [832, 704, 1024]], ["editor_position_buckets": [288, 832]],
                    ["fused_editor_only": false], ["editor_position_buckets": [288, 1024, 1056]]] as [[String: Any]] {
        try JSONSerialization.data(withJSONObject: shared.merging(invalid) { _, value in value }).write(to: metadataURL)
        #expect(throws: GraniteError.self) { try GraniteModelBundle(directory: url) }
    }
    let whole = shared.merging(["encoder_tile": 3000, "encoder_halo": 0]) { _, value in value }
    try JSONSerialization.data(withJSONObject: whole).write(to: metadataURL)
    let wholeBundle = try GraniteModelBundle(directory: url)
    #expect(wholeBundle.maximumAudioSeconds == 60)
    #expect(wholeBundle.maximumChunkSeconds == 60)
    #expect(wholeBundle.tiles?.halo == 0)
    for invalid in [["encoder_tile": 3400], ["encoder_halo": 100], ["encoder_tile": 3000, "encoder_halo": 200]] {
        try JSONSerialization.data(withJSONObject: whole.merging(invalid) { _, value in value }).write(to: metadataURL)
        #expect(throws: GraniteError.self) { try GraniteModelBundle(directory: url) }
    }
    let both = whole.merging(["encoder_tile": 3200, "encoder_tile_buckets": [1200, 2400, 2800, 3200]]) { _, value in value }
    try JSONSerialization.data(withJSONObject: both).write(to: metadataURL)
    let bothBundle = try GraniteModelBundle(directory: url)
    #expect(bothBundle.maximumAudioSeconds == 64)
    #expect(bothBundle.maximumChunkSeconds == 60)
    #expect(bothBundle.tiles?.projector == 1200)
    #expect(bothBundle.preparationFunctions["encoder_0"] == "frames_1200")
    #expect(bothBundle.preparationFunctions["projector"] == "main")
    #expect(bothBundle.preparationFunctions["editor_39"] == "main_positions_288")
    #expect(try GraniteModelBundle.capacity(for: 2641, buckets: bothBundle.tiles!.encoderBuckets) == 2800)
    #expect(bothBundle.entrypoint(for: "encoder_15", capacity: 2800) == "frames_2800")
    for invalid in [["encoder_tile_buckets": []], ["encoder_tile_buckets": [1200, 2800, 2400, 3200]],
                    ["encoder_tile_buckets": [1200, 2400]], ["encoder_tile_buckets": [1200, 2850, 3200]],
                    ["encoder_tile_buckets": [1200, 3400]], ["encoder_halo": 200, "encoder_tile": 2400]] as [[String: Any]] {
        try JSONSerialization.data(withJSONObject: both.merging(invalid) { _, value in value }).write(to: metadataURL)
        #expect(throws: GraniteError.self) { try GraniteModelBundle(directory: url) }
    }
}

/// Metadata and sparse placeholder files only. These contain no model weights
/// and must never be passed to AIModel or an inference test.
private func metadataFixture(frames: Int, positions: Int, configured: Int) throws -> URL {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("granite-metadata-\(UUID())")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let metadata: [String: Any] = [
        "format_version": 1, "revision": GraniteModelBundle.revision, "sample_rate": 16000,
        "encoder_frames": frames, "editor_positions": positions, "head_positions": 32,
        "vocabulary_partition": 2048, "editor_layers_per_stage": 8,
        "weight_precision": "fp16", "activation_precision": "fp16",
        "config": ["blank_token_id": 100257, "min_edit_sequence_length": 8,
                   "text_config": ["hidden_size": 2048, "vocab_size": 100352,
                                   "embedding_multiplier": 12, "num_attention_heads": 16,
                                   "num_hidden_layers": 40, "max_position_embeddings": configured,
                                   "rope_parameters": ["rope_theta": 10000]]]
    ]
    try JSONSerialization.data(withJSONObject: metadata).write(to: directory.appendingPathComponent("metadata.json"))
    for name in GraniteModelBundle.componentNames {
        let model = directory.appendingPathComponent(name + ".aimodel")
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        for file in ["main.mlirb", "main.hash", "metadata.json"] {
            try Data().write(to: model.appendingPathComponent(file))
        }
    }
    try Data().write(to: directory.appendingPathComponent("tokenizer.json"))
    let embedding = directory.appendingPathComponent("embeddings.f16")
    try Data().write(to: embedding)
    let handle = try FileHandle(forWritingTo: embedding)
    defer { try? handle.close() }
    try handle.truncate(atOffset: UInt64(100352 * 2048 * 2))
    return directory
}
