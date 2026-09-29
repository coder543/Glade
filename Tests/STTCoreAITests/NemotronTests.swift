import Foundation
import Testing
@testable import STTCoreAI
#if canImport(CoreAI)
import CoreAI

@Test(arguments: [1,2]) func nemotronCheckpointCopiesLogicalStateWithoutAliasingPaddedOutputs(lastStride: Int) {
    var array = NDArray(shape: [2,3,1,2], scalarType: .float16, strides: [128,32,16,lastStride])
    let expected = (0..<12).map(Float16.init)
    do {
        var view = array.mutableView(as: Float16.self)
        expected.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
    }
    let checkpoint = NemotronStateCopy.elements(array)
    do {
        var view = array.mutableView(as: Float16.self)
        [Float16](repeating: 99, count: 12).withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
    }
    #expect(checkpoint == expected)
    #expect(NemotronStateCopy.elements(array) == Array(repeating: 99, count: 12))
    NemotronStateCopy.overwrite(checkpoint, in: &array)
    #expect(NemotronStateCopy.elements(array) == expected)
}
#endif

@Test func nemotronBundleKeepsCheckpointIdentityAndRejectsUnqualifiedConfigurations() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    var metadata: [String: Any] = ["format":"nemotron-rnnt-streaming-coreai-v1",
        "repository":"nvidia/nemotron-speech-streaming-en-0.6b", "revision":"test-only",
        "chunk_milliseconds":1120, "query_positions":14, "history_positions":70,
        "first_mel_frames":105, "subsequent_mel_frames":112, "blank_id":1024,
        "vocabulary_size":1025, "decoder_hidden_size":640, "maximum_symbols_per_frame":10]
    func save(_ value: [String: Any]) throws {
        try JSONSerialization.data(withJSONObject: value).write(to: directory.appendingPathComponent("metadata.json"))
    }
    try save(metadata)
    let bundle = try NemotronModelBundle(directory: directory)
    #expect(bundle.chunkMilliseconds == 1120)
    #expect(bundle.repository == "nvidia/nemotron-speech-streaming-en-0.6b")
    #expect(!bundle.fusedSubsampling)
    #expect(!bundle.usesANEDecoder)
    metadata["decoder_backend"] = "ane"
    try save(metadata)
    let ane = try NemotronModelBundle(directory: directory)
    #expect(ane.usesANEDecoder)
    #expect(ane.modelNames.contains("decoder"))
    #expect(ane.modelFiles.contains("embeddings.f16"))
    #expect(!ane.modelFiles.contains("decoder.f32"))
    #expect(!ane.supportsLowLatencyPreview)
    #expect(throws: GraniteError.self) { try ane.geometry(for: .lowLatency) }
    var preview: [String: Any] = ["query_positions":2, "chunk_milliseconds":160,
        "first_mel_frames":9, "subsequent_mel_frames":16, "encoder_function":"preview",
        "first_function":"preview_first", "subsequent_function":"preview_subsequent",
        "decoder_step_function":"preview_step", "decoder_joint_function":"preview_joint"]
    metadata["preview"] = preview
    try save(metadata)
    let dual = try NemotronModelBundle(directory: directory)
    #expect(dual.supportsLowLatencyPreview)
    #expect(try dual.geometry(for: .lowLatency).query_positions == 2)
    preview["query_positions"] = 3
    metadata["preview"] = preview
    try save(metadata)
    #expect(throws: GraniteError.self) { try NemotronModelBundle(directory: directory) }
    metadata.removeValue(forKey: "preview")
    metadata["decoder_backend"] = "unsupported"
    try save(metadata)
    #expect(throws: GraniteError.self) { try NemotronModelBundle(directory: directory) }
    metadata["decoder_backend"] = "cpu"
    metadata["fused_subsampling"] = true
    try save(metadata)
    #expect(try NemotronModelBundle(directory: directory).fusedSubsampling)
    metadata["repository"] = "nvidia/nemotron-3.5-asr-streaming-0.6b"
    try save(metadata)
    #expect(throws: GraniteError.self) { try NemotronModelBundle(directory: directory) }
    metadata["history_positions"] = 56
    metadata["vocabulary_size"] = 13088
    metadata["blank_id"] = 13087
    metadata["num_prompts"] = 128
    metadata["prompt_dictionary"] = ["auto":101, "de-DE":9]
    try save(metadata)
    let multilingual = try NemotronModelBundle(directory: directory)
    #expect(multilingual.historyPositions == 56)
    #expect(multilingual.promptDictionary["de-DE"] == 9)
    metadata["prompt_dictionary"] = ["auto":101, "invalid":128]
    try save(metadata)
    #expect(throws: GraniteError.self) { try NemotronModelBundle(directory: directory) }
}

@Test func nemotronPreviewRunsSixTimesThenQualitySupersedesEvenSilence() {
    var cadence = NemotronPreviewCadence()
    for qualityUpdates in 0..<12 {
        for _ in 0..<6 { #expect(cadence.advance(qualityUpdates: qualityUpdates, policy: .live) == .preview) }
        #expect(cadence.advance(qualityUpdates: qualityUpdates+1, policy: .live) == .rebase)
    }
}

@Test func nemotronCatchUpSkipsPreviewAndWaitsForFreshQualityBoundary() {
    var cadence = NemotronPreviewCadence()
    #expect(cadence.advance(qualityUpdates: 0, policy: .live) == .preview)
    for update in 1...100 { #expect(cadence.advance(qualityUpdates: update, policy: .catchUp) == .qualityOnly) }
    // Neither leftover replay audio nor an empty live delivery runs preview.
    #expect(cadence.advance(qualityUpdates: 100, policy: .live) == .qualityOnly)
    #expect(cadence.advance(qualityUpdates: 100, policy: .live) == .qualityOnly)
    #expect(cadence.advance(qualityUpdates: 101, policy: .live) == .rebase)
    #expect(cadence.advance(qualityUpdates: 101, policy: .live) == .preview)
    #expect(cadence.advance(qualityUpdates: 101, policy: .catchUp) == .qualityOnly)
    #expect(cadence.advance(qualityUpdates: 101, policy: .live) == .qualityOnly)
}

@Test func nemotronContinuousFrontendIsIndependentOfInputBoundaries() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    // Synthetic filters: no model/checkpoint or inference is required.
    let filters: [Float] = (0..<(128*257)).map { Float(($0%257)+1)/257 }
    let window: [Float] = (0..<400).map { Float(0.5-0.5*cos(2*Double.pi*Double($0)/399)) }
    try filters.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent("mel-filter.f32")) }
    try window.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent("window.f32")) }
    let audio = (0..<40013).map { Float(sin(Double($0)*0.071)+0.3*cos(Double($0)*0.035)) }
    var whole = try NemotronFeatures(directory: directory)
    let expected = try whole.append(audio[...], final: true)
    #expect(expected.count == (audio.count/160+1)*128)
    #expect(expected.suffix(128).allSatisfy { $0 == 0 })
    var stream = try NemotronFeatures(directory: directory)
    var actual: [Float] = [], position = 0, step = 0
    let sizes = [1, 17, 100, 1280, 17920, 239, 81]
    while position < audio.count {
        let size = sizes[step % sizes.count]
        let end = min(audio.count, position+size)
        actual += try stream.append(audio[position..<end])
        position = end
        step += 1
    }
    actual += try stream.append([], final: true)
    #expect(stream.sampleCount == audio.count)
    #expect(actual.count == expected.count)
    #expect(zip(actual, expected).allSatisfy { abs($0-$1) < 0.00001 })
    stream.reset()
    #expect(stream.sampleCount == 0)
    #expect(try stream.append(audio[...], final: true) == expected)
}

@Test func nemotronBatchedJointPreservesRecurrentDecisionsAcrossUpdates() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    // Synthetic three-token RNN-T. Emitting either word changes the predictor
    // so a later frame switches from blank to the other word. This catches
    // reusing speculative joint decisions after a nonblank emission.
    var weights: [Float] = [], layout: [String: [String: Any]] = [:]
    func add(_ name: String, _ shape: [Int], _ entries: [Int: Float] = [:]) {
        let count = shape.reduce(1, *)
        layout[name] = ["offset": weights.count, "count": count, "shape": shape]
        var values = [Float](repeating: 0, count: count)
        for (index, value) in entries { values[index] = value }
        weights += values
    }
    var embedding: [Int: Float] = [:]
    for token in 0..<3 {
        embedding[token*2560] = 5
        embedding[token*2560+640] = -5
        embedding[token*2560+1920] = 5
    }
    embedding[1280] = -5
    embedding[2560+1280] = 5
    add("embedding_gates", [3,2560], embedding)
    add("hh0", [2560,640])
    add("ih1", [2560,640], [1280*640: 1])
    add("hh1", [2560,640])
    add("bias1", [2560], [0:5,640:-5,1920:5])
    add("project", [640,640], [0:1,640:-1])
    add("project_bias", [640], [0:0.5,1:0.5])
    add("head", [3,640], [0:1,641:1])
    add("head_bias", [3], [2:0.6])
    try weights.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent("decoder.f32")) }
    try JSONSerialization.data(withJSONObject: layout).write(to: directory.appendingPathComponent("decoder.json"))
    try JSONEncoder().encode(["▁one", "▁two", ""]).write(to: directory.appendingPathComponent("vocabulary.json"))
    var encoded = [Float](repeating: -2, count: 640*28)
    encoded[0] = 0.2
    encoded[28+1] = 0
    encoded[4] = 0
    encoded[28+15] = 0
    encoded[18] = 3 // Ten-symbol cap; the next frame still uses the new predictor.
    func decoder(_ batch: Int) throws -> NemotronCPUDecoder {
        try NemotronCPUDecoder(directory: directory, blank: 2, vocabularySize: 3,
            maximumSymbols: 10, jointBatchSize: batch)
    }
    var expected = try decoder(1)
    try expected.decode(encoded, frames: 28)
    #expect(Array(expected.tokenIDs.prefix(4)) == [0,1,0,1])
    #expect(Array(expected.tokenFrames.prefix(4)) == [0,1,4,15])
    #expect(expected.tokenFrames.filter { $0 == 18 }.count == 10)
    for batch in [1,4,8,14] {
        var actual = try decoder(batch)
        for begin in [0,14] {
            let chunk = (0..<640).flatMap { channel in Array(encoded[(channel*28+begin)..<(channel*28+begin+14)]) }
            try actual.decode(chunk)
        }
        #expect(actual.tokenIDs == expected.tokenIDs)
        #expect(actual.tokenFrames == expected.tokenFrames)
        actual.reset()
        try actual.decode(encoded, frames: 28)
        #expect(actual.tokenIDs == expected.tokenIDs)
        #expect(actual.tokenFrames == expected.tokenFrames)
    }
}
