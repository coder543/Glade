import Foundation
import Testing
@testable import STTCoreAI

@Test func parakeetFrontendRejectsNonfiniteAudioAndNormalizesSilence() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    // Synthetic filter coefficients: no downloaded checkpoint in unit tests.
    for (name, count) in [("mel-filter.f32", 128*257), ("window.f32", 400)] {
        let values = [Float](repeating: 1, count: count)
        try values.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent(name)) }
    }
    let frontend = try ParakeetFeatures(directory: directory)
    #expect(try frontend.extract([]).isEmpty)
    #expect(try frontend.extract([Float](repeating: 0, count: 300)).isEmpty)
    #expect(throws: GraniteError.self) { try frontend.extract([.nan]) }
    #expect(throws: GraniteError.self) { try frontend.extract([.infinity]) }
    let silence = try frontend.extract([Float](repeating: 0, count: 3200))
    #expect(silence.count == 21*128)
    #expect(silence.allSatisfy { $0 == 0 })
}

@Test(arguments: [80, 128]) func parakeetFrontendMatchesIndependentDFTAcrossBatchBoundary(melBins: Int) throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let bins = [0, 5, 37, 256]
    let window = (0..<400).map { Float(0.5-0.5*cos(2 * .pi * Double($0)/399)) }
    var filters = [Float](repeating: 0, count: melBins*257)
    for channel in 0..<melBins {
        for (index, bin) in bins.enumerated() {
            filters[channel*257+bin] = Float(1 + (channel*7 + index*13)%23)/23
        }
    }
    for (name, values) in [("mel-filter.f32", filters), ("window.f32", window)] {
        try values.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent(name)) }
    }
    let pcm: [Float] = (0..<(67*160+17)).map { i in
        let fundamental: Double = sin(Double(i)*0.039)
        let harmonic: Double = 0.3*cos(Double(i)*0.131)
        let amplitude: Double = 0.3+Double(i%1531)/1531.0
        return Float((fundamental+harmonic)*amplitude)
    }
    let frontend = try ParakeetFeatures(directory: directory, melBins: melBins)
    let actual = try frontend.extract(pcm)
    let frames = pcm.count/160
    var expected = [Float](repeating: 0, count: (frames+1)*melBins)
    // Direct DFT of four selected bins is independent of Accelerate's packed
    // real FFT, including the special DC/Nyquist representation. The waveform
    // covers both edges, a complete 64-frame batch, and a partial final batch.
    let cosines = bins.map { bin in (0..<400).map { cos(2 * .pi * Double(bin*$0)/512) } }
    let sines = bins.map { bin in (0..<400).map { sin(2 * .pi * Double(bin*$0)/512) } }
    for t in 0..<frames {
        var powers = [Float](repeating: 0, count: bins.count)
        for index in bins.indices {
            var real = 0.0, imaginary = 0.0
            for i in 0..<400 {
                let sample = t*160-200+i
                guard sample >= 0, sample < pcm.count else { continue }
                let emphasized = sample == 0 ? pcm[sample] : pcm[sample]-0.97*pcm[sample-1]
                let value = Double(emphasized*window[i])
                real += value*cosines[index][i]
                imaginary -= value*sines[index][i]
            }
            powers[index] = Float(real*real+imaginary*imaginary)
        }
        for channel in 0..<melBins {
            var value: Float = 0
            for index in bins.indices { value += powers[index]*filters[channel*257+bins[index]] }
            expected[t*melBins+channel] = log(value+Float(0x1p-24))
        }
    }
    for channel in 0..<melBins {
        var sum: Double = 0
        for t in 0..<frames { sum += Double(expected[t*melBins+channel]) }
        let mean: Double = sum/Double(frames)
        var squaredDeviations: Double = 0
        for t in 0..<frames {
            let delta: Double = Double(expected[t*melBins+channel])-mean
            squaredDeviations += delta*delta
        }
        let variance: Double = squaredDeviations/Double(frames-1)
        let denominator = Float(sqrt(variance))+1e-5
        for t in 0..<frames { expected[t*melBins+channel] = (expected[t*melBins+channel]-Float(mean))/denominator }
    }
    #expect(actual.count == expected.count)
    let maximumError = zip(actual, expected).map { abs($0-$1) }.max()!
    #expect(maximumError < 0.0005)
    #expect(actual.suffix(melBins).allSatisfy { $0 == 0 })

}

@Test func parakeetBundleChecksItsOwnConfigurationAndCapacity() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    var metadata: [String: Any] = ["format": "parakeet-tdt-coreai-v1",
        "repository": "nvidia/parakeet-tdt-0.6b-v2", "revision": "test", "precision": "w8a16",
        "frame_buckets": [128, 256, 768], "blank_id": 1024, "vocabulary_size": 1025,
        "durations": [0, 1, 2, 3, 4], "maximum_symbols_per_frame": 10]
    func write() throws {
        try JSONSerialization.data(withJSONObject: metadata).write(to: directory.appendingPathComponent("metadata.json"))
    }
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    for name in ["encoder.aimodel", "subsampling.aimodel", "decoder.f32", "decoder.json",
                 "vocabulary.json", "mel-filter.f32", "window.f32"] {
        try Data().write(to: directory.appendingPathComponent(name))
    }
    let bundle = try ParakeetModelBundle(directory: directory)
    #expect(bundle.maximumAudioSeconds == 61.43)
    #expect(bundle.encoderBatchSize == 1)
    #expect(bundle.subsamplingOutputScale == 1)
    metadata["subsampling_output_scale"] = 16
    try write()
    #expect(try ParakeetModelBundle(directory: directory).subsamplingOutputScale == 16)
    metadata["subsampling_output_scale"] = 3
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    metadata.removeValue(forKey: "subsampling_output_scale")
    metadata["repository"] = "nvidia/parakeet-tdt-0.6b-v3"
    metadata["blank_id"] = 8192
    metadata["vocabulary_size"] = 8193
    try write()
    #expect(try ParakeetModelBundle(directory: directory).vocabularySize == 8193)
    metadata["repository"] = "moondream/parakeet-ultra"
    metadata["subsampling_valid_mask"] = true
    try write()
    let ultra = try ParakeetModelBundle(directory: directory)
    #expect(ultra.repository == "moondream/parakeet-ultra")
    #expect(ultra.subsamplingValidMask)
    metadata["repository"] = "FermionResearch/Phonon-2"
    metadata["precision"] = "lut4a16"
    try write()
    let phonon = try ParakeetModelBundle(directory: directory)
    #expect(phonon.vocabularySize == 8193)
    #expect(phonon.subsamplingValidMask)
    metadata["decoder_storage"] = "phonon-int6-v1"
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    for name in ["decoder.i6", "decoder-packed.json"] {
        try Data().write(to: directory.appendingPathComponent(name))
    }
    #expect(try ParakeetModelBundle(directory: directory).decoderStorage == "phonon-int6-v1")
    metadata["encoder_stage_boundaries"] = [0, 4, 24]
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    for name in ["encoder_0.aimodel", "encoder_1.aimodel"] {
        try Data().write(to: directory.appendingPathComponent(name))
    }
    let stagedPhonon = try ParakeetModelBundle(directory: directory)
    #expect(stagedPhonon.encoderAssetNames == ["encoder_0", "encoder_1"])
    #expect(stagedPhonon.modelNames == ["subsampling", "encoder_0", "encoder_1"])
    metadata["encoder_weight_storage"] = "phonon-five-value-v1"
    metadata["decoder_graph_layout"] = "batched-only"
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    for name in ["encoder.fv", "encoder-packed.json", "decoder_batch.aimodel"] {
        try Data().write(to: directory.appendingPathComponent(name))
    }
    let policy: [String: Any] = ["profile":"fast", "chunk_policy":"fixed", "chunk_seconds":15,
        "encoder_concurrency":4, "decoder":"ane", "decoder_batch_size":128,
        "decoder_reuse_outputs":true, "decoder_cache_features":true]
    try JSONSerialization.data(withJSONObject: policy).write(to: directory.appendingPathComponent("runtime.json"))
    let external = try ParakeetModelBundle(directory: directory)
    #expect(external.externalEncoderWeights)
    #expect(external.batchedDecoderOnly)
    #expect(external.modelNames == ["subsampling", "encoder_0", "encoder_1", "decoder_batch"])
    metadata["decoder_graph_layout"] = "invalid"
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    metadata.removeValue(forKey: "encoder_weight_storage")
    metadata.removeValue(forKey: "decoder_graph_layout")
    try FileManager.default.removeItem(at: directory.appendingPathComponent("runtime.json"))
    for boundaries in [[0, 4, 4, 24], [0, 24, 4], [1, 24], [0, 23], []] {
        metadata["encoder_stage_boundaries"] = boundaries
        try write()
        #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    }
    metadata.removeValue(forKey: "encoder_stage_boundaries")
    metadata.removeValue(forKey: "decoder_storage")
    metadata["subsampling_valid_mask"] = false
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    metadata["repository"] = "nvidia/parakeet-tdt-0.6b-v3"
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    metadata["precision"] = "w8a16"
    metadata.removeValue(forKey: "subsampling_valid_mask")
    metadata["blank_id"] = 1024
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    metadata["repository"] = "nvidia/parakeet-tdt-0.6b-v2"
    metadata["vocabulary_size"] = 1025
    metadata["encoder_batch_size"] = 4
    try write()
    #expect(try ParakeetModelBundle(directory: directory).encoderBatchSize == 4)
    metadata["encoder_batch_layout"] = "batch"
    try write()
    #expect(try ParakeetModelBundle(directory: directory).encoderBatchLayout == "batch")
    metadata["encoder_batch_layout"] = "unknown"
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    metadata.removeValue(forKey: "encoder_batch_layout")
    metadata["encoder_batch_size"] = 3
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    metadata["encoder_batch_size"] = 1
    metadata["frame_buckets"] = [256, 128]
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    metadata["frame_buckets"] = [256]
    metadata["durations"] = [0, 1, 2, 4]
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    metadata["durations"] = [0, 1, 2, 3, 4]
    metadata["fused_subsampling"] = true
    try FileManager.default.removeItem(at: directory.appendingPathComponent("subsampling.aimodel"))
    try write()
    #expect(try ParakeetModelBundle(directory: directory).fusedSubsampling)
    metadata["subsampling_output_scale"] = 16
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    metadata.removeValue(forKey: "subsampling_output_scale")
    metadata["encoder_batch_size"] = 4
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
    metadata["encoder_batch_size"] = 1
    metadata["fused_subsampling"] = false
    try write()
    #expect(throws: GraniteError.self) { try ParakeetModelBundle(directory: directory) }
}

@Test func fixedQualityChunkingKeepsFiveMinutesAndTailWithoutDroppingSamples() throws {
    var chunker = try GraniteChunker(maximumSeconds: 300, fixedLength: true)
    chunker.append([Float](repeating: 0, count: 300*16000+713))
    let firstValue = chunker.next()
    let first = try #require(firstValue)
    #expect(first.samples.count == 300*16000)
    #expect(first.startSample == 0)
    let pending = chunker.next()
    #expect(pending == nil)
    let tailValue = chunker.next(final: true)
    let tail = try #require(tailValue)
    #expect(tail.samples.count == 713)
    #expect(tail.startSample == 300*16000)
    #expect(chunker.bufferedSamples == 0)
}

@Test func parakeetRuntimePolicyValidatesCapacityAndDecoderLimits() throws {
    var settings: [String: Any] = ["profile": "quality", "chunk_policy": "fixed", "chunk_seconds": 75,
        "encoder_concurrency": 2, "decoder": "cpu", "decoder_batch_size": 3,
        "decoder_reuse_outputs": false, "decoder_cache_features": false]
    func policy() throws -> ParakeetRuntimePolicy {
        try JSONDecoder().decode(ParakeetRuntimePolicy.self, from: JSONSerialization.data(withJSONObject: settings))
    }
    try policy().validate(maximumAudioSeconds: 81.91)
    #expect(throws: GraniteError.self) { try policy().validate(maximumAudioSeconds: 61.43) }
    settings["decoder_batch_size"] = 128
    #expect(throws: GraniteError.self) { try policy().validate(maximumAudioSeconds: 81.91) }
    settings["decoder"] = "ane"
    settings["decoder_reuse_outputs"] = true
    settings["decoder_cache_features"] = true
    try policy().validate(maximumAudioSeconds: 81.91)
    settings["chunk_policy"] = "unknown"
    #expect(throws: GraniteError.self) { try policy().validate(maximumAudioSeconds: 81.91) }
}
