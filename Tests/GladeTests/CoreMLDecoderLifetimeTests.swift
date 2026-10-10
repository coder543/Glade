import Foundation
import Testing
@testable import Glade

/// Synthetic decoder data only. No checkpoint, MLModel load or prediction.
struct CoreMLDecoderLifetimeTests {
    @Test func watchAuthoringGraphNamesStillLoadCompiledBundle() async throws {
        let directory = try fixture(streaming: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("metadata.json")
        var metadata =
            try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        metadata["graphs"] = ["subsampling.mlpackage", "encoder_0.mlpackage"]
        try JSONSerialization.data(withJSONObject: metadata).write(to: url)
        let runtime = try CoreMLParakeetTDTTranscriber(directory: directory)
        #expect(await runtime.hasLoadedCPUDecoder)
        await runtime.unload()
    }

    @Test func unloadedFinalRuntimeReleasesCPUWeightsEvenWhileRetained() async throws {
        let directory = try fixture(streaming: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let runtime = try CoreMLParakeetTDTTranscriber(directory: directory)
        #expect(await runtime.hasLoadedCPUDecoder)
        await runtime.unload()
        #expect(await runtime.hasLoadedCPUDecoder == false)
        await runtime.unload()
        // Reuse must reopen decoder weights before attempting any Core ML load.
        try FileManager.default.removeItem(at: directory.appendingPathComponent("decoder.f32"))
        await #expect(throws: CocoaError.self) { try await runtime.prepare() }
        #expect(await runtime.hasLoadedCPUDecoder == false)
    }

    @Test func streamingSuspendRetainsPredictorButUnloadReleasesIt() async throws {
        let directory = try fixture(streaming: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let runtime = try CoreMLNemotronStreamingTranscriber(directory: directory)
        #expect(await runtime.hasLoadedCPUDecoder)
        try await runtime.suspend()
        #expect(await runtime.hasLoadedCPUDecoder)
        try await runtime.unload()
        #expect(await runtime.hasLoadedCPUDecoder == false)
        // Reset recreates fresh predictor state without loading model graphs.
        try await runtime.reset()
        #expect(await runtime.hasLoadedCPUDecoder)
        try await runtime.unload()
        #expect(await runtime.hasLoadedCPUDecoder == false)
    }

    private func fixture(streaming: Bool) throws -> URL {
        let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var metadata: [String: Any] = ["revision": String(repeating: "a", count: 40),
            "precision": "w8a16", "encoder_width": 1024, "encoder_layers": 24,
            "vocabulary_size": 1025, "blank_id": 1024, "maximum_symbols_per_frame": 10,
            "encoder_stage_boundaries": [0, 24], "encoder_stage_names": ["encoder_0"],
            "relative_attention": "full-fourier", "accurate_silu": true]
        var policy: [String: Any] = ["encoder_loading": "resident", "decoder": "cpu",
            "compute_units": "cpuAndNeuralEngine", "prediction_api": "async", "specialization_strategy": "default"]
        let names: [String]
        if streaming {
            metadata.merge(["format": "nemotron-rnnt-streaming-coreml-v1",
                "repository": "nvidia/nemotron-speech-streaming-en-0.6b", "decoder_backend": "cpu",
                "chunk_milliseconds": 1120, "query_positions": 14, "history_positions": 70,
                "cache_history_positions": 70, "first_mel_frames": 105, "subsequent_mel_frames": 112,
                "decoder_hidden_size": 640, "decoder_layers": 2, "decoder_joint_batch_size": 1,
                "subsampling_cache_layout": "frequency-last", "supported_locales": ["en"]]) { _, new in new }
            policy["decoder_joint_batch_size"] = 1; policy["streaming_cadence_milliseconds"] = 1120
            names = ["subsampling_first", "subsampling_subsequent", "encoder_0"]
        } else {
            metadata.merge(["format": "parakeet-tdt-coreml-v1", "repository": "nvidia/parakeet-tdt-0.6b-v2",
                "frame_buckets": [192], "mel_bins": 128, "decoder_width": 640, "decoder_layers": 2,
                "durations": [0, 1, 2, 3, 4], "frame_seconds": 0.08, "subsampling_valid_mask": false,
                "encoder_output": "encoded", "frontend": "parakeet-128-mel-v1", "decoder_storage": "float32"]) { _, new in new }
            policy["chunk_seconds"] = 15; policy["encoder_concurrency"] = 1; policy["recording_batch_size"] = 1
            names = ["subsampling", "encoder_0"]
        }
        metadata["graphs"] = names.map { $0 + ".mlmodelc" }
        for name in names { try Data().write(to: directory.appendingPathComponent(name + ".mlmodelc")) }
        try JSONSerialization.data(withJSONObject: metadata).write(to: directory.appendingPathComponent("metadata.json"))
        try JSONSerialization.data(withJSONObject: policy).write(to: directory.appendingPathComponent("runtime.json"))
        let counts = ["embedding_gates": 1025*2560, "hh0": 2560*640, "ih1": 2560*640,
            "hh1": 2560*640, "bias1": 2560, "project": 640*640, "project_bias": 640,
            "head": (streaming ? 1025 : 1030)*640, "head_bias": streaming ? 1025 : 1030]
        // Overlapping zero tensors suffice to validate ownership; no decoder is
        // evaluated, so don't allocate multiple full-sized synthetic weights.
        let layout = counts.mapValues { ["offset": 0, "count": $0, "shape": [$0]] as [String: Any] }
        try Data(repeating: 0, count: 1025*2560*4).write(to: directory.appendingPathComponent("decoder.f32"))
        try JSONSerialization.data(withJSONObject: layout).write(to: directory.appendingPathComponent("decoder.json"))
        try JSONEncoder().encode((0..<(streaming ? 1025 : 1024)).map { "▁word\($0)" }).write(to: directory.appendingPathComponent("vocabulary.json"))
        try Data(repeating: 0, count: 128*257*4).write(to: directory.appendingPathComponent("mel-filter.f32"))
        try Data(repeating: 0, count: 400*4).write(to: directory.appendingPathComponent("window.f32"))
        return directory
    }
}
