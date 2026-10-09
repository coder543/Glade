import Foundation

public struct PocketModelBundle: Sendable {
    public let directory: URL
    public let contextCapacity, prefillPositions, voicePrefixPositions, codecStateCount: Int
    public let codecBatches: [Int]
    public let computeUnits: [String: String]
    struct Metadata: Decodable {
        struct State: Decodable { let shape: [Int]; let first, count: Int }
        let schema_version, sample_rate, latent_dimension, hidden_size, layers, heads, head_dimension: Int
        let context_capacity, prefill_positions, codec_positions, codec_context_capacity, codec_attention_context: Int
        let codec_layers, codec_heads, samples_per_latent, voice_prefix_positions: Int
        let sampler_decode_steps, minimum_frames_before_eos, maximum_tokens_per_chunk: Int
        let temperature, eos_threshold, tokens_per_second_estimate, generation_seconds_padding: Double
        let model_family: String
        let codec_state_layout: [State]
        let voices: [String]
        let compute_units: [String: String]
        let codec_batches: [Int]
    }
    public init(directory: URL) throws {
        let m = try JSONDecoder().decode(Metadata.self, from: Data(contentsOf: directory.appending(path: "metadata.json")))
        guard m.schema_version == 1, m.model_family == "pocket", m.sample_rate == 24000,
              m.latent_dimension == 32, m.hidden_size == 1024, m.layers == 6, m.heads == 16, m.head_dimension == 64,
              (256...4096).contains(m.context_capacity), (1...64).contains(m.prefill_positions),
              m.codec_positions == 16, m.codec_context_capacity == 256, m.codec_attention_context == 250,
              m.codec_layers == 2, m.codec_heads == 8, m.samples_per_latent == 1920,
              m.sampler_decode_steps == 1, m.minimum_frames_before_eos == 6, m.maximum_tokens_per_chunk == 50,
              m.temperature == 0.3, m.eos_threshold == -4, m.tokens_per_second_estimate == 3,
              m.generation_seconds_padding == 2, (1..<m.context_capacity).contains(m.voice_prefix_positions),
              m.voices == ["alba"], Set(m.compute_units.keys) == Set(["language", "codec"]),
              m.compute_units.values.allSatisfy({ ["neural_engine", "gpu", "cpu"].contains($0) }) else {
            throw PocketError.invalidBundle("unsupported architecture or sampling conventions")
        }
        var count = 0
        for state in m.codec_state_layout {
            guard state.first == count, state.shape.count == 4, state.shape.allSatisfy({ $0 >= 0 }),
                  state.count == state.shape.reduce(1, *) else { throw PocketError.invalidBundle("invalid codec state layout") }
            count += state.count
        }
        for name in ["language", "codec"] { _ = try CoreAIModelAsset.required(in: directory, named: name) }
        self.directory = directory; contextCapacity = m.context_capacity; prefillPositions = m.prefill_positions
        voicePrefixPositions = m.voice_prefix_positions; codecStateCount = count; computeUnits = m.compute_units
        codecBatches = m.codec_batches
        guard codecBatches.contains(1), Set(codecBatches).count == codecBatches.count,
              codecBatches.allSatisfy({ [1,2,4,8].contains($0) }) else { throw PocketError.invalidBundle("invalid codec batches") }
    }
}
