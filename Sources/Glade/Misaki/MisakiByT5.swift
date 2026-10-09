import Foundation

/// Permissively licensed Charsiu ByT5 pronunciation inference. This supplies
/// languages whose original Kokoro phonemizer requires a GPL runtime.
struct MisakiByT5: Sendable {
    private struct Configuration: Decodable {
        let d_ff, d_kv, d_model, num_decoder_layers, num_heads, num_layers, vocab_size: Int
        let relative_attention_max_distance, relative_attention_num_buckets: Int
        let layer_norm_epsilon: Float
        let tie_word_embeddings: Bool
    }
    private struct KV {
        var keys: [Float] = []
        var values: [Float] = []
    }
    private let configuration: Configuration
    private let tensors: MisakiTensors
    private let embedding, head, encoderBias, decoderBias: MisakiTensor
    init(directory: URL) throws {
        configuration = try JSONDecoder().decode(Configuration.self,
            from: Data(contentsOf: directory.appending(path: "config.json")))
        guard configuration.d_model == 256, configuration.d_ff == 1024,
              configuration.num_heads == 6, configuration.d_kv == 64,
              configuration.num_layers == 12, configuration.num_decoder_layers == 4,
              configuration.vocab_size == 384, !configuration.tie_word_embeddings,
              configuration.relative_attention_max_distance == 128,
              configuration.relative_attention_num_buckets == 32 else {
            throw TTSError.invalidRequest("Unsupported multilingual pronunciation model")
        }
        tensors = try MisakiTensors(directory: directory)
        embedding = try tensors.tensor("shared.weight", shape: [384, 256])
        head = try tensors.tensor("lm_head.weight", shape: [384, 256])
        encoderBias = try tensors.tensor("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", shape: [32, 6])
        decoderBias = try tensors.tensor("decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", shape: [32, 6])
    }
    func generate(_ word: String, language: String, diagnostic: ((String, [Float]) -> Void)? = nil) throws -> (phonemes: String, ids: [Int]) {
        let ids = ("<\(language)>: " + word).utf8.map { Int($0) + 3 }
        guard !word.isEmpty, ids.count <= 512 else { throw TTSError.invalidRequest("One word exceeds the pronunciation model's capacity") }
        var encoded = embed(ids)
        for block in 0..<configuration.num_layers {
            let prefix = "encoder.block.\(block).layer"
            let normalized = try norm(encoded, prefix: prefix + ".0.layer_norm")
            let attentionPrefix = prefix + ".0.SelfAttention"
            let query = try linear(normalized, prefix: attentionPrefix + ".q")
            let keys = try linear(normalized, prefix: attentionPrefix + ".k")
            let values = try linear(normalized, prefix: attentionPrefix + ".v")
            let attention = weighted(query, keys: keys, values: values, position: 0, bias: encoderBias, bidirectional: true)
            encoded = add(encoded, try linear(attention, prefix: attentionPrefix + ".o"))
            encoded = add(encoded, try feedForward(norm(encoded, prefix: prefix + ".1.layer_norm"), prefix: prefix + ".1.DenseReluDense"))
        }
        encoded = try norm(encoded, prefix: "encoder.final_layer_norm")
        diagnostic?("encoder", encoded)
        let cross = try (0..<configuration.num_decoder_layers).map { block in
            let prefix = "decoder.block.\(block).layer.1.EncDecAttention"
            return KV(keys: try linear(encoded, prefix: prefix + ".k"), values: try linear(encoded, prefix: prefix + ".v"))
        }
        var selfKV = [KV](repeating: KV(), count: configuration.num_decoder_layers), generated = [0]
        let limit = min(1024, max(64, ids.count * 8))
        for position in 0..<limit {
            var hidden = embed([generated.last!])
            for block in 0..<configuration.num_decoder_layers {
                let prefix = "decoder.block.\(block).layer"
                let normalized = try norm(hidden, prefix: prefix + ".0.layer_norm")
                let attentionPrefix = prefix + ".0.SelfAttention"
                let query = try linear(normalized, prefix: attentionPrefix + ".q")
                selfKV[block].keys += try linear(normalized, prefix: attentionPrefix + ".k")
                selfKV[block].values += try linear(normalized, prefix: attentionPrefix + ".v")
                let attended = weighted(query, keys: selfKV[block].keys, values: selfKV[block].values,
                    position: position, bias: decoderBias, bidirectional: false)
                hidden = add(hidden, try linear(attended, prefix: attentionPrefix + ".o"))
                let crossPrefix = prefix + ".1.EncDecAttention"
                let crossQuery = try linear(norm(hidden, prefix: prefix + ".1.layer_norm"), prefix: crossPrefix + ".q")
                let attendedCross = weighted(crossQuery, keys: cross[block].keys, values: cross[block].values,
                    position: 0, bias: nil, bidirectional: false)
                hidden = add(hidden, try linear(attendedCross, prefix: crossPrefix + ".o"))
                hidden = add(hidden, try feedForward(norm(hidden, prefix: prefix + ".2.layer_norm"), prefix: prefix + ".2.DenseReluDense"))
            }
            hidden = try norm(hidden, prefix: "decoder.final_layer_norm")
            let logits = MisakiNumerics.linear(hidden, rows: 1, input: 256, weight: head, bias: [Float](repeating: 0, count: 384))
            if position == 0 { diagnostic?("first_logits", logits) }
            guard logits.allSatisfy(\.isFinite) else { throw TTSError.invalidRequest("Nonfinite pronunciation output") }
            var next = 0
            for index in 1..<logits.count where logits[index] > logits[next] { next = index }
            generated.append(next)
            if next == 1 {
                let bytes = generated.filter { (3..<259).contains($0) }.map { UInt8($0 - 3) }
                guard let result = String(bytes: bytes, encoding: .utf8), !result.isEmpty else {
                    throw TTSError.invalidRequest("Invalid pronunciation output")
                }
                return (result, generated)
            }
        }
        throw TTSError.invalidRequest("Pronunciation generation did not finish")
    }
    private func embed(_ ids: [Int]) -> [Float] {
        ids.flatMap { Array(embedding.values[($0 * 256)..<(($0 + 1) * 256)]) }
    }
    private func linear(_ input: [Float], prefix: String) throws -> [Float] {
        let weight = try tensors.tensor(prefix + ".weight")
        guard weight.shape.count == 2, input.count.isMultiple(of: weight.shape[1]) else { throw TTSError.invalidRequest("Invalid pronunciation projection") }
        return MisakiNumerics.linear(input, rows: input.count / weight.shape[1], input: weight.shape[1], weight: weight,
            bias: [Float](repeating: 0, count: weight.shape[0]))
    }
    private func norm(_ input: [Float], prefix: String) throws -> [Float] {
        let gain = try tensors.tensor(prefix + ".weight", shape: [256]).values
        var result = input
        for first in stride(from: 0, to: input.count, by: 256) {
            var power: Float = 0
            for index in 0..<256 { power += input[first + index] * input[first + index] }
            let scale = 1 / sqrt(power / 256 + configuration.layer_norm_epsilon)
            for index in 0..<256 { result[first + index] = input[first + index] * scale * gain[index] }
        }
        return result
    }
    private func feedForward(_ input: [Float], prefix: String) throws -> [Float] {
        let gate = try linear(input, prefix: prefix + ".wi_0"), value = try linear(input, prefix: prefix + ".wi_1")
        let activation = zip(gate, value).map { x, y in
            0.5 * x * (1 + tanh(sqrt(2 / Float.pi) * (x + 0.044715 * x * x * x))) * y
        }
        return try linear(activation, prefix: prefix + ".wo")
    }
    private func add(_ left: [Float], _ right: [Float]) -> [Float] {
        precondition(left.count == right.count); return zip(left, right).map(+)
    }
    private func weighted(_ queries: [Float], keys: [Float], values: [Float], position: Int,
                          bias: MisakiTensor?, bidirectional: Bool) -> [Float] {
        let heads = 6, width = 64, inner = heads * width, count = keys.count / inner, rows = queries.count / inner
        var result = [Float](repeating: 0, count: queries.count)
        for row in 0..<rows {
            for head in 0..<heads {
                var scores = [Float](repeating: 0, count: count)
                for key in 0..<count {
                    if let bias { scores[key] = bias.values[Self.bucket(key - (position + row), bidirectional: bidirectional) * heads + head] }
                    for column in 0..<width { scores[key] += queries[row * inner + head * width + column] * keys[key * inner + head * width + column] }
                }
                let maximum = scores.max()!
                var total: Float = 0
                for key in 0..<count { scores[key] = exp(scores[key] - maximum); total += scores[key] }
                for key in 0..<count {
                    for column in 0..<width { result[row * inner + head * width + column] += scores[key] / total * values[key * inner + head * width + column] }
                }
            }
        }
        return result
    }
    private static func bucket(_ relative: Int, bidirectional: Bool) -> Int {
        let buckets = bidirectional ? 16 : 32, exact = buckets / 2
        let sign = bidirectional && relative > 0 ? buckets : 0
        let distance = bidirectional ? abs(relative) : max(0, -relative)
        if distance < exact { return sign + distance }
        let logarithmic = exact + Int(log(Double(distance) / Double(exact)) / log(128 / Double(exact)) * Double(buckets - exact))
        return sign + min(buckets - 1, logarithmic)
    }
}
