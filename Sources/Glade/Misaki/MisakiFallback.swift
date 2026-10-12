import Foundation

/// The original 752k-parameter, one-layer BART pronunciation fallback, with
/// incremental decoder KV. All arithmetic uses the original FP32 parameters.
struct MisakiFallback: Sendable {
  private let tensors: MisakiTensors
  private let graphemes: [Unicode.Scalar: Int]
  private let phonemes: [Unicode.Scalar]
  private let shared: MisakiTensor
  init(tensors: MisakiTensors, graphemes: String, phonemes: String) throws {
    self.tensors = tensors
    self.graphemes = Dictionary(
      graphemes.unicodeScalars.enumerated().map { ($0.element, $0.offset) },
      uniquingKeysWith: { _, last in last })
    self.phonemes = Array(phonemes.unicodeScalars)
    shared = try tensors.tensor("bart.model.shared.weight", shape: [63, 128])
    guard (5...63).contains(self.phonemes.count) else {
      throw TTSError.invalidRequest("Unsupported Misaki fallback vocabulary")
    }
  }
  func generate(_ word: String, diagnostic: ((String, [Float]) -> Void)? = nil) throws -> (
    phonemes: String, ids: [Int]
  ) {
    let ids = [1] + word.unicodeScalars.map { graphemes[$0] ?? 3 } + [2]
    guard ids.count <= 64 else {
      throw TTSError.invalidRequest("One word exceeds the Misaki pronunciation fallback capacity")
    }
    let encoder = "model.encoder"
    let encoderLayer = encoder + ".layers.0"
    var encoded = try embed(ids, component: encoder)
    let encodedAttention = try attention(
      encoded, keys: encoded, values: encoded, prefix: encoderLayer + ".self_attn")
    encoded = try norm(
      add(encoded, encodedAttention), prefix: encoderLayer + ".self_attn_layer_norm")
    encoded = try feedForward(encoded, prefix: encoderLayer)
    diagnostic?("encoder", encoded)
    let decoder = "model.decoder"
    let decoderLayer = decoder + ".layers.0"
    let crossKeys = try linear(encoded, prefix: decoderLayer + ".encoder_attn.k_proj")
    let crossValues = try linear(encoded, prefix: decoderLayer + ".encoder_attn.v_proj")
    var cachedKeys: [Float] = []
    var cachedValues: [Float] = []
    var generated = [1]
    let logitBias = try tensors.tensor("bart.final_logits_bias", shape: [1, 63]).values
    for position in 0..<20 {
      var hidden = try embed([generated.last!], component: decoder, start: position)
      let prefix = decoderLayer + ".self_attn"
      let query = try linear(hidden, prefix: prefix + ".q_proj")
      cachedKeys += try linear(hidden, prefix: prefix + ".k_proj")
      cachedValues += try linear(hidden, prefix: prefix + ".v_proj")
      let attended = try linear(
        weighted(query, keys: cachedKeys, values: cachedValues), prefix: prefix + ".out_proj")
      hidden = try norm(add(hidden, attended), prefix: decoderLayer + ".self_attn_layer_norm")
      let crossQuery = try linear(hidden, prefix: decoderLayer + ".encoder_attn.q_proj")
      let cross = try linear(
        weighted(crossQuery, keys: crossKeys, values: crossValues),
        prefix: decoderLayer + ".encoder_attn.out_proj")
      hidden = try norm(add(hidden, cross), prefix: decoderLayer + ".encoder_attn_layer_norm")
      hidden = try feedForward(hidden, prefix: decoderLayer)
      let logits = MisakiNumerics.linear(
        hidden, rows: 1, input: 128, weight: shared, bias: logitBias)
      if position == 0 { diagnostic?("first_logits", logits) }
      let next = position == 19 ? 2 : logits.indices.max { logits[$0] < logits[$1] }!
      generated.append(next)
      if next == 2 { break }
    }
    return (
      String(
        String.UnicodeScalarView(
          generated.filter { $0 > 3 && $0 < phonemes.count }.map { phonemes[$0] })), generated
    )
  }
  private func embed(_ ids: [Int], component: String, start: Int = 0) throws -> [Float] {
    let positions = try tensors.tensor(
      "bart.\(component).embed_positions.weight", shape: [66, 128]
    ).values
    var result = [Float](repeating: 0, count: ids.count * 128)
    for (row, id) in ids.enumerated() {
      for c in 0..<128 {
        result[row * 128 + c] = shared.values[id * 128 + c] + positions[(start + row + 2) * 128 + c]
      }
    }
    return try norm(result, prefix: component + ".layernorm_embedding")
  }
  private func linear(_ x: [Float], prefix: String) throws -> [Float] {
    let weight = try tensors.tensor("bart.\(prefix).weight")
    let bias = try tensors.tensor("bart.\(prefix).bias")
    guard weight.shape.count == 2, bias.shape == [weight.shape[0]],
      x.count.isMultiple(of: weight.shape[1])
    else {
      throw TTSError.invalidRequest("Unsupported Misaki fallback projection")
    }
    return MisakiNumerics.linear(
      x, rows: x.count / weight.shape[1], input: weight.shape[1], weight: weight, bias: bias.values)
  }
  private func norm(_ x: [Float], prefix: String) throws -> [Float] {
    let gain = try tensors.tensor("bart.\(prefix).weight", shape: [128]).values
    let bias = try tensors.tensor("bart.\(prefix).bias", shape: [128]).values
    return MisakiNumerics.layerNorm(x, width: 128, gain: gain, bias: bias, epsilon: 1e-5)
  }
  private func feedForward(_ x: [Float], prefix: String) throws -> [Float] {
    let first = try linear(x, prefix: prefix + ".fc1").map(MisakiNumerics.gelu)
    return try norm(
      add(x, linear(first, prefix: prefix + ".fc2")), prefix: prefix + ".final_layer_norm")
  }
  private func attention(_ x: [Float], keys: [Float], values: [Float], prefix: String) throws
    -> [Float]
  {
    try linear(
      weighted(
        linear(x, prefix: prefix + ".q_proj"), keys: linear(keys, prefix: prefix + ".k_proj"),
        values: linear(values, prefix: prefix + ".v_proj")), prefix: prefix + ".out_proj")
  }
  private func weighted(_ queries: [Float], keys: [Float], values: [Float]) -> [Float] {
    let count = keys.count / 128
    let scale = 1 / sqrt(Float(128))
    var result = [Float](repeating: 0, count: queries.count)
    for row in 0..<(queries.count / 128) {
      var scores = [Float](repeating: 0, count: count)
      for key in 0..<count {
        for c in 0..<128 { scores[key] += queries[row * 128 + c] * scale * keys[key * 128 + c] }
      }
      let maximum = scores.max()!
      var total: Float = 0
      for i in scores.indices {
        scores[i] = exp(scores[i] - maximum)
        total += scores[i]
      }
      for key in 0..<count {
        for c in 0..<128 { result[row * 128 + c] += scores[key] / total * values[key * 128 + c] }
      }
    }
    return result
  }
  private func add(_ x: [Float], _ y: [Float]) -> [Float] {
    precondition(x.count == y.count)
    return zip(x, y).map(+)
  }
}
