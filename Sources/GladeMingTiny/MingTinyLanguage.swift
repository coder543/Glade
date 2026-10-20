import Foundation
import MLX
import MLXFast
import MLXNN

/// Native lane-one language backbone for Ming 3.0 TTS Tiny. The synthesizer
/// actor owns this object and its caches; MLX arrays are not sent across actors.
/// The unused language-vocabulary projection is deliberately absent.
package final class MingTinyLanguage {
  package struct Cache {
    fileprivate let owner: UUID
    fileprivate var layers = Array(repeating: LayerCache(), count: 24)
    package fileprivate(set) var positions = 0

    package var bytes: Int { arrays.reduce(0) { $0 + $1.nbytes } }
    package var arrays: [MLXArray] { layers.flatMap(\.arrays) }

    package mutating func reset() {
      layers = Array(repeating: LayerCache(), count: 24)
      positions = 0
    }
  }

  fileprivate struct LayerCache {
    var recurrent: MLXArray?
    var convolutionQ: MLXArray?
    var convolutionK: MLXArray?
    var convolutionV: MLXArray?
    var keys: MLXArray?
    var values: MLXArray?

    var arrays: [MLXArray] {
      [recurrent, convolutionQ, convolutionK, convolutionV, keys, values].compactMap { $0 }
    }
  }

  private struct Linear {
    let weight: MLXArray

    func callAsFunction(_ input: MLXArray) -> MLXArray {
      matmul(input.asType(weight.dtype), weight.T).asType(input.dtype)
    }
  }

  private struct ExpertLinear {
    let weight: MLXArray
    let scales: MLXArray
    let biases: MLXArray
    let quantization: MingTinyMappedWeights.Quantization

    func callAsFunction(
      _ input: MLXArray, experts: MLXArray, inputIndices: MLXArray? = nil
    ) -> MLXArray {
      // FP32 scales must not cause an implicit BF16 -> FP16 conversion.
      // Restore the source linear's output rounding point explicitly.
      gatherQuantizedMM(
        input.asType(.float32), weight, scales: scales, biases: biases,
        lhsIndices: inputIndices, rhsIndices: experts, transpose: true,
        groupSize: quantization.groupSize, bits: quantization.bits
      ).asType(input.dtype)
    }
  }

  private struct DenseMLP {
    let gate: Linear
    let up: Linear
    let down: Linear

    func callAsFunction(_ input: MLXArray) -> MLXArray {
      down((MingTinyLanguageMath.silu(gate(input)) * up(input)).asType(input.dtype))
    }
  }

  private struct MoE {
    let gate: ExpertLinear
    let up: ExpertLinear
    let down: ExpertLinear
    let router: MLXArray
    let expertBias: MLXArray
    let shared: DenseMLP

    func callAsFunction(
      _ input: MLXArray, diagnostic: ((String, MLXArray) -> Void)?
    ) -> MLXArray {
      let count = input.dim(1)
      let rows = input.reshaped(count, 1536)
      let routing = MingTinyLanguageMath.route(rows, router: router, expertBias: expertBias)
      diagnostic?("router.indices", routing.indices)
      diagnostic?("router.weights", routing.weights)
      diagnostic?("router.logits", routing.logits)
      let inputs = rows.reshaped(count, 1, 1536)
      let inputIndices = MLXArray(0..<count).reshaped(count, 1)
      let gateOutput = gate(inputs, experts: routing.indices, inputIndices: inputIndices)
      let upOutput = up(inputs, experts: routing.indices, inputIndices: inputIndices)
      let activated = (MingTinyLanguageMath.silu(gateOutput) * upOutput).asType(input.dtype)
      let output = down(activated, experts: routing.indices).squeezed(axis: -2)
      let combined = (output.asType(.float32) * routing.weights.expandedDimensions(axis: -1)).sum(
        axis: 1
      ).asType(input.dtype).reshaped(1, count, 1536)
      return (combined + shared(input)).asType(input.dtype)
    }
  }

  private struct KDA {
    let q: Linear
    let k: Linear
    let v: Linear
    let decay: Linear
    let beta: Linear
    let gate: Linear
    let out: Linear
    let qConvolution: MLXArray
    let kConvolution: MLXArray
    let vConvolution: MLXArray
    let aLog: MLXArray
    let dtBias: MLXArray
    let norm: MLXArray

    func callAsFunction(
      _ input: MLXArray, cache: inout LayerCache, epsilon: Float,
      diagnostic: ((String, MLXArray) -> Void)?
    ) -> MLXArray {
      let count = input.dim(1)
      let query = MingTinyLanguageMath.shortConvolution(
        q(input), weight: qConvolution, state: &cache.convolutionQ
      ).reshaped(1, count, 16, 128)
      let key = MingTinyLanguageMath.shortConvolution(
        k(input), weight: kConvolution, state: &cache.convolutionK
      ).reshaped(1, count, 16, 128)
      let value = MingTinyLanguageMath.shortConvolution(
        v(input), weight: vConvolution, state: &cache.convolutionV
      ).reshaped(1, count, 16, 128)
      let rawDecay = decay(input).reshaped(1, count, 16, 128)
      let logDecay = MingTinyLanguageMath.decay(rawDecay, aLog: aLog, dtBias: dtBias)
      let update = sigmoid(beta(input).asType(.float32))
      diagnostic?("kda.q", query)
      diagnostic?("kda.k", key)
      diagnostic?("kda.v", value)
      diagnostic?("kda.g", rawDecay)
      diagnostic?("kda.logDecay", logDecay)
      diagnostic?("kda.beta", update)
      let attended = MingTinyLanguageMath.deltaAttention(
        queries: MingTinyLanguageMath.l2Normalize(query),
        keys: MingTinyLanguageMath.l2Normalize(key), values: value,
        logDecay: logDecay, beta: update, state: &cache.recurrent)
      diagnostic?("kda.output", attended)
      diagnostic?("kda.state", cache.recurrent!)
      let normalized = MingTinyLanguageMath.gatedRMSNorm(
        attended, gate: gate(input).reshaped(1, count, 16, 128),
        weight: norm, epsilon: epsilon)
      return out(normalized.reshaped(1, count, 2048))
    }
  }

  private struct MLA {
    let qA: Linear
    let qB: Linear
    let kvA: Linear
    let kvB: Linear
    let gate: Linear
    let out: Linear
    let qNorm: MLXArray
    let kvNorm: MLXArray

    func callAsFunction(
      _ input: MLXArray, cache: inout LayerCache, offset: Int,
      epsilon: Float, theta: Float, diagnostic: ((String, MLXArray) -> Void)?
    ) -> MLXArray {
      let count = input.dim(1)
      let q = qB(MingTinyLanguageMath.rmsNorm(qA(input), weight: qNorm, epsilon: epsilon))
        .reshaped(1, count, 16, 192).transposed(0, 2, 1, 3)
      let compressed = kvA(input)
      let expanded = kvB(
        MingTinyLanguageMath.rmsNorm(
          compressed[0..., 0..., 0..<512], weight: kvNorm, epsilon: epsilon)
      ).reshaped(1, count, 16, 256).transposed(0, 2, 1, 3)
      let qRotated = MingTinyLanguageMath.rotaryInterleaved(
        q[0..., 0..., 0..., 128..<192], offset: offset, theta: theta)
      let kRotated = MingTinyLanguageMath.rotaryInterleaved(
        compressed[0..., 0..., 512..<576].reshaped(1, 1, count, 64),
        offset: offset, theta: theta)
      let query = concatenated([q[0..., 0..., 0..., 0..<128], qRotated], axis: -1)
      let keys = concatenated(
        [
          expanded[0..., 0..., 0..., 0..<128],
          broadcast(kRotated, to: [1, 16, count, 64]),
        ], axis: -1)
      let values = expanded[0..., 0..., 0..., 128..<256]
      cache.keys = cache.keys.map { concatenated([$0, keys], axis: 2) } ?? keys
      cache.values = cache.values.map { concatenated([$0, values], axis: 2) } ?? values
      let mask: MLXArray? =
        count == 1
        ? nil
        : MLXArray(0..<(offset + count)).reshaped(1, 1, 1, offset + count)
        .<= MLXArray(offset..<(offset + count)).reshaped(1, 1, count, 1)
      let attended = MLXFast.scaledDotProductAttention(
        queries: query, keys: cache.keys!, values: cache.values!,
        scale: 1 / sqrt(192), mask: mask
      ).transposed(0, 2, 1, 3)
      diagnostic?("mla.query", query)
      diagnostic?("mla.keys", cache.keys!)
      diagnostic?("mla.values", cache.values!)
      diagnostic?("mla.output", attended)
      let gating = sigmoid(gate(input).asType(.float32)).asType(input.dtype)
      return out(
        (attended * gating.expandedDimensions(axis: -1)).asType(input.dtype)
          .reshaped(1, count, 2048))
    }
  }

  private enum Attention {
    case delta(KDA)
    case latent(MLA)
  }

  private enum FeedForward {
    case dense(DenseMLP)
    case experts(MoE)
  }

  private struct Layer {
    let norm1: MLXArray
    let norm2: MLXArray
    let attention: Attention
    let feedForward: FeedForward
  }

  package let configuration: MingTinyLanguageConfiguration
  package let packedExpertBytes: Int
  package let otherMappedBytes: Int
  private let identity = UUID()
  private var embedding: MLXArray?
  private var finalNorm: MLXArray?
  private var layers: [Layer] = []

  package init(directory: URL) throws {
    configuration = try JSONDecoder().decode(
      MingTinyLanguageConfiguration.self,
      from: Data(contentsOf: directory.appending(path: "language.json")))
    try configuration.validate()
    let weights = try MingTinyMappedWeights(
      directory: directory, manifestName: configuration.weights)
    packedExpertBytes = weights.manifest.tensors.filter { $0.key.contains(".mlp.experts.") }
      .values.reduce(0) { $0 + $1.bytes }
    otherMappedBytes = weights.manifest.tensors.filter { !$0.key.contains(".mlp.experts.") }
      .values.reduce(0) { $0 + $1.bytes }
    func tensor(_ name: String, _ shape: [Int], fp32: Bool = false) throws -> MLXArray {
      let dtype = try weights.dtype(of: name)
      guard dtype == .bfloat16 || dtype == .float32, !fp32 || dtype == .float32 else {
        throw MingTinyLanguageError.invalidBundle("unexpected floating dtype for \(name)")
      }
      return try weights.array(name, shape: shape, dtype: dtype)
    }
    func linear(_ name: String, _ output: Int, _ input: Int) throws -> Linear {
      try Linear(weight: tensor(name + ".weight", [output, input]))
    }
    func expert(_ name: String, _ output: Int, _ input: Int) throws -> ExpertLinear {
      guard let quantization = weights.manifest.quantizedLinears[name] else {
        throw MingTinyLanguageError.invalidBundle("missing expert quantization for \(name)")
      }
      return try ExpertLinear(
        weight: weights.array(name + ".weight", shape: [128, output, input / 8], dtype: .uint32),
        scales: weights.array(name + ".scales", shape: [128, output, input / 64], dtype: .float32),
        biases: weights.array(name + ".biases", shape: [128, output, input / 64], dtype: .float32),
        quantization: quantization)
    }
    func dense(_ name: String, intermediate: Int) throws -> DenseMLP {
      try DenseMLP(
        gate: linear(name + ".gate_proj", intermediate, 1536),
        up: linear(name + ".up_proj", intermediate, 1536),
        down: linear(name + ".down_proj", 1536, intermediate))
    }
    embedding = try tensor("model.model.word_embeddings.weight", [157_184, 1536])
    finalNorm = try tensor("model.model.norm.weight", [1536])
    for index in 0..<24 {
      try Task.checkCancellation()
      let p = "model.model.layers.\(index)"
      let a = p + ".attention"
      let attention: Attention
      if (index + 1).isMultiple(of: 4) {
        attention = try .latent(
          MLA(
            qA: linear(a + ".q_a_proj", 256, 1536),
            qB: linear(a + ".q_b_proj", 3072, 256),
            kvA: linear(a + ".kv_a_proj_with_mqa", 576, 1536),
            kvB: linear(a + ".kv_b_proj", 4096, 512),
            gate: linear(a + ".g_proj", 16, 1536),
            out: linear(a + ".dense", 1536, 2048),
            qNorm: tensor(a + ".q_a_layernorm.weight", [256]),
            kvNorm: tensor(a + ".kv_a_layernorm.weight", [512])))
      } else {
        attention = try .delta(
          KDA(
            q: linear(a + ".q_proj", 2048, 1536),
            k: linear(a + ".k_proj", 2048, 1536),
            v: linear(a + ".v_proj", 2048, 1536),
            decay: linear(a + ".f_proj", 2048, 1536),
            beta: linear(a + ".b_proj", 16, 1536),
            gate: linear(a + ".g_proj", 2048, 1536),
            out: linear(a + ".o_proj", 1536, 2048),
            qConvolution: tensor(a + ".q_conv1d.weight", [2048, 1, 4]),
            kConvolution: tensor(a + ".k_conv1d.weight", [2048, 1, 4]),
            vConvolution: tensor(a + ".v_conv1d.weight", [2048, 1, 4]),
            aLog: tensor(a + ".A_log", [16], fp32: true),
            dtBias: tensor(a + ".dt_bias", [2048], fp32: true),
            norm: tensor(a + ".o_norm.weight", [128])))
      }
      let feedForward: FeedForward
      if index == 0 {
        feedForward = try .dense(dense(p + ".mlp", intermediate: 4608))
      } else {
        let m = p + ".mlp"
        feedForward = try .experts(
          MoE(
            gate: expert(m + ".experts.gate_proj", 512, 1536),
            up: expert(m + ".experts.up_proj", 512, 1536),
            down: expert(m + ".experts.down_proj", 1536, 512),
            router: tensor(m + ".gate.weight", [128, 1536], fp32: true),
            expertBias: tensor(m + ".gate.expert_bias", [128], fp32: true),
            shared: dense(m + ".shared_experts", intermediate: 512)))
      }
      layers.append(
        try Layer(
          norm1: tensor(p + ".input_layernorm.weight", [1536]),
          norm2: tensor(p + ".post_attention_layernorm.weight", [1536]),
          attention: attention, feedForward: feedForward))
    }
  }

  package func emptyCache() -> Cache { Cache(owner: identity) }

  package func embeddings(tokenIDs: [Int32]) throws -> MLXArray {
    guard let embedding else { throw MingTinyLanguageError.unloaded }
    guard !tokenIDs.isEmpty, tokenIDs.count <= configuration.maximumPositions,
      tokenIDs.allSatisfy({ $0 >= 0 && $0 < 157_184 })
    else {
      throw MingTinyLanguageError.invalidInput("empty, oversized or out-of-vocabulary prompt")
    }
    return embedding.take(MLXArray(tokenIDs), axis: 0)
      .reshaped(1, tokenIDs.count, 1536).asType(configuration.dtype)
  }

  /// Returns all normalized hidden rows. Callers may retain only the last row
  /// for decoding. Cache updates are published only after the complete call.
  package func hidden(
    _ rows: MLXArray, cache: inout Cache, diagnostic: ((String, MLXArray) -> Void)? = nil
  ) throws -> MLXArray {
    guard let finalNorm, layers.count == 24 else { throw MingTinyLanguageError.unloaded }
    guard rows.ndim == 3, rows.dtype.isFloatingPoint,
      rows.dim(0) == 1, rows.dim(1) > 0, rows.dim(2) == 1536,
      cache.owner == identity,
      cache.positions >= 0,
      rows.dim(1) <= configuration.maximumPositions - cache.positions
    else {
      throw MingTinyLanguageError.invalidInput("expected [1, positions, 1536] within the context")
    }
    try Task.checkCancellation()
    try MingTinyLanguageMath.requireFinite([rows], context: "embedding input")
    var next = cache
    var hidden = rows.asType(configuration.dtype)
    let epsilon = configuration.normalizationEpsilon
    for (index, layer) in layers.enumerated() {
      try Task.checkCancellation()
      let report: ((String, MLXArray) -> Void)? = diagnostic.map { callback in
        { name, value in callback("layer.\(index).\(name)", value) }
      }
      let normalized = MingTinyLanguageMath.rmsNorm(hidden, weight: layer.norm1, epsilon: epsilon)
      report?("normalizedInput", normalized)
      let attended: MLXArray
      switch layer.attention {
      case .delta(let attention):
        attended = attention(
          normalized, cache: &next.layers[index], epsilon: epsilon, diagnostic: report)
      case .latent(let attention):
        attended = attention(
          normalized, cache: &next.layers[index], offset: cache.positions, epsilon: epsilon,
          theta: configuration.ropeTheta, diagnostic: report)
      }
      hidden = (hidden + attended).asType(configuration.dtype)
      report?("afterAttention", hidden)
      let feedInput = MingTinyLanguageMath.rmsNorm(hidden, weight: layer.norm2, epsilon: epsilon)
      let feedOutput: MLXArray
      switch layer.feedForward {
      case .dense(let dense): feedOutput = dense(feedInput)
      case .experts(let experts): feedOutput = experts(feedInput, diagnostic: report)
      }
      hidden = (hidden + feedOutput).asType(configuration.dtype)
      report?("output", hidden)
      // Bound the lazy graph to one layer and retire temporary expert outputs.
      eval(hidden, next.layers[index].arrays)
    }
    next.positions += rows.dim(1)
    let output = MingTinyLanguageMath.rmsNorm(hidden, weight: finalNorm, epsilon: epsilon)
    eval(output)
    try MingTinyLanguageMath.requireFinite(
      [output] + next.arrays, context: "hidden output or cache")
    try Task.checkCancellation()
    cache = next
    diagnostic?("normalizedHidden", output)
    return output
  }

  /// Release this model's mappings. Existing caller-owned caches remain valid
  /// data and can be explicitly reset; no process-wide allocator policy changes.
  package func unload() {
    embedding = nil
    finalNorm = nil
    layers.removeAll()
  }
}
