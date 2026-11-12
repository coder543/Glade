import Foundation
import Glade
import MLX
import MLXNN

/// One source-faithful utterance. All arrays remain inside the owning actor.
/// Encoder states and cross K/V persist; decoder self K/V is rebuilt for each
/// parallel hypothesis check because new audio can revise old token decisions.
/// The owning transcriber guards every access with its busy flag, including
/// calls that suspend in Core AI. No reference escapes that actor.
final class EarlybirdNetwork: @unchecked Sendable {
  private let computePolicy: EarlybirdComputePolicy
  typealias KV = (keys: MLXArray, values: MLXArray)
  private let aneEncoder: EarlybirdANEEncoder?
  private let weights: [String: MLXArray]
  private let tokenizer: EarlybirdTokenDecoder
  private let guessCount: Int
  private let ahead = [3, 3, 0, 0, 3, 3]
  private var conv0 = MLXArray.zeros([1, 0, 320])
  private var conv1 = MLXArray.zeros([1, 0, 640])
  private var seen0 = 0, seen1 = 0
  private var remainder: [Float] = []
  private var finalized = (0..<7).map { _ in MLXArray.zeros([1, 0, 320]) }
  private var cross = (0..<6).map { _ in
    (keys: MLXArray.zeros([1, 8, 0, 40]), values: MLXArray.zeros([1, 8, 0, 40]))
  }
  private var hypothesis: [Int] = [], probabilities: [Float] = []
  private var guessed: [Int] = [], guessProbabilities: [Float] = []
  private var latestProvisional = MLXArray.zeros([1, 0, 320])
  private(set) var samples = 0

  init(
    bundle: EarlybirdModelBundle, guesses: Int, computePolicy: EarlybirdComputePolicy,
    aneEncoder: EarlybirdANEEncoder? = nil
  ) throws {
    self.computePolicy = computePolicy
    self.aneEncoder = aneEncoder
    weights = try EarlybirdWeights.load(bundle.directory.appending(path: "earlybird.safetensors"))
    tokenizer = try EarlybirdTokenDecoder(
      data: Data(contentsOf: bundle.directory.appending(path: "vocabulary.json")),
      vocabularySize: 19007)
    guessCount = guesses
  }

  func reset() {
    conv0 = MLXArray.zeros([1, 0, 320])
    conv1 = MLXArray.zeros([1, 0, 640])
    seen0 = 0
    seen1 = 0
    samples = 0
    remainder = []
    finalized = (0..<7).map { _ in MLXArray.zeros([1, 0, 320]) }
    cross = (0..<6).map { _ in (MLXArray.zeros([1, 8, 0, 40]), MLXArray.zeros([1, 8, 0, 40])) }
    hypothesis = []
    probabilities = []
    guessed = []
    guessProbabilities = []
    latestProvisional = MLXArray.zeros([1, 0, 320])
  }

  private func linear(_ x: MLXArray, _ name: String) -> MLXArray {
    let y = matmul(x, weights[name + ".weight"]!.T)
    return weights[name + ".bias"].map { y + $0 } ?? y
  }

  private func norm(_ x: MLXArray, _ name: String, encoder: Bool = false) -> MLXArray {
    let weight = encoder ? weights[name + ".gamma"]! + 1 : weights[name + ".weight"]!
    return MLXFast.layerNorm(x, weight: weight, bias: nil, eps: 1e-5)
  }

  private func heads(_ x: MLXArray) -> MLXArray {
    x.reshaped(1, x.dim(1), 8, 40).transposed(0, 2, 1, 3)
  }

  private func attend(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, mask: MLXArray? = nil)
    -> MLXArray
  {
    MLXFast.scaledDotProductAttention(
      queries: q, keys: k, values: v, scale: 1 / sqrt(40), mask: mask
    )
    .transposed(0, 2, 1, 3).reshaped(1, q.dim(2), 320)
  }

  /// NTC equivalent of the original causal conv helper. Only the unfinished
  /// input suffix is retained, and no padding is committed into its state.
  private func convolution(
    _ new: MLXArray, buffer: inout MLXArray, seen: inout Int, name: String
  ) -> MLXArray {
    let x = concatenated([buffer, new], axis: 1)
    let first = seen + new.dim(1) - x.dim(1)
    let total = seen + new.dim(1)
    let i0 = (seen + 1) / 2
    let i1 = total == 0 ? 0 : (total - 1) / 2 + 1
    seen = total
    guard i1 > i0 else {
      buffer = x
      return MLXArray.zeros([1, 0, weights[name + ".weight"]!.dim(0)])
    }
    let lo = 2 * i0 - 4
    var segment = x[0..., max(0, lo - first)..<(2 * (i1 - 1) - first + 1), 0...]
    if lo < first {
      segment = concatenated([MLXArray.zeros([1, first - lo, x.dim(2)]), segment], axis: 1)
    }
    let y =
      conv1d(segment, weights[name + ".weight"]!.transposed(0, 2, 1), stride: 2)
      + weights[name + ".bias"]!
    let keep = max(0, 2 * i1 - 4 - first)
    buffer = x[0..., keep..., 0...]
    return y
  }

  private func embed(_ pcm: [Float]) -> MLXArray {
    let all = remainder + pcm
    let count = all.count / 80
    remainder = Array(all.dropFirst(count * 80))
    guard count > 0 else { return MLXArray.zeros([1, 0, 320]) }
    var x = MLXArray(Array(all.prefix(count * 80))).reshaped(1, count, 80)
    x = x - x.mean(axis: -1, keepDims: true)
    x = x * rsqrt((x * x).mean(axis: -1, keepDims: true) + 1e-6)
    x = asinh(exp(weights["model.encoder.embedder.comp.log_k"]!) * x)
    x = silu(linear(x, "model.encoder.embedder.linear"))
    let y = convolution(x, buffer: &conv0, seen: &seen0, name: "model.encoder.embedder.conv1")
    guard y.dim(1) > 0 else { return MLXArray.zeros([1, 0, 320]) }
    return convolution(silu(y), buffer: &conv1, seen: &seen1, name: "model.encoder.embedder.conv2")
  }

  private func paddingFrames() -> MLXArray {
    let i0 = (seen0 + 1) / 2
    let i1 = (seen0 + 3) / 2 + 1
    guard seen0 > 0, i1 > i0 else { return MLXArray.zeros([1, 0, 320]) }
    let need0 = 2 * (i1 - 1) + 1 - seen0
    var b0 = conv0
    var n0 = seen0
    var b1 = conv1
    var n1 = seen1
    let y = silu(
      convolution(
        MLXArray.zeros([1, need0, 320]), buffer: &b0, seen: &n0,
        name: "model.encoder.embedder.conv1"))
    let n = seen1 + y.dim(1)
    let j1 = (n + 3) / 2 + 1
    let need1 = max(0, 2 * (j1 - 1) + 1 - n)
    return convolution(
      concatenated([y, MLXArray.zeros([1, need1, 640])], axis: 1),
      buffer: &b1, seen: &n1, name: "model.encoder.embedder.conv2")
  }

  private func encoderLayer(_ x: MLXArray, layer: Int, queryStart: Int) -> MLXArray {
    let p = "model.encoder.layers.\(layer)"
    let h = norm(x, p + ".input_layernorm", encoder: true)
    let query = heads(linear(h[0..., queryStart..., 0...], p + ".self_attn.q_proj"))
    let key = heads(linear(h, p + ".self_attn.k_proj"))
    let value = heads(linear(h, p + ".self_attn.v_proj"))
    let delta =
      MLXArray(queryStart..<x.dim(1)).reshaped(-1, 1) - MLXArray(0..<x.dim(1)).reshaped(1, -1)
    let mask = ((delta .>= 0) .&& (delta .< 16)) .|| ((delta .< 0) .&& ((-delta) .<= ahead[layer]))
    let y =
      x[0..., queryStart..., 0...]
      + linear(attend(query, key, value, mask: mask), p + ".self_attn.o_proj")
    return y
      + linear(
        gelu(linear(norm(y, p + ".post_attention_layernorm", encoder: true), p + ".mlp.fc1")),
        p + ".mlp.fc2")
  }

  private func encode(_ new: MLXArray) async throws -> (Int, MLXArray) {
    finalized[0] = concatenated([finalized[0], new], axis: 1)
    var provisional = paddingFrames()
    if let aneEncoder {
      let end = finalized[0].dim(1) + provisional.dim(1)
      func slice(_ x: MLXArray, start: Int, count: Int) -> MLXArray {
        let lo = max(0, start)
        let hi = min(x.dim(1), start + count)
        let prefix = MLXArray.zeros([1, max(0, min(count, -start)), 320])
        let middle = x[0..., lo..<max(lo, hi), 0...]
        let suffix = MLXArray.zeros([1, max(0, count - prefix.dim(1) - middle.dim(1)), 320])
        return concatenated([prefix, middle, suffix], axis: 1)
      }
      let fresh = slice(
        concatenated([finalized[0], provisional], axis: 1), start: end - 7, count: 7)
      var histories: [MLXArray] = []
      var previousQueries = 7
      for layer in 0..<6 {
        let count = EarlybirdANEEncoder.history[layer]
        histories.append(
          slice(finalized[layer], start: end - previousQueries - count, count: count))
        previousQueries = EarlybirdANEEncoder.queries[layer]
      }
      let output = try await aneEncoder.call(
        new: fresh.transposed(0, 2, 1).expandedDimensions(axis: 2),
        histories: concatenated(histories, axis: 1).transposed(0, 2, 1).expandedDimensions(axis: 2),
        end: end)
      var offset = 0
      var newFinal = 0
      for layer in 0..<6 {
        let count = EarlybirdANEEncoder.queries[layer]
        let y = output[0..., offset..<(offset + count), 0...]
        let done = finalized[layer + 1].dim(1)
        newFinal = max(0, finalized[layer].dim(1) - ahead[layer] - done)
        let begin = done - (end - count)
        guard begin >= 0, begin + newFinal <= count else {
          throw GraniteError.invalidBundle("invalid Earlybird encoder history geometry")
        }
        finalized[layer + 1] = concatenated(
          [finalized[layer + 1], y[0..., begin..<(begin + newFinal), 0...]], axis: 1)
        provisional = y[0..., (begin + newFinal)..., 0...]
        offset += count
      }
      return (newFinal, provisional)
    }
    var newFinal = 0
    for layer in 0..<6 {
      let inputCount = finalized[layer].dim(1)
      let done = finalized[layer + 1].dim(1)
      let x = concatenated([finalized[layer], provisional], axis: 1)
      let lo = max(0, done - 15)
      let y = encoderLayer(x[0..., lo..., 0...], layer: layer, queryStart: done - lo)
      newFinal = max(0, inputCount - ahead[layer] - done)
      finalized[layer + 1] = concatenated(
        [finalized[layer + 1], y[0..., 0..<newFinal, 0...]], axis: 1)
      provisional = y[0..., newFinal..., 0...]
    }
    return (newFinal, provisional)
  }

  private func crossKV(_ x: MLXArray, start: Int) -> [KV] {
    let h =
      norm(x, "model.encoder.final_norm", encoder: true)
      + weights["model.decoder.pos_emb.weight"]![start..<(start + x.dim(1))].expandedDimensions(
        axis: 0)
    return (0..<6).map {
      let p = "model.decoder.layers.\($0).encoder_attn"
      return (heads(linear(h, p + ".k_proj")), heads(linear(h, p + ".v_proj")))
    }
  }

  private func decoder(_ ids: [Int], offset: Int, cache: inout [KV?], audio: [KV]) -> MLXArray {
    var x = weights["model.decoder.embed_tokens.weight"]![MLXArray(ids.map(Int32.init))]
      .expandedDimensions(axis: 0)
    let count = ids.count
    for layer in 0..<6 {
      let p = "model.decoder.layers.\(layer)"
      let h = norm(x, p + ".input_layernorm")
      let q = MLXFast.RoPE(
        heads(linear(h, p + ".self_attn.q_proj")), dimensions: 32, traditional: true, base: 10000,
        scale: 1, offset: offset)
      var k = MLXFast.RoPE(
        heads(linear(h, p + ".self_attn.k_proj")), dimensions: 32, traditional: true, base: 10000,
        scale: 1, offset: offset)
      var v = heads(linear(h, p + ".self_attn.v_proj"))
      if let old = cache[layer] {
        k = concatenated([old.keys, k], axis: 2)
        v = concatenated([old.values, v], axis: 2)
      }
      cache[layer] = (k, v)
      let mask: MLXArray? =
        count == 1 ? nil : MLXArray(0..<k.dim(2)).reshaped(1, -1)
        .<= MLXArray(offset..<(offset + count)).reshaped(-1, 1)
      x = x + linear(attend(q, k, v, mask: mask), p + ".self_attn.o_proj")
      let cq = heads(linear(norm(x, p + ".post_attention_layernorm"), p + ".encoder_attn.q_proj"))
      x = x + linear(attend(cq, audio[layer].keys, audio[layer].values), p + ".encoder_attn.o_proj")
      let up = linear(norm(x, p + ".final_layernorm"), p + ".mlp.fc1")
      x = x + linear(up[0..., 0..., 0..<1280] * silu(up[0..., 0..., 1280..<2560]), p + ".mlp.fc2")
    }
    return matmul(norm(x, "model.decoder.norm"), weights["model.decoder.embed_tokens.weight"]!.T)
      .squeezed(axis: 0)
  }

  private func decode(audio: [KV], maximumTokens: Int) throws {
    var cache = [KV?](repeating: nil, count: 6)
    let logits = decoder([1] + hypothesis, offset: 0, cache: &cache, audio: audio)
    let logp = logSoftmax(logits, axis: -1)
    let best = try MLX.withError { argMax(logp, axis: -1).asArray(Int32.self).map(Int.init) }
    guard best.count == hypothesis.count + 1 else { throw GraniteError.nonfiniteOutput }
    guard isFinite(logp).all().item(Bool.self) else { throw GraniteError.nonfiniteOutput }
    var keep = 0
    while keep < hypothesis.count, keep < maximumTokens, best[keep] == hypothesis[keep] {
      keep += 1
    }
    var ids = Array(hypothesis.prefix(keep))
    var probs: [Float] = []
    if keep > 0 {
      probs = try MLX.withError {
        exp(takeAlong(logp[0..<keep], MLXArray(ids.map(Int32.init)).reshaped(-1, 1), axis: 1))
          .asArray(Float.self)
      }
      guard probs.count == keep, probs.allSatisfy({ $0.isFinite && (0...1).contains($0) }) else {
        throw GraniteError.nonfiniteOutput
      }
    }
    cache = cache.map { pair in
      pair.map {
        ($0.keys[0..., 0..., 0..<(keep + 1), 0...], $0.values[0..., 0..., 0..<(keep + 1), 0...])
      }
    }
    var row = logp[keep]
    while ids.count < maximumTokens {
      try Task.checkCancellation()
      let token = try MLX.withError { argMax(row).item(Int.self) }
      guard (0..<19007).contains(token) else { throw GraniteError.nonfiniteOutput }
      if token == 2 { break }
      ids.append(token)
      let probability = try MLX.withError { exp(row[token]).item(Float.self) }
      guard probability.isFinite, (0...1).contains(probability) else {
        throw GraniteError.nonfiniteOutput
      }
      probs.append(probability)
      if ids.count == maximumTokens { break }
      row = logSoftmax(
        decoder([token], offset: ids.count, cache: &cache, audio: audio)[-1], axis: -1)
      guard isFinite(row).all().item(Bool.self) else { throw GraniteError.nonfiniteOutput }
    }
    hypothesis = ids
    probabilities = probs
    guessed = []
    guessProbabilities = []
    if guessCount > 0, ids.count < maximumTokens {
      var token = 2
      var position = ids.count + 1
      var words = 0
      for _ in 0..<(4 * guessCount + 2) {
        try Task.checkCancellation()
        let next = logSoftmax(
          decoder([token], offset: position, cache: &cache, audio: audio)[-1], axis: -1)
        guard isFinite(next).all().item(Bool.self) else { throw GraniteError.nonfiniteOutput }
        position += 1
        token = try MLX.withError { argMax(next).item(Int.self) }
        guard (0..<19007).contains(token) else { throw GraniteError.nonfiniteOutput }
        if token == 2 { break }
        if tokenizer.startsWord(token) {
          words += 1
          if words > guessCount { break }
        }
        guessed.append(token)
        let probability = try MLX.withError { exp(next[token]).item(Float.self) }
        guard probability.isFinite, (0...1).contains(probability) else {
          throw GraniteError.nonfiniteOutput
        }
        guessProbabilities.append(probability)
      }
    }
  }

  func step(_ pcm: [Float], final: Bool = false) async throws -> EarlybirdStreamingUpdate {
    try await Device.withDefaultDevice(computePolicy == .gpu ? .gpu : .cpu) {
      try await MLX.withError { try await self.stepBody(pcm, final: final) }
    }
  }

  private func stepBody(_ pcm: [Float], final: Bool) async throws -> EarlybirdStreamingUpdate {
    try Task.checkCancellation()
    samples += pcm.count
    var audio = pcm
    if final, !(remainder.count + audio.count).isMultiple(of: 80) {
      audio += Array(repeating: 0, count: 80 - ((remainder.count + audio.count) % 80))
    }
    let (count, provisional) = try await encode(embed(audio))
    latestProvisional = provisional
    let full = finalized[6]
    if count > 0 {
      let next = crossKV(full[0..., (full.dim(1) - count)..., 0...], start: full.dim(1) - count)
      cross = zip(cross, next).map {
        (concatenated([$0.keys, $1.keys], axis: 2), concatenated([$0.values, $1.values], axis: 2))
      }
    }
    let duration = Double(samples) / 16000
    if duration >= 0.24, full.dim(1) + provisional.dim(1) > 0 {
      var current = cross
      if provisional.dim(1) > 0 {
        let tail = crossKV(provisional, start: full.dim(1))
        current = zip(cross, tail).map {
          (
            concatenated([$0.keys, $1.keys], axis: 2),
            concatenated([$0.values, $1.values], axis: 2)
          )
        }
      }
      try decode(audio: current, maximumTokens: Int(duration * 6.5) + 4)
    }
    // Materialize persistent arrays every update: never retain an unevaluated
    // graph linking the next update to all past audio computations.
    let retained =
      finalized + cross.flatMap { [$0.keys, $0.values] } + [conv0, conv1, latestProvisional]
    eval(retained)
    let nonempty = retained.filter { $0.size > 0 }
    guard stacked(nonempty.map { isFinite($0).all() }).all().item(Bool.self) else {
      throw GraniteError.nonfiniteOutput
    }
    try Task.checkCancellation()
    return update()
  }

  func update() -> EarlybirdStreamingUpdate {
    .init(
      audioSeconds: Double(samples) / 16000, text: tokenizer.decode(hypothesis),
      tokenIDs: hypothesis, tokenProbabilities: probabilities,
      words: tokenizer.words(hypothesis, probabilities: probabilities),
      guesses: tokenizer.words(guessed, probabilities: guessProbabilities))
  }
  func writeDiagnosticSnapshot(to url: URL) throws {
    var arrays = Dictionary(
      uniqueKeysWithValues: finalized.enumerated().map { ("fin_\($0.offset)", $0.element) })
    arrays["conv0"] = conv0
    arrays["conv1"] = conv1
    var audio = cross
    if latestProvisional.dim(1) > 0 {
      let tail = crossKV(latestProvisional, start: finalized[6].dim(1))
      audio = zip(cross, tail).map {
        (concatenated([$0.keys, $1.keys], axis: 2), concatenated([$0.values, $1.values], axis: 2))
      }
    }
    for index in 0..<6 {
      arrays["cross_k_\(index)"] = audio[index].keys
      arrays["cross_v_\(index)"] = audio[index].values
    }
    var cache = [KV?](repeating: nil, count: 6)
    arrays["decoder_logits"] = decoder([1] + hypothesis, offset: 0, cache: &cache, audio: audio)
    try save(arrays: arrays, url: url)
  }

}
