import Accelerate
import Foundation
import STTAccelerate

/// Cached FP32 autoregressive decoder. Independent chunks reuse dense weights
/// through SGEMM; no token or cross-attention state is shared between chunks.
struct CohereCPUDecoder: Sendable {
  struct Input: Sendable {
    let values: [Float]
    let frames: Int
    let capacity: Int
  }
  struct Tensor: Decodable {
    let offset: Int
    let count: Int
    let shape: [Int]
  }
  let includesDecoder: Bool
  let weights: [Float]
  let halfEmbeddings: [Float16]
  let layout: [String: Tensor]
  let vocabulary: [String]
  let prompts: [String: [Int]]

  init(directory: URL, embeddingsOnly: Bool = false, usesRotary: Bool = false) throws {
    guard !usesRotary || embeddingsOnly else {
      throw STTError.unsupportedConfiguration("Cohere Transcribe 2 requires the graph decoder")
    }
    let embeddingNames =
      usesRotary ? ["embed_tokens.weight"] : ["embed_tokens.weight", "pos_emb.weight"]
    includesDecoder = !embeddingsOnly
    let name = embeddingsOnly ? "embeddings" : "decoder"
    let sourceLayout = try JSONDecoder().decode(
      [String: Tensor].self,
      from: Data(contentsOf: directory.appendingPathComponent(name + ".json")))
    if embeddingsOnly {
      let data = try Data(
        contentsOf: directory.appendingPathComponent(name + ".f32"), options: .mappedIfSafe)
      var selected: [Float] = []
      var selectedHalf: [Float16] = []
      var selectedLayout: [String: Tensor] = [:]
      for name in embeddingNames {
        guard let tensor = sourceLayout[name], tensor.count > 0, tensor.offset >= 0,
          tensor.count <= data.count / 4, tensor.offset <= data.count / 4 - tensor.count
        else {
          throw STTError.invalidBundle("invalid Cohere embedding tensor")
        }
        selectedLayout[name] = Tensor(
          offset: usesRotary ? selectedHalf.count : selected.count,
          count: tensor.count, shape: tensor.shape)
        data.withUnsafeBytes { raw in
          let floats = raw.bindMemory(to: Float.self)
          if usesRotary {
            let start = selectedHalf.count
            selectedHalf.append(contentsOf: repeatElement(0, count: tensor.count))
            selectedHalf.withUnsafeMutableBufferPointer { dst in
              let src = floats.baseAddress! + tensor.offset
              let out = dst.baseAddress! + start
              for i in 0..<tensor.count { out[i] = Float16(src[i]) }
            }
          } else {
            selected.append(contentsOf: floats[tensor.offset..<tensor.offset + tensor.count])
          }
        }
      }
      weights = selected
      halfEmbeddings = selectedHalf
      layout = selectedLayout
    } else {
      weights = try ParakeetFeatures.floats(directory.appendingPathComponent("decoder.f32"))
      halfEmbeddings = []
      layout = sourceLayout
    }
    vocabulary = try JSONDecoder().decode(
      [String].self, from: Data(contentsOf: directory.appendingPathComponent("vocabulary.json")))
    prompts = try JSONDecoder().decode(
      [String: [Int]].self, from: Data(contentsOf: directory.appendingPathComponent("prompts.json"))
    )
    var shapes: [String: [Int]] = [
      "embed_tokens.weight": [16384, 1024], "pos_emb.weight": [1024, 1024],
      "head.weight": [16384, 1024], "head.bias": [16384],
    ]
    for name in ["norm", "embedding_layernorm"] {
      shapes[name + ".weight"] = [1024]
      shapes[name + ".bias"] = [1024]
    }
    for layer in 0..<8 {
      let p = "layers.\(layer)."
      for name in ["input_layernorm", "post_attention_layernorm", "final_layernorm"] {
        shapes[p + name + ".weight"] = [1024]
        shapes[p + name + ".bias"] = [1024]
      }
      for a in ["self_attn", "encoder_attn"] {
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
          shapes[p + a + "." + n + ".weight"] = [1024, 1024]
          shapes[p + a + "." + n + ".bias"] = [1024]
        }
      }
      shapes[p + "mlp.fc1.weight"] = [4096, 1024]
      shapes[p + "mlp.fc1.bias"] = [4096]
      shapes[p + "mlp.fc2.weight"] = [1024, 4096]
      shapes[p + "mlp.fc2.bias"] = [1024]
    }
    let totalWeightCount = usesRotary ? halfEmbeddings.count : weights.count
    for (name, shape) in shapes
    where !embeddingsOnly || embeddingNames.contains(name) {
      let count = shape.reduce(1, *)
      guard let t = layout[name], t.shape == shape, t.count == count, t.offset >= 0,
        t.offset <= totalWeightCount - count
      else {
        throw STTError.invalidBundle("invalid Cohere tensor \(name)")
      }
    }
    guard vocabulary.count == 16384,
      prompts.values.allSatisfy({
        $0.count == (usesRotary ? 6 : 10) && $0.allSatisfy({ (0..<16384).contains($0) })
      })
    else {
      throw STTError.invalidBundle("invalid Cohere vocabulary or prompts")
    }
  }

  func text(_ tokens: [Int]) -> String {
    CohereText.decode(tokens.map { vocabulary[$0] })
  }

  func decode(_ inputs: [Input], language: String) throws -> [[Int]] {
    let batch = inputs.count
    guard includesDecoder else {
      throw STTError.unsupportedConfiguration("Cohere CPU decoder weights are not loaded")
    }
    guard (1...32).contains(batch) else {
      throw STTError.invalidInput("invalid Cohere decoder batch")
    }
    guard let prompt = prompts[language] else {
      throw STTError.unsupportedLanguage("unsupported Cohere decoder language \(language)")
    }
    guard
      inputs.allSatisfy({
        $0.frames > 0 && $0.frames <= $0.capacity && $0.capacity <= 448
          && $0.values.count == $0.capacity * 1024 && $0.values.allSatisfy(\.isFinite)
      })
    else {
      throw STTError.invalidInput("invalid Cohere decoder input")
    }
    let offsets = inputs.reduce(into: [0]) { $0.append($0.last! + $1.frames) }
    let total = offsets.last!
    var encoded = [Float](repeating: 0, count: total * 1024)
    for b in inputs.indices {
      for t in 0..<inputs[b].frames {
        for d in 0..<1024 {
          encoded[(offsets[b] + t) * 1024 + d] = inputs[b].values[d * inputs[b].capacity + t]
        }
      }
    }
    var crossK: [[Float]] = []
    var crossV: [[Float]] = []
    var keys = [[Float]](repeating: [], count: 8)
    var values = keys
    var tokens = [[Int]](repeating: [], count: batch)
    var finished = [Bool](repeating: false, count: batch)
    var previous = [Int](repeating: prompt[0], count: batch)
    return try weights.withUnsafeBufferPointer { weights in
      let base = weights.baseAddress!
      func tensor(_ name: String) throws -> UnsafePointer<Float> {
        guard let entry = layout[name] else {
          throw STTError.invalidBundle("invalid Cohere tensor \(name)")
        }
        return base + entry.offset
      }
      func linear(_ name: String, _ x: [Float], rows: Int) throws -> [Float] {
        guard let weightEntry = layout[name + ".weight"] else {
          throw STTError.invalidBundle("invalid Cohere tensor \(name).weight")
        }
        let shape = weightEntry.shape
        let width = shape[0]
        let inner = shape[1]
        var result = [Float](repeating: 0, count: rows * width)
        stt_sgemm(
          false, true, Int32(rows), Int32(width), Int32(inner),
          1, x, Int32(inner), try tensor(name + ".weight"), Int32(inner), 0, &result, Int32(width))
        let bias = try tensor(name + ".bias")
        for row in 0..<rows { for d in 0..<width { result[row * width + d] += bias[d] } }
        return result
      }
      func norm(_ name: String, _ x: [Float]) throws -> [Float] {
        var result = x
        let w = try tensor(name + ".weight")
        let bias = try tensor(name + ".bias")
        for b in 0..<batch {
          let offset = b * 1024
          var mean: Float = 0
          for d in 0..<1024 { mean += x[offset + d] }
          mean /= 1024
          var variance: Float = 0
          for d in 0..<1024 {
            let delta = x[offset + d] - mean
            variance += delta * delta
          }
          let scale = 1 / sqrtf(variance / 1024 + 1e-5)
          for d in 0..<1024 { result[offset + d] = (x[offset + d] - mean) * scale * w[d] + bias[d] }
        }
        return result
      }
      func add(_ a: [Float], _ b: [Float]) -> [Float] {
        var result = a
        vDSP_vadd(a, 1, b, 1, &result, 1, vDSP_Length(a.count))
        return result
      }
      func attention(_ q: [Float], _ k: [Float], _ v: [Float], step: Int?, cross: Bool) -> [Float] {
        var result = [Float](repeating: 0, count: batch * 1024)
        q.withUnsafeBufferPointer { query in
          k.withUnsafeBufferPointer { key in
            v.withUnsafeBufferPointer { value in
              result.withUnsafeMutableBufferPointer { output in
                for b in 0..<batch where !finished[b] {
                  let length = cross ? inputs[b].frames : step! + 1
                  let pitch = cross ? 1024 : batch * 1024
                  let start = cross ? offsets[b] * 1024 : b * 1024
                  var scores = [Float](repeating: 0, count: length)
                  for head in 0..<8 {
                    let channel = head * 128
                    stt_sgemv(
                      false, Int32(length), 128, Float(1 / sqrt(128.0)),
                      key.baseAddress! + start + channel, Int32(pitch),
                      query.baseAddress! + b * 1024 + channel, 1, 0, &scores, 1)
                    let maximum = scores.max()!
                    for i in scores.indices { scores[i] -= maximum }
                    var n = Int32(length)
                    vvexpf(&scores, scores, &n)
                    var sum: Float = 0
                    vDSP_sve(scores, 1, &sum, vDSP_Length(length))
                    var reciprocal = 1 / sum
                    vDSP_vsmul(scores, 1, &reciprocal, &scores, 1, vDSP_Length(length))
                    stt_sgemv(
                      true, Int32(length), 128, 1,
                      value.baseAddress! + start + channel, Int32(pitch), scores, 1, 0,
                      output.baseAddress! + b * 1024 + channel, 1)
                  }
                }
              }
            }
          }
        }
        return result
      }
      for layer in 0..<8 {
        let prefix = "layers.\(layer).encoder_attn."
        crossK.append(try linear(prefix + "k_proj", encoded, rows: total))
        crossV.append(try linear(prefix + "v_proj", encoded, rows: total))
      }
      for step in 0..<1024 {
        try Task.checkCancellation()
        var hidden = [Float](repeating: 0, count: batch * 1024)
        let position = try tensor("pos_emb.weight") + step * 1024
        for b in 0..<batch {
          let token = step < prompt.count ? prompt[step] : previous[b]
          let embedding = try tensor("embed_tokens.weight") + token * 1024
          for d in 0..<1024 { hidden[b * 1024 + d] = embedding[d] + position[d] }
        }
        hidden = try norm("embedding_layernorm", hidden)
        for layer in 0..<8 {
          let prefix = "layers.\(layer)."
          let n = try norm(prefix + "input_layernorm", hidden)
          let q = try linear(prefix + "self_attn.q_proj", n, rows: batch)
          keys[layer] += try linear(prefix + "self_attn.k_proj", n, rows: batch)
          values[layer] += try linear(prefix + "self_attn.v_proj", n, rows: batch)
          let a = attention(q, keys[layer], values[layer], step: step, cross: false)
          hidden = add(hidden, try linear(prefix + "self_attn.o_proj", a, rows: batch))
          let nq = try linear(
            prefix + "encoder_attn.q_proj", try norm(prefix + "post_attention_layernorm", hidden),
            rows: batch)
          let ca = attention(nq, crossK[layer], crossV[layer], step: nil, cross: true)
          hidden = add(hidden, try linear(prefix + "encoder_attn.o_proj", ca, rows: batch))
          var up = try linear(prefix + "mlp.fc1", try norm(prefix + "final_layernorm", hidden), rows: batch)
          for i in up.indices { up[i] = max(0, up[i]) }
          hidden = add(hidden, try linear(prefix + "mlp.fc2", up, rows: batch))
        }
        if step + 1 < prompt.count { continue }
        let logits = try linear("head", try norm("norm", hidden), rows: batch)
        guard logits.allSatisfy(\.isFinite) else { throw STTError.nonfiniteOutput }
        for b in 0..<batch where !finished[b] {
          let first = b * 16384
          var token = 0
          for i in 1..<16384 where logits[first + i] > logits[first + token] { token = i }
          previous[b] = token
          if token == 3 { finished[b] = true } else { tokens[b].append(token) }
        }
        if finished.allSatisfy({ $0 }) { return tokens }
      }
      throw STTError.decoderCacheExhausted(capacity: 1024)
    }
  }
}
