import Foundation
import Glade
import MLX

/// Original 4-bit/8-bit codes, FP16 scales and zero points are kept on disk.
/// Expansion follows upstream's row-padding convention exactly, in FP32.
package enum EarlybirdWeights {
  struct Tensor: Decodable {
    let bits: Int
    let shape: [Int]
    let n, group, codes: Int?
  }

  private static var expectedShapes: [String: [Int]] {
    var shapes: [String: [Int]] = [
      "model.encoder.embedder.comp.log_k": [],
      "model.encoder.embedder.linear.weight": [320, 80],
      "model.encoder.embedder.conv1.weight": [640, 320, 5],
      "model.encoder.embedder.conv1.bias": [640],
      "model.encoder.embedder.conv2.weight": [320, 640, 5],
      "model.encoder.embedder.conv2.bias": [320],
      "model.encoder.final_norm.gamma": [320],
      "model.decoder.embed_tokens.weight": [19007, 320],
      "model.decoder.pos_emb.weight": [4096, 320],
      "model.decoder.norm.weight": [320],
    ]
    for family in ["encoder", "decoder"] {
      for layer in 0..<6 {
        let p = "model.\(family).layers.\(layer)"
        for attention in family == "encoder" ? ["self_attn"] : ["self_attn", "encoder_attn"] {
          for projection in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            shapes[p + ".\(attention).\(projection).weight"] = [320, 320]
          }
        }
        let inner = family == "encoder" ? 1280 : 2560
        shapes[p + ".mlp.fc1.weight"] = [inner, 320]
        shapes[p + ".mlp.fc1.bias"] = [inner]
        shapes[p + ".mlp.fc2.weight"] = [320, 1280]
        shapes[p + ".mlp.fc2.bias"] = [320]
        let norms =
          family == "encoder"
          ? ["input_layernorm", "post_attention_layernorm"]
          : ["input_layernorm", "post_attention_layernorm", "final_layernorm"]
        for norm in norms {
          shapes[p + ".\(norm)." + (family == "encoder" ? "gamma" : "weight")] = [320]
        }
      }
    }
    return shapes
  }

  package static func load(_ url: URL) throws -> [String: MLXArray] {
    let bytes = try Data(contentsOf: url, options: .mappedIfSafe)
    guard bytes.count >= 8 else { throw STTError.invalidBundle("truncated Earlybird weights") }
    let length = bytes.prefix(8).enumerated().reduce(UInt64(0)) {
      $0 | UInt64($1.element) << (8 * $1.offset)
    }
    guard length <= 4 * 1024 * 1024, length <= bytes.count - 8 else {
      throw STTError.invalidBundle("invalid Earlybird safetensors header")
    }
    let header =
      try JSONSerialization.jsonObject(with: bytes.subdata(in: 8..<(8 + Int(length))))
      as? [String: Any]
    guard let metadata = header?["__metadata__"] as? [String: String],
      let text = metadata["earlybird"]
    else { throw STTError.invalidBundle("missing packed-weight metadata") }
    let specs = try JSONDecoder().decode([String: Tensor].self, from: Data(text.utf8))
    let shapes = expectedShapes
    guard Set(specs.keys) == Set(shapes.keys),
      specs.allSatisfy({ shapes[$0.key] == $0.value.shape })
    else {
      throw STTError.unsupportedConfiguration(
        "Earlybird tensor names/shapes differ from its runtime contract")
    }
    let packed = try loadArrays(url: url)
    var result: [String: MLXArray] = [:]
    for (name, spec) in specs {
      guard spec.shape.count <= 3, spec.shape.allSatisfy({ $0 > 0 && $0 <= 19007 }) else {
        throw STTError.unsupportedConfiguration("invalid tensor shape for \(name)")
      }
      let count = spec.shape.reduce(1, *)
      guard count <= 19007 * 320 else {
        throw STTError.unsupportedConfiguration("oversized Earlybird tensor")
      }
      if spec.bits == 16 {
        guard let value = packed[name], value.shape == spec.shape else {
          throw STTError.invalidBundle("missing tensor \(name)")
        }
        result[name] = value.asType(.float32)
        continue
      }
      guard [4, 8].contains(spec.bits), let n = spec.n, let group = spec.group,
        let codes = spec.codes, n > 0, group == 128, codes == count, count.isMultiple(of: n),
        let raw = packed[name + ".q"], let scales = packed[name + ".s"],
        let biases = packed[name + ".z"],
        raw.size == (count * spec.bits + 7) / 8,
        scales.size == (count / n) * ((n + group - 1) / group), biases.shape == scales.shape
      else { throw STTError.invalidBundle("invalid packed tensor \(name)") }
      let q = try MLX.withError { raw.asType(.uint8).asArray(UInt8.self) }
      let s = try MLX.withError { scales.asType(.float32).asArray(Float.self) }
      let z = try MLX.withError { biases.asType(.float32).asArray(Float.self) }
      let groups = (n + group - 1) / group
      var values = Array(repeating: Float(0), count: count)
      for index in 0..<count {
        let code = spec.bits == 4 ? Int((q[index / 2] >> ((index % 2) * 4)) & 15) : Int(q[index])
        let g = (index / n) * groups + (index % n) / group
        values[index] = Float(code) * s[g] + z[g]
      }
      result[name] = MLXArray(values).reshaped(spec.shape)
    }
    guard result.count == 160 else {
      throw STTError.unsupportedConfiguration("unexpected Earlybird weight inventory")
    }
    eval(Array(result.values))
    guard stacked(result.values.map { isFinite($0).all() }).all().item(Bool.self) else {
      throw STTError.nonfiniteOutput
    }
    return result
  }
}
