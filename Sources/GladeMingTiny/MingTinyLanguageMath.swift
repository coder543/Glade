import Foundation
import MLX
import MLXNN

/// Numerics shared by the checkpoint implementation and model-free controls.
/// Shapes use one unpadded sequence; inference never admits fictitious lanes.
package enum MingTinyLanguageMath {
  package static func requireFinite(_ arrays: [MLXArray], context: String) throws {
    guard !arrays.isEmpty,
      stacked(arrays.map { isFinite($0).all() }).all().item(Bool.self)
    else {
      throw MingTinyLanguageError.nonFinite(context)
    }
  }

  /// Source RMSNorm rounds the normalized result before its learned scale.
  package static func rmsNorm(_ input: MLXArray, weight: MLXArray, epsilon: Float) -> MLXArray {
    let x = input.asType(.float32)
    let normalized = x * rsqrt((x * x).mean(axis: -1, keepDims: true) + epsilon)
    return (normalized.asType(input.dtype) * weight.asType(input.dtype)).asType(input.dtype)
  }

  /// FLA's fused output norm keeps the scale and sigmoid in FP32 until its
  /// single final cast. It has a different rounding point from backbone RMSNorm.
  package static func gatedRMSNorm(
    _ input: MLXArray, gate: MLXArray, weight: MLXArray, epsilon: Float
  ) -> MLXArray {
    let x = input.asType(.float32)
    return
      (x * rsqrt((x * x).mean(axis: -1, keepDims: true) + epsilon)
      * weight.asType(.float32) * sigmoid(gate.asType(.float32))).asType(input.dtype)
  }

  package static func l2Normalize(_ input: MLXArray) -> MLXArray {
    let x = input.asType(.float32)
    return (x * rsqrt((x * x).sum(axis: -1, keepDims: true) + 1e-6)).asType(input.dtype)
  }

  package static func silu(_ input: MLXArray) -> MLXArray {
    let x = input.asType(.float32)
    return (x * sigmoid(x)).asType(input.dtype)
  }

  /// The checkpoint uses the safe lower-bound gate, not softplus or a clamp.
  package static func decay(
    _ raw: MLXArray, aLog: MLXArray, dtBias: MLXArray, lowerBound: Float = -5
  ) -> MLXArray {
    let heads = raw.dim(-2)
    let width = raw.dim(-1)
    return lowerBound
      * sigmoid(
        exp(aLog.asType(.float32).reshaped(heads, 1))
          * (raw.asType(.float32) + dtBias.asType(.float32).reshaped(heads, width)))
  }

  /// Depthwise causal convolution. Retain four raw projected samples, matching
  /// FLA's cache layout [1, channels, kernel]; the oldest one is replaced first.
  package static func shortConvolution(
    _ input: MLXArray, weight: MLXArray, state: inout MLXArray?
  ) -> MLXArray {
    let count = input.dim(1)
    let channels = input.dim(2)
    let kernel = weight.dim(2)
    let previous =
      state ?? MLXArray.zeros([1, channels, kernel], dtype: input.dtype)
    let history = concatenated(
      [previous.transposed(0, 2, 1)[0..., 1..<kernel, 0...], input], axis: 1)
    var result = MLXArray.zeros([1, count, channels], dtype: .float32)
    for tap in 0..<kernel {
      result =
        result + history[0..., tap..<(tap + count), 0...].asType(.float32)
        * weight[0..., 0, tap].asType(.float32)
    }
    // FLA accumulates and applies SiLU before casting back to the input dtype.
    result = (result * sigmoid(result)).asType(input.dtype)
    let fullHistory = concatenated([previous.transposed(0, 2, 1), input], axis: 1)
    state = fullHistory[0..., count..<(count + kernel), 0...].transposed(0, 2, 1)
    return result
  }

  /// The mathematical delta recurrence, with an FP32 carried state. Qualification
  /// compares this with upstream chunk_kda, not its known-incompatible fused
  /// recurrent implementation. q/k are already normalized with source rounding.
  package static func deltaAttention(
    queries: MLXArray, keys: MLXArray, values: MLXArray, logDecay: MLXArray,
    beta: MLXArray, state: inout MLXArray?
  ) -> MLXArray {
    let count = queries.dim(1)
    let heads = queries.dim(2)
    let keyWidth = queries.dim(3)
    let valueWidth = values.dim(3)
    var recurrent =
      state ?? MLXArray.zeros([1, heads, keyWidth, valueWidth], dtype: .float32)
    var output: [MLXArray] = []
    output.reserveCapacity(count)
    for token in 0..<count {
      let q = queries[0..., token, 0..., 0...].asType(.float32) / sqrt(Float(keyWidth))
      let k = keys[0..., token, 0..., 0...].asType(.float32)
      let v = values[0..., token, 0..., 0...].asType(.float32)
      let b = beta[0..., token, 0...].asType(.float32).expandedDimensions(axis: -1)
      let decay = exp(logDecay[0..., token, 0..., 0...]).expandedDimensions(axis: -1)
      recurrent = recurrent * decay
      let residual = v - (k.expandedDimensions(axis: -1) * recurrent).sum(axis: -2)
      recurrent =
        recurrent + (b * k).expandedDimensions(axis: -1)
        * residual.expandedDimensions(axis: -2)
      output.append((q.expandedDimensions(axis: -1) * recurrent).sum(axis: -2))
      if (token + 1).isMultiple(of: 16) {
        eval(recurrent, Array(output.suffix(16)))
      }
    }
    state = recurrent
    return stacked(output, axis: 1).asType(values.dtype)
  }

  /// Adjacent input pairs become split-half output coordinates, exactly as
  /// apply_rotary_pos_emb_interleave does before its rotate_half operation.
  package static func rotaryInterleaved(
    _ input: MLXArray, offset: Int, theta: Float
  ) -> MLXArray {
    let width = input.dim(-1)
    let count = input.dim(-2)
    let frequencies = exp(
      MLXArray((0..<(width / 2)).map { -2 * Float($0) / Float(width) * log(theta) }))
    let positions = MLXArray((offset..<(offset + count)).map(Float.init))
    let angles = positions.expandedDimensions(axis: -1) * frequencies
    let cosine = cos(angles).asType(input.dtype)
    let sine = sin(angles).asType(input.dtype)
    let pairs = input.reshaped(Array(input.shape.dropLast()) + [width / 2, 2])
    let even = pairs[0..., 0..., 0..., 0..., 0]
    let odd = pairs[0..., 0..., 0..., 0..., 1]
    return concatenated([even * cosine - odd * sine, odd * cosine + even * sine], axis: -1)
  }

  package struct Routing {
    package let indices: MLXArray
    package let weights: MLXArray
    package let logits: MLXArray
  }

  package static func route(
    _ hidden: MLXArray, router: MLXArray, expertBias: MLXArray,
    groupCount: Int = 8, selectedGroups: Int = 4, selectedExperts: Int = 8,
    scalingFactor: Float = 2.5
  ) -> Routing {
    // The source's outer CUDA autocast rounds the router projection and sigmoid
    // to its activation dtype, despite the explicit FP32 linear inputs. Its
    // selected-score reduction/division runs in FP32. Preserve both boundaries.
    let logits = matmul(hidden.asType(.float32), router.asType(.float32).T).asType(hidden.dtype)
    let scores = sigmoid(logits.asType(.float32)).asType(hidden.dtype).asType(.float32)
    let selectionScores = scores + expertBias.asType(.float32)
    let groups = selectionScores.reshaped(-1, groupCount, router.dim(0) / groupCount)
    let bestTwo = argSort(-groups, axis: -1)[0..., 0..., 0..<2]
    let groupScores = takeAlong(groups, bestTwo, axis: -1).sum(axis: -1)
    let groupIndices = argSort(-groupScores, axis: -1)[0..., 0..<selectedGroups]
    let allGroups = MLXArray(0..<groupCount).reshaped(1, groupCount, 1)
    let allowedGroups =
      (allGroups .== groupIndices.expandedDimensions(axis: 1)).any(axis: -1)
    let allowedExperts = broadcast(
      allowedGroups.expandedDimensions(axis: -1), to: groups.shape
    ).reshaped(selectionScores.shape)
    let masked = which(allowedExperts, selectionScores, -Float.infinity)
    let indices = argSort(-masked, axis: -1)[0..., 0..<selectedExperts]
    // Bias changes membership only. The normalized mixture uses original scores.
    let selected = takeAlong(scores, indices, axis: -1)
    let normalized =
      selectedExperts > 1 ? selected / (selected.sum(axis: -1, keepDims: true) + 1e-20) : selected
    return Routing(indices: indices, weights: normalized * scalingFactor, logits: logits)
  }
}
