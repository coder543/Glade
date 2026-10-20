import Foundation
import MLX

package enum MingTinySpeakerError: Error, LocalizedError {
  case invalidBundle(String)
  case invalidFeatures
  case invalidOutput
  case unloaded

  package var errorDescription: String? {
    switch self {
    case .invalidBundle(let detail): "Invalid Ming Tiny speaker bundle: \(detail)"
    case .invalidFeatures: "Ming Tiny needs at least three finite 80-bin speaker feature frames."
    case .invalidOutput: "Ming Tiny could not produce a finite 192-dimensional speaker embedding."
    case .unloaded: "The Ming Tiny speaker model has been unloaded."
    }
  }
}

/// CAMP+ consumes the complete reference feature sequence. Feature extraction
/// and resampling are handled by Glade's shared audio frontend.
package final class MingTinySpeaker {
  package struct Operation: Codable, Sendable {
    package let kind: String
    package let name: String
    package let inputs: [String]
    package let output: String
    package var weight: String?
    package var bias: String?
    package var stride: [Int]?
    package var padding: [Int]?
    package var dilation: [Int]?
    package var epsilon: Float?
    package var scale: String?
    package var mean: String?
    package var variance: String?
    package var segmentFrames: Int?
    package var countIncludePadding: Bool?
  }

  package struct Manifest: Codable, Sendable {
    package let schemaVersion: Int
    package let modelFamily: String
    package let sourceSHA256: String
    package let weights: String
    package let input: String
    package let output: String
    package let featureBins: Int
    package let embeddingDimension: Int
    package let weightShapes: [String: [Int]]
    package let operations: [Operation]

    package func validate() throws {
      guard schemaVersion == 1, modelFamily == "ming_3_tts_tiny_speaker",
        sourceSHA256.count == 64,
        sourceSHA256.lowercased().allSatisfy({ "0123456789abcdef".contains($0) }),
        weights == "speaker-weights.safetensors", input == "input",
        output == "output", featureBins == 80, embeddingDimension == 192,
        operations.count == 669, !weightShapes.isEmpty, weightShapes.count < 1000
      else {
        throw MingTinySpeakerError.invalidBundle("unsupported network manifest")
      }
      _ = try usageCounts()
    }

    fileprivate func usageCounts() throws -> [String: Int] {
      var available: Set<String> = [input]
      var references: [String: Int] = [output: 1]
      for operation in operations {
        try MingTinySpeaker.validate(operation, shapes: weightShapes)
        guard operation.inputs.allSatisfy({ available.contains($0) }),
          !available.contains(operation.output)
        else {
          throw MingTinySpeakerError.invalidBundle("invalid graph edge at \(operation.name)")
        }
        available.insert(operation.output)
        for input in operation.inputs { references[input, default: 0] += 1 }
      }
      guard operations.last?.output == output else {
        throw MingTinySpeakerError.invalidBundle("missing output")
      }
      return references
    }
  }

  private let manifest: Manifest
  private let uses: [String: Int]
  private var weights: [String: MLXArray]

  package init(directory: URL) throws {
    let manifest = try JSONDecoder().decode(
      Manifest.self,
      from: Data(contentsOf: directory.appending(path: "speaker-network.json")))
    self.manifest = manifest
    try manifest.validate()
    let weightsURL = directory.appending(path: manifest.weights)
    try Self.validateWeightsFile(weightsURL, shapes: manifest.weightShapes)
    let weights = try loadArrays(url: weightsURL)
    self.weights = weights
    guard Set(weights.keys) == Set(manifest.weightShapes.keys),
      weights.allSatisfy({
        $0.value.dtype == .float32 && $0.value.shape == manifest.weightShapes[$0.key]
      })
    else {
      throw MingTinySpeakerError.invalidBundle("weights do not match network shapes")
    }
    uses = try manifest.usageCounts()
  }

  private static func validate(_ operation: Operation, shapes: [String: [Int]]) throws {
    let unary = [
      "inputHead", "flattenHead", "contextSummary", "statistics", "conv",
      "batchNorm", "relu", "sigmoid", "addTimeAxis", "removeTimeAxis",
    ]
    guard
      unary.contains(operation.kind) && operation.inputs.count == 1
        || ["add", "multiply", "concatenate"].contains(operation.kind)
          && operation.inputs.count == 2
    else {
      throw MingTinySpeakerError.invalidBundle("unsupported operation \(operation.kind)")
    }
    if operation.kind == "conv" {
      guard let name = operation.weight, let weight = shapes[name],
        [3, 4].contains(weight.count), let stride = operation.stride,
        let padding = operation.padding, let dilation = operation.dilation,
        stride.count == weight.count - 2, padding.count == stride.count,
        dilation.count == stride.count, stride.allSatisfy({ $0 > 0 && $0 <= 2 }),
        padding.allSatisfy({ $0 >= 0 && $0 <= 4 }),
        dilation.allSatisfy({ $0 > 0 && $0 <= 4 }),
        operation.bias == nil || shapes[operation.bias!] == [weight[0]]
      else {
        throw MingTinySpeakerError.invalidBundle("invalid convolution \(operation.name)")
      }
    } else if operation.kind == "batchNorm" {
      guard let scale = operation.scale, let bias = operation.bias,
        let mean = operation.mean, let variance = operation.variance,
        let scaleWeight = shapes[scale], scaleWeight.count == 1,
        [bias, mean, variance].allSatisfy({ shapes[$0] == scaleWeight }),
        let epsilon = operation.epsilon, epsilon > 0, epsilon.isFinite
      else {
        throw MingTinySpeakerError.invalidBundle("invalid normalization \(operation.name)")
      }
    } else if operation.kind == "contextSummary",
      operation.segmentFrames != 100 || operation.countIncludePadding == nil
    {
      throw MingTinySpeakerError.invalidBundle("unsupported context segment")
    }
  }

  /// Inspect only the bounded safetensors header before marking a bundle
  /// installed. This does not load weight arrays or initialize MLX.
  package static func validateWeightsFile(_ url: URL, shapes: [String: [Int]]) throws {
    struct Tensor: Decodable {
      let dtype: String
      let shape, data_offsets: [Int]
    }
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    let fileSize = try handle.seekToEnd()
    try handle.seek(toOffset: 0)
    guard let size = Int(exactly: fileSize),
      size >= 8, let prefix = try handle.read(upToCount: 8), prefix.count == 8
    else { throw MingTinySpeakerError.invalidBundle("missing safetensors header") }
    let length = prefix.withUnsafeBytes {
      UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self))
    }
    guard length <= 2 * 1024 * 1024, length <= UInt64(size - 8),
      let header = try handle.read(upToCount: Int(length)), header.count == Int(length),
      var dictionary = try JSONSerialization.jsonObject(with: header) as? [String: Any]
    else { throw MingTinySpeakerError.invalidBundle("invalid safetensors header length") }
    dictionary.removeValue(forKey: "__metadata__")
    let tensors = try JSONDecoder().decode(
      [String: Tensor].self, from: JSONSerialization.data(withJSONObject: dictionary))
    guard !shapes.isEmpty, tensors.count < 1000, Set(tensors.keys) == Set(shapes.keys) else {
      throw MingTinySpeakerError.invalidBundle("speaker weight names do not match")
    }
    var ranges: [(Int, Int)] = []
    for (name, tensor) in tensors {
      guard tensor.dtype == "F32", tensor.shape == shapes[name],
        !tensor.shape.isEmpty, tensor.shape.count <= 4,
        tensor.shape.allSatisfy({ (1...1_000_000).contains($0) }),
        tensor.data_offsets.count == 2
      else { throw MingTinySpeakerError.invalidBundle("invalid speaker weight \(name)") }
      var bytes = 4
      for dimension in tensor.shape {
        let product = bytes.multipliedReportingOverflow(by: dimension)
        guard !product.overflow, product.partialValue <= 512 * 1024 * 1024 else {
          throw MingTinySpeakerError.invalidBundle("oversized speaker weight \(name)")
        }
        bytes = product.partialValue
      }
      let start = tensor.data_offsets[0]
      let end = tensor.data_offsets[1]
      guard start >= 0, end >= start, end - start == bytes,
        end <= size - 8 - Int(length)
      else { throw MingTinySpeakerError.invalidBundle("truncated speaker weight \(name)") }
      ranges.append((start, end))
    }
    var end = 0
    for range in ranges.sorted(by: { $0.0 < $1.0 }) {
      guard range.0 == end else {
        throw MingTinySpeakerError.invalidBundle("speaker weights overlap or leave a gap")
      }
      end = range.1
    }
    guard end == size - 8 - Int(length), end <= 512 * 1024 * 1024 else {
      throw MingTinySpeakerError.invalidBundle("speaker weight payload length does not match")
    }
  }

  package func embedding(features: [Float], frames: Int) throws -> [Float] {
    guard frames >= 3, frames <= Int.max / 80, features.count == frames * 80,
      features.allSatisfy(\.isFinite)
    else { throw MingTinySpeakerError.invalidFeatures }
    let result = try embedding(MLXArray(features, [1, frames, 80]))
    return result.asArray(Float.self)
  }

  package func embedding(
    _ features: MLXArray, diagnostic: ((String, MLXArray) -> Void)? = nil
  ) throws -> MLXArray {
    guard !weights.isEmpty else { throw MingTinySpeakerError.unloaded }
    guard features.ndim == 3, features.dim(0) == 1, features.dim(1) >= 3,
      features.dim(2) == 80, features.dtype == .float32,
      isFinite(features).all().item(Bool.self)
    else { throw MingTinySpeakerError.invalidFeatures }
    var values = [manifest.input: features]
    var remaining = uses
    for (index, operation) in manifest.operations.enumerated() {
      try Task.checkCancellation()
      let inputs = try operation.inputs.map { name -> MLXArray in
        guard let value = values[name] else {
          throw MingTinySpeakerError.invalidBundle("missing live graph input \(name)")
        }
        return value
      }
      let result = try apply(operation, to: inputs)
      diagnostic?(operation.name, result)
      values[operation.output] = result
      for name in operation.inputs {
        remaining[name, default: 0] -= 1
        if remaining[name] == 0 { values[name] = nil }
      }
      // Retain only the live graph frontier, and bound deferred intermediate
      // activations even for long reference recordings.
      if (index + 1).isMultiple(of: 32) { eval(Array(values.values)) }
    }
    guard let result = values[manifest.output], result.shape == [1, 192],
      isFinite(result).all().item(Bool.self)
    else { throw MingTinySpeakerError.invalidOutput }
    try Task.checkCancellation()
    return result.reshaped(192)
  }

  private func apply(_ operation: Operation, to inputs: [MLXArray]) throws -> MLXArray {
    let x = inputs[0]
    switch operation.kind {
    case "inputHead": return x.transposed(0, 2, 1).expandedDimensions(axis: -1)
    case "flattenHead":
      guard x.ndim == 4 else { throw MingTinySpeakerError.invalidBundle("head rank") }
      return x.transposed(0, 2, 3, 1).reshaped(x.dim(0), x.dim(2), x.dim(3) * x.dim(1))
    case "contextSummary":
      return try Self.contextSummary(
        x, segmentFrames: operation.segmentFrames!,
        countIncludePadding: operation.countIncludePadding!)
    case "statistics": return try Self.statistics(x)
    case "conv":
      let weight = weights[operation.weight!]!
      guard x.ndim == weight.ndim, x.dim(-1) == weight.dim(-1) else {
        throw MingTinySpeakerError.invalidBundle("convolution input shape \(operation.name)")
      }
      let stride = operation.stride!
      let padding = operation.padding!
      let dilation = operation.dilation!
      var result: MLXArray
      if weight.ndim == 3 {
        result = conv1d(x, weight, stride: stride[0], padding: padding[0], dilation: dilation[0])
      } else {
        result = conv2d(
          x, weight, stride: IntOrPair(stride), padding: IntOrPair(padding),
          dilation: IntOrPair(dilation))
      }
      if let bias = operation.bias { result = result + weights[bias]! }
      return result
    case "batchNorm":
      guard x.dim(-1) == weights[operation.scale!]!.size else {
        throw MingTinySpeakerError.invalidBundle("normalization input shape \(operation.name)")
      }
      return (x - weights[operation.mean!]!)
        * rsqrt(weights[operation.variance!]! + operation.epsilon!)
        * weights[operation.scale!]! + weights[operation.bias!]!
    case "relu": return maximum(x, 0)
    case "sigmoid": return sigmoid(x)
    case "add":
      guard x.shape == inputs[1].shape else {
        throw MingTinySpeakerError.invalidBundle("residual shape \(operation.name)")
      }
      return x + inputs[1]
    case "multiply":
      guard x.shape == inputs[1].shape else {
        throw MingTinySpeakerError.invalidBundle("attention shape \(operation.name)")
      }
      return x * inputs[1]
    case "concatenate": return concatenated(inputs, axis: -1)
    case "addTimeAxis": return x.expandedDimensions(axis: 1)
    case "removeTimeAxis":
      guard x.ndim == 3, x.dim(1) == 1 else {
        throw MingTinySpeakerError.invalidBundle("output time axis")
      }
      return x.squeezed(axis: 1)
    default: throw MingTinySpeakerError.invalidBundle("unknown operation")
    }
  }

  /// Global mean plus nonoverlapping segment means. The manifest declares the
  /// source runtime's denominator for the incomplete segment. All real frames
  /// contribute; padding is internal to pooling and never trims the reference.
  package static func contextSummary(
    _ x: MLXArray, segmentFrames: Int, countIncludePadding: Bool
  ) throws -> MLXArray {
    guard x.ndim == 3, x.dim(1) > 0, segmentFrames > 0 else {
      throw MingTinySpeakerError.invalidFeatures
    }
    let frames = x.dim(1)
    let segments = (frames + segmentFrames - 1) / segmentFrames
    let paddedFrames = segments * segmentFrames
    let padded =
      frames == paddedFrames
      ? x
      : concatenated(
        [x, MLXArray.zeros([x.dim(0), paddedFrames - frames, x.dim(2)], dtype: x.dtype)], axis: 1)
    let lengths = MLXArray(
      (0..<segments).map {
        Float(countIncludePadding ? segmentFrames : min(segmentFrames, frames - $0 * segmentFrames))
      }
    ).reshaped(1, segments, 1)
    let pooled =
      padded.reshaped(x.dim(0), segments, segmentFrames, x.dim(2))
      .sum(axis: 2) / lengths
    let expanded = broadcast(
      pooled.expandedDimensions(axis: 2),
      to: [x.dim(0), segments, segmentFrames, x.dim(2)]
    ).reshaped(x.dim(0), paddedFrames, x.dim(2))[0..., 0..<frames, 0...]
    return x.mean(axis: 1, keepDims: true) + expanded
  }

  package static func statistics(_ x: MLXArray) throws -> MLXArray {
    guard x.ndim == 3, x.dim(1) > 1 else { throw MingTinySpeakerError.invalidFeatures }
    let mean = x.mean(axis: 1)
    let centered = x - mean.expandedDimensions(axis: 1)
    let meanSquare = (centered * centered).mean(axis: 1)
    let variance = meanSquare * Float(x.dim(1)) / Float(x.dim(1) - 1)
    return concatenated([mean, sqrt(variance)], axis: -1)
  }

  package func unload() { weights.removeAll() }
}
