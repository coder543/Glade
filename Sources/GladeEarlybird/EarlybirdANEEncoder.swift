import CoreAI
import Foundation
import Glade
import MLX
import os

/// One Core AI call covers all six encoder layers. The host supplies bounded
/// layer histories and startup masks; only the decoder retains utterance-wide
/// attention. Buffers are owned by the transcriber's serial session.
// Immutable inference function; access is serialized by the owning session.
final class EarlybirdANEEncoder: @unchecked Sendable {
  static let history = [18, 18, 15, 15, 18, 18]
  static let queries = [10, 13, 13, 13, 16, 19]
  private let function: InferenceFunction
  private let signposter = OSSignposter(subsystem: "Glade", category: "Earlybird")

  init(directory: URL) async throws {
    let loaded = try await CoreAIModelAsset.loadFunctions(
      asset: CoreAIModelAsset.required(in: directory, named: "encoder"),
      options: .init(preferredComputeUnitKind: .neuralEngine), names: ["main"], onRetry: { _ in })
    function = loaded["main"]!
  }

  private func array(_ x: MLXArray) throws -> NDArray {
    let values = try MLX.withError { x.asType(.float16).asArray(Float16.self) }
    guard values.count == x.size, values.allSatisfy(\.isFinite) else {
      throw GraniteError.nonfiniteOutput
    }
    var array = NDArray(shape: x.shape, scalarType: .float16)
    var view = array.mutableView(as: Float16.self)
    values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
    return array
  }

  func call(new: MLXArray, histories: MLXArray, end: Int) async throws -> MLXArray {
    var masks: [Float16] = []
    let ahead = [3, 3, 0, 0, 3, 3]
    for layer in 0..<6 {
      let q = Self.queries[layer]
      let k = q + 15
      for key in (end - k)..<end {
        for query in (end - q)..<end {
          let delta = query - key
          let valid =
            key >= 0 && ((delta >= 0 && delta < 16) || (delta < 0 && -delta <= ahead[layer]))
          masks.append(valid || (query < 0 && query == key) ? 0 : -40000)
        }
      }
    }
    let inputs = [
      "new": try array(new), "history": try array(histories),
      "masks": try array(MLXArray(masks).reshaped(1, masks.count, 1, 1)),
    ]
    let scope = signposter.beginInterval("Encoder step", id: signposter.makeSignpostID())
    defer { signposter.endInterval("Encoder step", scope) }
    var outputs = try await function.run(inputs: inputs)
    guard let result = outputs.remove("hidden")?.ndArray, result.scalarType == .float16,
      result.shape == [1, 320, 1, Self.queries.reduce(0, +)]
    else {
      throw GraniteError.invalidBundle("invalid Earlybird encoder output")
    }
    let values: [Float] = result.view(as: Float16.self).withUnsafePointer { p, shape, strides in
      var values = [Float](repeating: 0, count: 320 * shape[3])
      for c in 0..<320 {
        for t in 0..<shape[3] {
          values[c * shape[3] + t] = Float(p[c * strides[1] + t * strides[3]])
        }
      }
      return values
    }
    guard values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
    return MLXArray(values).reshaped(1, 320, 1, Self.queries.reduce(0, +)).squeezed(axis: 2)
      .transposed(0, 2, 1)
  }
}
