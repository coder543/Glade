import CoreAI
import Foundation
import Glade

enum GraphProbe {
  static func run(manifest: URL, output: URL) async throws {
    struct Input: Decodable {
      let path: String
      let shape: [Int]
    }
    struct Spec: Decodable {
      let asset, function, expected, output_name: String
      let inputs: [String: Input]
      let output_shape: [Int]
      let active_positions: Int
      let capture_path: String?
      let invalidate_cache: Bool?
    }
    let spec = try JSONDecoder().decode(Spec.self, from: Data(contentsOf: manifest))
    let root = manifest.deletingLastPathComponent()
    var inputs: [String: NDArray] = [:]
    for (name, input) in spec.inputs {
      let data = try Data(contentsOf: root.appendingPathComponent(input.path))
      let values = data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
      guard values.count == input.shape.reduce(1, *) else {
        throw GraniteError.invalidBundle("probe tensor length")
      }
      var array = NDArray(shape: input.shape, scalarType: .float16)
      var view = array.mutableView(as: Float16.self)
      view.copyElements(fromContentsOf: values)
      inputs[name] = array
    }
    let asset = URL(filePath: spec.asset)
    let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
    if spec.invalidate_cache == true {
      try STTModelCache.deleteEntry(for: asset, options: options)
    }
    let start = ProcessInfo.processInfo.systemUptime
    print("Preparing graph", spec.function)
    let model = try await STTModelCache.load(
      contentsOf: asset, options: options)
    guard let function = try model.loadFunction(named: spec.function) else {
      throw GraniteError.missingOutput(spec.function)
    }
    let preparation = ProcessInfo.processInfo.systemUptime - start
    print("Prepared graph", preparation)
    let expected = try Data(contentsOf: root.appendingPathComponent(spec.expected)).withUnsafeBytes
    { Array($0.bindMemory(to: Float.self)) }
    var timings: [Double] = []
    var rms: [Double] = []
    for index in 0..<4 {
      let begin = ProcessInfo.processInfo.systemUptime
      var result = try await function.run(inputs: inputs)
      let seconds = ProcessInfo.processInfo.systemUptime - begin
      guard let hidden = result.remove(spec.output_name)?.ndArray else {
        throw GraniteError.missingOutput(spec.output_name)
      }
      guard hidden.shape == spec.output_shape, expected.count == spec.output_shape.reduce(1, *),
        spec.active_positions > 0, spec.active_positions <= spec.output_shape.last!
      else {
        throw GraniteError.invalidBundle("probe output shape")
      }
      let actual = hidden.view(as: Float16.self).withUnsafePointer { pointer, shape, strides in
        (0..<expected.count).map { linear -> Float16 in
          var index = linear
          var offset = 0
          for axis in shape.indices.reversed() {
            offset += (index % shape[axis]) * strides[axis]
            index /= shape[axis]
          }
          return pointer[offset]
        }
      }
      guard actual.count == expected.count, actual.allSatisfy(\.isFinite) else {
        throw GraniteError.nonfiniteOutput
      }
      if index == 0, let capture = spec.capture_path {
        try actual.withUnsafeBytes { try Data($0).write(to: root.appendingPathComponent(capture)) }
      }
      var error = 0.0
      var norm = 0.0
      let width = spec.output_shape.last!
      for i in actual.indices where i % width < spec.active_positions {
        error += pow(Double(actual[i]) - Double(expected[i]), 2)
        norm += pow(Double(expected[i]), 2)
      }
      timings.append(seconds)
      rms.append(sqrt(error / max(norm, 1e-30)))
      print("Graph run", index, seconds, "relative RMS", rms.last!)
    }
    let placement = STTModelCache.placement(
      for: URL(filePath: spec.asset),
      options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
    try JSONSerialization.data(
      withJSONObject: [
        "preparation_seconds": preparation, "seconds": timings,
        "model_specific_cache_entry_invalidated": spec.invalidate_cache == true,
        "relative_rms": rms,
        "placement": try JSONSerialization.jsonObject(with: JSONEncoder().encode(placement)),
      ],
      options: [.prettyPrinted, .sortedKeys]
    ).write(to: output)
  }
}
