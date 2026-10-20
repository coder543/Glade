import CoreAI
import Foundation
import Glade

/// Compare exported graph outputs with the original FP32 PyTorch fixtures.
enum PocketGraphProbe {
  struct Reference: Decodable {
    struct Tensor: Decodable {
      let path: String
      let shape: [Int]
      let active_positions: Int?
    }
    struct Stage: Decodable {
      let asset, function: String
      let inputs, outputs: [String: Tensor]
    }
    let stages: [Stage]
  }
  static func run(
    directory: URL, referenceDirectory: URL, output: URL,
    policy: KokoroSynthesizer.ComputePolicy
  ) async throws {
    let reference = try JSONDecoder().decode(
      Reference.self, from: Data(contentsOf: referenceDirectory.appending(path: "reference.json")))
    let metadata =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: directory.appending(path: "metadata.json"))) as? [String: Any] ?? [:]
    let placements = metadata["compute_units"] as? [String: String] ?? [:]
    let defaultPlacement = metadata["preferred_compute_unit_kind"] as? String
    var rows = [[String: Any]]()
    for asset in Set(reference.stages.map(\.asset)).sorted() {
      let options: SpecializationOptions
      switch policy {
      case .cpu: options = .cpuOnly
      case .gpu: options = .init(preferredComputeUnitKind: .gpu)
      case .automatic:
        switch placements[asset] ?? defaultPlacement {
        case "cpu": options = .cpuOnly
        case "gpu": options = .init(preferredComputeUnitKind: .gpu)
        default: options = .init(preferredComputeUnitKind: .neuralEngine)
        }
      }
      let begin = ProcessInfo.processInfo.systemUptime
      print("Preparing graph asset \(asset) (\(policy.rawValue))")
      let model = try await STTModelCache.load(
        contentsOf: directory.appending(path: asset + ".aimodel"), options: options)
      print("Prepared graph asset \(asset) in \(ProcessInfo.processInfo.systemUptime - begin)s")
      for stage in reference.stages where stage.asset == asset && !stage.outputs.isEmpty {
        guard let function = try model.loadFunction(named: stage.function) else {
          throw PocketError.invalidBundle("Missing graph \(asset)/\(stage.function)")
        }
        var inputs = [String: NDArray]()
        for (name, tensor) in stage.inputs {
          let data = try Data(
            contentsOf: referenceDirectory.appending(path: "fixture/" + tensor.path))
          guard data.count == tensor.shape.reduce(1, *) * 2 else {
            throw PocketError.invalidBundle("Invalid graph fixture \(tensor.path)")
          }
          var array = NDArray(shape: tensor.shape, scalarType: .float16)
          data.withUnsafeBytes { bytes in
            var view = array.mutableView(as: Float16.self)
            view.copyElements(fromContentsOf: bytes.bindMemory(to: Float16.self))
          }
          inputs[name] = array
        }
        var result = try await function.run(inputs: inputs)
        for (name, tensor) in stage.outputs {
          guard let array = result.remove(name)?.ndArray else {
            throw PocketError.invalidBundle("Missing graph output \(name)")
          }
          let shape = array.shape
          guard array.scalarType == .float16, shape.count == 4, tensor.shape.count == 4,
            (0..<4).allSatisfy({ shape[$0] == tensor.shape[$0] })
          else {
            throw PocketError.invalidBundle("Invalid graph output geometry \(name)")
          }
          let expected = try Data(
            contentsOf: referenceDirectory.appending(path: "fixture/" + tensor.path)
          )
          .withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
          var actual = [Float]()
          array.view(as: Float16.self).withUnsafePointer { values, shape, strides in
            for b in 0..<shape[0] {
              for c in 0..<shape[1] {
                for h in 0..<shape[2] {
                  for w in 0..<shape[3] {
                    actual.append(
                      Float(
                        values[b * strides[0] + c * strides[1] + h * strides[2] + w * strides[3]]))
                  }
                }
              }
            }
          }
          guard actual.count == expected.count, actual.allSatisfy(\.isFinite),
            expected.allSatisfy(\.isFinite)
          else {
            throw PocketError.invalidBundle("Invalid graph output \(name)")
          }
          let count = tensor.shape.last!
          let indices = actual.indices.filter { $0 % count < (tensor.active_positions ?? count) }
          let squaredError = indices.reduce(0.0) { $0 + pow(Double(actual[$1] - expected[$1]), 2) }
          let squaredReference = indices.reduce(0.0) { $0 + pow(Double(expected[$1]), 2) }
          let relative = sqrt(squaredError / max(squaredReference, 1e-20))
          rows.append([
            "asset": asset, "function": stage.function, "output": name,
            "relative_rms": relative, "sample_count": indices.count,
          ])
          print("\(asset)/\(stage.function)/\(name): relative RMS \(relative)")
        }
      }
    }
    try JSONSerialization.data(withJSONObject: rows, options: [.prettyPrinted, .sortedKeys]).write(
      to: output)
  }
}
