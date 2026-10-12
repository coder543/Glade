import CoreAI
import Foundation
import Glade

/// Explicit real-model diagnostic, never part of routine model-free tests.
enum GPUShapeProbe {
  private struct Tensor: Decodable {
    let path: String
    let shape: [Int]
  }
  private struct Case: Decodable {
    let batch, context: Int
    let inputs, outputs: [String: Tensor]
  }
  private struct Manifest: Decodable {
    let cases: [Case]
    let scope: String
  }
  static func run(manifest: URL, output: URL, variant: String, frequent: Bool, clear: Bool)
    async throws
  {
    guard ["single", "many", "dynamic"].contains(variant) else {
      throw GraniteError.invalidBundle("GPU probe variant")
    }
    let spec = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifest))
    let root = manifest.deletingLastPathComponent()
    let asset = root.appendingPathComponent(variant + ".aimodel")
    var options = SpecializationOptions(preferredComputeUnitKind: .gpu)
    options.expectFrequentReshapes = frequent
    if clear { try STTModelCache.deleteEntry(for: asset, options: options) }
    let before = MemoryMetrics.snapshot()
    let start = ProcessInfo.processInfo.systemUptime
    let model = try await STTModelCache.load(contentsOf: asset, options: options)
    let specialization = ProcessInfo.processInfo.systemUptime - start
    var functions: [String: InferenceFunction] = [:]
    for name in model.functionNames.sorted() {
      guard let fn = try model.loadFunction(named: name) else {
        throw GraniteError.missingOutput(name)
      }
      functions[name] = fn
    }
    let load = ProcessInfo.processInfo.systemUptime - start
    print(
      "GPU probe prepared", variant, specialization, "specialization", load, "total",
      functions.count, "functions")
    let after = MemoryMetrics.snapshot()
    var rows: [[String: Any]] = []
    for test in spec.cases {
      let name = variant == "dynamic" ? "decode" : "decode_\(test.batch)_\(test.context)"
      guard let function = functions[name] else { continue }
      var inputs: [String: NDArray] = [:]
      var expected: [String: [Float]] = [:]
      for (name, spec) in test.inputs {
        let data = try Data(contentsOf: root.appendingPathComponent(spec.path))
        guard data.count == spec.shape.reduce(1, *) * 2 else {
          throw GraniteError.invalidBundle("GPU probe input size")
        }
        var array = NDArray(shape: spec.shape, scalarType: .float16)
        var view = array.mutableView(as: Float16.self)
        data.withUnsafeBytes { view.copyElements(fromContentsOf: $0.bindMemory(to: Float16.self)) }
        inputs[name] = array
      }
      for (name, spec) in test.outputs {
        expected[name] = try Data(contentsOf: root.appendingPathComponent(spec.path))
          .withUnsafeBytes {
            Array($0.bindMemory(to: Float.self))
          }
      }
      var seconds: [Double] = []
      var errors: [String: Double] = [:]
      for _ in 0..<21 {
        let begin = ProcessInfo.processInfo.systemUptime
        var outputs = try await function.run(inputs: inputs)
        seconds.append(ProcessInfo.processInfo.systemUptime - begin)
        for (name, reference) in expected {
          guard let actual = outputs.remove(name)?.ndArray,
            actual.shape == test.outputs[name]!.shape
          else { throw GraniteError.missingOutput(name) }
          let error = actual.view(as: Float16.self).withUnsafePointer {
            p, shape, strides -> Double in
            var norm = 0.0
            var difference = 0.0
            for linear in reference.indices {
              var remainder = linear
              var offset = 0
              for axis in shape.indices.reversed() {
                offset += (remainder % shape[axis]) * strides[axis]
                remainder /= shape[axis]
              }
              let value = Double(p[offset])
              let want = Double(reference[linear])
              if !value.isFinite { return .infinity }
              difference += (value - want) * (value - want)
              norm += want * want
            }
            return sqrt(difference / max(norm, 1e-30))
          }
          guard error < 0.05 else {
            throw GraniteError.invalidBundle("GPU probe \(name) RMS \(error)")
          }
          errors[name] = max(errors[name, default: 0], error)
        }
      }
      rows.append([
        "batch": test.batch, "context": test.context, "function": name, "seconds": seconds,
        "maximum_relative_rms": errors, "memory": MemoryMetrics.snapshot(),
      ])
      print(
        "GPU shape", test.batch, test.context, "first", seconds[0], "median",
        seconds.dropFirst().sorted()[10], "RMS", errors)
    }
    let placement = STTModelCache.placement(for: asset, options: options)
    try JSONSerialization.data(
      withJSONObject: [
        "variant": variant, "frequent_reshapes": frequent,
        "cleared_public_model_cache": clear, "specialization_seconds": specialization,
        "load_seconds": load,
        "function_count": functions.count, "before_memory": before, "prepared_memory": after,
        "cases": rows,
        "placement": try JSONSerialization.jsonObject(with: JSONEncoder().encode(placement)),
        "scope": spec.scope,
        "timing_scope":
          "Preparation excludes input files. Each call timer excludes readback/oracle checks. First call retained; 20 warm calls. Public cache deletion does not purge underlying compiler caches.",
      ],
      options: [.prettyPrinted, .sortedKeys]
    ).write(to: output)
  }
}
