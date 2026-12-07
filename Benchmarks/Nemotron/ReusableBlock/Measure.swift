import CoreAI
import Foundation

/// Encoder-only comparison. Run each variant in a fresh process.
@main struct Measure {
  struct TensorFile: Decodable {
    let file: String
    let shape: [Int]
  }
  struct Profile: Decodable {
    let banks: [[String: TensorFile]]
    let history, schedule: [Int]
  }
  struct StepResult: Codable {
    let run: Int
    let warmup: Bool
    let seconds: Double
    let rmsError: [Double]
    let thermalStart, thermalEnd: Int
  }

  final class Buffers {
    var encoded, keys, values, convolution: NDArray?

    init(_ function: InferenceFunction, shared: Bool) {
      func output(_ name: String) -> NDArray {
        guard case .ndArray(let d) = function.descriptor.outputDescriptor(of: name) else {
          preconditionFailure("Missing output " + name)
        }
        if let layout = d.interleaveLayout {
          return NDArray(
            shape: d.shape, scalarType: d.scalarType, strides: d.preferredStrides,
            interleaveLayout: layout)
        }
        return NDArray(shape: d.shape, scalarType: d.scalarType, strides: d.preferredStrides)
      }
      encoded = output("encoded")
      keys = output("next_keys")
      values = output("next_values")
      convolution = output(shared ? "next_convolution" : "next_convolutions")
    }
  }

  static var now: Double { ProcessInfo.processInfo.systemUptime }

  static func tensor(_ shape: [Int], bytes: Data? = nil) -> NDArray {
    var array = NDArray(shape: shape, scalarType: .float16)
    let count = shape.reduce(1, *)
    let data = bytes ?? Data(count: count * 2)
    precondition(data.count == count * 2)
    var view = array.mutableView(as: Float16.self)
    data.withUnsafeBytes { view.copyElements(fromContentsOf: $0.bindMemory(to: Float16.self)) }
    return array
  }

  static func error(_ array: NDArray, expected: Data, valid: Int) -> Double {
    precondition(array.scalarType == .float16)
    return array.view(as: Float16.self).withUnsafePointer { p, shape, stride in
      expected.withUnsafeBytes { raw in
        let reference = raw.bindMemory(to: Float.self)
        precondition(
          shape[0] == 1 && shape[2] == 1 && shape[3] >= valid && shape[1] * valid == reference.count
        )
        var squared = 0.0
        var norm = 0.0
        for ch in 0..<shape[1] {
          for i in 0..<valid {
            let value = Double(reference[ch * valid + i])
            let diff = Double(p[ch * stride[1] + i * stride[3]]) - value
            squared += diff * diff
            norm += value * value
          }
        }
        return sqrt(squared / norm)
      }
    }
  }

  static func main() async throws {
    setbuf(stdout, nil)
    let args = CommandLine.arguments
    precondition(
      (5...6).contains(args.count),
      "Measure probe-directory encoder.aimodel shared|published|padded report.json"
    )
    let reuse = args.last == "--reuse-outputs"
    let capture = args.count == 6 && !reuse ? URL(filePath: args[5]) : nil
    if let capture {
      try FileManager.default.createDirectory(at: capture, withIntermediateDirectories: true)
    }
    let root = URL(filePath: args[1])
    let asset = URL(filePath: args[2])
    let shared = args[3] == "shared"
    let padded = args[3] == "padded"
    precondition(shared || padded || args[3] == "published")
    let profiles = try JSONDecoder().decode(
      [String: Profile].self, from: Data(contentsOf: root.appending(path: "manifest.json")))
    let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
    let cached = try AIModelCache.default.model(for: asset, options: options) != nil
    let start = now
    let model = try await AIModel(contentsOf: asset, options: options)
    let specialized = now
    var functions: [String: InferenceFunction] = [:]
    for name in model.functionNames {
      functions[name] = try model.loadFunction(named: name)
    }
    let functionsReady = now
    let placement = STTModelPlacement.inspect(model)
    print(
      "Cached \(cached), specialization \(specialized - start)s, functions \(functionsReady - specialized)s, placement \(placement.status)"
    )
    var weights: [String: NDArray] = [:]
    var perMode: [String: [[String: NDArray]]] = [:]
    let bankStart = now
    if shared {
      for (q, profile) in profiles {
        perMode[q] = try profile.banks.map { bank in
          try bank.mapValues { item in
            if let value = weights[item.file] { return value }
            let value = tensor(
              item.shape,
              bytes: try Data(
                contentsOf: root.appending(path: "tensors/" + item.file), options: .mappedIfSafe))
            weights[item.file] = value
            return value
          }
        }
      }
    }
    let bankSeconds = now - bankStart
    var results: [String: [StepResult]] = [:]
    let cases = capture == nil ? ["14", "2"] : ["14", "2", "mixed"]
    for name in cases {
      let profile = profiles[name]!
      let directory = root.appending(path: name)
      let inputs = try profile.schedule.enumerated().map { i, q in
        let width = padded ? 14 : q
        let bytes = try Data(contentsOf: directory.appending(path: "input-\(i).f16"))
        if width == q { return tensor([1, 1024, 1, q], bytes: bytes) }
        var data = [Float16](repeating: 0, count: 1024 * width)
        bytes.withUnsafeBytes { raw in
          let src = raw.bindMemory(to: Float16.self)
          for c in 0..<1024 {
            for t in 0..<q { data[c * width + t] = src[c * q + t] }
          }
        }
        return data.withUnsafeBytes { tensor([1, 1024, 1, width], bytes: Data($0)) }
      }
      let references = try profile.history.indices.map {
        try Data(contentsOf: directory.appending(path: "expected-\($0).f32"))
      }
      let masks = zip(profile.history, profile.schedule).map { history, q in
        let width = padded ? 14 : q
        let values = (0..<(70 + width)).map {
          Float16($0 < 70 - history || $0 >= 70 + q ? -40000 : 0)
        }
        return values.withUnsafeBytes { tensor([1, 70 + width, 1, 1], bytes: Data($0)) }
      }
      let gates = [2, 14].map { q in
        [Float16(q == 2 ? 1 : 0)].withUnsafeBytes { tensor([1, 1, 1, 1], bytes: Data($0)) }
      }
      let layerCount = shared ? 24 : 1
      let stateBatch = shared ? 1 : 24
      for run in 0...(capture == nil ? 3 : 0) {
        var keys = (0..<layerCount).map { _ in tensor([stateBatch, 1024, 1, 70]) }
        var values = (0..<layerCount).map { _ in tensor([stateBatch, 1024, 1, 70]) }
        var conv = (0..<layerCount).map { _ in tensor([stateBatch, 1024, 1, 8]) }
        let q = profile.schedule[0]
        let entry = shared ? "block_\(q)" : (padded || q == 14 ? "main" : "preview")
        let buffers =
          reuse ? (0..<layerCount).map { _ in Buffers(functions[entry]!, shared: shared) } : []
        var errors: [Double] = []
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        let begin = now
        for i in inputs.indices {
          let q = profile.schedule[i]
          let block = functions[shared ? "block_\(q)" : (padded || q == 14 ? "main" : "preview")]!
          var x = inputs[i]
          for layer in 0..<layerCount {
            var arguments: [String: NDArray] = shared ? perMode[String(q)]![layer] : [:]
            if padded { arguments["preview"] = gates[q == 2 ? 0 : 1] }
            arguments["hidden"] = x
            arguments["mask"] = masks[i]
            arguments["keys"] = keys[layer]
            arguments["values"] = values[layer]
            arguments[shared ? "convolution" : "convolutions"] = conv[layer]
            if reuse {
              let next = buffers[layer]
              var encoded = next.encoded!
              var nextK = next.keys!
              var nextV = next.values!
              var nextConv = next.convolution!
              next.encoded = nil
              next.keys = nil
              next.values = nil
              next.convolution = nil
              var outputs = InferenceFunction.MutableViews()
              outputs.insert(&encoded, for: "encoded")
              outputs.insert(&nextK, for: "next_keys")
              outputs.insert(&nextV, for: "next_values")
              outputs.insert(&nextConv, for: shared ? "next_convolution" : "next_convolutions")
              _ = try await block.run(inputs: arguments, outputViews: consume outputs)
              x = encoded
              next.encoded = encoded
              next.keys = keys[layer]
              next.values = values[layer]
              next.convolution = conv[layer]
              keys[layer] = nextK
              values[layer] = nextV
              conv[layer] = nextConv
            } else {
              var result = try await block.run(inputs: arguments)
              x = result.remove("encoded")!.ndArray!
              keys[layer] = result.remove("next_keys")!.ndArray!
              values[layer] = result.remove("next_values")!.ndArray!
              conv[layer] = result.remove(shared ? "next_convolution" : "next_convolutions")!
                .ndArray!
            }
          }
          if shared {
            var projected = try await functions["project_\(q)"]!.run(inputs: ["hidden": x])
            x = projected.remove("encoded")!.ndArray!
          }
          if run == 0 {
            let rms = error(x, expected: references[i], valid: q)
            precondition(rms.isFinite)
            errors.append(rms)
            if let capture {
              let data = x.view(as: Float16.self).withUnsafePointer { ptr, shape, strides in
                var elements = [Float]()
                elements.reserveCapacity(q * shape[1])
                for t in 0..<q {
                  for c in 0..<shape[1] {
                    elements.append(Float(ptr[c * strides[1] + t * strides[3]]))
                  }
                }
                return elements.withUnsafeBytes { Data($0) }
              }
              try data.write(to: capture.appending(path: "\(name)-\(i).f32"))
            }
          }
        }
        let seconds = now - begin
        let row = StepResult(
          run: run, warmup: run == 0, seconds: seconds, rmsError: errors, thermalStart: thermal,
          thermalEnd: ProcessInfo.processInfo.thermalState.rawValue)
        results[name, default: []].append(row)
        print("Profile \(name), run \(run), \(seconds)s")
      }
    }
    let encoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(results))
    let report: [String: Any] = [
      "reuseBlockOutputs": reuse, "variant": args[3], "cached": cached,
      "specializeSeconds": specialized - start,
      "loadFunctionsSeconds": functionsReady - specialized, "weightLoadSeconds": bankSeconds,
      "placement": placement.status.rawValue, "placementDetail": placement.detail,
      "runs": encoded,
    ]
    try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys, .prettyPrinted])
      .write(to: URL(filePath: args[4]))
  }
}
