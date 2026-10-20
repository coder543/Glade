import CryptoKit
import Foundation
import Glade
import GladeMingTiny
import MLX

struct TinyLanguageReference {
  struct Metadata: Decodable {
    struct Tensor: Decodable {
      let shape: [Int]
      let dtype: String
    }
    let files: [String: String]
    let tensors: [String: Tensor]
    let source_reference_sha256, source_tensor_sha256: String?
    let packed_weights_sha256, packed_manifest_sha256: String?
  }
  let metadata: Metadata
  let arrays: [String: MLXArray]
  let metadataSHA256: String
  let tensorSHA256: String

  init(directory: URL) throws {
    let data = try Data(contentsOf: directory.appending(path: "reference.json"))
    metadata = try JSONDecoder().decode(Metadata.self, from: data)
    metadataSHA256 = Self.hash(data)
    let tensorFile = directory.appending(path: "reference.safetensors")
    tensorSHA256 = Self.hash(try Data(contentsOf: tensorFile))
    guard tensorSHA256 == metadata.files["reference.safetensors"] else {
      throw TTSError.invalidRequest("Tiny reference tensors do not match their manifest")
    }
    arrays = try loadArrays(url: tensorFile)
  }

  func tensor(_ name: String) throws -> MLXArray {
    guard let record = metadata.tensors[name], let array = arrays[name],
      array.shape == record.shape
    else { throw TTSError.invalidRequest("Missing or malformed Tiny reference tensor \(name)") }
    let expected: DType
    switch record.dtype {
    case "torch.bfloat16": expected = .bfloat16
    case "torch.float32": expected = .float32
    case "torch.int64": expected = .int64
    default: throw TTSError.invalidRequest("Unsupported Tiny reference dtype")
    }
    guard array.dtype == expected else {
      throw TTSError.invalidRequest("Tiny reference dtype does not match \(name)")
    }
    return array
  }

  private static func hash(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }
}

func languagePrimitives(directory: URL, output: URL) throws {
  let reference = try TinyLanguageReference(directory: directory)
  struct Row: Codable {
    let layer: Int
    let step: Int
    let positions: Int
    let isolatedOutput: Difference
    let isolatedState: Difference
    let carriedOutput: Difference
    let carriedState: Difference
    let passed: Bool
  }
  struct Report: Codable {
    let referenceSHA256: String
    let tensorSHA256: String
    let comparison: String
    let relativeRMSTolerance: Double
    let rows: [Row]
  }
  func difference(_ actual: MLXArray, _ expected: MLXArray) throws -> Difference {
    guard actual.shape == expected.shape else {
      throw TTSError.invalidRequest("Tiny primitive output geometry does not match")
    }
    return try Difference(
      actual: actual.asType(.float32).asArray(Float.self),
      expected: expected.asType(.float32).asArray(Float.self))
  }
  let tolerance = 0.01
  var rows: [Row] = []
  for layer in [0, 1] {
    var carried: MLXArray?
    for step in 0..<3 {
      try Task.checkCancellation()
      let prefix = "step\(step).layer\(layer).kda"
      let queries = try MingTinyLanguageMath.l2Normalize(reference.tensor(prefix + ".input.q"))
      let keys = try MingTinyLanguageMath.l2Normalize(reference.tensor(prefix + ".input.k"))
      let values = try reference.tensor(prefix + ".input.v")
      let decay = try MingTinyLanguageMath.decay(
        reference.tensor(prefix + ".input.g"),
        aLog: reference.tensor(prefix + ".input.A_log"),
        dtBias: reference.tensor(prefix + ".input.dt_bias"))
      let beta = try reference.tensor(prefix + ".input.beta")
      let expected = try reference.tensor(prefix + ".output.0")
      let expectedState = try reference.tensor(prefix + ".output.1")
      var isolated: MLXArray? =
        step == 0 ? nil : try reference.tensor(prefix + ".input.initial_state")
      let isolatedOutput = MingTinyLanguageMath.deltaAttention(
        queries: queries, keys: keys, values: values, logDecay: decay, beta: beta, state: &isolated)
      let carriedOutput: MLXArray
      if step == 0 {
        carriedOutput = isolatedOutput
        carried = isolated
      } else {
        carriedOutput = MingTinyLanguageMath.deltaAttention(
          queries: queries, keys: keys, values: values, logDecay: decay, beta: beta, state: &carried
        )
      }
      let a = try difference(isolatedOutput, expected)
      let b = try difference(isolated!, expectedState)
      let c = try difference(carriedOutput, expected)
      let d = try difference(carried!, expectedState)
      rows.append(
        Row(
          layer: layer, step: step, positions: queries.dim(1),
          isolatedOutput: a, isolatedState: b, carriedOutput: c, carriedState: d,
          passed: [a, b, c, d].allSatisfy { $0.relativeRMS <= tolerance }))
    }
  }
  let report = Report(
    referenceSHA256: reference.metadataSHA256, tensorSHA256: reference.tensorSHA256,
    comparison: "Native FP32 delta recurrence against actual upstream BF16 chunk_kda",
    relativeRMSTolerance: tolerance, rows: rows)
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
  let data = try encoder.encode(report)
  try data.write(to: output, options: .atomic)
  print(String(decoding: data, as: UTF8.self))
  guard rows.allSatisfy(\.passed) else {
    throw TTSError.invalidRequest("Tiny delta-attention primitive did not match upstream chunk_kda")
  }
}

func languageReference(
  directory: URL, bundle: URL, output: URL, w4Directory: URL? = nil
) throws {
  let retainedDirectory = URL(filePath: output.path + ".tensors")
  guard !FileManager.default.fileExists(atPath: retainedDirectory.path),
    !FileManager.default.fileExists(atPath: output.path)
  else {
    throw TTSError.invalidRequest("Refusing to overwrite retained language comparison evidence")
  }
  let reference = try TinyLanguageReference(directory: directory)
  let weights = try MingTinyMappedWeights(directory: bundle)
  let w4Reference = try w4Directory.map { try TinyLanguageReference(directory: $0) }
  if let w4Reference {
    func fileHash(_ url: URL) throws -> String {
      let file = try FileHandle(forReadingFrom: url)
      defer { try? file.close() }
      var hash = SHA256()
      while let bytes = try file.read(upToCount: 1024 * 1024), !bytes.isEmpty {
        try Task.checkCancellation()
        hash.update(data: bytes)
      }
      return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
    guard w4Reference.metadata.source_reference_sha256 == reference.metadataSHA256,
      w4Reference.metadata.source_tensor_sha256 == reference.tensorSHA256,
      try w4Reference.metadata.packed_manifest_sha256
        == fileHash(bundle.appending(path: "mapped-weights.json")),
      try w4Reference.metadata.packed_weights_sha256
        == fileHash(bundle.appending(path: weights.manifest.file))
    else {
      throw TTSError.invalidRequest(
        "W4 control does not describe these source inputs and packed weights")
    }
  }
  func progress(_ message: String) {
    FileHandle.standardOutput.write(Data("Tiny language: \(message)\n".utf8))
  }
  struct RouterRow: Codable {
    let layer: Int
    let step: Int
    let positions: Int
    let differentExpertSets: Int
    let logits: Difference
    let weightsByExpert: Difference
  }
  struct LayerRow: Codable {
    let layer: Int
    let step: Int
    let difference: Difference
  }
  struct ConvolutionRow: Codable {
    let layer: Int
    let step: Int
    let projection: String
    let output: Difference
    let cache: Difference
  }
  struct StepRow: Codable {
    let step: Int
    let positions: Int
    let cacheBytes: Int
    let hidden: Difference
    let condition: Difference
  }
  struct DirectRow: Codable {
    let tensor: String
    let difference: Difference
  }
  struct Report: Codable {
    let referenceSHA256: String
    let tensorSHA256: String
    let packedExpertBytes: Int
    let otherMappedBytes: Int
    let isolatedRouters: [RouterRow]
    let isolatedConvolutions: [ConvolutionRow]
    let layers: [LayerRow]
    let steps: [StepRow]
    let partitionedPrefillChunkSize: Int
    let partitionedSteps: [StepRow]
    let nativeTensors: String
    let w4ReferenceSHA256, w4TensorSHA256: String?
    let directW4Comparisons: [DirectRow]
  }
  func difference(_ actual: MLXArray, _ expected: MLXArray) throws -> Difference {
    guard actual.shape == expected.shape else {
      throw TTSError.invalidRequest("Tiny language fixture geometry does not match")
    }
    return try Difference(
      actual: actual.asType(.float32).asArray(Float.self),
      expected: expected.asType(.float32).asArray(Float.self))
  }
  var routerRows: [RouterRow] = []
  progress("isolated router controls")
  for layer in [1, 3] {
    let prefix = "model.model.layers.\(layer).mlp.gate"
    let router = try weights.array(prefix + ".weight", shape: [128, 1536], dtype: .float32)
    let bias = try weights.array(prefix + ".expert_bias", shape: [128], dtype: .float32)
    for step in 0..<3 {
      let p = "step\(step).layer\(layer)"
      let input = try reference.tensor(p + ".post_attention_layernorm").reshaped(-1, 1536)
      let routed = MingTinyLanguageMath.route(input, router: router, expertBias: bias)
      let actualIDs = routed.indices.asArray(Int32.self)
      let expectedIDs = try reference.tensor(p + ".router.ids").asType(.int32).asArray(Int32.self)
      guard actualIDs.count == expectedIDs.count else {
        throw TTSError.invalidRequest("Tiny router selected an unexpected number of experts")
      }
      var different = 0
      let actualWeights = routed.weights.asArray(Float.self)
      let expectedWeights = try reference.tensor(p + ".router.weights").asArray(Float.self)
      var actualByExpert = Array(repeating: Float(0), count: input.dim(0) * 128)
      var expectedByExpert = actualByExpert
      for start in stride(from: 0, to: actualIDs.count, by: 8) {
        if Set(actualIDs[start..<(start + 8)]) != Set(expectedIDs[start..<(start + 8)]) {
          different += 1
        }
        for slot in start..<(start + 8) {
          actualByExpert[start / 8 * 128 + Int(actualIDs[slot])] = actualWeights[slot]
          expectedByExpert[start / 8 * 128 + Int(expectedIDs[slot])] = expectedWeights[slot]
        }
      }
      routerRows.append(
        try RouterRow(
          layer: layer, step: step, positions: input.dim(0), differentExpertSets: different,
          logits: difference(routed.logits, reference.tensor(p + ".router.logits")),
          weightsByExpert: Difference(actual: actualByExpert, expected: expectedByExpert)))
    }
  }
  var convolutionRows: [ConvolutionRow] = []
  progress("isolated convolution controls")
  for layer in [0, 1] {
    for projection in ["q", "k", "v"] {
      let name = "model.model.layers.\(layer).attention.\(projection)_conv1d.weight"
      let weight = try weights.array(name, shape: [2048, 1, 4], dtype: weights.dtype(of: name))
      for step in 0..<3 {
        let p = "step\(step).layer\(layer).\(projection)_conv1d"
        var cache: MLXArray? = step == 0 ? nil : try reference.tensor(p + ".input.cache")
        let actual = try MingTinyLanguageMath.shortConvolution(
          reference.tensor(p + ".input.x"), weight: weight, state: &cache)
        convolutionRows.append(
          try ConvolutionRow(
            layer: layer, step: step, projection: projection,
            output: difference(actual, reference.tensor(p + ".output.0")),
            cache: difference(cache!, reference.tensor(p + ".output.1"))))
      }
    }
  }
  let model = try MingTinyLanguage(directory: bundle)
  defer { model.unload() }
  var cache = model.emptyCache()
  var layerRows: [LayerRow] = []
  var stepRows: [StepRow] = []
  var retained: [String: MLXArray] = [:]
  for step in 0..<3 {
    progress("full prefill, step \(step)")
    let prefix = "step\(step)"
    let input = try reference.tensor(prefix + ".language.input.inputs_embeds")
    var callbackError: Error?
    let hidden = try model.hidden(input, cache: &cache) { name, value in
      guard callbackError == nil, name.hasPrefix("layer."), name.hasSuffix(".output") else {
        return
      }
      let components = name.split(separator: ".")
      guard components.count == 3, let layer = Int(components[1]) else { return }
      do {
        retained["full.\(prefix).layer\(layer).output"] = value
        layerRows.append(
          try LayerRow(
            layer: layer, step: step,
            difference: difference(value, reference.tensor("\(prefix).layer\(layer).output"))))
        if layer.isMultiple(of: 4) { progress("step \(step), layer \(layer)") }
      } catch {
        callbackError = error
      }
    }
    if let callbackError { throw callbackError }
    retained["full.\(prefix).hidden"] = hidden
    retained["full.\(prefix).condition"] = hidden[0..., (hidden.dim(1) - 1)..<hidden.dim(1), 0...]
    stepRows.append(
      try StepRow(
        step: step, positions: cache.positions, cacheBytes: cache.bytes,
        hidden: difference(hidden, reference.tensor(prefix + ".language.hidden")),
        condition: difference(
          hidden[0..., (hidden.dim(1) - 1)..<hidden.dim(1), 0...],
          reference.tensor(prefix + ".condition"))))
  }
  cache.reset()
  let prefillChunkSize = 16
  var partitionedSteps: [StepRow] = []
  for step in 0..<3 {
    let prefix = "step\(step)"
    let input = try reference.tensor(prefix + ".language.input.inputs_embeds")
    var pieces: [MLXArray] = []
    var layerPieces: [Int: [MLXArray]] = [:]
    for start in stride(from: 0, to: input.dim(1), by: prefillChunkSize) {
      let end = min(start + prefillChunkSize, input.dim(1))
      progress("partitioned prefill, step \(step), positions \(start)..<\(end)")
      pieces.append(
        try model.hidden(input[0..., start..<end, 0...], cache: &cache) { name, value in
          let parts = name.split(separator: ".")
          guard parts.count == 3, parts[0] == "layer", parts[2] == "output",
            let layer = Int(parts[1])
          else { return }
          layerPieces[layer, default: []].append(value)
        })
    }
    let hidden = concatenated(pieces, axis: 1)
    for (layer, values) in layerPieces {
      let joined = concatenated(values, axis: 1)
      eval(joined)
      retained["partitioned.\(prefix).layer\(layer).output"] = joined
    }
    retained["partitioned.\(prefix).hidden"] = hidden
    retained["partitioned.\(prefix).condition"] =
      hidden[0..., (hidden.dim(1) - 1)..<hidden.dim(1), 0...]
    partitionedSteps.append(
      try StepRow(
        step: step, positions: cache.positions, cacheBytes: cache.bytes,
        hidden: difference(hidden, reference.tensor(prefix + ".language.hidden")),
        condition: difference(
          hidden[0..., (hidden.dim(1) - 1)..<hidden.dim(1), 0...],
          reference.tensor(prefix + ".condition"))))
  }
  guard retained.count == 156 else {
    throw TTSError.invalidRequest("Language diagnostics did not retain all expected tensors")
  }
  var directRows: [DirectRow] = []
  if let w4Reference {
    for name in retained.keys.sorted() {
      directRows.append(
        try DirectRow(
          tensor: name, difference: difference(retained[name]!, w4Reference.tensor(name))))
    }
  }
  try FileManager.default.createDirectory(
    at: retainedDirectory, withIntermediateDirectories: true)
  let tensorURL = retainedDirectory.appending(path: "reference.safetensors")
  try save(arrays: retained, url: tensorURL)
  let tensorHash = SHA256.hash(data: try Data(contentsOf: tensorURL))
    .map { String(format: "%02x", $0) }.joined()
  var tensorMetadata: [String: Any] = [:]
  for (name, array) in retained {
    guard array.dtype == .bfloat16 else {
      throw TTSError.invalidRequest("Unexpected native hidden-state diagnostic dtype")
    }
    tensorMetadata[name] = ["shape": array.shape, "dtype": "torch.bfloat16"]
  }
  try JSONSerialization.data(
    withJSONObject: [
      "purpose": "Native teacher-forced numerical outputs; not performance measurements",
      "source_reference_sha256": reference.metadataSHA256,
      "source_tensor_sha256": reference.tensorSHA256,
      "files": ["reference.safetensors": tensorHash], "tensors": tensorMetadata,
    ], options: [.prettyPrinted, .sortedKeys]
  ).write(to: retainedDirectory.appending(path: "reference.json"), options: .atomic)
  let report = Report(
    referenceSHA256: reference.metadataSHA256, tensorSHA256: reference.tensorSHA256,
    packedExpertBytes: model.packedExpertBytes, otherMappedBytes: model.otherMappedBytes,
    isolatedRouters: routerRows, isolatedConvolutions: convolutionRows,
    layers: layerRows, steps: stepRows,
    partitionedPrefillChunkSize: prefillChunkSize, partitionedSteps: partitionedSteps,
    nativeTensors: retainedDirectory.path,
    w4ReferenceSHA256: w4Reference?.metadataSHA256,
    w4TensorSHA256: w4Reference?.tensorSHA256, directW4Comparisons: directRows)
  cache.reset()
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
  let data = try encoder.encode(report)
  try data.write(to: output, options: .atomic)
  print(String(decoding: data, as: UTF8.self))
}
