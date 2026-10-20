import Darwin
import Foundation
import MLX

package enum MingTinyLanguageError: Error, LocalizedError {
  case invalidBundle(String)
  case invalidInput(String)
  case nonFinite(String)
  case unloaded

  package var errorDescription: String? {
    switch self {
    case .invalidBundle(let detail): "Invalid Ming Tiny language bundle: \(detail)"
    case .invalidInput(let detail): "Invalid Ming Tiny language input: \(detail)"
    case .nonFinite(let detail): "Ming Tiny produced nonfinite values in \(detail)."
    case .unloaded: "The Ming Tiny language model has been unloaded."
    }
  }
}

/// The language configuration is separate from the Core AI audio assets.
package struct MingTinyLanguageConfiguration: Codable, Sendable {
  package let schemaVersion: Int
  package let modelFamily: String
  package let activationDType: String
  package let maximumPositions: Int
  package let normalizationEpsilon: Float
  package let ropeTheta: Float
  package let weights: String

  package var dtype: DType { activationDType == "bfloat16" ? .bfloat16 : .float32 }

  package func validate() throws {
    guard schemaVersion == 1, modelFamily == "ming_3_tts_tiny_language",
      ["bfloat16", "float32"].contains(activationDType),
      maximumPositions > 0, maximumPositions <= 4096,
      normalizationEpsilon == 1e-6, ropeTheta == 10_000,
      weights == "mapped-weights.json"
    else {
      throw MingTinyLanguageError.invalidBundle("unsupported configuration")
    }
  }
}

/// An MLX pointer initializer may copy and invoke its finalizer immediately
/// when Metal cannot wrap a file mapping. Detect that case instead of silently
/// keeping both a file mapping and an eager copy of the model.
private final class MingTinyMappingLifetime: @unchecked Sendable {
  private let lock = NSLock()
  private let pointer: UnsafeMutableRawPointer
  private let length: Int
  private var released = false

  init(pointer: UnsafeMutableRawPointer, length: Int) {
    self.pointer = pointer
    self.length = length
  }

  var isReleased: Bool { lock.withLock { released } }

  func release() {
    lock.withLock {
      guard !released else { return }
      released = true
      _ = munmap(pointer, length)
    }
  }

  deinit { release() }
}

/// Read-only, page-aligned model data. These counts describe mapped bytes,
/// not resident memory; no inference tensors or global MLX caches are retained.
package struct MingTinyMappedWeights {
  package struct Tensor: Codable, Sendable {
    package let offset: Int
    package let bytes: Int
    package let shape: [Int]
    package let dtype: String
  }

  package struct Quantization: Codable, Sendable {
    package let bits: Int
    package let groupSize: Int
  }

  package struct Manifest: Codable, Sendable {
    package let schemaVersion: Int
    package let modelFamily: String
    package let alignment: Int
    package let file: String
    package let quantizedLinears: [String: Quantization]
    package let tensors: [String: Tensor]

    /// Validate descriptors before installation or any Metal allocation.
    /// Additional source buffers may be present, but must have valid ranges.
    package func validateLayout(fileSize: Int? = nil) throws {
      guard schemaVersion == 1, modelFamily == "ming_3_tts_tiny_language",
        alignment == 16_384, alignment.isMultiple(of: Int(sysconf(_SC_PAGESIZE))),
        file == "weights.bin",
        Set(quantizedLinears.keys) == MingTinyMappedWeights.requiredQuantizedLinears,
        quantizedLinears.values.allSatisfy({ $0.bits == 4 && $0.groupSize == 64 }),
        !tensors.isEmpty, tensors.count <= 4096
      else { throw MingTinyLanguageError.invalidBundle("unsupported mapped weight layout") }
      for (name, descriptor) in MingTinyMappedWeights.requiredTensors {
        guard let tensor = tensors[name], tensor.shape == descriptor.shape,
          descriptor.dtypes.contains(tensor.dtype)
        else {
          throw MingTinyLanguageError.invalidBundle("missing or invalid required tensor \(name)")
        }
      }
      var totalBytes = 0
      var previousEnd = 0
      for (name, tensor) in tensors.sorted(by: { $0.value.offset < $1.value.offset }) {
        let scalarBytes: Int
        switch tensor.dtype {
        case "bfloat16": scalarBytes = 2
        case "float32", "uint32": scalarBytes = 4
        default: throw MingTinyLanguageError.invalidBundle("unsupported tensor dtype \(name)")
        }
        guard !tensor.shape.isEmpty, tensor.shape.count <= 4,
          tensor.shape.allSatisfy({ (1..<1_000_000).contains($0) }),
          tensor.offset >= previousEnd, tensor.offset.isMultiple(of: alignment)
        else { throw MingTinyLanguageError.invalidBundle("invalid tensor layout \(name)") }
        var bytes = scalarBytes
        for dimension in tensor.shape {
          let product = bytes.multipliedReportingOverflow(by: dimension)
          guard !product.overflow else {
            throw MingTinyLanguageError.invalidBundle("tensor size overflows \(name)")
          }
          bytes = product.partialValue
        }
        guard bytes == tensor.bytes, bytes <= Int.max - (alignment - 1) else {
          throw MingTinyLanguageError.invalidBundle("invalid tensor byte count \(name)")
        }
        let padded = (bytes + alignment - 1) / alignment * alignment
        let end = tensor.offset.addingReportingOverflow(padded)
        let total = totalBytes.addingReportingOverflow(bytes)
        guard !end.overflow, !total.overflow, fileSize.map({ end.partialValue <= $0 }) ?? true
        else {
          throw MingTinyLanguageError.invalidBundle("invalid mapped tensor extent \(name)")
        }
        previousEnd = end.partialValue
        totalBytes = total.partialValue
      }
    }
  }

  package struct Descriptor {
    package let shape: [Int]
    package let dtypes: Set<String>
  }

  package static var requiredQuantizedLinears: Set<String> {
    Set(
      (1..<24).flatMap { layer in
        ["gate_proj", "up_proj", "down_proj"].map {
          "model.model.layers.\(layer).mlp.experts.\($0)"
        }
      })
  }

  package static var requiredTensors: [String: Descriptor] {
    var result: [String: Descriptor] = [:]
    func add(_ name: String, _ shape: [Int], _ dtypes: Set<String> = ["bfloat16", "float32"]) {
      result[name] = Descriptor(shape: shape, dtypes: dtypes)
    }
    func linear(_ name: String, _ output: Int, _ input: Int) {
      add(name + ".weight", [output, input])
    }
    func dense(_ name: String, _ intermediate: Int) {
      linear(name + ".gate_proj", intermediate, 1536)
      linear(name + ".up_proj", intermediate, 1536)
      linear(name + ".down_proj", 1536, intermediate)
    }
    func expert(_ name: String, _ output: Int, _ input: Int) {
      add(name + ".weight", [128, output, input / 8], ["uint32"])
      add(name + ".scales", [128, output, input / 64], ["float32"])
      add(name + ".biases", [128, output, input / 64], ["float32"])
    }
    add("model.model.word_embeddings.weight", [157_184, 1536])
    add("model.model.norm.weight", [1536])
    for index in 0..<24 {
      let p = "model.model.layers.\(index)"
      let a = p + ".attention"
      add(p + ".input_layernorm.weight", [1536])
      add(p + ".post_attention_layernorm.weight", [1536])
      if (index + 1).isMultiple(of: 4) {
        linear(a + ".q_a_proj", 256, 1536)
        linear(a + ".q_b_proj", 3072, 256)
        linear(a + ".kv_a_proj_with_mqa", 576, 1536)
        linear(a + ".kv_b_proj", 4096, 512)
        linear(a + ".g_proj", 16, 1536)
        linear(a + ".dense", 1536, 2048)
        add(a + ".q_a_layernorm.weight", [256])
        add(a + ".kv_a_layernorm.weight", [512])
      } else {
        for name in ["q", "k", "v"] {
          linear(a + ".\(name)_proj", 2048, 1536)
          add(a + ".\(name)_conv1d.weight", [2048, 1, 4])
        }
        linear(a + ".f_proj", 2048, 1536)
        linear(a + ".b_proj", 16, 1536)
        linear(a + ".g_proj", 2048, 1536)
        linear(a + ".o_proj", 1536, 2048)
        add(a + ".A_log", [16], ["float32"])
        add(a + ".dt_bias", [2048], ["float32"])
        add(a + ".o_norm.weight", [128])
      }
      if index == 0 {
        dense(p + ".mlp", 4608)
      } else {
        let m = p + ".mlp"
        expert(m + ".experts.gate_proj", 512, 1536)
        expert(m + ".experts.up_proj", 512, 1536)
        expert(m + ".experts.down_proj", 1536, 512)
        add(m + ".gate.weight", [128, 1536], ["float32"])
        add(m + ".gate.expert_bias", [128], ["float32"])
        dense(m + ".shared_experts", 512)
      }
    }
    return result
  }

  package let manifest: Manifest
  private let file: URL

  package init(directory: URL, manifestName: String = "mapped-weights.json") throws {
    guard manifestName == "mapped-weights.json" else {
      throw MingTinyLanguageError.invalidBundle("unsupported weight manifest path")
    }
    manifest = try JSONDecoder().decode(
      Manifest.self, from: Data(contentsOf: directory.appending(path: manifestName)))
    try manifest.validateLayout()
    file = directory.appending(path: manifest.file)
  }

  package func array(_ name: String, shape: [Int], dtype: DType) throws -> MLXArray {
    guard let tensor = manifest.tensors[name], tensor.shape == shape,
      tensor.dtype == Self.name(dtype), tensor.offset >= 0,
      tensor.offset.isMultiple(of: manifest.alignment), !shape.isEmpty,
      shape.allSatisfy({ $0 > 0 && $0 < 1_000_000 })
    else {
      throw MingTinyLanguageError.invalidBundle("tensor layout does not match \(name)")
    }
    var count = 1
    for dimension in shape {
      let product = count.multipliedReportingOverflow(by: dimension)
      guard !product.overflow else {
        throw MingTinyLanguageError.invalidBundle("tensor size overflows \(name)")
      }
      count = product.partialValue
    }
    let bytes = count.multipliedReportingOverflow(by: dtype.size)
    guard !bytes.overflow, bytes.partialValue == tensor.bytes,
      tensor.bytes <= Int.max - manifest.alignment
    else {
      throw MingTinyLanguageError.invalidBundle("tensor byte count does not match \(name)")
    }
    let length = (tensor.bytes + manifest.alignment - 1) / manifest.alignment * manifest.alignment
    let fd = open(file.path, O_RDONLY)
    guard fd >= 0 else { throw CocoaError(.fileReadNoSuchFile) }
    defer { close(fd) }
    var status = stat()
    guard fstat(fd, &status) == 0, let fileLength = Int(exactly: status.st_size),
      length <= fileLength, tensor.offset <= fileLength - length
    else {
      throw MingTinyLanguageError.invalidBundle("tensor exceeds mapped file \(name)")
    }
    guard let pointer = mmap(nil, length, PROT_READ, MAP_SHARED, fd, off_t(tensor.offset)),
      pointer != MAP_FAILED
    else {
      throw MingTinyLanguageError.invalidBundle("cannot map tensor \(name)")
    }
    let lifetime = MingTinyMappingLifetime(pointer: pointer, length: length)
    let allocation = MLXArray(rawPointer: pointer, [length / dtype.size], dtype: dtype) {
      lifetime.release()
    }
    guard !lifetime.isReleased else {
      throw MingTinyLanguageError.invalidBundle(
        "Metal copied \(name) instead of wrapping its file-backed memory")
    }
    return allocation[0..<count].reshaped(shape)
  }

  package func dtype(of name: String) throws -> DType {
    switch manifest.tensors[name]?.dtype {
    case "bfloat16": .bfloat16
    case "float32": .float32
    case "uint32": .uint32
    default: throw MingTinyLanguageError.invalidBundle("unsupported dtype for \(name)")
    }
  }

  private static func name(_ dtype: DType) -> String {
    switch dtype {
    case .bfloat16: "bfloat16"
    case .float32: "float32"
    case .uint32: "uint32"
    default: "unsupported"
    }
  }
}
