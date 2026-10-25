import Foundation
import STTAccelerate

/// Expands the publisher's INT6/BF16 tables without requantizing them. The large
/// embedding-to-LSTM table is derived once at load instead of being downloaded.
enum ParakeetPackedDecoderWeights {
  static func unpack(_ bytes: UnsafeRawPointer, rows: Int, columns: Int) -> [Float] {
    let count = rows * columns
    let packedBytes = ((count + 3) / 4) * 3
    let scales = (0..<rows).map {
      Float(
        Float16(
          bitPattern: UInt16(
            littleEndian: bytes.loadUnaligned(fromByteOffset: packedBytes + $0 * 2, as: UInt16.self)
          )))
    }
    var result = [Float](repeating: 0, count: count)
    for first in stride(from: 0, to: count, by: 4) {
      let offset = first / 4 * 3
      let word =
        UInt32(bytes.load(fromByteOffset: offset, as: UInt8.self))
        | UInt32(bytes.load(fromByteOffset: offset + 1, as: UInt8.self)) << 8
        | UInt32(bytes.load(fromByteOffset: offset + 2, as: UInt8.self)) << 16
      for j in 0..<min(4, count - first) {
        result[first + j] = Float(Int((word >> (6 * j)) & 63) - 32) * scales[(first + j) / columns]
      }
    }
    return result
  }

  static func unpackBFloat16(_ bytes: UnsafeRawPointer, count: Int) -> [Float] {
    (0..<count).map {
      Float(
        bitPattern: UInt32(
          UInt16(
            littleEndian: bytes.loadUnaligned(
              fromByteOffset: $0 * 2, as: UInt16.self))) << 16)
    }
  }

  private struct Record: Decodable {
    let offset: Int
    let bytes: Int
    let shape: [Int]
    let kind: String
  }
  private struct Metadata: Decodable {
    let format: String
    let tensors: [String: Record]
  }

  static func load(directory: URL, storage: String) throws -> (
    [Float], [String: ParakeetCPUDecoder.Tensor]
  ) {
    guard ["phonon-int6-v1", "packed-v1"].contains(storage) else {
      throw GraniteError.invalidBundle("unsupported packed Parakeet decoder format")
    }
    let phonon = storage == "phonon-int6-v1"
    let metadata = try JSONDecoder().decode(
      Metadata.self,
      from: Data(contentsOf: directory.appendingPathComponent("decoder-packed.json")))
    let shapes = [
      "embedding": [8193, 640], "ih0": [2560, 640], "hh0": [2560, 640],
      "ih1": [2560, 640], "hh1": [2560, 640], "project": [640, 640], "head": [8198, 640],
      "project_bias": [640], "head_bias": [8198],
      "bias_ih0": [2560], "bias_hh0": [2560], "bias_ih1": [2560], "bias_hh1": [2560],
    ]
    guard metadata.format == (phonon ? "phonon-int6-decoder-v1" : "parakeet-packed-decoder-v1"),
      Set(metadata.tensors.keys) == Set(shapes.keys)
    else {
      throw GraniteError.invalidBundle("unsupported packed Parakeet decoder storage")
    }
    let data = try Data(
      contentsOf: directory.appendingPathComponent(phonon ? "decoder.i6" : "decoder.bin"),
      options: .mappedIfSafe)
    func tensor(_ name: String) throws -> [Float] {
      let record = metadata.tensors[name]!
      let shape = shapes[name]!
      let count = shape.reduce(1, *)
      let packedBytes = ((count + 3) / 4) * 3
      let matrix = shape.count == 2
      let bfloat = matrix && !phonon && record.kind == "bfloat16"
      let expectedBytes = matrix ? (bfloat ? count * 2 : packedBytes + shape[0] * 2) : count * 4
      guard record.shape == shape, record.bytes == expectedBytes, record.offset >= 0,
        record.offset <= data.count - expectedBytes,
        record.kind == (matrix ? (bfloat ? "bfloat16" : "int6") : "float32")
      else {
        throw GraniteError.invalidBundle("invalid packed Parakeet decoder tensor \(name)")
      }
      let result: [Float] = data.withUnsafeBytes { raw in
        let base = raw.baseAddress!.advanced(by: record.offset)
        if shape.count == 1 {
          return (0..<count).map {
            Float(
              bitPattern: UInt32(
                littleEndian: base.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)))
          }
        }
        return bfloat
          ? unpackBFloat16(base, count: count) : unpack(base, rows: shape[0], columns: shape[1])
      }
      guard result.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
      return result
    }
    let bias0 = try zip(tensor("bias_ih0"), tensor("bias_hh0")).map(+)
    let bias1 = try zip(tensor("bias_ih1"), tensor("bias_hh1")).map(+)
    var gates = [Float](repeating: 0, count: 8193 * 2560)
    for row in 0..<8193 { gates.replaceSubrange(row * 2560..<(row + 1) * 2560, with: bias0) }
    do {
      let embedding = try tensor("embedding")
      let ih0 = try tensor("ih0")
      stt_sgemm(false, true, 8193, 2560, 640, 1, embedding, 640, ih0, 640, 1, &gates, 2560)
    }
    guard gates.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
    var weights: [Float] = []
    swap(&weights, &gates)
    var layout: [String: ParakeetCPUDecoder.Tensor] = [
      "embedding_gates": .init(offset: 0, count: weights.count, shape: [8193, 2560])
    ]
    for name in ["hh0", "ih1", "hh1", "bias1", "project", "project_bias", "head", "head_bias"] {
      let values = try name == "bias1" ? bias1 : tensor(name)
      layout[name] = .init(
        offset: weights.count, count: values.count, shape: shapes[name] ?? [2560])
      weights += values
    }
    return (weights, layout)
  }
}
