import Foundation
import STTAccelerate

/// CPU inference for the small upstream frontend networks. These are trained
/// spaCy/BART parameters, rather than a replacement pronunciation heuristic.
struct MisakiTensor: Sendable {
  let shape: [Int]
  let values: [Float]
}

struct MisakiTensors: Sendable {
  private struct Entry: Decodable {
    let offset: Int
    let shape: [Int]
  }
  let values: [String: MisakiTensor]
  init(directory: URL) throws {
    let entries = try JSONDecoder().decode(
      [String: Entry].self, from: Data(contentsOf: directory.appending(path: "tensors.json")))
    let data = try Data(
      contentsOf: directory.appending(path: "weights.f32"), options: .mappedIfSafe)
    guard data.count.isMultiple(of: 4) else {
      throw TTSError.invalidRequest("Invalid Misaki weights")
    }
    var tensors: [String: MisakiTensor] = [:]
    for (name, entry) in entries {
      guard !entry.shape.isEmpty, entry.shape.allSatisfy({ (1...1_000_000).contains($0) }) else {
        throw TTSError.invalidRequest("Invalid Misaki tensor \(name)")
      }
      var count = 1
      for dimension in entry.shape {
        let product = count.multipliedReportingOverflow(by: dimension)
        guard !product.overflow else { throw TTSError.invalidRequest("Invalid Misaki tensor size") }
        count = product.partialValue
      }
      guard entry.offset >= 0, count <= data.count / 4, entry.offset <= data.count / 4 - count
      else {
        throw TTSError.invalidRequest("Missing Misaki tensor data")
      }
      let floats = data.withUnsafeBytes { raw in
        (0..<count).map {
          Float(
            bitPattern: raw.loadUnaligned(fromByteOffset: (entry.offset + $0) * 4, as: UInt32.self)
              .littleEndian)
        }
      }
      guard floats.allSatisfy(\.isFinite) else {
        throw TTSError.invalidRequest("Nonfinite Misaki weights")
      }
      tensors[name] = MisakiTensor(shape: entry.shape, values: floats)
    }
    values = tensors
  }
  func tensor(_ name: String, shape: [Int]? = nil) throws -> MisakiTensor {
    guard let value = values[name], shape == nil || shape == value.shape else {
      throw TTSError.invalidRequest("Unsupported Misaki tensor \(name)")
    }
    return value
  }
}

enum MisakiNumerics {
  static func linear(_ x: [Float], rows: Int, input: Int, weight: MisakiTensor, bias: [Float])
    -> [Float]
  {
    let width = bias.count
    precondition(x.count == rows * input && weight.values.count == width * input)
    guard rows > 0 else { return [] }
    var result = [Float](repeating: 0, count: rows * width)
    x.withUnsafeBufferPointer { a in
      weight.values.withUnsafeBufferPointer { b in
        result.withUnsafeMutableBufferPointer { c in
          stt_sgemm(
            false, true, Int32(rows), Int32(width), Int32(input), 1, a.baseAddress!, Int32(input),
            b.baseAddress!, Int32(input), 0, c.baseAddress!, Int32(width))
        }
      }
    }
    for row in 0..<rows { for column in 0..<width { result[row * width + column] += bias[column] } }
    return result
  }
  static func layerNorm(_ x: [Float], width: Int, gain: [Float], bias: [Float], epsilon: Float)
    -> [Float]
  {
    precondition(x.count.isMultiple(of: width) && gain.count == width && bias.count == width)
    var result = x
    for first in stride(from: 0, to: x.count, by: width) {
      var mean: Float = 0
      var variance: Float = 0
      for i in 0..<width { mean += x[first + i] }
      mean /= Float(width)
      for i in 0..<width {
        let delta = x[first + i] - mean
        variance += delta * delta
      }
      let scale = 1 / sqrt(variance / Float(width) + epsilon)
      for i in 0..<width { result[first + i] = (x[first + i] - mean) * scale * gain[i] + bias[i] }
    }
    return result
  }
  static func gelu(_ x: Float) -> Float { 0.5 * x * (1 + erf(x / sqrt(2))) }
}

/// The same public-domain Murmur hashes used by spaCy string IDs and Thinc's
/// four-bucket embedding. Wrapping arithmetic is part of their definition.
enum MisakiHash {
  static func string(_ text: String) -> UInt64 {
    let bytes = Array(text.utf8)
    let multiplier: UInt64 = 0xc6a4_a793_5bd1_e995
    var hash = UInt64(1) ^ (UInt64(bytes.count) &* multiplier)
    var first = 0
    while first + 8 <= bytes.count {
      var word: UInt64 = 0
      for i in 0..<8 { word |= UInt64(bytes[first + i]) << (8 * i) }
      word &*= multiplier
      word ^= word >> 47
      word &*= multiplier
      hash ^= word
      hash &*= multiplier
      first += 8
    }
    if first < bytes.count {
      for i in first..<bytes.count { hash ^= UInt64(bytes[i]) << (8 * (i - first)) }
      hash &*= multiplier
    }
    hash ^= hash >> 47
    hash &*= multiplier
    hash ^= hash >> 47
    return hash
  }
  static func buckets(_ id: UInt64, seed: UInt64, rows: Int) -> [Int] {
    var first = id &* 0x87c3_7b91_1142_53d5
    first = (first << 31) | (first >> 33)
    first &*= 0x4cf5_ad43_2745_937f
    first ^= seed
    first ^= 8
    var second = seed ^ 8
    first &+= second
    second &+= first
    func mix(_ value: UInt64) -> UInt64 {
      var x = value
      x ^= x >> 33
      x &*= 0xff51_afd7_ed55_8ccd
      x ^= x >> 33
      x &*= 0xc4ce_b9fe_1a85_ec53
      x ^= x >> 33
      return x
    }
    first = mix(first)
    second = mix(second)
    first &+= second
    second &+= first
    return [first & 0xffff_ffff, first >> 32, second & 0xffff_ffff, second >> 32].map {
      Int($0 % UInt64(rows))
    }
  }
}
