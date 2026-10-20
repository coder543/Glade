import Foundation

/// Byte-level BPE with an explicit model-specific pretokenization expression.
struct ByteLevelBPETokenizer: Sendable {
  static let qwenPattern =
    #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
  private let vocabulary: [String: Int]
  private let merges: [Pair: Merge]
  private let byteTokens: [Int]
  private let expression: NSRegularExpression
  private struct Pair: Hashable, Sendable {
    let left: Int
    let right: Int
  }
  private struct Merge: Sendable {
    let rank: Int
    let token: Int
  }

  init(data: Data, pattern: String) throws {
    struct Spec: Decodable {
      struct Model: Decodable {
        let type: String
        let vocab: [String: Int]
        let merges: [[String]]
      }
      let model: Model
    }
    let spec = try JSONDecoder().decode(Spec.self, from: data)
    guard spec.model.type == "BPE" else {
      throw GraniteError.invalidBundle("Tokenizer requires byte-level BPE")
    }
    vocabulary = spec.model.vocab
    var bytes = Array(33...126) + Array(161...172) + Array(174...255)
    var scalars = bytes
    for byte in 0...255 where !bytes.contains(byte) {
      bytes.append(byte)
      scalars.append(256 + scalars.count - 188)
    }
    var byteIDs = [Int](repeating: -1, count: 256)
    for (byte, scalar) in zip(bytes, scalars) {
      guard let id = vocabulary[String(UnicodeScalar(scalar)!)] else {
        throw GraniteError.invalidBundle("Byte-level tokenizer is missing a byte")
      }
      byteIDs[byte] = id
    }
    byteTokens = byteIDs
    var pairs: [Pair: Merge] = [:]
    for (rank, pair) in spec.model.merges.enumerated() {
      guard pair.count == 2, let left = vocabulary[pair[0]], let right = vocabulary[pair[1]],
        let token = vocabulary[pair[0] + pair[1]]
      else {
        throw GraniteError.invalidBundle("Invalid byte-level BPE merge")
      }
      pairs[Pair(left: left, right: right)] = Merge(rank: rank, token: token)
    }
    merges = pairs
    expression = try NSRegularExpression(pattern: pattern)
  }

  func encode(_ text: String) throws -> [Int] {
    let normalized = text.precomposedStringWithCanonicalMapping
    let string = normalized as NSString
    var result: [Int] = []
    for match in expression.matches(
      in: normalized, range: NSRange(location: 0, length: string.length))
    {
      var tokens = string.substring(with: match.range).utf8.map { byteTokens[Int($0)] }
      while tokens.count > 1 {
        var best: (index: Int, merge: Merge)?
        for index in 0..<(tokens.count - 1) {
          if let candidate = merges[Pair(left: tokens[index], right: tokens[index + 1])],
            best == nil || candidate.rank < best!.merge.rank
          {
            best = (index, candidate)
          }
        }
        guard let best else { break }
        tokens[best.index] = best.merge.token
        tokens.remove(at: best.index + 1)
      }
      result.append(contentsOf: tokens)
    }
    guard !result.isEmpty else { throw GraniteError.invalidBundle("Empty byte-level tokenization") }
    return result
  }
}
