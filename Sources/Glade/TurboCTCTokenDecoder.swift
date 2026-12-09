import Foundation

/// The multilingual checkpoint's Replace → ByteFallback → Fuse → Strip decoder.
/// ASR consumes predicted IDs, so text normalization and BPE encoding are unnecessary.
struct TurboCTCTokenDecoder: Sendable {
  private struct Piece: Sendable {
    let bytes: [UInt8]
    let fallback: Bool
  }
  private let pieces: [Int: Piece]
  private let special: Set<Int>

  init(data: Data) throws {
    struct Specification: Decodable {
      struct Model: Decodable {
        let type: String
        let vocab: [String: Int]
        let byte_fallback: Bool
      }
      struct Decoder: Decodable {
        struct Step: Decodable {
          struct Pattern: Decodable {
            let string: String
            enum CodingKeys: String, CodingKey { case string = "String" }
          }
          let type: String
          let pattern: Pattern?
          let content: String?
          let start: Int?
          let stop: Int?
        }
        let type: String
        let decoders: [Step]
      }
      struct Added: Decodable {
        let id: Int
        let special: Bool
      }
      let model: Model
      let decoder: Decoder
      let added_tokens: [Added]
    }
    let spec = try JSONDecoder().decode(Specification.self, from: data)
    let steps = spec.decoder.decoders
    let ids = Set(spec.model.vocab.values)
    guard spec.model.type == "BPE", spec.model.byte_fallback,
      !ids.isEmpty, ids.count == spec.model.vocab.count,
      spec.model.vocab["<unk>"] == 0,
      spec.decoder.type == "Sequence",
      steps.map(\.type) == ["Replace", "ByteFallback", "Fuse", "Strip"],
      steps[0].pattern?.string == "▁", steps[0].content == " ",
      steps[3].content == " ", steps[3].start == 1, steps[3].stop == 0,
      spec.added_tokens.allSatisfy({ ids.contains($0.id) })
    else { throw STTError.unsupportedConfiguration("unsupported multilingual TurboCTC tokenizer") }
    let specialIDs = Set(spec.added_tokens.filter(\.special).map(\.id))
    special = specialIDs
    guard specialIDs.contains(0) else {
      throw STTError.unsupportedConfiguration("TurboCTC blank must be a special token")
    }
    pieces = Dictionary(
      uniqueKeysWithValues: spec.model.vocab.compactMap { text, id in
        guard !specialIDs.contains(id) else { return nil }
        let replaced = text.replacingOccurrences(of: "▁", with: " ")
        if replaced.utf8.count == 6, replaced.hasPrefix("<0x"), replaced.hasSuffix(">"),
          let byte = UInt8(replaced.dropFirst(3).dropLast(), radix: 16)
        {
          return (id, Piece(bytes: [byte], fallback: true))
        }
        return (id, Piece(bytes: Array(replaced.utf8), fallback: false))
      })
  }

  private func piece(_ id: Int) throws -> Piece? {
    if special.contains(id) { return nil }
    guard let piece = pieces[id] else {
      throw STTError.stageFailed("TurboCTC tokenizer", "token \(id) is absent from the vocabulary")
    }
    return piece
  }

  func decode(_ ids: [Int]) throws -> String {
    var output: [String] = []
    var fallback: [UInt8] = []
    func flush() {
      guard !fallback.isEmpty else { return }
      // HF ByteFallback replaces every byte in a malformed run, including
      // otherwise valid bytes in that same run.
      output.append(
        String(bytes: fallback, encoding: .utf8)
          ?? String(repeating: "\u{fffd}", count: fallback.count))
      fallback.removeAll(keepingCapacity: true)
    }
    for id in ids {
      guard let piece = try piece(id) else { continue }
      if piece.fallback {
        fallback.append(contentsOf: piece.bytes)
      } else {
        flush()
        output.append(String(decoding: piece.bytes, as: UTF8.self))
      }
    }
    flush()
    var text = output.joined()
    if text.unicodeScalars.first == " " { text.unicodeScalars.removeFirst() }
    return text
  }

  func wordTimings(_ timings: [STTTokenTiming]) throws -> [STTWordTiming]? {
    var bytes = try timings.map { try piece($0.tokenID)?.bytes ?? [] }
    if let first = bytes.firstIndex(where: { !$0.isEmpty }), bytes[first].first == 32 {
      bytes[first].removeFirst()
    }
    return try STTWordAlignment.words(pieces: bytes, timings: timings)
  }
}
