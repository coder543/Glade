import Foundation

/// The checkpoint uses a trimmed SentencePiece-style BPE vocabulary. Only
/// decoding is needed; the recognizer never tokenizes user-supplied text.
package struct EarlybirdTokenDecoder: Sendable {
  private let pieces: [String]
  private let specials: Set<Int>

  package init(data: Data, vocabularySize: Int) throws {
    // An ID-ordered array preserves canonically equivalent Unicode spellings
    // that a Swift Dictionary<String, Int> would collapse into one key.
    let values = try JSONDecoder().decode([String].self, from: data)
    guard values.count == vocabularySize, Array(values.prefix(3)) == ["<unk>", "<s>", "</s>"]
    else { throw GraniteError.invalidBundle("invalid Earlybird vocabulary") }
    pieces = values
    specials = [0, 1, 2]
  }

  package func startsWord(_ id: Int) -> Bool { pieces[id].hasPrefix("▁") }

  package func decode(_ ids: [Int]) -> String {
    var bytes: [UInt8] = []
    var fallback: [UInt8] = []
    func flushFallback() {
      guard !fallback.isEmpty else { return }
      let text =
        String(bytes: fallback, encoding: .utf8)
        ?? String(repeating: "�", count: fallback.count)
      bytes.append(contentsOf: text.utf8)
      fallback.removeAll(keepingCapacity: true)
    }
    for id in ids where !specials.contains(id) {
      let piece = pieces[id]
      if piece.hasPrefix("<0x"), piece.hasSuffix(">"), piece.count == 6,
        let byte = UInt8(piece.dropFirst(3).dropLast(), radix: 16)
      {
        fallback.append(byte)
      } else {
        flushFallback()
        bytes.append(contentsOf: piece.replacingOccurrences(of: "▁", with: " ").utf8)
      }
    }
    flushFallback()
    // HF's decoder strips one leading space; the public upstream helper then
    // calls strip(). Apply that final strip to the assembled Unicode text.
    return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
  }

  package func words(_ ids: [Int], probabilities: [Float]) -> [EarlybirdWord] {
    guard !ids.isEmpty else { return [] }
    var result: [EarlybirdWord] = []
    var start = 0
    for end in 1...ids.count where end == ids.count || startsWord(ids[end]) {
      let word = decode(Array(ids[start..<end]))
      if !word.isEmpty {
        result.append(.init(text: word, confidence: probabilities[start..<end].reduce(1, *)))
      }
      start = end
    }
    return result
  }
}
