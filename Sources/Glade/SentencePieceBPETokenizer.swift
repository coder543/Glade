import Foundation

// Native port of SentencePiece BPE and its Darts normalization-map reader.
// Source attribution and license texts are retained under Notices/SentencePiece*.
/// Deterministic SentencePiece BPE with the model's compiled normalization map.
/// Byte fallback and user-defined pieces retain the original token IDs.
struct SentencePieceBPETokenizer: Sendable {
  struct Piece: Decodable, Sendable {
    let text: String
    let score: Float
    let type: Int
  }
  private struct Specification: Decodable {
    let format: String
    let pieces: [Piece]
    let charsmap: Data
    let added_special_tokens: [String]
  }
  private struct Symbol {
    var text: String
    var frozen: Bool
    var previous, next: Int
  }
  private struct Pair {
    let left, right, length, id: Int
    let score: Float
  }
  private struct Agenda {
    var values: [Pair] = []
    func before(_ a: Pair, _ b: Pair) -> Bool {
      a.score > b.score || a.score == b.score && a.left < b.left
    }
    mutating func add(_ value: Pair) {
      values.append(value)
      var index = values.count - 1
      while index > 0 {
        let parent = (index - 1) / 2
        if !before(values[index], values[parent]) { break }
        values.swapAt(index, parent)
        index = parent
      }
    }
    mutating func pop() -> Pair? {
      guard !values.isEmpty else { return nil }
      if values.count == 1 { return values.removeLast() }
      let result = values[0]
      values[0] = values.removeLast()
      var index = 0
      while index * 2 + 1 < values.count {
        var child = index * 2 + 1
        if child + 1 < values.count, before(values[child + 1], values[child]) { child += 1 }
        if !before(values[child], values[index]) { break }
        values.swapAt(index, child)
        index = child
      }
      return result
    }
  }
  private let pieces: [Piece]
  private let ids: [String: Int]
  private let users: [String]
  private let added: [String]
  private let fallback: [Int]
  private let normalization: SentencePieceNormalizationMap
  var vocabularyCount: Int { pieces.count }

  init(data: Data) throws {
    let spec = try JSONDecoder().decode(Specification.self, from: data)
    guard spec.format == "sentencepiece-bpe-v1", !spec.pieces.isEmpty,
      spec.pieces.allSatisfy({
        !$0.text.isEmpty && $0.score.isFinite && (1...6).contains($0.type) && $0.type != 5
      }),
      Set(spec.pieces.map(\.text)).count == spec.pieces.count,
      spec.charsmap.count >= 8
    else { throw TTSError.invalidRequest("Invalid SentencePiece BPE bundle") }
    normalization = try SentencePieceNormalizationMap(data: spec.charsmap)
    pieces = spec.pieces
    let lookup = Dictionary(
      uniqueKeysWithValues: spec.pieces.enumerated().map { ($0.element.text, $0.offset) })
    ids = lookup
    users = spec.pieces.filter { $0.type == 4 }.map(\.text).sorted { $0.utf8.count > $1.utf8.count }
    added = spec.added_special_tokens.sorted { $0.utf8.count > $1.utf8.count }
    guard added.allSatisfy({ lookup[$0] != nil }) else {
      throw TTSError.invalidRequest("Missing tokenizer special pieces")
    }
    fallback = try (0..<256).map { value in
      guard let id = lookup[String(format: "<0x%02X>", value)], spec.pieces[id].type == 6 else {
        throw TTSError.invalidRequest("Missing byte fallback")
      }
      return id
    }
  }

  private func normalPrefix(_ bytes: [UInt8], _ start: Int) throws -> (value: [UInt8], count: Int) {
    for user in users {
      let value = Array(user.utf8)
      if bytes[start...].starts(with: value) { return (value, value.count) }
    }
    return try normalization.prefix(bytes, start)
  }

  private func normalize(_ text: String) throws -> String {
    let bytes = Array(text.utf8)
    let space = Array("▁".utf8)
    var output: [UInt8] = []
    var cursor = 0
    var previousSpace = true
    while cursor < bytes.count {
      let piece = try normalPrefix(bytes, cursor)
      cursor += piece.count
      var value = piece.value
      if previousSpace { while value.first == 32 { value.removeFirst() } }
      if value.isEmpty { continue }
      if output.isEmpty { output += space }
      for byte in value { if byte == 32 { output += space } else { output.append(byte) } }
      previousSpace = value.last == 32
    }
    while output.suffix(space.count).elementsEqual(space), !output.isEmpty {
      output.removeLast(space.count)
    }
    return String(decoding: output, as: UTF8.self)
  }

  private func ordinary(_ text: String) throws -> [Int] {
    let input = try normalize(text)
    var symbols: [Symbol] = []
    var cursor = input.startIndex
    while cursor < input.endIndex {
      if let user = users.first(where: { input[cursor...].hasPrefix($0) }) {
        symbols.append(
          Symbol(text: user, frozen: true, previous: symbols.count - 1, next: symbols.count + 1))
        cursor = input.index(cursor, offsetBy: user.count)
      } else {
        let next = input.unicodeScalars.index(after: cursor)
        symbols.append(
          Symbol(
            text: String(input[cursor..<next]), frozen: false, previous: symbols.count - 1,
            next: symbols.count + 1))
        cursor = next
      }
    }
    guard !symbols.isEmpty else { return [] }
    symbols[symbols.count - 1].next = -1
    var agenda = Agenda()
    func pair(_ left: Int, _ right: Int) -> Pair? {
      guard left >= 0, right >= 0, !symbols[left].frozen, !symbols[right].frozen,
        let id = ids[symbols[left].text + symbols[right].text], pieces[id].type == 1
      else { return nil }
      return Pair(
        left: left, right: right,
        length: symbols[left].text.utf8.count + symbols[right].text.utf8.count, id: id,
        score: pieces[id].score)
    }
    for index in 0..<symbols.count - 1 {
      if let value = pair(index, index + 1) { agenda.add(value) }
    }
    while let selected = agenda.pop() {
      let left = selected.left
      let right = selected.right
      guard !symbols[left].text.isEmpty, !symbols[right].text.isEmpty, symbols[left].next == right,
        symbols[left].text.utf8.count + symbols[right].text.utf8.count == selected.length
      else { continue }
      symbols[left].text = pieces[selected.id].text
      symbols[left].next = symbols[right].next
      if symbols[right].next >= 0 { symbols[symbols[right].next].previous = left }
      symbols[right].text = ""
      if let value = pair(symbols[left].previous, left) { agenda.add(value) }
      if let value = pair(left, symbols[left].next) { agenda.add(value) }
    }
    return symbols.filter { !$0.text.isEmpty }.flatMap { symbol in
      if let id = ids[symbol.text], [1, 4].contains(pieces[id].type) { return [id] }
      return symbol.text.utf8.map { fallback[Int($0)] }
    }
  }

  func encode(_ text: String) throws -> [Int] {
    var result: [Int] = []
    var start = text.startIndex
    var cursor = start
    while cursor < text.endIndex {
      if let token = added.first(where: { text[cursor...].hasPrefix($0) }) {
        result += try ordinary(String(text[start..<cursor]))
        result.append(ids[token]!)
        cursor = text.index(cursor, offsetBy: token.count)
        start = cursor
      } else {
        cursor = text.index(after: cursor)
      }
    }
    result += try ordinary(String(text[start...]))
    return result
  }
}

/// Darts trie and replacement bytes shared by tokenizer formats with an
/// upstream SentencePiece normalization map.
struct SentencePieceNormalizationMap: Sendable {
  private let trie: [UInt32]
  private let replacements: [UInt8]

  init(data: Data) throws {
    guard data.count >= 8 else { throw TTSError.invalidRequest("Invalid normalization map") }
    let raw = Array(data)
    func word(_ index: Int) -> UInt32 {
      (0..<4).reduce(UInt32(0)) { $0 | UInt32(raw[index + $1]) << ($1 * 8) }
    }
    let size = Int(word(0))
    guard size >= 1024, size % 1024 == 0, size < raw.count - 4 else {
      throw TTSError.invalidRequest("Invalid normalization map")
    }
    trie = stride(from: 4, to: 4 + size, by: 4).map(word)
    replacements = Array(raw.dropFirst(4 + size))
    guard replacements.last == 0 else {
      throw TTSError.invalidRequest("Unterminated normalization map")
    }
  }

  func apply(_ text: String) throws -> String {
    let bytes = Array(text.utf8)
    var result: [UInt8] = []
    var index = 0
    while index < bytes.count {
      let step = try prefix(bytes, index)
      result += step.value
      index += step.count
    }
    return String(decoding: result, as: UTF8.self)
  }

  func prefix(_ bytes: [UInt8], _ start: Int) throws -> (value: [UInt8], count: Int) {
    func offset(_ unit: UInt32) -> Int { Int(unit >> 10) << Int((unit >> 9 & 1) * 8) }
    var node = offset(trie[0])
    var matched: (length: Int, value: Int)?
    for end in start..<bytes.count {
      node ^= Int(bytes[end])
      guard trie.indices.contains(node) else { break }
      let unit = trie[node]
      if unit & 0x8000_00ff != UInt32(bytes[end]) { break }
      node ^= offset(unit)
      if unit & 0x100 != 0 {
        guard trie.indices.contains(node) else {
          throw TTSError.invalidRequest("Invalid normalization transition")
        }
        matched = (end - start + 1, Int(trie[node] & 0x7fff_ffff))
      }
    }
    if let matched {
      guard replacements.indices.contains(matched.value),
        let end = replacements[matched.value...].firstIndex(of: 0)
      else { throw TTSError.invalidRequest("Invalid normalization value") }
      return (Array(replacements[matched.value..<end]), matched.length)
    }
    let first = bytes[start]
    let length = first < 0x80 ? 1 : first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4
    return (
      Array(bytes[start..<min(bytes.count, start + length)]), min(length, bytes.count - start)
    )
  }

}
