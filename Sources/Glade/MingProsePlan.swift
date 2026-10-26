import Foundation

/// Literal prose grouping shared by the dense and Tiny Ming models. Numerals,
/// punctuation, controls and source boundaries are retained; only whitespace
/// is folded in the spoken prompt. A grouping target never cuts a long clause.
package enum MingProsePlan {
  package struct Unit: Sendable {
    package let source: String
    package let pauseBeforeSeconds: Double
    package init(source: String, pauseBeforeSeconds: Double = 0) {
      self.source = source
      self.pauseBeforeSeconds = pauseBeforeSeconds
    }
    package var text: String {
      source.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
  }
  package static func units(_ text: String) throws -> [Unit] {
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw TTSError.invalidRequest("Ming text is empty")
    }
    var result: [Unit] = []
    for (index, paragraph) in Self.paragraphs(text).enumerated() {
      if Self.semanticLength(paragraph) <= 24 {
        result += [Unit(source: paragraph, pauseBeforeSeconds: index > 0 ? 0.6 : 0)]
        continue
      }
      var sources: [String] = []
      var current = ""
      let clauses = Self.clauses(paragraph)
      var cursor = 0
      while cursor < clauses.count {
        var clause = clauses[cursor]
        cursor += 1
        // A short sentence prefix belongs with its following clause, rather
        // than dangling after the preceding complete sentence.
        if Self.semanticLength(clause) < 5, !Self.endsSentence(clause), cursor < clauses.count,
          Self.semanticLength(clause + clauses[cursor]) <= 24
        {
          clause += clauses[cursor]
          cursor += 1
        }
        let candidate = current + clause
        let shortNewSentence =
          Self.semanticLength(current) > 0 && Self.endsSentence(current)
          && Self.semanticLength(clause) < 5
        if !current.isEmpty, Self.semanticLength(candidate) > 24 || shortNewSentence {
          sources.append(current)
          current = clause
        } else {
          current = candidate
        }
      }
      if !current.isEmpty { sources.append(current) }
      for (part, source) in sources.enumerated() {
        result += [Unit(source: source, pauseBeforeSeconds: index > 0 && part == 0 ? 0.6 : 0)]
      }
    }
    return result
  }
  private static func endsSentence(_ source: String) -> Bool {
    let ending = source.reversed().drop(while: { $0.isWhitespace || "\"'”’)]}」』】》".contains($0) })
    return ending.first.map { ".!?。！？".contains($0) } ?? false
  }

  /// Blank lines delimit paragraphs; single wrapped lines stay in one spoken
  /// paragraph. Keep separators in the source slices for exact reconstruction.
  private static func paragraphs(_ source: String) -> [String] {
    let characters = Array(source)
    var result: [String] = []
    var start = 0
    var breaks = 0
    var paragraphSeparator = false
    for index in characters.indices {
      let character = characters[index]
      if character.isNewline {
        breaks += 1
        paragraphSeparator = paragraphSeparator || character == "\u{2029}"
      } else if !character.isWhitespace {
        if breaks >= 2 || paragraphSeparator,
          characters[start..<index].contains(where: { !$0.isWhitespace })
        {
          result.append(String(characters[start..<index]))
          start = index
        }
        breaks = 0
        paragraphSeparator = false
      }
    }
    if start < characters.count { result.append(String(characters[start...])) }
    return result
  }

  /// Keep complete clauses even when one exceeds the grouping estimate. A
  /// native stop succeeds normally; only a real runout causes smaller retries.
  private static func clauses(_ source: String) -> [String] {
    let characters = Array(source)
    var result: [String] = []
    var start = 0
    var brackets = 0
    for index in characters.indices {
      let character = characters[index]
      if "[<".contains(character) { brackets += 1 }
      if "]>".contains(character) { brackets = max(0, brackets - 1) }
      guard brackets == 0, ".,;:!?。！？；，、：".contains(character) else { continue }
      var end = index + 1
      if index > 0, end < characters.count,
        characters[index - 1].isNumber, characters[end].isNumber
      {
        continue
      }
      while end < characters.count, "\"'”’)]}」』】》".contains(characters[end]) { end += 1 }
      // A dotted initialism or abbreviation without a following space remains
      // attached. Chinese punctuation does not require following whitespace.
      if end < characters.count, !characters[end].isWhitespace,
        ".,;:!?".contains(character)
      {
        continue
      }
      result.append(String(characters[start..<end]))
      start = end
    }
    if start < characters.count {
      let tail = String(characters[start...])
      if tail.allSatisfy(\.isWhitespace), !result.isEmpty {
        result[result.count - 1] += tail
      } else {
        result.append(tail)
      }
    }
    return result
  }

  /// A Latin word (including accents/contractions) or CJK character is one
  /// semantic unit. This is a clause-grouping target, never a forced word cut
  /// or a change to the native decoder's duration bounds.
  package static func semanticLength(_ text: String) -> Int {
    let text = text.precomposedStringWithCanonicalMapping
    let expression = try! NSRegularExpression(
      pattern:
        #"[\u4e00-\u9fff\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fc-\u30ff\uac00-\ud7a3]|[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff]+(?:['’][A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff]+)*"#
    )
    let string = text as NSString
    return expression.numberOfMatches(in: text, range: NSRange(location: 0, length: string.length))
  }

  /// Prefer a sentence boundary near the middle, then whitespace. CJK prose
  /// can also split between characters. Never cut an attached Latin word,
  /// number, or a bracketed delivery control just to fill a chunk.
  package static func bisect(_ source: String) throws -> (String, String) {
    let characters = Array(source)
    let count = characters.count
    var sentences: [Int] = []
    var words: [Int] = []
    var cjk: [Int] = []
    var brackets = 0
    for index in characters.indices {
      let character = characters[index]
      if "[<".contains(character) { brackets += 1 }
      if "]>".contains(character) { brackets = max(0, brackets - 1) }
      guard brackets == 0, index + 1 < count else { continue }
      if character.isWhitespace {
        if index > 0 && ".!?。！？".contains(characters[index - 1]) { sentences.append(index + 1) }
        words.append(index + 1)
      } else if character.unicodeScalars.contains(where: {
        (0x3040...0x30ff).contains($0.value) || (0x3400...0x9fff).contains($0.value)
          || (0xac00...0xd7af).contains($0.value)
      }) {
        cjk.append(index + 1)
        if index > 0 && "。！？".contains(characters[index - 1]) { sentences.append(index) }
      }
    }
    func usable(_ index: Int) -> Bool {
      characters[..<index].contains { !$0.isWhitespace }
        && characters[index...].contains { !$0.isWhitespace }
    }
    let middle = count / 2
    let centralSentences = sentences.filter { $0 >= count / 4 && $0 <= count * 3 / 4 }
    let candidates = [centralSentences, words, cjk].first { $0.contains(where: usable) } ?? []
    guard let split = candidates.filter(usable).min(by: { abs($0 - middle) < abs($1 - middle) })
    else {
      throw TTSError.invalidRequest(
        "Ming cannot fit this text or reference into its speech-generation context")
    }
    return (String(characters[..<split]), String(characters[split...]))
  }
}
