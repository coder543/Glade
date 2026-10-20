import Foundation

/// Paradee's upstream wrapper phonemizes each sentence once, then bounds an
/// oversized sentence at its last fitting phoneme-space (or its hard limit).
/// Source ranges survive that split without repeating a context-dependent G2P.
enum ParadeeTextPlan {
  struct Token {
    let phonemes, whitespace: String
    let sourceRangeUTF16: Range<Int>
  }
  private struct Sentence {
    let input, source: String
    let inputOffsetUTF16: Int
  }
  private struct ResolvedToken {
    let phonemes: Range<Int>
    let source: Range<Int>
  }

  static func plan(
    _ text: String, capacity: Int,
    phonemize: (String) throws -> [Token]
  ) throws -> [MisakiPhonemizer.Unit] {
    guard capacity > 0 else { throw TTSError.invalidRequest("Invalid phoneme capacity") }
    var result: [MisakiPhonemizer.Unit] = []
    var unspoken = ""
    for sentence in try sentences(text) {
      let units = try split(sentence, tokens: phonemize(sentence.input), capacity: capacity)
      if units.isEmpty {
        unspoken += sentence.source
      } else {
        for (index, unit) in units.enumerated() {
          result.append(
            .init(text: (index == 0 ? unspoken : "") + unit.text, phonemes: unit.phonemes))
        }
        unspoken = ""
      }
    }
    guard let last = result.popLast() else {
      throw TTSError.invalidRequest("Enter some text to speak")
    }
    result.append(.init(text: last.text + unspoken, phonemes: last.phonemes))
    return result
  }

  private static func sentences(_ text: String) throws -> [Sentence] {
    let content = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !content.isEmpty else { return [] }
    let original = text as NSString
    let leading = original.range(of: content, options: .literal).location
    let boundaries = sourceBoundaries(text)
    let input = content as NSString
    // This is the released wrapper's sentence/newline policy, including ellipses.
    let delimiter = try NSRegularExpression(pattern: #"(?<=[.!?…])\s+|\n+"#)
    var result: [Sentence] = []
    var inputStart = 0
    var sourceStart = 0
    func append(until inputEnd: Int, sourceEnd: Int) {
      let value = input.substring(
        with: NSRange(location: inputStart, length: inputEnd - inputStart))
      guard !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
      result.append(
        Sentence(
          input: value,
          source: original.substring(
            with: NSRange(
              location: sourceStart,
              length: floorBoundary(sourceEnd, in: boundaries) - sourceStart)),
          inputOffsetUTF16: leading + inputStart - sourceStart))
      sourceStart = floorBoundary(sourceEnd, in: boundaries)
    }
    for match in delimiter.matches(in: content, range: NSRange(location: 0, length: input.length)) {
      append(until: match.range.location, sourceEnd: leading + NSMaxRange(match.range))
      inputStart = NSMaxRange(match.range)
    }
    append(until: input.length, sourceEnd: original.length)
    return result
  }

  private static func split(
    _ sentence: Sentence, tokens: [Token], capacity: Int
  ) throws -> [MisakiPhonemizer.Unit] {
    var phonemes: [Unicode.Scalar] = []
    var resolved: [ResolvedToken] = []
    for token in tokens {
      guard token.sourceRangeUTF16.lowerBound >= 0,
        token.sourceRangeUTF16.upperBound <= sentence.input.utf16.count,
        Range(
          NSRange(
            location: token.sourceRangeUTF16.lowerBound, length: token.sourceRangeUTF16.count),
          in: sentence.input) != nil
      else { throw TTSError.invalidRequest("Invalid phoneme source range") }
      let start = phonemes.count
      phonemes += token.phonemes.unicodeScalars
      resolved.append(
        ResolvedToken(phonemes: start..<phonemes.count, source: token.sourceRangeUTF16))
      phonemes += token.whitespace.unicodeScalars
    }
    guard phonemes.contains(where: { !$0.properties.isWhitespace }) else { return [] }
    var ranges: [Range<Int>] = []
    var start = 0
    while phonemes.count - start > capacity {
      let limit = start + capacity
      let space = (start..<limit).last(where: { phonemes[$0] == " " })
      let cut = space.map { $0 > start ? $0 : limit } ?? limit
      ranges.append(start..<cut)
      start = cut
      while start < phonemes.count, phonemes[start].properties.isWhitespace { start += 1 }
    }
    if start < phonemes.count { ranges.append(start..<phonemes.count) }

    let source = sentence.source as NSString
    let boundaries = sourceBoundaries(sentence.source)
    var sourceStart = 0
    var result: [MisakiPhonemizer.Unit] = []
    for (index, range) in ranges.enumerated() {
      let end =
        index == ranges.count - 1
        ? source.length
        : floorBoundary(
          sentence.inputOffsetUTF16
            + sourceBoundary(
              at: range.upperBound, tokens: resolved, text: sentence.input), in: boundaries)
      guard end >= sourceStart, end <= source.length else {
        throw TTSError.invalidRequest("Non-monotonic phoneme source ranges")
      }
      result.append(
        .init(
          text: source.substring(with: NSRange(location: sourceStart, length: end - sourceStart)),
          phonemes: String(String.UnicodeScalarView(phonemes[range]))))
      sourceStart = end
    }
    return result
  }

  private static func sourceBoundaries(_ text: String) -> [Int] {
    var result = [0]
    for character in text { result.append(result.last! + character.utf16.count) }
    return result
  }
  private static func floorBoundary(_ position: Int, in boundaries: [Int]) -> Int {
    var low = 0
    var high = boundaries.count
    while low < high {
      let middle = low + (high - low) / 2
      if boundaries[middle] <= position { low = middle + 1 } else { high = middle }
    }
    return boundaries[max(0, low - 1)]
  }

  private static func sourceBoundary(at position: Int, tokens: [ResolvedToken], text: String) -> Int
  {
    let source = text as NSString
    for token in tokens {
      if position <= token.phonemes.lowerBound { return token.source.lowerBound }
      if position <= token.phonemes.upperBound {
        if position == token.phonemes.upperBound { return token.source.upperBound }
        // An individual word can exceed the entire budget. Its pronunciation
        // must then be hard-cut upstream too; retain each original grapheme once.
        let word = source.substring(
          with: NSRange(location: token.source.lowerBound, length: token.source.count))
        let characters = Array(word)
        let fraction = position - token.phonemes.lowerBound
        let count = characters.count * fraction / token.phonemes.count
        return token.source.lowerBound + String(characters.prefix(count)).utf16.count
      }
    }
    return source.length
  }
}
