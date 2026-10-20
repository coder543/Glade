import Foundation

enum QwenAlignmentText {
  /// Keep the caller's punctuation attached to the same alignment units.
  /// The network still receives exactly the source's stripped word sequence.
  static func displayWords(_ text: String) -> [String] {
    text.split(whereSeparator: \.isWhitespace).flatMap { part -> [String] in
      let chunk = String(part)
      let units = words(chunk)
      guard !units.isEmpty else { return [] }
      if units.count == 1 { return [chunk] }
      let scalars = chunk.unicodeScalars
      let retained = scalars.indices.filter { index in
        let scalar = scalars[index]
        switch scalar.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter,
          .otherLetter, .decimalNumber, .letterNumber, .otherNumber:
          return true
        default: return scalar == "'"
        }
      }
      var first = chunk.startIndex
      var consumed = 0
      return units.enumerated().map { index, unit in
        consumed += unit.unicodeScalars.count
        let end = index + 1 == units.count ? chunk.endIndex : retained[consumed]
        defer { first = end }
        return String(chunk[first..<end])
      }
    }
  }

  static func words(_ text: String) -> [String] {
    var words: [String] = []
    var word = ""
    func flush() {
      if !word.isEmpty {
        words.append(word)
        word = ""
      }
    }
    for scalar in text.unicodeScalars {
      let n = scalar.value
      let cjk =
        (0x4E00...0x9FFF).contains(n) || (0x3400...0x4DBF).contains(n)
        || (0x20000...0x2A6DF).contains(n) || (0x2A700...0x2B73F).contains(n)
        || (0x2B740...0x2B81F).contains(n) || (0x2B820...0x2CEAF).contains(n)
        || (0xF900...0xFAFF).contains(n) || (0x2F800...0x2FA1F).contains(n)
      if cjk {
        flush()
        words.append(String(scalar))
      } else if scalar.properties.isWhitespace {
        flush()
      } else {
        switch scalar.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter,
          .otherLetter, .decimalNumber, .letterNumber, .otherNumber:
          word.unicodeScalars.append(scalar)
        default:
          if scalar == "'" { word.unicodeScalars.append(scalar) }
        }
      }
    }
    flush()
    return words
  }

  /// Preserve the source's nondecreasing-subsequence tie breaking and its
  /// integer-millisecond interpolation. Zero-duration words remain explicit.
  static func repairedMilliseconds(_ raw: [Int]) -> [Int] {
    guard !raw.isEmpty else { return [] }
    var lengths = [Int](repeating: 1, count: raw.count)
    var parent = [Int](repeating: -1, count: raw.count)
    for current in raw.indices.dropFirst() {
      for previous in 0..<current
      where raw[previous] <= raw[current] && lengths[previous] + 1 > lengths[current] {
        lengths[current] = lengths[previous] + 1
        parent[current] = previous
      }
    }
    var index = lengths.firstIndex(of: lengths.max()!)!
    var normal = [Bool](repeating: false, count: raw.count)
    while index != -1 {
      normal[index] = true
      index = parent[index]
    }
    var result = raw
    var first = 0
    while first < raw.count {
      if normal[first] {
        first += 1
        continue
      }
      var end = first
      while end < raw.count && !normal[end] { end += 1 }
      let left: Int? = first > 0 ? result[first - 1] : nil
      let right: Int? = end < raw.count ? result[end] : nil
      for i in first..<end {
        if let left, let right {
          if end - first <= 2 {
            result[i] = i - (first - 1) <= end - i ? left : right
          } else {
            result[i] = Int(
              Double(left) + Double(right - left) / Double(end - first + 1) * Double(i - first + 1))
          }
        } else {
          result[i] = left ?? right!
        }
      }
      first = end
    }
    return result
  }
}
