import Foundation

/// Source-preserving word anchors and an audio timeline. Alignment updates can
/// arrive after playback starts; seeking uses the same index in either direction.
struct PlaybackText {
  struct Token: Identifiable {
    let id: Int
    let text: String
    let range: Range<Int>
    let lineBreaks: Int
  }
  struct Timing: Hashable {
    let range: Range<Int>
    let start, end: Double
  }
  let source: String
  let tokens: [Token]
  private let sourceLength: Int
  private(set) var timings: [Timing] = []
  private var seen = Set<Timing>()

  init(_ source: String = "") {
    self.source = source
    let string = source as NSString
    sourceLength = string.length
    let expression = try! NSRegularExpression(pattern: #"\S+"#)
    var previous = 0
    tokens = expression.matches(in: source, range: NSRange(location: 0, length: string.length))
      .map { match in
        let gap = string.substring(
          with: NSRange(location: previous, length: match.range.location - previous))
        previous = NSMaxRange(match.range)
        return Token(
          id: match.range.location, text: string.substring(with: match.range),
          range: match.range.location..<NSMaxRange(match.range),
          lineBreaks: gap.filter(\.isNewline).count)
      }
  }
  mutating func append(range: Range<Int>, start: Double, end: Double) {
    guard !range.isEmpty, range.lowerBound >= 0, range.upperBound <= sourceLength,
      start.isFinite, end.isFinite, start >= 0, end >= start
    else { return }
    let utf16 = source.utf16
    guard
      utf16.index(utf16.startIndex, offsetBy: range.lowerBound).samePosition(
        in: source.unicodeScalars) != nil,
      utf16.index(utf16.startIndex, offsetBy: range.upperBound).samePosition(
        in: source.unicodeScalars) != nil
    else { return }
    let timing = Timing(range: range, start: start, end: end)
    guard seen.insert(timing).inserted else { return }
    var low = 0
    var high = timings.count
    while low < high {
      let middle = (low + high) / 2
      if timings[middle].start <= start { low = middle + 1 } else { high = middle }
    }
    timings.insert(timing, at: low)
  }
  func activeToken(at seconds: Double) -> Int? {
    guard seconds.isFinite, seconds >= 0 else { return nil }
    var low = 0
    var high = timings.count
    while low < high {
      let middle = (low + high) / 2
      if timings[middle].start <= seconds { low = middle + 1 } else { high = middle }
    }
    guard low > 0 else { return nil }
    let timing = timings[low - 1]
    guard seconds <= timing.end else { return nil }
    low = 0
    high = tokens.count
    while low < high {
      let middle = (low + high) / 2
      if tokens[middle].range.lowerBound <= timing.range.lowerBound {
        low = middle + 1
      } else {
        high = middle
      }
    }
    guard low > 0, tokens[low - 1].range.contains(timing.range.lowerBound) else { return nil }
    return tokens[low - 1].id
  }
}
