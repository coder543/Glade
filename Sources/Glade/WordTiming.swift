import Foundation

/// Model-derived acoustic timing, relative to the beginning of the input chunk.
/// Parakeet TDT and TurboCTC derive these from decoder frames; Qwen's dedicated
/// forced aligner predicts timestamp classes and applies monotonic repair.
/// Resolution and accuracy depend on the model that produced the timing.
public struct STTWordTiming: Sendable, Codable, Equatable {
  public let text: String
  public let startSeconds: Double
  public let endSeconds: Double
  /// True when acoustic search could not establish a reliable boundary.
  /// Clients should avoid projecting these estimates onto speaker activity.
  public let isEstimated: Bool?
  public init(text: String, startSeconds: Double, endSeconds: Double, isEstimated: Bool? = nil) {
    self.text = text
    self.startSeconds = startSeconds
    self.endSeconds = endSeconds
    self.isEstimated = isEstimated
  }
  public func shifted(by offset: Double) -> Self {
    Self(
      text: text, startSeconds: startSeconds + offset, endSeconds: endSeconds + offset,
      isEstimated: isEstimated)
  }

  /// Matches timed words to successive fragments of transcript text:
  /// each fragment spans from the previous match (or the start) through
  /// its word, so leading separators stay with the following word.
  /// Returns nil unless every word is found in order with only
  /// whitespace between matches and after the last word.
  public static func fragments(
    in text: String, words: [STTWordTiming]
  ) -> [STTWordFragment]? {
    guard !words.isEmpty else { return nil }
    var cursor = text.startIndex
    var result: [STTWordFragment] = []
    for word in words {
      guard let match = text.range(of: word.text, range: cursor..<text.endIndex),
        text[cursor..<match.lowerBound].allSatisfy(\.isWhitespace)
      else { return nil }
      result.append(
        STTWordFragment(
          text: String(text[cursor..<match.upperBound]),
          range: NSRange(cursor..<match.upperBound, in: text), timing: word))
      cursor = match.upperBound
    }
    guard text[cursor...].allSatisfy(\.isWhitespace) else { return nil }
    return result
  }
}

/// One timed word's slice of transcript text, including its leading
/// separator whitespace. See `STTWordTiming.fragments(in:words:)`.
public struct STTWordFragment: Sendable, Equatable {
  public let text: String
  public let range: NSRange
  public let timing: STTWordTiming
}

public struct STTTokenTiming: Sendable, Codable, Equatable {
  public let tokenID: Int
  public let startSeconds: Double
  public let endSeconds: Double
  public init(tokenID: Int, startSeconds: Double, endSeconds: Double) {
    self.tokenID = tokenID
    self.startSeconds = startSeconds
    self.endSeconds = endSeconds
  }
}

enum STTWordAlignment {
  /// Streaming word timings for Nemotron-style frame/ID streams: nil
  /// unless timings were requested, every ID is in vocabulary, and both
  /// tokenization and piece assembly succeed (best-effort by design).
  static func streamingWordTimings(
    ids: [Int], frames: [Int], vocabulary: [[UInt8]], policy: STTWordTimingPolicy,
    audioSeconds: Double
  ) -> [STTWordTiming]? {
    guard policy != .notRequested, ids.allSatisfy({ vocabulary.indices.contains($0) }),
      let tokens = try? tokens(
        ids: ids, starts: frames, ends: frames.map { $0 + 1 },
        frameSeconds: 0.08, audioSeconds: audioSeconds)
    else { return nil }
    return try? words(pieces: ids.map { vocabulary[$0] }, timings: tokens)
  }

  static func tokens(
    ids: [Int], starts: [Int], ends: [Int], frameSeconds: Double,
    audioSeconds: Double
  ) throws -> [STTTokenTiming] {
    guard ids.count == starts.count, ids.count == ends.count,
      audioSeconds.isFinite, audioSeconds >= 0, frameSeconds.isFinite, frameSeconds > 0,
      zip(starts, ends).allSatisfy({ $0 >= 0 && $1 >= $0 }),
      zip(starts, starts.dropFirst()).allSatisfy({ $0 <= $1 })
    else {
      throw STTError.stageFailed("word alignment", "invalid acoustic token alignment")
    }
    return ids.indices.map { i in
      .init(
        tokenID: ids[i], startSeconds: min(audioSeconds, Double(starts[i]) * frameSeconds),
        endSeconds: min(audioSeconds, Double(ends[i]) * frameSeconds))
    }
  }

  /// Join token bytes before decoding Unicode: a BPE token may contain only
  /// part of a UTF-8 scalar. Never invent offsets for malformed UTF-8.
  static func words(
    pieces: [[UInt8]], timings: [STTTokenTiming],
    refineTDTPunctuation: Bool = false
  ) throws -> [STTWordTiming]? {
    guard pieces.count == timings.count else {
      throw STTError.stageFailed("word alignment", "token alignment count mismatch")
    }
    var spans = timings
    if refineTDTPunctuation {
      // NeMo's TDT timestamp refinement attaches a standalone punctuation
      // token to the preceding token end, even if emitted after a pause.
      for i in pieces.indices.dropFirst() {
        guard let text = String(bytes: pieces[i], encoding: .utf8) else { continue }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty,
          trimmed.unicodeScalars.allSatisfy({ CharacterSet.punctuationCharacters.contains($0) })
        {
          spans[i] = .init(
            tokenID: spans[i].tokenID, startSeconds: spans[i - 1].endSeconds,
            endSeconds: spans[i - 1].endSeconds)
        }
      }
    }
    var bytes: [UInt8] = []
    var owners: [Int] = []
    for i in pieces.indices {
      bytes.append(contentsOf: pieces[i])
      owners.append(contentsOf: repeatElement(i, count: pieces[i].count))
    }
    guard let text = String(bytes: bytes, encoding: .utf8) else { return nil }
    var result: [STTWordTiming] = []
    var word = ""
    var start = Double.infinity
    var end = 0.0
    var offset = 0
    func flush() {
      if !word.isEmpty { result.append(.init(text: word, startSeconds: start, endSeconds: end)) }
      word = ""
      start = .infinity
      end = 0
    }
    for scalar in text.unicodeScalars {
      let count = scalar.utf8.count
      if scalar.properties.isWhitespace {
        flush()
      } else {
        word.unicodeScalars.append(scalar)
        for byte in offset..<(offset + count) {
          let span = spans[owners[byte]]
          start = min(start, span.startSeconds)
          end = max(end, span.endSeconds)
        }
      }
      offset += count
    }
    flush()
    return result
  }
}
