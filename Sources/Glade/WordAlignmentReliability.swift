import Foundation

/// A complete HMM path is insufficient evidence of reliable word boundaries.
/// Large changes under a wider acoustic search identify words needing another
/// timing source, while stable MFA words can be preserved.
struct STTUncertainWordAlignment: Error, LocalizedError, Sendable {
  let words: [STTWordTiming]
  let uncertainIndices: Set<Int>
  var errorDescription: String? {
    "MFA acoustic search produced unstable boundaries for \(uncertainIndices.count) words"
  }

  init?(narrow: [STTWordTiming], wide: [STTWordTiming]) throws {
    guard narrow.count == wide.count, narrow.map(\.text) == wide.map(\.text),
      (narrow + wide).allSatisfy({
        $0.startSeconds.isFinite && $0.endSeconds.isFinite
          && ($0.endSeconds * 100).isFinite
          && $0.startSeconds >= 0 && $0.endSeconds >= $0.startSeconds
      }),
      zip(narrow, narrow.dropFirst()).allSatisfy({ $0.endSeconds <= $1.startSeconds }),
      zip(wide, wide.dropFirst()).allSatisfy({ $0.endSeconds <= $1.startSeconds })
    else {
      throw GraniteError.invalidBundle("MFA acoustic searches returned inconsistent words")
    }
    // Ten 10ms frames is far beyond normal frame-level refinement. This is a
    // reliability check between acoustic searches, never a native-time clamp.
    let uncertain = Set(
      narrow.indices.filter {
        abs((narrow[$0].startSeconds * 100).rounded() - (wide[$0].startSeconds * 100).rounded())
          > 10
          || abs((narrow[$0].endSeconds * 100).rounded() - (wide[$0].endSeconds * 100).rounded())
            > 10
      })
    guard !uncertain.isEmpty else { return nil }
    words = wide
    uncertainIndices = uncertain
  }

  func merging(_ fallback: [STTWordTiming]?, duration: Double) -> [STTWordTiming] {
    guard let fallback, !fallback.isEmpty,
      fallback.allSatisfy({
        $0.startSeconds.isFinite && $0.endSeconds.isFinite
          && $0.startSeconds >= 0 && $0.endSeconds >= $0.startSeconds && $0.endSeconds <= duration
      }),
      zip(fallback, fallback.dropFirst()).allSatisfy({ $0.startSeconds <= $1.startSeconds })
    else { return [] }
    // Different tokenization cannot be merged by index. A complete backup
    // remains usable; returning only stable words would lose transcript text.
    guard Self.content(fallback) == Self.content(words) else { return [] }
    guard fallback.map(\.text) == words.map(\.text) else { return fallback }
    var replace = uncertainIndices
    var result = words
    var changed = true
    while changed {
      changed = false
      for index in result.indices {
        result[index] = replace.contains(index) ? fallback[index] : words[index]
      }
      for index in result.indices.dropFirst() {
        guard result[index - 1].endSeconds > result[index].startSeconds,
          replace.contains(index - 1) != replace.contains(index)
        else { continue }
        // Include an adjacent backup word if mixing timing sources would cross
        // their boundary. Existing overlap within a backup stays unchanged.
        changed = replace.insert(index - 1).inserted || changed
        changed = replace.insert(index).inserted || changed
      }
    }
    return result
  }

  func resolving(_ native: [STTWordTiming]?, duration: Double) -> [STTWordTiming] {
    let merged = merging(native, duration: duration)
    if !merged.isEmpty { return merged }
    guard duration.isFinite, duration > 0, words.allSatisfy({ $0.endSeconds <= duration }) else {
      return []
    }
    // Preserve all source words and stable MFA boundaries. Only disputed
    // boundaries remain estimates, which speaker projection must not trust.
    return words.enumerated().map { index, word in
      STTWordTiming(
        text: word.text, startSeconds: word.startSeconds, endSeconds: word.endSeconds,
        isEstimated: uncertainIndices.contains(index) ? true : word.isEstimated)
    }
  }

  private static func content(_ words: [STTWordTiming]) -> String {
    words.map(\.text).joined(separator: " ").precomposedStringWithCanonicalMapping
      .split(whereSeparator: \.isWhitespace).joined(separator: " ")
  }
}
