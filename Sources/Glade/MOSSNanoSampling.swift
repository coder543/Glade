import Foundation

enum MOSSNanoSampling {
  struct Candidate {
    let id: Int
    let weight: Double
  }
  /// Native Nano keeps top-k threshold ties and the token crossing the
  /// nucleus threshold. A top-p of zero or one disables nucleus filtering.
  static func candidates(
    _ values: [Float], temperature: Float, topK: Int, topP: Float,
    repetitionPenalty: Float, seen: Set<Int>
  ) throws -> [Candidate] {
    guard !values.isEmpty, values.allSatisfy(\.isFinite), temperature.isFinite, temperature > 0,
      topK > 0, (0...1).contains(topP), repetitionPenalty.isFinite, repetitionPenalty > 0
    else {
      throw TTSError.invalidRequest("Invalid Nano sampling inputs")
    }
    let scores = values.enumerated().map { index, value -> Float in
      let adjusted =
        seen.contains(index)
        ? (value < 0 ? value * repetitionPenalty : value / repetitionPenalty) : value
      return adjusted / temperature
    }
    guard scores.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Nonfinite Nano logits")
    }
    let ranked = scores.indices.sorted {
      scores[$0] == scores[$1] ? $0 < $1 : scores[$0] > scores[$1]
    }
    let threshold = scores[ranked[min(topK, ranked.count) - 1]]
    let peak = scores[ranked[0]]
    var kept = ranked.filter { scores[$0] >= threshold }.map {
      Candidate(id: $0, weight: Double(expf(scores[$0] - peak)))
    }
    if topP > 0 && topP < 1 {
      let total = kept.reduce(0.0) { $0 + $1.weight }
      var cumulative = 0.0
      for index in kept.indices {
        cumulative += kept[index].weight / total
        if cumulative > Double(topP) {
          kept = Array(kept.prefix(index + 1))
          break
        }
      }
    }
    return kept
  }
}
