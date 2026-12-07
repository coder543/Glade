import Foundation

struct CohereTimingScores: Sendable {
  let ctc, boundaries: [Float16]
  let frames, melFrames: Int
}

struct CohereWordAligner: Sendable {
  let config: CohereModelBundle.TimingConfiguration
  private let transcript: CohereBPETokenizer
  private let alignment: CohereBPETokenizer

  init(directory: URL, config: CohereModelBundle.TimingConfiguration) throws {
    self.config = config
    transcript = try CohereBPETokenizer(directory.appendingPathComponent("tokenizer.json"))
    alignment = try CohereBPETokenizer(directory.appendingPathComponent("alignment-tokenizer.json"))
  }

  func align(text: String, language: String, scores: CohereTimingScores, duration: Double)
    -> [STTWordTiming]?
  {
    let words: [String]
    do {
      let normalized = try transcript.normalized(text)
      let script = text.unicodeScalars.filter { CharacterSet.letters.contains($0) }
      let autoCJK =
        language == "auto" && !script.isEmpty
        && script.filter { Self.isCJK(Int($0.value)) }.count * 2 > script.count
      if language == "ja" || language == "zh" || autoCJK {
        words = transcript.pieces(normalized).map { CohereText.decode([$0]) }
      } else {
        words = normalized.split(whereSeparator: { $0.isWhitespace || $0 == "▁" })
          .map(String.init)
      }
      let tokens = try words.map { word in
        let folded = word.precomposedStringWithCompatibilityMapping
          .folding(options: [.caseInsensitive], locale: Locale(identifier: "en_US_POSIX"))
        let normalized = try alignment.normalized(folded)
        return alignment.pieces(normalized).flatMap(alignment.ids).filter { $0 != config.blank }
      }
      return timed(words: words, labels: tokens, scores: scores, duration: duration)
    } catch {
      return nil
    }
  }

  private static func isCJK(_ scalar: Int) -> Bool {
    (0x3040...0x30ff).contains(scalar) || (0x31f0...0x31ff).contains(scalar)
      || (0x3400...0x9fff).contains(scalar) || (0xf900...0xfaff).contains(scalar)
      || (0xff66...0xff9f).contains(scalar) || (0x20000...0x2fa1f).contains(scalar)
  }

  private func timed(words: [String], labels: [[Int]], scores: CohereTimingScores, duration: Double)
    -> [STTWordTiming]?
  {
    let targets = labels.flatMap { $0 }
    if targets.isEmpty { return [] }
    guard scores.frames > 0, scores.melFrames > 0,
      scores.ctc.count == scores.frames * config.classes,
      scores.boundaries.count == 2 * scores.melFrames,
      targets.allSatisfy({ (0..<config.classes).contains($0) && $0 != config.blank })
    else { return nil }
    let repeats = zip(targets, targets.dropFirst()).filter(==).count
    let required = targets.count + repeats
    let split = required > scores.frames ? 2 : 1
    guard required <= scores.frames * split,
      let spans = Self.search(
        targets: targets, blank: config.blank, scores: scores.ctc, frames: scores.frames,
        split: split)
    else { return nil }
    var cursor = 0
    var anchors: [Int] = []
    var timedWords: [String] = []
    for (word, labels) in zip(words, labels) where !labels.isEmpty {
      let step = 8 / split
      anchors.append(spans[cursor].lowerBound * step)
      cursor += labels.count
      anchors.append(spans[cursor - 1].upperBound * step)
      timedWords.append(word)
    }
    let boundaries = refine(anchors, scores: scores) ?? anchors
    return timedWords.enumerated().map { i, word in
      func time(_ frame: Int) -> Double {
        min(duration, Double(min(scores.melFrames, frame)) * 0.01)
      }
      return .init(
        text: word, startSeconds: time(boundaries[i * 2]),
        endSeconds: time(boundaries[i * 2 + 1]))
    }
  }

  /// CTC states alternate blank and label. A two-state jump bypasses the
  /// intervening blank only when the two labels differ.
  static func search(targets: [Int], blank: Int, scores: [Float16], frames: Int, split: Int)
    -> [Range<Int>]?
  {
    let states = targets.count * 2 + 1
    let labels = (0..<states).map { $0.isMultiple(of: 2) ? blank : targets[$0 / 2] }
    let time = frames * split
    var history = [UInt8](repeating: 0, count: time * states)
    var previous = [Float](repeating: -.infinity, count: states)
    var next = previous
    previous[0] = 0
    for t in 0..<time {
      for state in 0..<states {
        var score = previous[state]
        var jump: UInt8 = 0
        if state > 0 && previous[state - 1] > score {
          score = previous[state - 1]
          jump = 1
        }
        if state > 1 && labels[state] != blank && labels[state] != labels[state - 2]
          && previous[state - 2] > score
        {
          score = previous[state - 2]
          jump = 2
        }
        next[state] = score + Float(scores[labels[state] * frames + t / split])
        history[t * states + state] = jump
      }
      swap(&previous, &next)
    }
    var state = previous[states - 1] > previous[states - 2] ? states - 1 : states - 2
    guard previous[state].isFinite else { return nil }
    var starts = [Int](repeating: -1, count: targets.count)
    var ends = starts
    for t in (0..<time).reversed() {
      if !state.isMultiple(of: 2) {
        let index = state / 2
        if ends[index] == -1 { ends[index] = t + 1 }
        starts[index] = t
      }
      state -= Int(history[t * states + state])
    }
    guard starts.allSatisfy({ $0 >= 0 }) else { return nil }
    return zip(starts, ends).map { $0..<$1 }
  }

  private func refine(_ anchors: [Int], scores: CohereTimingScores) -> [Int]? {
    var priorLow = 0
    var priorValues: [Float] = []
    var history: [(low: Int, origins: [Int])] = []
    for (i, anchor) in anchors.enumerated() {
      let end = !i.isMultiple(of: 2)
      let low = max(0, anchor - config.window)
      let high = min(scores.melFrames, anchor + config.window)
      guard low <= high else { return nil }
      var origins: [Int] = []
      var values: [Float] = []
      var cursor = 0
      var best = -Float.infinity
      var bestPosition = 0
      let spacing = end ? config.minimum_duration : 0
      for position in low...high {
        while cursor < priorValues.count && cursor + priorLow <= position - spacing {
          if priorValues[cursor] >= best {
            best = priorValues[cursor]
            bestPosition = cursor + priorLow
          }
          cursor += 1
        }
        let frame = min(position, scores.melFrames - 1)
        let logit = Float(scores.boundaries[(end ? scores.melFrames : 0) + frame])
        let boundary = -max(0, -logit) - log1pf(expf(-abs(logit)))
        values.append(
          boundary - config.penalty * Float(abs(position - anchor)) + (i == 0 ? 0 : best))
        origins.append(bestPosition)
      }
      priorLow = low
      priorValues = values
      history.append((low, origins))
    }
    guard let best = priorValues.max(), best.isFinite,
      let index = priorValues.firstIndex(of: best)
    else { return nil }
    var position = priorLow + index
    var path: [Int] = []
    for row in history.reversed() {
      path.append(position)
      position = row.origins[position - row.low]
    }
    return path.reversed()
  }
}

private struct CohereBPETokenizer: Sendable {
  private struct Spec: Decodable {
    struct Model: Decodable {
      let vocab: [String: Int]
      let merges: [[String]]
      let unk_token: String
      let byte_fallback: Bool
    }
    struct Normalizer: Decodable {
      struct Operation: Decodable {
        let type: String
        let precompiled_charsmap: Data?
      }
      let normalizers: [Operation]
    }
    let model: Model
    let normalizer: Normalizer
  }

  private let vocabulary: [String: Int]
  private let ranks: [String: [String: Int]]
  private let map: SentencePieceNormalizationMap
  private let isAlignment: Bool
  private let unknown: Int
  private static let regexes = [
    #"[\s\x{1C}-\x{1F}]+"#,
    #"(?<=[\p{Nd}\p{No}])\x{066B}(?=[\p{Nd}\p{No}])"#,
    #"[[\p{C}\p{P}\p{S}]&&[^.]]|\.(?![\p{Nd}\p{No}])|(?<![\p{Nd}\p{No}])\."#,
  ].map { try! NSRegularExpression(pattern: $0) }

  init(_ url: URL) throws {
    let spec = try JSONDecoder().decode(Spec.self, from: Data(contentsOf: url))
    let operations = spec.normalizer.normalizers
    let main = ["Precompiled", "Prepend", "Replace"]
    let alignment = ["Replace", "Replace", "Replace", "Strip"] + main
    let kinds = operations.map(\.type)
    guard kinds == main || kinds == alignment, spec.model.byte_fallback,
      let data = operations.first(where: { $0.type == "Precompiled" })?.precompiled_charsmap,
      let unknown = spec.model.vocab[spec.model.unk_token],
      spec.model.merges.allSatisfy({ $0.count == 2 })
    else { throw GraniteError.invalidBundle("invalid Cohere alignment tokenizer") }
    isAlignment = kinds == alignment
    map = try SentencePieceNormalizationMap(data: data)
    vocabulary = spec.model.vocab
    self.unknown = unknown
    var ranks: [String: [String: Int]] = [:]
    for (index, pair) in spec.model.merges.enumerated() {
      ranks[pair[0], default: [:]][pair[1]] = index
    }
    self.ranks = ranks
  }

  func normalized(_ text: String) throws -> String {
    var value = text
    if isAlignment {
      for (regex, replacement) in zip(Self.regexes, [" ", ".", ""]) {
        value = regex.stringByReplacingMatches(
          in: value, range: NSRange(value.startIndex..., in: value), withTemplate: replacement)
      }
      value = value.trimmingCharacters(in: .whitespacesAndNewlines)
    }
    return "▁" + (try map.apply(value)).replacingOccurrences(of: " ", with: "▁")
  }

  func pieces(_ input: String) -> [String] {
    var symbols = input.unicodeScalars.map(String.init)
    while symbols.count >= 2 {
      var bestRank = Int.max
      var bestIndex: Int?
      for i in 0..<(symbols.count - 1) {
        if let rank = ranks[symbols[i]]?[symbols[i + 1]], rank < bestRank {
          bestRank = rank
          bestIndex = i
        }
      }
      guard let index = bestIndex else { break }
      symbols[index].append(symbols.remove(at: index + 1))
    }
    return symbols
  }

  func ids(_ piece: String) -> [Int] {
    if let id = vocabulary[piece] { return [id] }
    return piece.utf8.map { vocabulary[String(format: "<0x%02X>", $0)] ?? unknown }
  }
}
