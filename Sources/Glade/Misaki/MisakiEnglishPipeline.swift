import Foundation

/// A direct implementation of Misaki's English G2P pipeline. Tokenization and
/// Penn tags come from the original spaCy model; lexical and neural stages use
/// their original data. No sentence-specific pronunciation patches are applied.
struct MisakiEnglishPipeline: Sendable {
  struct Configuration: Decodable {
    struct BART: Decodable { let grapheme_chars, phoneme_chars: String }
    let format: String
    let tokenizer: MisakiTokenizer.Configuration
    let pos_labels: [String]
    let hash_seeds: [UInt64]
    let bart: BART
  }
  let tokenizer: MisakiTokenizer
  let tagger: MisakiPOSTagger
  let lexicon: MisakiEnglishLexicon
  enum PronunciationFallback: Sendable {
    case american(MisakiFallback)
    case british(MisakiByT5)
    func generate(_ word: String, diagnostic: ((String, [Float]) -> Void)? = nil) throws -> (
      phonemes: String, ids: [Int]
    ) {
      switch self {
      case .american(let model): return try model.generate(word, diagnostic: diagnostic)
      case .british(let model):
        let result = try model.generate(word, language: "eng-uk", diagnostic: diagnostic)
        return (MisakiMultilingual.canonicalize(result.phonemes), result.ids)
      }
    }
  }
  let fallback: PronunciationFallback
  private static let punctuationTags = Set([
    ".", ",", "-LRB-", "-RRB-", "``", "\"\"", "''", ":", "$", "#", "NFP",
  ])
  private static let punctuation = Set(";:,.!?—…\"“”")
  private static let junk = Set("',-._‘’/")
  private let subtokens: NSRegularExpression
  private let links: NSRegularExpression
  init(directory: URL, british: Bool = false) throws {
    let config = try JSONDecoder().decode(
      Configuration.self, from: Data(contentsOf: directory.appending(path: "metadata.json")))
    guard config.format == "misaki-v1" else {
      throw TTSError.invalidRequest("Unsupported Misaki frontend")
    }
    let weights = try MisakiTensors(directory: directory)
    tokenizer = try MisakiTokenizer(configuration: config.tokenizer)
    tagger = try MisakiPOSTagger(
      tensors: weights, labels: config.pos_labels, seeds: config.hash_seeds)
    lexicon = try MisakiEnglishLexicon(directory: directory, british: british)
    fallback =
      try british
      ? .british(MisakiByT5(directory: directory.appending(path: "multilingual")))
      : .american(
        MisakiFallback(
          tensors: weights, graphemes: config.bart.grapheme_chars,
          phonemes: config.bart.phoneme_chars))
    subtokens = try NSRegularExpression(
      pattern:
        #"^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[^-_\p{L}'‘’\d]|['‘’]+$"#
    )
    links = try NSRegularExpression(pattern: #"\[([^\]]+)\]\(([^\)]*)\)"#)
  }
  private struct Feature {
    let range: NSRange
    let value: String
  }
  private struct Group {
    var tokens: [MisakiToken]
    let joined: Bool
  }
  func phonemize(_ input: String) throws -> (
    phonemes: String, tokens: [MisakiToken], sourceRangesUTF16: [Range<Int>]
  ) {
    let (text, features, sourceBoundaries) = preprocess(input)
    var tokens = tokenizer.tokenize(text)
    let tags = tagger.tag(tokens, tokenizer: tokenizer)
    for i in tokens.indices {
      tokens[i].tag = tags[i]
      for feature in features
      where NSIntersectionRange(
        feature.range, NSRange(location: tokens[i].startUTF16, length: tokens[i].text.utf16.count)
      ).length > 0 {
        if let stress = Double(feature.value) {
          tokens[i].stress = stress
        } else if feature.value.hasPrefix("/") {
          let head = tokens[i].startUTF16 <= feature.range.location
          tokens[i].isHead = head
          tokens[i].phonemes = head ? String(feature.value.dropFirst()) : ""
          tokens[i].rating = 5
        } else if feature.value.hasPrefix("#") {
          tokens[i].numberFlags = String(feature.value.dropFirst())
        }
      }
    }
    var folded: [MisakiToken] = []
    for token in tokens {
      if !token.isHead, !folded.isEmpty {
        folded.append(merge([folded.removeLast(), token]))
      } else {
        folded.append(token)
      }
    }
    var groups = retokenize(folded)
    var context = MisakiContext()
    for i in groups.indices.reversed() {
      if !groups[i].joined {
        var token = groups[i].tokens[0]
        if token.phonemes == nil {
          let result = lexicon.transcribe(token, context: context)
          token.phonemes = result.0
          token.rating = result.1
        }
        if token.phonemes == nil {
          token.phonemes = try fallback.generate(token.text).phonemes
          token.rating = 1
        }
        context = tokenContext(context, phonemes: token.phonemes, token: token)
        groups[i].tokens[0] = token
        continue
      }
      var group = groups[i].tokens
      var left = 0
      var right = group.count
      var needsFallback = false
      while left < right {
        let range = left..<right
        let combined =
          group[range].contains(where: { $0.alias != nil || $0.phonemes != nil })
          ? nil : merge(Array(group[range]))
        let result = combined.map { lexicon.transcribe($0, context: context) } ?? (nil, nil)
        if let sound = result.0, let combined {
          group[left].phonemes = sound
          group[left].rating = result.1
          for index in (left + 1)..<right {
            group[index].phonemes = ""
            group[index].rating = result.1
          }
          context = tokenContext(context, phonemes: sound, token: combined)
          right = left
          left = 0
        } else if left + 1 < right {
          left += 1
        } else {
          right -= 1
          if group[right].phonemes == nil {
            if group[right].text.allSatisfy({ Self.junk.contains($0) }) {
              group[right].phonemes = ""
              group[right].rating = 3
            } else {
              needsFallback = true
              break
            }
          }
          left = 0
        }
      }
      if needsFallback {
        let token = merge(group)
        group[0].phonemes = try fallback.generate(token.text).phonemes
        group[0].rating = 1
        for j in 1..<group.count {
          group[j].phonemes = ""
          group[j].rating = 1
        }
      } else {
        resolve(&group)
      }
      groups[i].tokens = group
    }
    tokens = groups.map { $0.joined ? merge($0.tokens) : $0.tokens[0] }
    // Kokoro v1 uses Misaki's original phone alphabet convention.
    for i in tokens.indices {
      tokens[i].phonemes = tokens[i].phonemes?.replacingOccurrences(of: "ɾ", with: "T")
        .replacingOccurrences(of: "ʔ", with: "t")
    }
    let ranges = tokens.map { token in
      let start = sourceBoundaries[token.startUTF16]
      let end = sourceBoundaries[token.startUTF16 + token.text.utf16.count]
      return start..<end
    }
    return (tokens.map { ($0.phonemes ?? "") + $0.whitespace }.joined(), tokens, ranges)
  }
  private func preprocess(_ input: String) -> (String, [Feature], [Int]) {
    let text = String(input.drop(while: { $0.isWhitespace }))
    let string = text as NSString
    var output = ""
    var features: [Feature] = []
    let leading = input.utf16.count - text.utf16.count
    var sourceBoundaries = [leading]
    func appendOriginal(_ range: NSRange) {
      output += string.substring(with: range)
      for offset in 0..<range.length {
        sourceBoundaries.append(leading + range.location + offset + 1)
      }
    }
    var position = 0
    for match in links.matches(in: text, range: NSRange(location: 0, length: string.length)) {
      appendOriginal(NSRange(location: position, length: match.range.location - position))
      let spoken = string.substring(with: match.range(at: 1))
      let raw = string.substring(with: match.range(at: 2))
      let start = output.utf16.count
      output += spoken
      // The first/last spoken boundaries retain the entire source annotation.
      // Interior boundaries refer to its visible word, without lexical changes.
      for offset in 1...spoken.utf16.count {
        sourceBoundaries.append(
          leading
            + (offset == spoken.utf16.count
              ? NSMaxRange(match.range) : match.range(at: 1).location + offset))
      }
      let value: String?
      if let integer = Int(raw) {
        value = String(integer)
      } else if ["0.5", "+0.5", "-0.5"].contains(raw) {
        value = raw
      } else if raw.count > 1, ["/", "#"].contains(raw.prefix(1)), raw.first == raw.last {
        var reduced = raw
        while reduced.count > 1 && reduced.last == raw.first { reduced.removeLast() }
        value = reduced
      } else {
        value = nil
      }
      if let value {
        features.append(
          Feature(range: NSRange(location: start, length: spoken.utf16.count), value: value))
      }
      position = NSMaxRange(match.range)
    }
    appendOriginal(NSRange(location: position, length: string.length - position))
    return (output, features, sourceBoundaries)
  }
  private func retokenize(_ tokens: [MisakiToken]) -> [Group] {
    var groups: [Group] = []
    var currency: String?
    for (i, token) in tokens.enumerated() {
      var pieces: [MisakiToken]
      if token.alias != nil || token.phonemes != nil {
        pieces = [token]
      } else {
        let string = token.text as NSString
        pieces = subtokens.matches(
          in: token.text, range: NSRange(location: 0, length: string.length)
        ).map { match in
          var part = token
          part.text = string.substring(with: match.range)
          part.whitespace = ""
          part.startUTF16 += match.range.location
          part.isHead = true
          part.prespace = false
          return part
        }
      }
      guard !pieces.isEmpty else { continue }
      pieces[pieces.count - 1].whitespace = token.whitespace
      for j in pieces.indices {
        var part = pieces[j]
        if part.alias != nil || part.phonemes != nil {
        } else if part.tag == "$", MisakiEnglishLexicon.currencies[part.text] != nil {
          currency = part.text
          part.phonemes = ""
          part.rating = 4
        } else if part.tag == ":", ["-", "–"].contains(part.text) {
          part.phonemes = "—"
          part.rating = 3
        } else if Self.punctuationTags.contains(part.tag),
          !part.text.allSatisfy({ $0.isASCII && $0.isLetter })
        {
          let explicit = ["-LRB-": "(", "-RRB-": ")", "``": "“", "\"\"": "”", "''": "”"]
          part.phonemes =
            explicit[part.tag] ?? String(part.text.filter { Self.punctuation.contains($0) })
          part.rating = 4
        } else if currency != nil {
          if part.tag != "CD" {
            currency = nil
          } else if j + 1 == pieces.count && (i + 1 == tokens.count || tokens[i + 1].tag != "CD") {
            part.currency = currency
          }
        } else if j > 0, j < pieces.count - 1, part.text == "2",
          pieces[j - 1].text.last?.isLetter == true, pieces[j + 1].text.first?.isLetter == true
        {
          part.alias = "to"
        }
        if part.alias != nil || part.phonemes != nil {
          groups.append(Group(tokens: [part], joined: false))
        } else if let last = groups.last, last.joined, last.tokens.last?.whitespace.isEmpty == true
        {
          part.isHead = false
          groups[groups.count - 1].tokens.append(part)
        } else {
          groups.append(Group(tokens: [part], joined: part.whitespace.isEmpty))
        }
      }
    }
    return groups.map { Group(tokens: $0.tokens, joined: $0.joined && $0.tokens.count > 1) }
  }
  private func merge(_ tokens: [MisakiToken]) -> MisakiToken {
    precondition(!tokens.isEmpty)
    let text = tokens.dropLast().map { $0.text + $0.whitespace }.joined() + tokens.last!.text
    let stress = Set(tokens.compactMap(\.stress))
    let selected = tokens.enumerated().max { left, right in
      func score(_ text: String) -> Int {
        text.reduce(0) { $0 + (String($1) == String($1).lowercased() ? 1 : 2) }
      }
      // Python max keeps the first element on ties.
      return score(left.element.text) < score(right.element.text)
    }!.element
    var result = MisakiToken(
      text: text, tag: selected.tag, whitespace: tokens.last!.whitespace,
      startUTF16: tokens[0].startUTF16)
    result.isHead = tokens[0].isHead
    result.stress = stress.count == 1 ? stress.first : nil
    result.currency = tokens.compactMap(\.currency).max()
    result.numberFlags = String(Set(tokens.flatMap { Array($0.numberFlags) }).sorted())
    result.prespace = tokens[0].prespace
    if tokens.allSatisfy({ $0.rating != nil }) { result.rating = tokens.compactMap(\.rating).min() }
    var sound = ""
    for token in tokens {
      if token.prespace, !sound.isEmpty, sound.last?.isWhitespace == false,
        token.phonemes?.isEmpty == false
      {
        sound += " "
      }
      sound += token.phonemes ?? ""
    }
    result.phonemes = tokens.allSatisfy({ $0.phonemes != nil }) ? sound : nil
    return result
  }
  private func tokenContext(_ previous: MisakiContext, phonemes: String?, token: MisakiToken)
    -> MisakiContext
  {
    var vowel = previous.futureVowel
    if let phonemes {
      for char in phonemes {
        if MisakiEnglishLexicon.nonQuotePunctuation.contains(char) {
          vowel = nil
          break
        }
        if MisakiEnglishLexicon.vowels.contains(char) {
          vowel = true
          break
        }
        if MisakiEnglishLexicon.consonants.contains(char) {
          vowel = false
          break
        }
      }
    }
    return MisakiContext(
      futureVowel: vowel,
      futureTo: ["to", "To"].contains(token.text)
        || token.text == "TO" && ["TO", "IN"].contains(token.tag))
  }
  private func resolve(_ tokens: inout [MisakiToken]) {
    let text = tokens.dropLast().map { $0.text + $0.whitespace }.joined() + tokens.last!.text
    let categories = Set(
      text.filter { !Self.junk.contains($0) }.map {
        $0.isLetter ? 0 : $0.isASCII && $0.isNumber ? 1 : 2
      })
    let prespace = text.contains(" ") || text.contains("/") || categories.count > 1
    for i in tokens.indices {
      if tokens[i].phonemes == nil {
        if i == tokens.count - 1,
          tokens[i].text.allSatisfy({ MisakiEnglishLexicon.nonQuotePunctuation.contains($0) })
        {
          tokens[i].phonemes = tokens[i].text
          tokens[i].rating = 3
        } else if tokens[i].text.allSatisfy({ Self.junk.contains($0) }) {
          tokens[i].phonemes = ""
          tokens[i].rating = 3
        }
      } else if i > 0 {
        tokens[i].prespace = prespace
      }
    }
    guard !prespace else { return }
    var candidates = tokens.indices.filter { tokens[$0].phonemes?.isEmpty == false }
    if candidates.count == 2, tokens[candidates[0]].text.count == 1 {
      let index = candidates[1]
      tokens[index].phonemes = MisakiEnglishLexicon.stress(tokens[index].phonemes, -0.5)
      return
    }
    guard candidates.count >= 2,
      candidates.filter({ tokens[$0].phonemes?.contains("ˈ") == true }).count
        > (candidates.count + 1) / 2
    else { return }
    func key(_ index: Int) -> (Int, Int, Int) {
      let sound = tokens[index].phonemes!
      return (
        sound.contains("ˈ") ? 1 : 0, sound.reduce(0) { $0 + ("AIOQWYʤʧ".contains($1) ? 2 : 1) },
        index
      )
    }
    candidates.sort { key($0) < key($1) }
    for index in candidates.prefix(candidates.count / 2) {
      tokens[index].phonemes = MisakiEnglishLexicon.stress(tokens[index].phonemes, -0.5)
    }
  }
}
