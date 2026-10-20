import Foundation

/// The released Ling tokenizer and base prompt layout. Tiny's runtime protocol
/// is named thinking_v1, but this checkpoint's prompt has no thinking prefix.
package struct MingTinyPrompt: Sendable {
  private let tokenizer: ByteLevelBPETokenizer
  private let added: [String: Int]
  private let addedPattern: NSRegularExpression
  private static let splitPattern =
    #"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"#

  package init(tokenizerData: Data) throws {
    struct Spec: Decodable {
      struct Added: Decodable {
        let id: Int
        let content: String
        let single_word, lstrip, rstrip, normalized: Bool
      }
      struct Normalizer: Decodable { let type: String }
      struct Pretokenizer: Decodable {
        struct Part: Decodable {
          struct Pattern: Decodable { let Regex: String }
          let type: String
          let pattern: Pattern?
          let behavior: String?
          let invert, add_prefix_space, trim_offsets, use_regex: Bool?
        }
        let type: String
        let pretokenizers: [Part]
      }
      struct Model: Decodable {
        let type: String
        let dropout: Double?
        let unk_token, continuing_subword_prefix, end_of_word_suffix: String?
        let byte_fallback, ignore_merges, fuse_unk: Bool
      }
      let normalizer: Normalizer
      let pre_tokenizer: Pretokenizer
      let added_tokens: [Added]
      let model: Model
    }
    let spec = try JSONDecoder().decode(Spec.self, from: tokenizerData)
    guard spec.normalizer.type == "NFC",
      spec.model.type == "BPE", spec.model.dropout == nil || spec.model.dropout == 0,
      spec.model.unk_token == nil, !spec.model.byte_fallback,
      !spec.model.ignore_merges, !spec.model.fuse_unk,
      spec.model.continuing_subword_prefix?.isEmpty != false,
      spec.model.end_of_word_suffix?.isEmpty != false,
      spec.pre_tokenizer.type == "Sequence", spec.pre_tokenizer.pretokenizers.count == 2
    else { throw TTSError.invalidRequest("Unsupported Ming Tiny tokenizer conventions") }
    let parts = spec.pre_tokenizer.pretokenizers
    guard parts[0].type == "Split", parts[0].pattern?.Regex == Self.splitPattern,
      parts[0].behavior == "Isolated", parts[0].invert == false,
      parts[1].type == "ByteLevel", parts[1].add_prefix_space == false,
      parts[1].trim_offsets == true, parts[1].use_regex == false,
      spec.added_tokens.allSatisfy({
        !$0.single_word && !$0.lstrip && !$0.rstrip && !$0.normalized
          && !$0.content.isEmpty && $0.content.allSatisfy(\.isASCII)
          && (0..<157184).contains($0.id)
      }),
      Set(spec.added_tokens.map(\.content)).count == spec.added_tokens.count,
      Set(spec.added_tokens.map(\.id)).count == spec.added_tokens.count
    else { throw TTSError.invalidRequest("Unsupported Ming Tiny token boundaries") }
    added = Dictionary(uniqueKeysWithValues: spec.added_tokens.map { ($0.content, $0.id) })
    for (token, expected) in [
      "<|role_end|>": 156895, "<role>": 157151, "</role>": 157152,
      "<audioPatch>": 157164, "<audio>": 157165, "</audio>": 157166,
      "<spk>": 157175, "</spk>": 157176,
    ] {
      guard added[token] == expected else {
        throw TTSError.invalidRequest("Ming Tiny token IDs do not match its trained prompt")
      }
    }
    tokenizer = try ByteLevelBPETokenizer(data: tokenizerData, pattern: Self.splitPattern)
    addedPattern = try NSRegularExpression(
      pattern: added.keys.sorted {
        $0.count == $1.count ? $0 < $1 : $0.count > $1.count
      }.map(NSRegularExpression.escapedPattern(for:)).joined(separator: "|"))
  }

  package func encode(_ text: String) throws -> [Int] {
    let string = text as NSString
    var cursor = 0
    var ids: [Int] = []
    for match in addedPattern.matches(in: text, range: NSRange(location: 0, length: string.length))
    {
      if match.range.location > cursor {
        ids += try tokenizer.encode(
          string.substring(with: NSRange(location: cursor, length: match.range.location - cursor)))
      }
      ids.append(added[string.substring(with: match.range)]!)
      cursor = NSMaxRange(match.range)
    }
    if cursor < string.length { ids += try tokenizer.encode(string.substring(from: cursor)) }
    return ids
  }

  package struct Input: Sendable {
    package let ids, speakerPositions: [Int]
    package let acousticStart: Int?
  }

  package func input(
    _ request: MingTinyResolvedTask, referenceFrames: Int
  ) throws -> Input {
    guard (0...4096).contains(referenceFrames),
      request.needsAcousticReference == (referenceFrames > 0),
      (request.referenceTranscript != nil) == (referenceFrames > 0)
    else { throw TTSError.invalidRequest("Ming Tiny transcript and acoustic reference must match") }
    let description =
      "<role>HUMAN</role>Please generate speech based on the following description.\n"
      + (request.includesTargetLanguage
        ? "Target language: \(try request.targetLanguage ?? Self.inferredLanguage(request.text)).\n"
        : "")
    var ids: [Int]
    var positions: [Int] = []
    if request.conditioning == .multipleSpeakers {
      ids = try encode(description)
      for speaker in 1...request.speakerCount {
        ids += try encode((speaker == 1 ? "" : "\n") + "  speaker_\(speaker):")
        ids.append(157175)
        positions.append(ids.count)
        ids += [157164, 157176]
      }
    } else {
      ids = try encode(description + "  speaker_1:")
      ids.append(157175)
      positions.append(ids.count)
      ids += [157164, 157176]
    }
    // Keep these encode calls separate: upstream does not merge BPE across
    // the reference/target boundary, even when neither side has whitespace.
    ids += try encode("\n Text input:\n")
    if let reference = request.referenceTranscript { ids += try encode(reference) }
    ids += try encode(request.text)
    ids += try encode("<role>ASSISTANT</role>")
    if let instruction = request.instruction {
      ids += try encode(instruction)
      ids.append(156895)
    }
    ids.append(157165)
    let acousticStart = referenceFrames > 0 ? ids.count : nil
    ids += repeatElement(157164, count: referenceFrames)
    return Input(ids: ids, speakerPositions: positions, acousticStart: acousticStart)
  }

  private static func inferredLanguage(_ text: String) throws -> String {
    var lexical = text
    for pattern in [
      #"(?im)^\s*speaker[_ ]?\d+\s*[:\uFF1A]\s*"#,
      #"\[[^\]\n]{1,128}\]|\([A-Za-z][A-Za-z _-]{0,127}\)"#,
    ] {
      let expression = try NSRegularExpression(pattern: pattern)
      lexical = expression.stringByReplacingMatches(
        in: lexical, range: NSRange(location: 0, length: (lexical as NSString).length),
        withTemplate: "")
    }
    return lexical.unicodeScalars.contains {
      (0x3400...0x4DBF).contains($0.value) || (0x4E00...0x9FFF).contains($0.value)
    } ? "Chinese" : "English"
  }
}
