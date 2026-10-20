import Foundation

/// The task-specific controls supported by the dense Ming checkpoint.
/// Voice design, dialect, emotion and attribute control are distinct tasks.
public enum MingTTSTask: Sendable, Equatable {
  case speech
  case voice(String)
  case emotion(Emotion)
  case dialect(Dialect)
  case attributes(speed: Speed?, pitch: Level?, volume: Level?)
  case voiceDesign(String)
  case instruction(String)

  public enum Emotion: String, Sendable, CaseIterable {
    case happy = "高兴", sad = "悲伤", angry = "愤怒", fearful = "恐惧"
    case disgusted = "厌恶", surprised = "惊讶", neutral = "中性"
  }
  public enum Dialect: String, Sendable, CaseIterable {
    case sichuanese = "chuanyu dialect", cantonese
  }
  public enum Speed: String, Sendable, CaseIterable {
    case slow = "慢速", medium = "中速", fast = "快速"
  }
  public enum Level: String, Sendable, CaseIterable {
    case low = "低", medium = "中", high = "高"
  }

  var usesZeroSpeakerByDefault: Bool {
    switch self {
    case .voice, .voiceDesign, .instruction: true
    default: false
    }
  }

  func resolving(voice: String?) throws -> Self {
    guard let voice else { return self }
    switch self {
    case .speech, .voice: return .voice(voice)
    default:
      throw TTSError.invalidRequest("Choose a Ming control task or a built-in voice")
    }
  }

  var isWholeUtterance: Bool {
    switch self {
    case .voiceDesign, .instruction: true
    default: false
    }
  }
  func caption() throws -> String? {
    var fields = [String: String]()
    var english = false
    switch self {
    case .speech: return nil
    case .instruction(let text):
      let result = text.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !result.isEmpty else { throw TTSError.invalidRequest("Supply a Ming instruction") }
      return result
    case .voice(let voice): fields["IP"] = voice
    case .emotion(let emotion): fields["情感"] = emotion.rawValue
    case .dialect(let dialect):
      english = true
      fields["dialect"] = dialect.rawValue
    case .attributes(let speed, let pitch, let volume):
      guard speed != nil || pitch != nil || volume != nil else {
        throw TTSError.invalidRequest("Supply at least one Ming speech attribute")
      }
      fields["语速"] = speed?.rawValue
      fields["基频"] = pitch?.rawValue
      fields["音量"] = volume?.rawValue
    case .voiceDesign(let description):
      guard !description.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
        throw TTSError.invalidRequest("Supply a Ming voice description")
      }
      fields["风格"] = description
    }
    func quoted(_ value: String) throws -> String {
      String(
        decoding: try JSONSerialization.data(
          withJSONObject: value, options: [.fragmentsAllowed, .withoutEscapingSlashes]),
        as: UTF8.self)
    }
    let ordered =
      english
      ? ["id", "speaker", "dialect", "style", "speed", "pitch", "volume", "emotion"]
      : ["序号", "说话人", "方言", "风格", "语速", "基频", "音量", "情感"]
    var entries = try ordered.enumerated().map { index, key in
      let value =
        index == 0 ? "1" : index == 1 ? "\"speaker_1\"" : try fields[key].map(quoted) ?? "null"
      return try quoted(key) + ": " + value
    }
    entries.append(
      "\"BGM\": {\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}"
    )
    entries.append(english ? "\"ip\": null" : "\"IP\": " + (try fields["IP"].map(quoted) ?? "null"))
    return "{\"audio_sequence\": [{" + entries.joined(separator: ", ") + "}]}"
  }
}

struct MingTTSPrompt: Sendable {
  private let tokenizer: ByteLevelBPETokenizer
  private let added: [String: Int]
  private let addedPattern: NSRegularExpression

  init(tokenizerData: Data) throws {
    struct Spec: Decodable {
      struct Added: Decodable {
        let id: Int
        let content: String
        let single_word, lstrip, rstrip: Bool
      }
      let added_tokens: [Added]
    }
    let spec = try JSONDecoder().decode(Spec.self, from: tokenizerData)
    guard
      spec.added_tokens.allSatisfy({
        !$0.single_word && !$0.lstrip && !$0.rstrip && !$0.content.isEmpty
          && $0.content.allSatisfy(\.isASCII) && (0..<151936).contains($0.id)
      }), Set(spec.added_tokens.map(\.content)).count == spec.added_tokens.count
    else { throw TTSError.invalidRequest("Unsupported Ming added-token conventions") }
    added = Dictionary(uniqueKeysWithValues: spec.added_tokens.map { ($0.content, $0.id) })
    for (token, expected) in [
      "<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645,
      "<|vision_start|>": 151652, "<|vision_end|>": 151653, "<|vision_pad|>": 151654,
      "<audioPatch>": 151705, "<audio>": 151706,
    ] {
      guard added[token] == expected else {
        throw TTSError.invalidRequest("Ming token IDs do not match the trained prompt")
      }
    }
    tokenizer = try ByteLevelBPETokenizer(
      data: tokenizerData, pattern: ByteLevelBPETokenizer.qwenPattern)
    addedPattern = try NSRegularExpression(
      pattern: added.keys.sorted { $0.count > $1.count }.map(
        NSRegularExpression.escapedPattern(for:)
      ).joined(separator: "|"))
  }

  func encode(_ text: String) throws -> [Int] {
    let string = text as NSString
    var cursor = 0
    var ids: [Int] = []
    for match in addedPattern.matches(in: text, range: NSRange(location: 0, length: string.length))
    {
      if match.range.location > cursor {
        ids += try tokenizer.encode(
          string.substring(
            with: NSRange(
              location: cursor, length: match.range.location - cursor)))
      }
      ids.append(added[string.substring(with: match.range)]!)
      cursor = NSMaxRange(match.range)
    }
    if cursor < string.length { ids += try tokenizer.encode(string.substring(from: cursor)) }
    return ids
  }

  static func language(_ input: String?) throws -> String? {
    guard let input else { return nil }
    let code = input.lowercased().replacingOccurrences(of: "_", with: "-")
    switch code {
    case "chinese", "zh", "zh-cn": return "Chinese"
    case "english", "en": return "English"
    case "japanese", "ja": return "Japanese"
    case "korean", "ko": return "Korean"
    case "german", "de": return "German"
    case "french", "fr": return "French"
    case "spanish", "es": return "Spanish"
    case "cantonese", "yue", "zh-yue": return "Chinese"
    default: throw TTSError.invalidRequest("Unsupported Ming language: \(input)")
    }
  }

  struct Input {
    let ids: [Int]
    let speakerPositions: [Int]
    let latentPosition: Int?
  }
  func input(
    text: String, language: String?, task: MingTTSTask, speakerCount: Int = 0,
    referenceTranscript: String? = nil, referenceFrames: Int = 0
  ) throws -> Input {
    guard speakerCount >= 0, speakerCount <= 1, referenceFrames >= 0,
      referenceFrames == 0 || referenceTranscript != nil
    else { throw TTSError.invalidRequest("Invalid Ming voice reference") }
    var prompt = "Please generate speech based on the following description.\n"
    if case .dialect = task {
      // The upstream dialect task deliberately has no target-language line.
    } else if let language = try Self.language(language) {
      prompt += "Target language: \(language).\n"
    }
    var ids = try encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n")
    ids += try encode("<|im_start|>user\n")
    ids += try encode(prompt)
    var speakerPositions: [Int] = []
    for index in 0..<speakerCount {
      ids += try encode("  speaker_\(index + 1):")
      ids += [151652]
      speakerPositions.append(ids.count)
      ids += [151654]
      ids += try encode("<|vision_end|>\n")
    }
    if !["Genre: ", "Mood: ", "Instrument: ", "Theme: ", "Duration: "].allSatisfy(text.contains) {
      ids += try encode(" Text input:\n")
    }
    if referenceFrames > 0, let referenceTranscript { ids += try encode(referenceTranscript) }
    ids += try encode(text)
    ids += try encode("<|im_end|>\n")
    ids += try encode("<|im_start|>assistant\n")
    if let caption = try task.caption() {
      ids += try encode(caption)
      ids += [151645]
    }
    ids += [151706]
    let latentPosition = referenceFrames == 0 ? nil : ids.count
    ids += Array(repeating: 151705, count: referenceFrames)
    guard ids.allSatisfy({ (0..<151936).contains($0) }) else {
      throw TTSError.invalidRequest("Invalid Ming token")
    }
    return Input(ids: ids, speakerPositions: speakerPositions, latentPosition: latentPosition)
  }
}
