import Foundation

/// The released Ming Tiny tasks. Reference requirements differ by task:
/// speech needs audio and its transcript; delivery controls need a speaker
/// reference; built-in voices and voice design do not use reference audio.
public enum MingTinyTask: Sendable, Equatable {
  case speech
  case paralinguistic
  case voice(String)
  case emotion(Emotion)
  case dialect(Dialect)
  case attributes(speed: Speed, pitch: Level, volume: Level)
  case voiceDesign(String)
  case instruction(String)
  case podcast

  public enum Emotion: String, Sendable, CaseIterable {
    case neutral = "中性", sad = "悲伤", angry = "愤怒", happy = "高兴"
    case surprised = "惊讶", fearful = "恐惧", disgusted = "厌恶"
  }
  public enum Dialect: String, Sendable, CaseIterable {
    case sichuanese = "川渝话", cantonese = "广粤话"
  }
  public enum Speed: String, Sendable, CaseIterable {
    case slow = "慢速", medium = "中速", fast = "快速"
  }
  public enum Level: String, Sendable, CaseIterable {
    case low = "低", medium = "中", high = "高"
  }
}

package struct MingTinyResolvedTask: Sendable {
  package enum Conditioning: String, Sendable {
    case promptLatent = "prompt_latent"
    case speaker = "speaker_only"
    case maskedSpeaker = "masked_speaker"
    case multipleSpeakers = "multi_speaker"
  }
  package let name, text: String
  package let instruction, referenceTranscript, targetLanguage: String?
  package let conditioning: Conditioning
  package let referenceCount: Int
  package let includesTargetLanguage: Bool
  /// Native decode-loop bounds. With old_shift, the terminal latent is emitted
  /// before testing the updated emitted count against `minimumDecodeSteps`.
  package let minimumDecodeSteps, maximumDecodeSteps: Int
  package var defaultSeed: UInt64 { name == "podcast" ? 1235 : 1234 }
  package var speakerCount: Int { conditioning == .multipleSpeakers ? referenceCount : 1 }
  package var needsAcousticReference: Bool {
    conditioning == .promptLatent || conditioning == .multipleSpeakers
  }

  /// Mirrors the pinned public task contract. `targetLanguage` is a model
  /// prompt control, distinct from an application's language-selection setting.
  package static func resolve(
    task: MingTinyTask, text: String, targetLanguage: String?,
    referenceCount: Int, referenceTranscripts: [String]?
  ) throws -> Self {
    _ = try required(text, name: "text")
    guard referenceCount >= 0 else { throw invalid("Invalid reference count") }
    let language = try normalizedLanguage(targetLanguage)
    var target = text
    var instruction: String?
    var transcript: String?
    var condition: Conditioning
    var includeLanguage = false
    var minimum = 13
    var maximum = 250
    let name: String
    switch task {
    case .speech, .paralinguistic:
      guard referenceCount == 1, let referenceTranscripts,
        referenceTranscripts.count == 1
      else { throw invalid("Speech requires one reference recording and its transcript") }
      transcript = try required(referenceTranscripts[0], name: "reference transcript")
      guard let language else { throw invalid("Speech requires a target language") }
      let primary = ["Chinese", "English"].contains(language)
      if task == .paralinguistic {
        guard primary else {
          throw invalid("Paralinguistic tags require Chinese or English")
        }
        name = "paralinguistic"
      } else {
        name = primary ? "seed" : "multilingual"
      }
      condition = .promptLatent
      includeLanguage = true
    case .podcast:
      guard language == nil else { throw invalid("Podcast infers its target language") }
      guard referenceCount >= 2, let referenceTranscripts,
        referenceTranscripts.count == referenceCount
      else { throw invalid("Podcast requires at least two recordings with matching transcripts") }
      let references = try referenceTranscripts.map {
        try required($0, name: "reference transcript")
      }
      transcript = references.enumerated().map { " speaker_\($0.offset + 1):\($0.element)\n" }
        .joined()
      let turns = try podcastTurns(text, speakerCount: referenceCount)
      target = turns.map { " speaker_\($0.speaker):\($0.text)\n" }.joined()
      let bounds = podcastBounds(turns.map(\.text))
      minimum = bounds.0
      maximum = bounds.1
      name = "podcast"
      condition = .multipleSpeakers
      includeLanguage = true
    case .voice(let voice):
      name = "ip"
      condition = .maskedSpeaker
      instruction = try control(fields: ["IP": required(voice, name: "voice")])
    case .voiceDesign(let style):
      name = "voice_design"
      condition = .maskedSpeaker
      instruction = try control(fields: ["风格": required(style, name: "voice description")])
    case .instruction(let value):
      name = "freeform"
      guard referenceCount <= 1 else {
        throw invalid("An instruction accepts at most one reference")
      }
      condition = referenceCount == 1 ? .speaker : .maskedSpeaker
      let value = try required(value, name: "instruction")
      instruction =
        value.hasPrefix("Speaking instruction:")
        ? value : "Speaking instruction: Speak in this style: \(value)"
    case .emotion(let emotion):
      name = "emotion"
      condition = .speaker
      instruction = try control(fields: ["情感": emotion.rawValue], emotionOrder: true)
    case .dialect(let dialect):
      name = "dialect"
      condition = .speaker
      instruction = try control(fields: ["方言": dialect.rawValue])
    case .attributes(let speed, let pitch, let volume):
      name = "basic"
      condition = .speaker
      instruction = try control(
        fields: ["语速": speed.rawValue, "基频": pitch.rawValue, "音量": volume.rawValue])
    }
    if !includeLanguage {
      guard language == nil else { throw invalid("\(name) does not use a target-language line") }
      guard referenceTranscripts == nil else {
        throw invalid("\(name) does not use a reference transcript")
      }
      if name != "freeform" {
        let expected = condition == .speaker ? 1 : 0
        guard referenceCount == expected else {
          throw invalid("\(name) requires \(expected) reference recordings")
        }
      }
    }
    return Self(
      name: name, text: target, instruction: instruction,
      referenceTranscript: transcript, targetLanguage: language,
      conditioning: condition, referenceCount: referenceCount,
      includesTargetLanguage: includeLanguage,
      minimumDecodeSteps: minimum, maximumDecodeSteps: maximum)
  }

  private static func control(
    fields: [String: String], emotionOrder: Bool = false
  ) throws -> String {
    let order =
      emotionOrder
      ? ["序号", "说话人", "方言", "风格", "语速", "基频", "音量", "情感"]
      : ["序号", "说话人", "方言", "情感", "风格", "语速", "基频", "音量"]
    var entries = try order.enumerated().map { index, key in
      let value =
        index == 0 ? "1" : index == 1 ? "\"speaker_1\"" : try fields[key].map(quoted) ?? "null"
      return try quoted(key) + ": " + value
    }
    entries.append(
      "\"BGM\": {\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}"
    )
    entries.append("\"IP\": " + (try fields["IP"].map(quoted) ?? "null"))
    return "{\"audio_sequence\": [{" + entries.joined(separator: ", ") + "}]}"
  }

  private static func quoted(_ value: String) throws -> String {
    String(
      decoding: try JSONSerialization.data(
        withJSONObject: value, options: [.fragmentsAllowed, .withoutEscapingSlashes]),
      as: UTF8.self)
  }

  package static func normalizedLanguage(_ value: String?) throws -> String? {
    guard let value else { return nil }
    let key = try required(value, name: "target language").lowercased()
      .replacingOccurrences(of: "_", with: "-")
    switch key {
    case "zh", "zh-cn", "chinese": return "Chinese"
    case "en", "english": return "English"
    case "de", "german": return "German"
    case "es", "spanish": return "Spanish"
    case "fr", "french": return "French"
    case "ko", "korean": return "Korean"
    case "ja", "japanese": return "Japanese"
    default: throw invalid("Unsupported target language: \(value)")
    }
  }

  private struct Turn {
    let speaker: Int
    let text: String
  }
  private static func podcastTurns(_ text: String, speakerCount: Int) throws -> [Turn] {
    let expression = try NSRegularExpression(pattern: #"^\s*speaker_(\d+)\s*:"#)
    let separators = CharacterSet.newlines.union(
      CharacterSet(charactersIn: "\u{1C}\u{1D}\u{1E}"))
    var turns: [Turn] = []
    for line in text.components(separatedBy: separators) where !trimmed(line).isEmpty {
      let string = line as NSString
      guard
        let match = expression.firstMatch(
          in: line, range: NSRange(location: 0, length: string.length))
      else { throw invalid("Every Podcast line must begin with speaker_N:") }
      var speaker = 0
      for character in string.substring(with: match.range(at: 1)) {
        guard let digit = character.wholeNumberValue, (0...9).contains(digit) else {
          throw invalid("Invalid Podcast speaker number")
        }
        let multiplied = speaker.multipliedReportingOverflow(by: 10)
        let added = multiplied.partialValue.addingReportingOverflow(digit)
        guard !multiplied.overflow, !added.overflow else {
          throw invalid("Invalid Podcast speaker number")
        }
        speaker = added.partialValue
      }
      let turn = try required(
        string.substring(from: NSMaxRange(match.range)), name: "Podcast turn")
      turns.append(Turn(speaker: speaker, text: turn))
    }
    guard Set(turns.map(\.speaker)) == Set(1...speakerCount) else {
      throw invalid("Podcast speakers must match its ordered references")
    }
    return turns
  }

  private static func podcastBounds(_ turns: [String]) -> (Int, Int) {
    var minimum = 0
    var maximum = 0
    for turn in turns {
      let ascii = turn.unicodeScalars.allSatisfy { $0.value < 128 }
      let units =
        ascii
        ? turn.unicodeScalars.split(whereSeparator: whitespace).count
        : turn.unicodeScalars.count
      minimum = min(600, minimum + min(units, 600))
      maximum = min(600, maximum + min(units, 600) * (ascii ? 8 : 4))
    }
    maximum = max(8, maximum)
    return (min(maximum, max(8, minimum)), maximum)
  }

  private static func whitespace(_ scalar: Unicode.Scalar) -> Bool {
    scalar.properties.isWhitespace || (0x1C...0x1F).contains(scalar.value)
  }
  private static func trimmed(_ value: String) -> String {
    let scalars = value.unicodeScalars
    return String(
      String.UnicodeScalarView(
        scalars.drop(while: whitespace).reversed().drop(while: whitespace).reversed()))
  }
  private static func required(_ value: String, name: String) throws -> String {
    let result = trimmed(value)
    guard !result.isEmpty else { throw invalid("Supply nonempty \(name)") }
    return result
  }
  private static func invalid(_ message: String) -> TTSError {
    .invalidRequest("Ming Tiny: \(message)")
  }
}
