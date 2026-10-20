// Native port of inclusionAI/Ming-3.0-tts's text frontend (MIT).
// The token-field ordering follows WeTextProcessing's Apache-2.0 TokenParser.
// Copyright (c) 2022 Zhendong Peng (pzd17@tsinghua.org.cn).
// License and attribution: Notices/MingTTSTokenParser-LICENSE.txt and MingTTS-NOTICE.txt.
import Foundation
import STTMFA

enum MingText {
  static func matches(_ text: String, _ pattern: String) -> [String] {
    let expression = try! NSRegularExpression(pattern: pattern)
    let value = text as NSString
    return expression.matches(in: text, range: NSRange(location: 0, length: value.length))
      .map { value.substring(with: $0.range) }
  }
  static func replace(_ text: String, _ pattern: String, _ replacement: String) -> String {
    let expression = try! NSRegularExpression(pattern: pattern)
    return expression.stringByReplacingMatches(
      in: text, range: NSRange(text.startIndex..., in: text), withTemplate: replacement)
  }
  static func replacing(
    _ text: String, _ pattern: String, transform: ([String]) -> String
  ) -> String {
    let expression = try! NSRegularExpression(pattern: pattern)
    let value = text as NSString
    var result = ""
    var cursor = 0
    for match in expression.matches(in: text, range: NSRange(location: 0, length: value.length)) {
      result += value.substring(
        with: NSRange(location: cursor, length: match.range.location - cursor))
      result += transform(
        (0..<match.numberOfRanges).map {
          match.range(at: $0).location == NSNotFound
            ? "" : value.substring(with: match.range(at: $0))
        })
      cursor = NSMaxRange(match.range)
    }
    return result + value.substring(from: cursor)
  }
  static func trimmed(_ text: String) -> String {
    text.trimmingCharacters(in: .whitespacesAndNewlines)
  }
  static func isChinese(_ text: String) -> Bool {
    text.unicodeScalars.contains { (0x4E00...0x9FFF).contains($0.value) }
  }
  static func semanticLength(_ text: String) -> Int {
    matches(text, #"[\u4e00-\u9fa5]|[a-zA-Z]+"#).count
  }
}

/// Each synthesizer owns its normalizers, serialized by its actor.
final class MingTTSTextProcessor {
  private let chinese: MingTTSChineseNormalization
  private let englishTagger, englishVerbalizer, chineseTagger, chineseVerbalizer: Transducer
  static let tags = [
    "[Breathing]", "[Cough]", "[Sigh]", "[Laughter]", "[Surprise-ah]", "[Surprise-oh]",
    "[Dissatisfaction-hnn]", "[Uhm]", "[Confirmation-en]", "[Question-ei]", "[Question-ah]",
    "[Question-en]", "[Question-oh]", "[Question-huh]",
  ]
  init(directory: URL) throws {
    chinese = try MingTTSChineseNormalization(
      configurationURL: directory.appending(path: "talker_re.json"))
    englishTagger = try Transducer(directory.appending(path: "en_tn_tagger.fst"))
    englishVerbalizer = try Transducer(directory.appending(path: "en_tn_verbalizer.fst"))
    chineseTagger = try Transducer(directory.appending(path: "zh_tn_tagger.fst"))
    chineseVerbalizer = try Transducer(directory.appending(path: "zh_tn_verbalizer.fst"))
  }
  func fragments(_ text: String, task: MingTTSTask, language: String?) throws -> [String] {
    let target = try MingTTSPrompt.language(language)
    let bypass =
      target != nil && target != "Chinese" && target != "English"
      || ["yue", "zh-yue", "cantonese"].contains(language?.lowercased() ?? "")
    let clean = Self.preprocess(text)
    let units: [String]
    if bypass {
      units = Self.split(MingText.trimmed(clean))
    } else if task.isWholeUtterance {
      units = [Self.addPeriod(clean)]
    } else {
      units = Self.split(Self.addPeriod(clean))
    }
    var result: [String] = []
    for unit in units where !MingText.trimmed(unit).isEmpty {
      let normalized = bypass ? unit : try normalizeProtectingTags(unit)
      if !MingText.trimmed(normalized).isEmpty { result.append(normalized) }
    }
    guard !result.isEmpty else {
      throw TTSError.invalidRequest("Ming text contains no synthesizable content")
    }
    return result
  }
  func normalizeProtectingTags(_ text: String) throws -> String {
    let regex = try NSRegularExpression(
      pattern: Self.tags.map(NSRegularExpression.escapedPattern(for:)).joined(separator: "|"))
    let string = text as NSString
    let matches = regex.matches(in: text, range: NSRange(location: 0, length: string.length))
    if matches.isEmpty { return try normalizeFragment(text) }
    var result = ""
    var cursor = 0
    func normalized(_ segment: String) throws -> String {
      guard !MingText.trimmed(segment).isEmpty else { return segment }
      return (segment.first?.isWhitespace == true ? " " : "")
        + MingText.trimmed(try normalizeFragment(segment))
        + (segment.last?.isWhitespace == true ? " " : "")
    }
    for match in matches {
      result += try normalized(
        string.substring(with: NSRange(location: cursor, length: match.range.location - cursor)))
      result += string.substring(with: match.range)
      cursor = NSMaxRange(match.range)
    }
    return result + (try normalized(string.substring(from: cursor)))
  }
  private func normalizeFragment(_ input: String) throws -> String {
    var text = MingText.isChinese(input) ? input : MingTTSEnglishNumbers.normalize(input)
    text = Self.preprocessTalker(text)
    if text.isEmpty { return "" }
    if MingText.isChinese(text) {
      text = chinese.normalize(text)
      text = MingText.replace(text, #"(?<=\d)-(?=\d)"#, "，")
      text = try chineseVerbalizer.apply(Self.reorder(chineseTagger.apply(text), english: false))
    } else {
      text = try englishVerbalizer.apply(Self.reorder(englishTagger.apply(text), english: true))
    }
    text = Self.normalizeFormatting(text)
    if text.first == "，" { text.removeFirst() }
    return text
  }
  static func preprocess(_ input: String) -> String {
    MingText.replace(MingText.replace(input, #"``(.+?)``"#, "$1"), #"`(.+?)`"#, "$1")
      .replacingOccurrences(of: "`", with: "")
  }
  static func preprocessTalker(_ input: String) -> String {
    var text = input
    for (pattern, replacement) in [
      (#"(?s)\$\$.*?\$\$|\$.*?\$"#, ""),
      (#"https?://[a-zA-Z0-9./?=&_:-]+|www\.[a-zA-Z0-9./?=&_:-]+"#, ""),
      (#"(?s)`.*?`"#, ""), (#"(?s)```.*?```"#, ""), (#"!\[.*?\]\(.*?\)"#, ""),
      (#"(?<=\d),(?=\d{3})"#, ""), (#"(?<=[^a-zA-Z0-9.])[ ]+(?=[^a-zA-Z0-9.])"#, ""),
      (#"(?<=[a-zA-Z])[ ]+(?=[a-zA-Z])"#, " "), (#"\*\*\*|\*\*|###|---"#, ""),
    ] { text = MingText.replace(text, pattern, replacement) }
    let removed = Set("▼●★☆■□▲△◆◇○◎√×✔︎✖︎\t\n\r\u{0c}".unicodeScalars)
    return String(
      String.UnicodeScalarView(
        text.unicodeScalars.filter {
          !(0x1F600...0x1F64F).contains($0.value) && !removed.contains($0)
        }))
  }
  static func addPeriod(_ text: String) -> String {
    let stripped = MingText.trimmed(text)
    guard let last = stripped.last else { return "." }
    if "，,、;；".contains(last) {
      return String(stripped.dropLast()) + (MingText.isChinese(stripped) ? "。" : ".")
    }
    if !last.isLetter && !last.isNumber { return stripped }
    let value = last.unicodeScalars.first!.value
    return stripped
      + ((0x4E00...0x9FFF).contains(value) || (0x3400...0x4DBF).contains(value) ? "。" : ".")
  }
  static func normalizeFormatting(_ input: String) -> String {
    var text = MingText.replace(input, #"[^一-鿿A-Za-z0-9，。！？；：、,.!?;:. ’‘'"()（）“”]"#, "，")
    text = MingText.trimmed(MingText.replace(text, "，+", "，"))
    if !MingText.matches(text, #"[\u4e00-\u9fa5]"#).isEmpty {
      let urls = MingText.matches(text, #"https?://[^\s，。！？]+"#)
      for (index, url) in urls.enumerated() {
        text = text.replacingOccurrences(of: url, with: "URLHOLDER\(index)")
      }
      text = MingText.replace(text, #"(?<=\d)\.(?=\d)"#, "DOTPLACEHOLDER")
      text = text.replacingOccurrences(of: "...", with: "……")
      let mapping: [Character: String] = [
        ",": "，", ".": "。", ";": "；", ":": "：", "!": "！", "?": "？",
        "(": "（", ")": "）", "[": "【", "]": "】", "<": "《", ">": "》", "_": "——",
      ]
      text = text.map { mapping[$0] ?? String($0) }.joined()
        .replacingOccurrences(of: "DOTPLACEHOLDER", with: ".")
      var doubleQuotes = 0
      var singleQuotes = 0
      text = text.map { character in
        if character == "\"" {
          doubleQuotes += 1
          return doubleQuotes.isMultiple(of: 2) ? "”" : "“"
        }
        if character == "'" {
          singleQuotes += 1
          return singleQuotes.isMultiple(of: 2) ? "’" : "‘"
        }
        return String(character)
      }.joined()
      text = MingText.replace(
        text, #"[ \t\u00A0\u3000]*([，。！？；：“”‘’（）【】《》——……、])[ \t\u00A0\u3000]*"#, "$1")
      var old = ""
      while old != text {
        old = text
        for (pattern, replacement) in [
          (#"([，。！？；：“”‘’（）【】《》——……、])\1+"#, "$1"),
          (#"[，；、]+([。！？])"#, "$1"), (#"([。！？])[，；、]+"#, "$1"),
          (#"[，；]+[、]|[、][，；]+"#, "、"), (#"([。！？])[。！？]+"#, "$1"),
          (#"([，；、])[，；、]+"#, "$1"),
        ] { text = MingText.replace(text, pattern, replacement) }
      }
      text = MingText.replace(text, #"[ \t\u00A0\u3000]+"#, " ")
      for (index, url) in urls.enumerated() {
        text = text.replacingOccurrences(of: "URLHOLDER\(index)", with: url)
      }
    }
    text = MingText.replace(text, #"^[，。！？；：、…….!?\-—]+"#, " ")
    return MingText.trimmed(MingText.replace(text, #"\s+"#, " "))
  }
  static func split(_ text: String, maximum: Int = 50, minimumTail: Int = 5) -> [String] {
    let asciiPunctuation = Set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ \t\n\r\u{0b}\u{0c}")
    func valid(_ value: String) -> Bool { value.contains { !asciiPunctuation.contains($0) } }
    guard maximum > 0, valid(text) else { return [] }
    let dot = "##DOT##"
    var value = MingText.replace(text, #"(\d)\.(\d)"#, "$1" + dot + "$2")
    for _ in 0..<3 { value = MingText.replace(value, #"([A-Z])\.([A-Z])"#, "$1" + dot + "$2") }
    value = value.replacingOccurrences(of: "\n", with: " ").replacingOccurrences(
      of: "。，", with: "。")
    if MingText.semanticLength(value) <= maximum {
      return [value.replacingOccurrences(of: dot, with: ".")]
    }
    for (a, b) in [(".", "。"), ("!", "！"), ("?", "？"), (",", "，")] {
      value = value.replacingOccurrences(of: a, with: b)
    }
    func cut(_ input: String, separators: String) -> [String] {
      var result: [String] = []
      var pending = ""
      for character in input {
        pending.append(character)
        if separators.contains(character) {
          result.append(MingText.trimmed(pending))
          pending = ""
        }
      }
      if !MingText.trimmed(pending).isEmpty { result.append(MingText.trimmed(pending)) }
      return result.filter { !$0.isEmpty }
    }
    var sentences = cut(value, separators: "。！？")
    if let last = sentences.last,
      !last.hasSuffix("。") && !last.hasSuffix("！") && !last.hasSuffix("？")
    {
      sentences[sentences.count - 1] += "。"
    }
    var result: [String] = []
    func append(_ input: String) {
      let value = MingText.replace(input, #"^[，,:;\s]+"#, "")
      guard valid(value) else { return }
      if let last = result.last,
        MingText.semanticLength(last) + MingText.semanticLength(value) <= maximum,
        !(["。", "！", "？"].contains(String(last.suffix(1)))
          && MingText.semanticLength(value) < minimumTail)
      {
        let separator =
          !last.hasSuffix(" ") && !MingText.matches(value, "^[a-zA-Z0-9]").isEmpty ? " " : ""
        result[result.count - 1] += separator + value
      } else {
        result.append(value)
      }
    }
    func splitLong(_ text: String) -> [String] {
      let expression = try! NSRegularExpression(pattern: #"([，、；。！？,;!?]|\s+[-•·])"#)
      let string = text as NSString
      var clauses: [String] = []
      var cursor = 0
      for match in expression.matches(in: text, range: NSRange(location: 0, length: string.length))
      {
        if match.range.location > cursor {
          clauses.append(
            string.substring(with: NSRange(location: cursor, length: match.range.location - cursor))
          )
        }
        let separator = string.substring(with: match.range)
        if clauses.isEmpty {
          clauses.append(separator)
        } else {
          clauses[clauses.count - 1] += separator
        }
        cursor = NSMaxRange(match.range)
      }
      if cursor < string.length { clauses.append(string.substring(from: cursor)) }
      var pieces: [String] = []
      var current = ""
      for clause in clauses {
        if MingText.semanticLength(clause) > maximum {
          if !current.isEmpty {
            pieces.append(current)
            current = ""
          }
          let tokens = MingText.matches(
            clause, #"(\s+|[，、；。！？,;!?]|[\u4e00-\u9fa5]|[a-zA-Z]+|[^a-zA-Z\u4e00-\u9fa5]+)"#)
          for token in tokens {
            if MingText.semanticLength(current) + MingText.semanticLength(token) > maximum {
              if !current.isEmpty { pieces.append(current) }
              current = token
            } else {
              current += token
            }
          }
          if !current.isEmpty {
            pieces.append(current)
            current = ""
          }
        } else if MingText.semanticLength(current) + MingText.semanticLength(clause) <= maximum {
          current += clause
        } else {
          if !current.isEmpty { pieces.append(current) }
          current = clause
        }
      }
      if !current.isEmpty { pieces.append(current) }
      return pieces
    }
    for sentence in sentences {
      var clauses: [String] = []
      for piece in cut(sentence, separators: "，;；") {
        if valid(piece) {
          clauses.append(piece)
        } else if !clauses.isEmpty {
          clauses[clauses.count - 1] += piece
        }
      }
      var index = 0
      while index < clauses.count {
        let clause = clauses[index]
        if MingText.semanticLength(clause) < minimumTail, index + 1 < clauses.count,
          MingText.semanticLength(clause + clauses[index + 1]) <= maximum
        {
          append(clause + clauses[index + 1])
          index += 2
        } else {
          if MingText.semanticLength(clause) > maximum {
            for part in splitLong(clause) { append(part) }
          } else {
            append(clause)
          }
          index += 1
        }
      }
    }
    return result.map { $0.replacingOccurrences(of: dot, with: ".") }
  }

  static func reorder(_ input: String, english: Bool) throws -> String {
    let orders =
      english
      ? [
        "date": ["preserve_order", "text", "day", "month", "year"],
        "money": ["integer_part", "fractional_part", "quantity", "currency_maj"],
      ]
      : [
        "date": ["year", "month", "day"], "fraction": ["denominator", "numerator"],
        "measure": ["denominator", "numerator", "value"], "money": ["value", "currency"],
        "time": ["noon", "hour", "minute", "second"],
      ]
    let characters = Array(input)
    var cursor = 0
    var result: [String] = []
    func skip(_ allowed: String) {
      while cursor < characters.count && allowed.contains(characters[cursor]) { cursor += 1 }
    }
    func key() throws -> String {
      let start = cursor
      while cursor < characters.count
        && (characters[cursor].isASCII && characters[cursor].isLetter || characters[cursor] == "_")
      { cursor += 1 }
      guard cursor > start else {
        throw TTSError.invalidRequest("Invalid Ming normalization token")
      }
      return String(characters[start..<cursor])
    }
    while cursor < characters.count {
      skip(" ")
      if cursor == characters.count { break }
      let name = try key()
      skip(" {")
      var ordered: [String] = []
      var members: [String: String] = [:]
      while cursor < characters.count && characters[cursor] != "}" {
        skip(" ")
        if cursor < characters.count && characters[cursor] == "}" { break }
        let name = try key()
        skip(" ")
        guard cursor < characters.count && characters[cursor] == ":" else {
          throw TTSError.invalidRequest("Missing Ming normalization field separator")
        }
        cursor += 1
        skip(" ")
        guard cursor < characters.count && characters[cursor] == "\"" else {
          throw TTSError.invalidRequest("Missing Ming normalization value quote")
        }
        cursor += 1
        var value = ""
        while cursor < characters.count && characters[cursor] != "\"" {
          let character = characters[cursor]
          value.append(character)
          cursor += 1
          if character == "\\", cursor < characters.count {
            value.append(characters[cursor])
            cursor += 1
          }
        }
        guard cursor < characters.count else {
          throw TTSError.invalidRequest("Unterminated Ming normalization field")
        }
        cursor += 1
        ordered.append(name)
        members[name] = value
        skip(" ")
      }
      guard cursor < characters.count && characters[cursor] == "}" else {
        throw TTSError.invalidRequest("Unterminated Ming normalization token")
      }
      cursor += 1
      if members["preserve_order"] != "true", let order = orders[name] { ordered = order }
      result.append(
        name + " {"
          + ordered.compactMap { key in members[key].map { " \(key): \"\($0)\"" } }.joined() + " }")
    }
    return result.joined(separator: " ")
  }
  private final class Transducer {
    let handle: OpaquePointer
    init(_ file: URL) throws {
      var error = [CChar](repeating: 0, count: 1024)
      guard let handle = glade_text_fst_create(file.path, &error, error.count) else {
        throw TTSError.invalidRequest(
          String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self))
      }
      self.handle = handle
    }
    deinit { glade_text_fst_destroy(handle) }
    func apply(_ text: String) throws -> String {
      if text.isEmpty { return "" }
      guard !text.utf8.contains(0) else {
        throw TTSError.invalidRequest("Ming text contains a null byte")
      }
      var error = [CChar](repeating: 0, count: 1024)
      guard let output = glade_text_fst_apply(handle, text, &error, error.count) else {
        throw TTSError.invalidRequest(
          String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self))
      }
      defer { glade_text_fst_free(output) }
      return String(cString: output)
    }
  }
}
