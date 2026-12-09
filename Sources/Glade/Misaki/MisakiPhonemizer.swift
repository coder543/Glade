import Foundation

/// Kokoro's language-aware text frontend. Assets are bundled with each model.
public struct MisakiPhonemizer: Sendable {
  public struct Unit: Sendable { public let text, phonemes: String }
  public struct Result: Sendable {
    public let phonemes: String
    public let fallbackWords: [String]
  }
  public let language: MisakiLanguage
  private enum Pipeline: Sendable {
    case english(MisakiEnglishPipeline)
    case japanese(MisakiJapanese)
    case chinese(MisakiChinese)
    case multilingual(MisakiMultilingual)
  }
  private let pipeline: Pipeline
  public init(directory: URL, language: MisakiLanguage = .americanEnglish) throws {
    self.language = language
    switch language {
    case .americanEnglish, .britishEnglish:
      pipeline = .english(
        try MisakiEnglishPipeline(directory: directory, british: language == .britishEnglish))
    case .japanese:
      pipeline = .japanese(try MisakiJapanese(directory: directory.appending(path: "japanese")))
    case .mandarin:
      pipeline = .chinese(try MisakiChinese(directory: directory.appending(path: "chinese")))
    default:
      pipeline = .multilingual(
        try MisakiMultilingual(
          directory: directory.appending(path: "multilingual"), language: language))
    }
  }
  public func phonemize(_ text: String) throws -> Result {
    let result = try rawPhonemize(text)
    guard !result.phonemes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw TTSError.invalidRequest("Enter some text to speak")
    }
    return result
  }
  private func rawPhonemize(_ text: String) throws -> Result {
    let result: Result
    switch pipeline {
    case .english(let frontend):
      let output = try frontend.phonemize(text)
      result = Result(
        phonemes: output.phonemes,
        fallbackWords: output.tokens.filter { $0.rating == 1 }.map(\.text))
    case .japanese(let frontend):
      result = Result(phonemes: try frontend.phonemize(text), fallbackWords: [])
    case .chinese(let frontend):
      result = Result(phonemes: frontend.phonemize(text), fallbackWords: [])
    case .multilingual(let frontend):
      result = Result(phonemes: try frontend.phonemize(text).phonemes, fallbackWords: [])
    }
    return result
  }
  /// The upstream punctuation waterfall, applied to one full G2P pass. A cut
  /// never recomputes context-dependent pronunciations on a shortened prefix.
  public func plan(_ text: String, capacity: Int) throws -> [Unit] {
    guard capacity > 0 else { throw TTSError.invalidRequest("Invalid phoneme capacity") }
    let paragraphs = text.split(separator: "\n", omittingEmptySubsequences: true).map {
      $0.trimmingCharacters(in: .whitespacesAndNewlines)
    }.filter { !$0.isEmpty }
    let result = try paragraphs.flatMap { paragraph in
      if case .english(let frontend) = pipeline {
        return try Self.plan(tokens: frontend.phonemize(paragraph).tokens, capacity: capacity)
      }
      return try Self.planNonEnglish(paragraph, language: language, capacity: capacity) {
        try rawPhonemize($0).phonemes
      }
    }
    guard !result.isEmpty else { throw TTSError.invalidRequest("Enter some text to speak") }
    return result
  }
  /// Paradee releases use their own sentence-first wrapper policy rather than
  /// Kokoro's punctuation waterfall. Pronunciations retain full sentence context.
  func planParadee(_ text: String, capacity: Int) throws -> [Unit] {
    guard language == .americanEnglish, case .english(let frontend) = pipeline else {
      throw TTSError.unsupportedInput("Paradee provides American English")
    }
    return try ParadeeTextPlan.plan(text, capacity: capacity) { sentence in
      let output = try frontend.phonemize(sentence)
      return zip(output.tokens, output.sourceRangesUTF16).map { token, range in
        ParadeeTextPlan.Token(
          phonemes: token.phonemes ?? "", whitespace: token.whitespace, sourceRangeUTF16: range)
      }
    }
  }
  static func planNonEnglish(
    _ text: String, language: MisakiLanguage, capacity: Int,
    phonemize: (String) throws -> String
  ) throws -> [Unit] {
    guard capacity > 0 else { throw TTSError.invalidRequest("Invalid phoneme capacity") }
    let usesWordBoundaries = language != .japanese && language != .mandarin
    var remaining = text
    var result: [Unit] = []
    var unspoken = ""
    while !remaining.isEmpty {
      let characters = Array(remaining)
      let maximum = min(400, characters.count)
      func continuesToken(at position: Int) -> Bool {
        guard position > 0 && position < characters.count else { return false }
        func letterOrNumber(_ c: Character) -> Bool { c.isLetter || c.isNumber }
        let left = characters[position - 1]
        let right = characters[position]
        if letterOrNumber(left) && letterOrNumber(right) { return true }
        let connectors = Set("'’-.,")
        return
          (connectors.contains(left) && position > 1 && letterOrNumber(characters[position - 2])
          && letterOrNumber(right))
          || (letterOrNumber(left) && connectors.contains(right) && position + 1 < characters.count
            && letterOrNumber(characters[position + 1]))
      }
      var end = maximum
      if maximum < characters.count,
        let boundary = (0..<maximum).last(where: {
          let decimal =
            characters[$0] == "." && $0 > 0 && $0 + 1 < characters.count
            && characters[$0 - 1].isNumber && characters[$0 + 1].isNumber
          return !decimal && ".!?。！？".contains(characters[$0])
        })
      {
        end = boundary + 1
      }
      if usesWordBoundaries && continuesToken(at: end) {
        if let boundary = (0..<end).last(where: { characters[$0].isWhitespace }) {
          end = boundary + 1
        } else {
          end =
            (end..<characters.count).first(where: { characters[$0].isWhitespace })
            ?? characters.count
        }
      }
      var source = String(characters[..<end])
      var sound = try phonemize(source)
      if sound.unicodeScalars.count > capacity {
        var low = 1
        var high = end
        var best = 0
        while low <= high {
          let middle = (low + high) / 2
          let candidate = String(characters[..<middle])
          let count = try phonemize(candidate).unicodeScalars.count
          if count <= capacity {
            best = middle
            low = middle + 1
          } else {
            high = middle - 1
          }
        }
        guard best > 0 else {
          throw TTSError.invalidRequest("One spoken character exceeds this bundle's capacity")
        }
        end = best
        if usesWordBoundaries && continuesToken(at: end) {
          guard let boundary = (0..<end).last(where: { characters[$0].isWhitespace }) else {
            throw TTSError.invalidRequest("One spoken word exceeds this bundle's capacity")
          }
          end = boundary + 1
        }
        source = String(characters[..<end])
        sound = try phonemize(source)
        guard sound.unicodeScalars.count <= capacity else {
          throw TTSError.invalidRequest("One spoken word exceeds this bundle's capacity")
        }
      }
      if sound.isEmpty {
        unspoken += source
      } else {
        result.append(Unit(text: unspoken + source, phonemes: sound))
        unspoken = ""
      }
      remaining = String(characters[end...])
    }
    if !unspoken.isEmpty, let last = result.popLast() {
      result.append(Unit(text: last.text + unspoken, phonemes: last.phonemes))
    }
    return result
  }
  static func plan(tokens: [MisakiToken], capacity: Int) throws -> [Unit] {
    func phonemes(_ tokens: ArraySlice<MisakiToken>) -> String {
      tokens.map { ($0.phonemes ?? "") + ($0.whitespace.isEmpty ? "" : " ") }.joined()
        .trimmingCharacters(in: .whitespacesAndNewlines)
    }
    func unit(_ tokens: ArraySlice<MisakiToken>) -> Unit {
      Unit(
        text: tokens.map { $0.text + $0.whitespace }.joined().trimmingCharacters(
          in: .whitespacesAndNewlines), phonemes: phonemes(tokens))
    }
    var pending: [MisakiToken] = []
    var result: [Unit] = []
    for token in tokens {
      let combined = pending + [token]
      if phonemes(combined[...]).unicodeScalars.count > capacity {
        var cut = pending.count
        for punctuation in ["!.?…", ":;", ",—"] {
          if let index = pending.indices.last(where: {
            (pending[$0].phonemes ?? "").count == 1
              && punctuation.contains(pending[$0].phonemes!.first!)
          }) {
            var candidate = index + 1
            if candidate < pending.count, [")", "”"].contains(pending[candidate].phonemes ?? "") {
              candidate += 1
            }
            if phonemes(combined[candidate...]).unicodeScalars.count <= capacity {
              cut = candidate
              break
            }
          }
        }
        guard cut > 0 else {
          throw TTSError.invalidRequest("One spoken word exceeds this bundle's phoneme capacity")
        }
        let chunk = unit(pending[..<cut])
        guard chunk.phonemes.unicodeScalars.count <= capacity else {
          throw TTSError.invalidRequest("One spoken word exceeds this bundle's phoneme capacity")
        }
        if !chunk.phonemes.isEmpty { result.append(chunk) }
        pending.removeFirst(cut)
      }
      pending.append(token)
      guard phonemes(pending[...]).unicodeScalars.count <= capacity else {
        throw TTSError.invalidRequest("One spoken word exceeds this bundle's phoneme capacity")
      }
    }
    if !pending.isEmpty {
      let chunk = unit(pending[...])
      guard chunk.phonemes.unicodeScalars.count <= capacity else {
        throw TTSError.invalidRequest("One spoken word exceeds this bundle's phoneme capacity")
      }
      if !chunk.phonemes.isEmpty { result.append(chunk) }
    }
    guard !result.isEmpty else { throw TTSError.invalidRequest("Enter some text to speak") }
    return result
  }
  public static func licenseText() -> String {
    ["NOTICE", "LICENSE", "MECAB-LICENSE"].compactMap { name in
      Bundle.module.url(forResource: name, withExtension: "txt").flatMap {
        try? String(contentsOf: $0, encoding: .utf8)
      }
    }.joined(separator: "\n\n")
  }
}

public struct MisakiFrontendReference: Decodable, Sendable {
  public let format, directory: String
  public let languages: [String]
  public func resolve(in modelDirectory: URL) throws -> URL {
    guard format == "misaki-v1", directory == "frontend", !languages.isEmpty,
      languages.allSatisfy({ MisakiLanguage(rawValue: $0) != nil }),
      Set(languages).count == languages.count
    else { throw TTSError.invalidRequest("Unsupported Misaki frontend reference") }
    return modelDirectory.appending(path: directory)
  }
  public func availableLanguages(in modelDirectory: URL) throws -> [MisakiLanguage] {
    let root = try resolve(in: modelDirectory)
    return languages.compactMap(MisakiLanguage.init(rawValue:)).filter { language in
      Self.requiredFiles(for: language).allSatisfy { file in
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(
          atPath: root.appending(path: file).path, isDirectory: &isDirectory)
          && !isDirectory.boolValue
      }
    }
  }
  public static func requiredFiles(for language: MisakiLanguage) -> [String] {
    var files = ["metadata.json"]
    switch language {
    case .americanEnglish, .britishEnglish:
      files += ["tensors.json", "weights.f32"]
      let prefix = language == .americanEnglish ? "us" : "gb"
      files += [prefix + "_gold.json.zlib", prefix + "_silver.json.zlib"]
    case .japanese:
      files += [
        "japanese/mapping.json", "japanese/dictionary.json", "japanese/sys.dic.zlib",
        "japanese/matrix.bin.zlib", "japanese/char.bin", "japanese/unk.dic", "japanese/dicrc",
        "japanese/mecabrc",
      ]
    case .mandarin: files += ["chinese/lexicon.json.zlib"]
    default: files += ["multilingual/\(language.rawValue).json.zlib"]
    }
    if ![.americanEnglish, .japanese, .mandarin].contains(language) {
      files += [
        "multilingual/config.json", "multilingual/tensors.json", "multilingual/weights.f32",
      ]
    }
    return files
  }

}

enum MisakiTTSInput {
  static func language(_ request: TTSRequest) throws -> MisakiLanguage {
    if let language = request.language { return try MisakiLanguage(gladeLanguage: language) }
    return try MisakiLanguage.language(forVoice: request.voice ?? "af_heart")
  }
  static func phonemes(_ request: TTSRequest, frontend: MisakiPhonemizer) throws -> String {
    if let prepared = request.preparedPhonemes { return prepared }
    switch request.input {
    case .phonemes(let value): return value
    case .text(let value):
      guard try language(request) == frontend.language else {
        throw TTSError.invalidRequest("The request and frontend languages differ")
      }
      return try frontend.phonemize(value).phonemes
    }
  }
}
