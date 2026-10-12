import Compression
import Foundation

struct MisakiContext: Sendable {
  var futureVowel: Bool?
  var futureTo = false
}

/// Complete English lexical stage, kept separate from tokenization and the
/// trained fallback. Gold/silver priorities and POS variants remain distinct.
struct MisakiEnglishLexicon: Sendable {
  enum Entry: Decodable, Sendable {
    case text(String)
    case variants([String: String?])
    init(from decoder: any Decoder) throws {
      let value = try decoder.singleValueContainer()
      if let text = try? value.decode(String.self) {
        self = .text(text)
      } else {
        self = .variants(try value.decode([String: String?].self))
      }
    }
    func value(_ key: String? = nil) -> String? {
      switch self {
      case .text(let value): value
      case .variants(let values): key.flatMap { values[$0] ?? nil } ?? values["DEFAULT"] ?? nil
      }
    }
  }
  let british: Bool
  let golds, silvers: [String: Entry]
  static let vowels = Set("AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ")
  static let consonants = Set("bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ")
  static let nonQuotePunctuation = Set(";:,.!?—…")
  static let symbols = ["%": "percent", "&": "and", "+": "plus", "@": "at"]
  static let currencies = ["$": ("dollar", "cent"), "£": ("pound", "pence"), "€": ("euro", "cent")]
  init(directory: URL, british: Bool = false) throws {
    self.british = british
    let prefix = british ? "gb" : "us"
    golds = Self.grow(try Self.load(directory.appending(path: prefix + "_gold.json")))
    silvers = Self.grow(try Self.load(directory.appending(path: prefix + "_silver.json")))
  }
  private static func load(_ url: URL) throws -> [String: Entry] {
    let compressed = url.appendingPathExtension("zlib")
    let source = try Data(contentsOf: compressed)
    let limit = 12 * 1024 * 1024
    var output = [UInt8](repeating: 0, count: limit)
    let count = source.withUnsafeBytes { bytes in
      output.withUnsafeMutableBufferPointer { destination in
        compression_decode_buffer(
          destination.baseAddress!, limit, bytes.bindMemory(to: UInt8.self).baseAddress!,
          source.count, nil, COMPRESSION_ZLIB)
      }
    }
    guard count > 0, count < limit else {
      throw TTSError.invalidRequest("Invalid Misaki dictionary")
    }
    let data = Data(output.prefix(count))
    return try JSONDecoder().decode([String: Entry].self, from: data)
  }
  static func capitalize(_ word: String) -> String {
    word.prefix(1).uppercased() + word.dropFirst().lowercased()
  }
  private static func grow(_ entries: [String: Entry]) -> [String: Entry] {
    var result: [String: Entry] = [:]
    for (key, value) in entries where key.count >= 2 {
      if key == key.lowercased(), key != capitalize(key) {
        result[capitalize(key)] = value
      } else if key == capitalize(key.lowercased()) {
        result[key.lowercased()] = value
      }
    }
    return result.merging(entries) { _, original in original }
  }
  static func stress(_ value: String?, _ stress: Double?) -> String? {
    guard let value, let stress else { return value }
    if stress < -1 {
      return value.replacingOccurrences(of: "ˈ", with: "").replacingOccurrences(of: "ˌ", with: "")
    }
    if stress == -1 || ([0, -0.5].contains(stress) && value.contains("ˈ")) {
      return value.replacingOccurrences(of: "ˌ", with: "").replacingOccurrences(of: "ˈ", with: "ˌ")
    }
    if [0, 0.5, 1].contains(stress), !value.contains("ˈ"), !value.contains("ˌ") {
      return restress(value, mark: "ˌ")
    }
    if stress >= 1, !value.contains("ˈ"), value.contains("ˌ") {
      return value.replacingOccurrences(of: "ˌ", with: "ˈ")
    }
    if stress > 1, !value.contains("ˈ"), !value.contains("ˌ") { return restress(value, mark: "ˈ") }
    return value
  }
  private static func restress(_ value: String, mark: Character) -> String {
    guard value.contains(where: { vowels.contains($0) }) else { return value }
    let characters = Array(String(mark) + value)
    var indexed = characters.enumerated().map { (Double($0.offset), $0.element) }
    for i in characters.indices where characters[i] == "ˈ" || characters[i] == "ˌ" {
      if let vowel = characters[i...].indices.first(where: { vowels.contains(characters[$0]) }) {
        indexed[i].0 = Double(vowel) - 0.5
      }
    }
    return String(indexed.sorted { $0.0 < $1.0 }.map(\.1))
  }
  static func parent(_ tag: String?) -> String? {
    guard let tag else { return nil }
    if tag.hasPrefix("VB") { return "VERB" }
    if tag.hasPrefix("NN") { return "NOUN" }
    if tag.hasPrefix("ADV") || tag.hasPrefix("RB") { return "ADV" }
    if tag.hasPrefix("ADJ") || tag.hasPrefix("JJ") { return "ADJ" }
    return tag
  }
  func known(_ word: String) -> Bool {
    if golds[word] != nil || silvers[word] != nil || Self.symbols[word] != nil { return true }
    guard word.allSatisfy({ $0.isASCII && ($0.isLetter || $0 == "'" || $0 == "-") }),
      word.allSatisfy(\.isLetter)
    else { return false }
    return word.count == 1 || (word == word.uppercased() && golds[word.lowercased()] != nil)
      || word.dropFirst() == word.dropFirst().uppercased()
  }
  func lookup(_ input: String, tag: String?, stress: Double?, context: MisakiContext?) -> (
    String?, Int?
  ) {
    var word = input
    var proper = false
    if word == word.uppercased(), golds[word] == nil {
      word = word.lowercased()
      proper = tag == "NNP"
    }
    var value = golds[word]
    var rating = 4
    if value == nil && !proper {
      value = silvers[word]
      rating = 3
    }
    var key = tag
    if case .variants(let variants) = value {
      if let context, context.futureVowel == nil, variants.keys.contains("None") {
        key = "None"
      } else if key == nil || !variants.keys.contains(key!) {
        key = Self.parent(key)
      }
    }
    let sound = value?.value(key)
    if sound == nil || (proper && sound?.contains("ˈ") == false), let acronym = acronym(word) {
      return (acronym, 3)
    }
    return (Self.stress(sound, stress), rating)
  }
  private func acronym(_ word: String) -> String? {
    let letters = word.filter(\.isLetter).map { golds[String($0).uppercased()]?.value() }
    guard !letters.isEmpty, letters.allSatisfy({ $0 != nil }),
      let sound = Self.stress(letters.compactMap { $0 }.joined(), 0)
    else { return nil }
    guard let last = sound.range(of: "ˌ", options: .backwards) else { return sound }
    return String(sound[..<last.lowerBound]) + "ˈ" + sound[last.upperBound...]
  }
  func transcribe(_ token: MisakiToken, context: MisakiContext) -> (String?, Int?) {
    let raw = token.alias ?? token.text
    let word = raw.replacingOccurrences(of: "‘", with: "'").replacingOccurrences(of: "’", with: "'")
      .precomposedStringWithCompatibilityMapping
    let normalized = word.unicodeScalars.map { scalar -> String in
      if [.decimal, .digit].contains(scalar.properties.numericType),
        let number = scalar.properties.numericValue, number.rounded() == number
      {
        return String(Int(number))
      }
      return String(scalar)
    }.joined()
    let caps: Double? =
      normalized == normalized.lowercased()
      ? nil : (normalized == normalized.uppercased() ? 2 : 0.5)
    let result = getWord(normalized, tag: token.tag, stress: caps, context: context)
    if let sound = result.0 {
      let currency = token.currency.flatMap { Self.currencies[$0]?.0 }.flatMap {
        stem($0 + "s", kind: "s", tag: nil, stress: nil, context: nil).0
      }
      return (Self.stress(sound + (currency.map { " " + $0 } ?? ""), token.stress), result.1)
    }
    if Self.isNumber(normalized, isHead: token.isHead) {
      let number = number(
        normalized, currency: token.currency, isHead: token.isHead, flags: token.numberFlags)
      return (Self.stress(number.0, token.stress), number.1)
    }
    return (nil, nil)
  }
  private func special(_ word: String, tag: String?, stress: Double?, context: MisakiContext?)
    -> String?
  {
    if tag == "ADD", [".", "/"].contains(word) {
      return lookup(word == "." ? "dot" : "slash", tag: nil, stress: -0.5, context: context).0
    }
    if let symbol = Self.symbols[word] {
      return lookup(symbol, tag: nil, stress: nil, context: context).0
    }
    let stripped = word.trimmingCharacters(in: CharacterSet(charactersIn: "."))
    if stripped.contains("."), word.replacingOccurrences(of: ".", with: "").allSatisfy(\.isLetter),
      (word.split(separator: ".").map(\.count).max() ?? 0) < 3
    {
      return acronym(word)
    }
    if ["a", "A"].contains(word) { return tag == "DT" ? "ɐ" : "ˈA" }
    if ["am", "Am", "AM"].contains(word) {
      if tag?.hasPrefix("NN") == true { return acronym(word) }
      return context?.futureVowel == nil || word != "am" || (stress ?? 0) > 0
        ? golds["am"]?.value() : "ɐm"
    }
    if ["an", "An", "AN"].contains(word) {
      return word == "AN" && tag?.hasPrefix("NN") == true ? acronym(word) : "ɐn"
    }
    if word == "I", tag == "PRP" { return "ˌI" }
    if ["by", "By", "BY"].contains(word), Self.parent(tag) == "ADV" { return "bˈI" }
    if ["to", "To"].contains(word) || (word == "TO" && ["TO", "IN"].contains(tag ?? "")) {
      guard let vowel = context?.futureVowel else { return golds["to"]?.value() }
      return vowel ? "tʊ" : "tə"
    }
    if ["in", "In"].contains(word) || (word == "IN" && tag != "NNP") {
      return (context?.futureVowel == nil || tag != "IN" ? "ˈ" : "") + "ɪn"
    }
    if ["the", "The"].contains(word) || (word == "THE" && tag == "DT") {
      return context?.futureVowel == true ? "ði" : "ðə"
    }
    if tag == "IN", ["vs", "vs."].contains(word.lowercased()) {
      return lookup("versus", tag: nil, stress: nil, context: context).0
    }
    if ["used", "Used", "USED"].contains(word) {
      return golds["used"]?.value(
        ["VBD", "JJ"].contains(tag ?? "") && context?.futureTo == true ? "VBD" : "DEFAULT")
    }
    return nil
  }
  private func getWord(_ input: String, tag: String?, stress: Double?, context: MisakiContext?) -> (
    String?, Int?
  ) {
    if let value = special(input, tag: tag, stress: stress, context: context) { return (value, 4) }
    var word = input
    let lower = word.lowercased()
    if word.count > 1, word.replacingOccurrences(of: "'", with: "").allSatisfy(\.isLetter),
      word != lower,
      tag != "NNP" || word.count > 7, golds[word] == nil, silvers[word] == nil,
      word == word.uppercased() || word.dropFirst() == word.dropFirst().lowercased()
    {
      if golds[lower] != nil || silvers[lower] != nil
        || ["s", "ed", "ing"].contains(where: {
          stem(lower, kind: $0, tag: tag, stress: stress, context: context).0 != nil
        })
      {
        word = lower
      }
    }
    if known(word) { return lookup(word, tag: tag, stress: stress, context: context) }
    if word.hasSuffix("s'"), known(String(word.dropLast(2)) + "'s") {
      return lookup(String(word.dropLast(2)) + "'s", tag: tag, stress: stress, context: context)
    }
    if word.hasSuffix("'"), known(String(word.dropLast())) {
      return lookup(String(word.dropLast()), tag: tag, stress: stress, context: context)
    }
    for kind in ["s", "ed", "ing"] {
      let result = stem(
        word, kind: kind, tag: tag, stress: kind == "ing" ? stress ?? 0.5 : stress, context: context
      )
      if result.0 != nil { return result }
    }
    return (nil, nil)
  }
  func stem(_ word: String, kind: String, tag: String?, stress: Double?, context: MisakiContext?)
    -> (String?, Int?)
  {
    let base: String
    switch kind {
    case "s":
      guard word.count >= 3, word.hasSuffix("s") else { return (nil, nil) }
      if !word.hasSuffix("ss"), known(String(word.dropLast())) {
        base = String(word.dropLast())
      } else if word.hasSuffix("'s")
        || (word.count > 4 && word.hasSuffix("es") && !word.hasSuffix("ies")),
        known(String(word.dropLast(2)))
      {
        base = String(word.dropLast(2))
      } else if word.count > 4, word.hasSuffix("ies"), known(String(word.dropLast(3)) + "y") {
        base = String(word.dropLast(3)) + "y"
      } else {
        return (nil, nil)
      }
    case "ed":
      guard word.count >= 4, word.hasSuffix("d") else { return (nil, nil) }
      if !word.hasSuffix("dd"), known(String(word.dropLast())) {
        base = String(word.dropLast())
      } else if word.count > 4, word.hasSuffix("ed"), !word.hasSuffix("eed"),
        known(String(word.dropLast(2)))
      {
        base = String(word.dropLast(2))
      } else {
        return (nil, nil)
      }
    default:
      guard word.count >= 5, word.hasSuffix("ing") else { return (nil, nil) }
      if word.count > 5, known(String(word.dropLast(3))) {
        base = String(word.dropLast(3))
      } else if known(String(word.dropLast(3)) + "e") {
        base = String(word.dropLast(3)) + "e"
      } else if word.count > 5,
        word.range(of: #"([bcdgklmnprstvxz])\1ing$|cking$"#, options: .regularExpression) != nil,
        known(String(word.dropLast(4)))
      {
        base = String(word.dropLast(4))
      } else {
        return (nil, nil)
      }
    }
    let result = lookup(base, tag: tag, stress: stress, context: context)
    return (inflect(result.0, kind: kind), result.1)
  }
  private func inflect(_ sound: String?, kind: String) -> String? {
    guard let sound, !sound.isEmpty, let last = sound.last else { return nil }
    if kind == "s" {
      return sound
        + ("ptkfθ".contains(last)
          ? "s" : "szʃʒʧʤ".contains(last) ? (british ? "ɪ" : "ᵻ") + "z" : "z")
    }
    let previous = sound.dropLast().last
    let flap = !british && previous.map { "AIOWYiuæɑəɛɪɹʊʌ".contains($0) } == true
    if kind == "ing" {
      if british && "əː".contains(last) { return nil }
      return last == "t" && flap ? String(sound.dropLast()) + "ɾɪŋ" : sound + "ɪŋ"
    }
    if "pkfθʃsʧ".contains(last) { return sound + "t" }
    if last == "d" { return sound + (british ? "ɪ" : "ᵻ") + "d" }
    if last != "t" { return sound + "d" }
    if british || sound.count < 2 { return sound + "ɪd" }
    return flap ? String(sound.dropLast()) + "ɾᵻd" : sound + "ᵻd"
  }
  private static func isNumber(_ word: String, isHead: Bool) -> Bool {
    var value = word
    guard value.contains(where: { $0.isASCII && $0.isNumber }) else { return false }
    for suffix in ["ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s"]
    where value.hasSuffix(suffix) {
      value = String(value.dropLast(suffix.count))
      break
    }
    return value.enumerated().allSatisfy { index, char in
      char.isASCII && char.isNumber || ",.".contains(char) || (isHead && index == 0 && char == "-")
    }
  }
  private func number(_ input: String, currency: String?, isHead: Bool, flags: String) -> (
    String?, Int?
  ) {
    let suffix = input.range(of: #"[a-z']+$"#, options: .regularExpression).map {
      String(input[$0])
    }
    var word = suffix.map { String(input.dropLast($0.count)) } ?? input
    var result: [(String?, Int?)] = []
    if word.hasPrefix("-") {
      result.append(lookup("minus", tag: nil, stress: nil, context: nil))
      word.removeFirst()
    }
    func extend(_ words: [String]?, first: Bool = true) {
      guard let words else { return }
      for (index, word) in words.enumerated() {
        if word != "and" || flags.contains("&") {
          if first, index == 0, words.count > 1, word == "one", flags.contains("a") {
            result.append(("ə", 4))
          } else {
            result.append(lookup(word, tag: nil, stress: word == "point" ? -2 : nil, context: nil))
          }
        } else if flags.contains("n"), !result.isEmpty, let last = result.last?.0 {
          result[result.count - 1].0 = last + "ən"
        }
      }
    }
    let digits = word.replacingOccurrences(of: ",", with: "")
    let ordinal = ["st", "nd", "rd", "th"].contains(suffix ?? "")
    if word.allSatisfy(\.isNumber), ordinal {
      extend(MisakiNumbers.ordinal(word))
    } else if result.isEmpty, word.count == 4, Self.currencies[currency ?? ""] == nil,
      word.allSatisfy(\.isNumber)
    {
      extend(MisakiNumbers.year(word))
    } else if !isHead, !word.contains(".") {
      if digits.first == "0" || digits.count > 3 {
        for char in digits { extend(MisakiNumbers.cardinal(String(char)), first: false) }
      } else if digits.count == 3, !digits.hasSuffix("00") {
        extend(MisakiNumbers.cardinal(String(digits.prefix(1))))
        if digits.dropFirst().first == "0" {
          result.append(lookup("O", tag: nil, stress: -2, context: nil))
          extend(MisakiNumbers.cardinal(String(digits.suffix(1))), first: false)
        } else {
          extend(MisakiNumbers.cardinal(String(digits.dropFirst())), first: false)
        }
      } else {
        extend(MisakiNumbers.cardinal(digits))
      }
    } else if word.filter({ $0 == "." }).count > 1 || !isHead {
      var first = true
      for part in digits.split(separator: ".", omittingEmptySubsequences: false) {
        if !part.isEmpty {
          if part.first == "0"
            || (part.count != 2 && part.dropFirst().contains(where: { $0 != "0" }))
          {
            for char in part { extend(MisakiNumbers.cardinal(String(char)), first: false) }
          } else {
            extend(MisakiNumbers.cardinal(String(part)), first: first)
          }
        }
        first = false
      }
    } else if let units = Self.currencies[currency ?? ""], Self.isCurrency(word) {
      let pieces = digits.split(separator: ".", omittingEmptySubsequences: false)
      var pairs = zip(pieces, [units.0, units.1]).map { (Int($0.0) ?? 0, $0.1) }
      if pairs.count > 1 {
        if pairs[1].0 == 0 { pairs.removeLast() } else if pairs[0].0 == 0 { pairs.removeFirst() }
      }
      for (i, pair) in pairs.enumerated() {
        if i > 0 { result.append(lookup("and", tag: nil, stress: nil, context: nil)) }
        extend(MisakiNumbers.cardinal(String(pair.0)), first: i == 0)
        result.append(
          abs(pair.0) != 1 && pair.1 != "pence"
            ? stem(pair.1 + "s", kind: "s", tag: nil, stress: nil, context: nil)
            : lookup(pair.1, tag: nil, stress: nil, context: nil))
      }
    } else if word.hasPrefix(".") {
      extend(
        ["point"]
          + word.dropFirst().compactMap { $0.wholeNumberValue.map { MisakiNumbers.small[$0] } })
    } else {
      extend(
        word.contains(".")
          ? MisakiNumbers.decimal(digits)
          : ordinal ? MisakiNumbers.ordinal(digits) : MisakiNumbers.cardinal(digits))
    }
    guard !result.isEmpty, result.allSatisfy({ $0.0 != nil }) else { return (nil, nil) }
    let sound = result.compactMap(\.0).joined(separator: " ")
    let rating = result.compactMap(\.1).min()
    if ["s", "'s"].contains(suffix ?? "") { return (inflect(sound, kind: "s"), rating) }
    if ["ed", "'d"].contains(suffix ?? "") { return (inflect(sound, kind: "ed"), rating) }
    if suffix == "ing" { return (inflect(sound, kind: "ing"), rating) }
    return (sound, rating)
  }
  private static func isCurrency(_ word: String) -> Bool {
    if !word.contains(".") { return true }
    let parts = word.split(separator: ".", omittingEmptySubsequences: false)
    return parts.count == 2 && parts[1].count < 3
  }
}
