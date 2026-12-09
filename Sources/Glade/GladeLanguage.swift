import Foundation

/// The one language representation across Glade's STT and TTS APIs.
///
/// `identifier` is a normalized BCP 47 tag: primary language subtag
/// lowercased and alias-canonicalized (`nb→no`, `fil→tl`, `cmn→zh`,
/// `jv→jw`), script titlecased, region uppercased, separators `-`.
/// `code` is the canonical primary subtag — the form catalog
/// `languageCodes`, bundle prompt dictionaries, and family language
/// lists are keyed by. Region is preserved in the identifier because
/// a few surfaces distinguish it (Kokoro US/GB English, Nemotron
/// regional prompt tags such as `sw-KE`); everywhere else `code` is
/// the operative value.
///
/// Constructing from an arbitrary `Locale` or string goes through
/// the same normalization, so alias handling lives in exactly one
/// place. `automatic` is the sentinel for model-side language
/// detection (Cohere/Nemotron prompt key `"auto"`); a nil language
/// on options/requests means "family default", which is `automatic`
/// for multilingual STT families and English elsewhere.
public struct GladeLanguage: Hashable, Sendable, Codable {
  public let identifier: String

  private static let aliases: [String: String] = [
    "nb": "no",
    "fil": "tl",
    "cmn": "zh",
    "jv": "jw",
  ]

  /// Canonical primary subtag (alias-mapped, region/script dropped).
  public var code: String {
    String(identifier.split(separator: "-", maxSplits: 1).first ?? "")
  }

  public var isAutomatic: Bool { identifier == "auto" }

  /// Region subtag when present (`en-US` → `US`, `zh-Hant-TW` → `TW`).
  public var region: String? {
    let parts = identifier.split(separator: "-").map(String.init)
    guard parts.count > 1 else { return nil }
    if parts[1].count == 2 { return parts[1] }
    return parts.count > 2 && parts[2].count == 2 ? parts[2] : nil
  }

  /// English display name for prompt surfaces that interpolate a
  /// language name (MOSS family processors). Falls back to the
  /// system's English-localized name, then "English".
  public var englishName: String {
    if isAutomatic { return "English" }
    if let name = Self.englishNames[code] { return name }
    return Locale(identifier: "en").localizedString(forIdentifier: identifier) ?? "English"
  }

  private static let englishNames: [String: String] = [
    "en": "English", "es": "Spanish", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "zh": "Chinese", "ja": "Japanese",
    "ko": "Korean", "ru": "Russian", "ar": "Arabic", "hi": "Hindi",
    "nl": "Dutch", "pl": "Polish", "tr": "Turkish", "vi": "Vietnamese",
    "th": "Thai", "id": "Indonesian", "uk": "Ukrainian", "sv": "Swedish",
    "no": "Norwegian", "da": "Danish", "fi": "Finnish", "cs": "Czech",
    "el": "Greek", "he": "Hebrew", "fa": "Persian", "ur": "Urdu",
    "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "sw": "Swahili",
    "yue": "Cantonese",
  ]

  public static let automatic = GladeLanguage(identifier: "auto")!
  public static let english = GladeLanguage(identifier: "en")!

  public init?(identifier raw: String) {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { return nil }
    if trimmed.lowercased() == "auto" {
      identifier = "auto"
      return
    }
    var parts = trimmed.replacingOccurrences(of: "_", with: "-")
      .split(separator: "-", omittingEmptySubsequences: false)
      .map(String.init)
    guard !parts.isEmpty, parts.allSatisfy({ !$0.isEmpty }) else { return nil }
    let primary = parts[0].lowercased()
    guard (2...3).contains(primary.count),
      primary.allSatisfy({ $0.isLetter && $0.isASCII })
    else { return nil }
    parts[0] = Self.aliases[primary] ?? primary
    var index = 1
    if index < parts.count, parts[index].count == 4, parts[index].allSatisfy({ $0.isLetter }) {
      parts[index] =
        parts[index].prefix(1).uppercased() + parts[index].dropFirst().lowercased()
      index += 1
    }
    if index < parts.count, parts[index].count == 2, parts[index].allSatisfy({ $0.isLetter }) {
      parts[index] = parts[index].uppercased()
      index += 1
    }
    while index < parts.count {
      parts[index] = parts[index].lowercased()
      index += 1
    }
    identifier = parts.joined(separator: "-")
  }

  /// A Locale with no usable language subtag yields nil; callers
  /// that want language detection should use `automatic` explicitly.
  public init?(locale: Locale) {
    // Start from ICU's canonical primary (deprecated in->id, iw->he,
    // extlang zh-min-nan->nan) rather than the raw identifier, then
    // re-attach the identifier's remaining subtags as written (the
    // SDK's maximal script/region defaults are not injected, so
    // GladeLanguage(locale:) hashes equal to the same identifier
    // parsed from a string).
    guard let primary = locale.language.languageCode?.identifier else { return nil }
    let rest = locale.identifier.replacingOccurrences(of: "_", with: "-")
      .split(separator: "-").map(String.init).dropFirst()
    self.init(identifier: ([primary] + rest).joined(separator: "-"))
  }

  /// True when this language's canonical code equals the given code
  /// (which is itself alias-canonicalized first).
  public func matches(code other: String) -> Bool {
    guard let other = GladeLanguage(identifier: other) else { return false }
    return code == other.code
  }

  public init(from decoder: Decoder) throws {
    let container = try decoder.singleValueContainer()
    let raw = try container.decode(String.self)
    guard let language = GladeLanguage(identifier: raw) else {
      throw DecodingError.dataCorruptedError(
        in: container, debugDescription: "invalid GladeLanguage identifier: \(raw)")
    }
    self = language
  }

  public func encode(to encoder: Encoder) throws {
    var container = encoder.singleValueContainer()
    try container.encode(identifier)
  }
}
