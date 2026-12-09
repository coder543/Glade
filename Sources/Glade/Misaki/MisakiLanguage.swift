import Foundation

/// Kokoro v1's language profiles. English has separate American and British voices.
public enum MisakiLanguage: String, CaseIterable, Codable, Sendable, Identifiable {
  case americanEnglish = "en-US"
  case britishEnglish = "en-GB"
  case spanish = "es"
  case french = "fr-FR"
  case hindi = "hi"
  case italian = "it"
  case brazilianPortuguese = "pt-BR"
  case japanese = "ja"
  case mandarin = "zh"

  public var id: String { rawValue }
  public var name: String {
    switch self {
    case .americanEnglish: "English (US)"
    case .britishEnglish: "English (UK)"
    case .spanish: "Spanish"
    case .french: "French"
    case .hindi: "Hindi"
    case .italian: "Italian"
    case .brazilianPortuguese: "Portuguese (Brazil)"
    case .japanese: "Japanese"
    case .mandarin: "Mandarin Chinese"
    }
  }
  public var voicePrefix: Character {
    switch self {
    case .americanEnglish: "a"
    case .britishEnglish: "b"
    case .spanish: "e"
    case .french: "f"
    case .hindi: "h"
    case .italian: "i"
    case .brazilianPortuguese: "p"
    case .japanese: "j"
    case .mandarin: "z"
    }
  }
  public static func language(forVoice voice: String) throws -> Self {
    guard let value = allCases.first(where: { $0.voicePrefix == voice.first }) else {
      throw TTSError.invalidRequest("Unknown Kokoro voice language: \(voice)")
    }
    return value
  }
  public var gladeLanguage: GladeLanguage { GladeLanguage(identifier: rawValue)! }

  public init(gladeLanguage language: GladeLanguage) throws {
    switch language.identifier {
    case "en-GB", "en-UK":
      self = .britishEnglish
    case "en", "en-US":
      self = .americanEnglish
    default:
      switch language.code {
      case "es": self = .spanish
      case "fr": self = .french
      case "hi": self = .hindi
      case "it": self = .italian
      case "pt": self = .brazilianPortuguese
      case "ja": self = .japanese
      case "zh": self = .mandarin
      default:
        throw TTSError.unsupportedInput(
          "Unsupported Kokoro language: \(language.identifier)")
      }
    }
  }

  public init(identifier: String) throws {
    switch identifier.lowercased().replacingOccurrences(of: "_", with: "-") {
    case "a", "en", "english", "en-us": self = .americanEnglish
    case "b", "en-gb", "en-uk": self = .britishEnglish
    case "e", "es", "es-es", "spanish": self = .spanish
    case "f", "fr", "fr-fr", "french": self = .french
    case "h", "hi", "hi-in", "hindi": self = .hindi
    case "i", "it", "it-it", "italian": self = .italian
    case "p", "pt", "pt-br", "portuguese": self = .brazilianPortuguese
    case "j", "ja", "ja-jp", "japanese": self = .japanese
    case "z", "zh", "zh-cn", "cmn", "mandarin", "chinese": self = .mandarin
    default: throw TTSError.unsupportedInput("Unsupported Kokoro language: \(identifier)")
    }
  }
}
