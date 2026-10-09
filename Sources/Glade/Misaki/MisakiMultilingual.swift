import Foundation
import Compression

/// Permissive pronunciation data and neural inference for Kokoro's non-CJK
/// languages. IPA is converted to Kokoro v1's phoneme alphabet before synthesis.
struct MisakiMultilingual: Sendable {
    let language: MisakiLanguage
    private let model: MisakiByT5
    private let lexicon: [String: String]
    private let words: NSRegularExpression
    init(directory: URL, language: MisakiLanguage) throws {
        self.language = language
        model = try MisakiByT5(directory: directory)
        let source = try Data(contentsOf: directory.appending(path: language.rawValue + ".json.zlib"))
        let limit = 32 * 1024 * 1024
        var output = [UInt8](repeating: 0, count: limit)
        let count = source.withUnsafeBytes { input in output.withUnsafeMutableBufferPointer { buffer in
            compression_decode_buffer(buffer.baseAddress!, limit, input.bindMemory(to: UInt8.self).baseAddress!, source.count, nil, COMPRESSION_ZLIB)
        } }
        guard count > 0, count < limit else { throw TTSError.invalidRequest("Invalid pronunciation lexicon") }
        lexicon = try JSONDecoder().decode([String: String].self, from: Data(output.prefix(count)))
        words = try NSRegularExpression(pattern: #"[\p{L}\p{M}]+(?:['’\-][\p{L}\p{M}]+)*|[^\s]"#)
    }
    func phonemize(_ input: String) throws -> (phonemes: String, tokens: [MisakiToken]) {
        let text = normalizeNumbers(input), string = text as NSString
        var tokens: [MisakiToken] = [], cache: [String: String] = [:]
        let matches = words.matches(in: text, range: NSRange(location: 0, length: string.length))
        for (index, match) in matches.enumerated() {
            let word = string.substring(with: match.range)
            let end = index + 1 < matches.count ? matches[index+1].range.location : string.length
            let whitespace = string.substring(with: NSRange(location: NSMaxRange(match.range), length: end - NSMaxRange(match.range)))
            let pronunciation: String
            if word.unicodeScalars.contains(where: CharacterSet.letters.contains) {
                if let existing = cache[word] { pronunciation = existing }
                else {
                    let value = try lexicon[word.lowercased()] ?? model.generate(word, language: Self.code(language)).phonemes
                    pronunciation = Self.canonicalize(value)
                    cache[word] = pronunciation
                }
            } else { pronunciation = Self.canonicalize(word) }
            tokens.append(MisakiToken(text: word, whitespace: whitespace, startUTF16: match.range.location, phonemes: pronunciation))
        }
        return (tokens.map { ($0.phonemes ?? "") + ($0.whitespace.isEmpty ? "" : " ") }.joined().trimmingCharacters(in: .whitespacesAndNewlines), tokens)
    }
    private func normalizeNumbers(_ input: String) -> String {
        let formatter = NumberFormatter()
        formatter.locale = Locale(identifier: language.rawValue.replacingOccurrences(of: "-", with: "_"))
        formatter.numberStyle = .spellOut
        return MisakiJapanese.replace(#"-?\d+(?:[.,]\d+)?"#, in: input) { value in
            let separator = value.contains(",") ? "," : "."
            let normalized = value.replacingOccurrences(of: separator, with: ".")
            guard let number = Decimal(string: normalized, locale: Locale(identifier: "en_US_POSIX")),
                  let text = formatter.string(from: NSDecimalNumber(decimal: number)) else { return value }
            return text
        }
    }
    static func code(_ language: MisakiLanguage) -> String {
        switch language {
        case .americanEnglish: "eng-us"
        case .britishEnglish: "eng-uk"
        case .spanish: "spa"
        case .french: "fra"
        case .hindi: "hin"
        case .italian: "ita"
        case .brazilianPortuguese: "por-bz"
        case .japanese, .mandarin: preconditionFailure("Use the dedicated CJK frontend")
        }
    }
    /// Representation changes only: affricate ties, diphthong symbols and
    /// IPA diacritics not represented in Kokoro's published vocabulary.
    static func canonicalize(_ input: String) -> String {
        var result = input.replacingOccurrences(of: "\u{0361}", with: "").replacingOccurrences(of: "\u{035c}", with: "")
        for (old, new) in [("aɪ", "I"), ("aʊ", "W"), ("dʒ", "ʤ"), ("dʑ", "ʥ"), ("dz", "ʣ"),
            ("eɪ", "A"), ("oʊ", "O"), ("əʊ", "Q"), ("tʃ", "ʧ"), ("tɕ", "ʨ"), ("ts", "ʦ"),
            ("ɔɪ", "Y"), ("ʱ", "ʰ"), ("ä", "a"), ("ɫ", "l")] {
            result = result.replacingOccurrences(of: old, with: new)
        }
        for mark in ["\u{032a}", "\u{0325}", "\u{032f}"] {
            result = result.replacingOccurrences(of: mark, with: "")
        }
        return result
    }
}
