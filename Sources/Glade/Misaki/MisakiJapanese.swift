import Foundation
import MisakiMeCab

/// Native MeCab + UniDic analysis followed by Misaki's original Cutlet mapping.
final class MisakiJapanese: @unchecked Sendable {
    private struct Configuration: Decodable {
        let hepburn, extensions: [String: String]
        let words: [String]
    }
    struct Word {
        let surface, reading: String
        let characterType: Int
    }
    private final class Collected { var words: [Word] = [] }
    private let tagger: OpaquePointer
    private let lock = NSLock()
    private let table, extensions: [String: String]
    private let groups: Set<String>
    private static let small = Set("ゃゅょぁぃぅぇぉ")
    private static let repeatMarks = Set("〃々ゝゞヽ")

    init(directory: URL) throws {
        let config = try JSONDecoder().decode(Configuration.self,
            from: Data(contentsOf: directory.appending(path: "mapping.json")))
        table = config.hepburn; extensions = config.extensions; groups = Set(config.words)
        var error = [CChar](repeating: 0, count: 1024)
        let prepared = try MisakiJapaneseAssets.prepare(in: directory)
        guard let tagger = glade_mecab_create(prepared.path, &error, error.count) else {
            throw TTSError.invalidRequest("Japanese tokenizer: \(Self.errorMessage(error))")
        }
        self.tagger = tagger
    }
    deinit { glade_mecab_destroy(tagger) }

    func phonemize(_ input: String) throws -> String {
        let words = try analyze(normalize(input))
        var combined: [Word] = [], index = 0
        while index < words.count {
            let typeEnd = words[(index + 1)...].firstIndex { $0.characterType != words[index].characterType } ?? words.count
            let end = stride(from: typeEnd, through: index + 1, by: -1).first {
                groups.contains(words[index..<$0].map(\.surface).joined())
            } ?? index + 1
            combined.append(Word(surface: words[index..<end].map(\.surface).joined(),
                reading: words[index..<end].map(\.reading).joined(), characterType: words[index].characterType))
            index = end
        }
        var tokens: [(surface: String, space: Bool)] = []
        for word in combined {
            let sound = romanize(word)
            var space = false
            if "「『«".contains(word.surface) || "([".contains(sound), !tokens.isEmpty {
                tokens[tokens.count - 1].space = true
            } else if "」』»".contains(word.surface) || "]).,?!:".contains(sound) {
                if !tokens.isEmpty { tokens[tokens.count - 1].space = false }
                space = true
            } else if sound != " " { space = true }
            tokens.append((sound.replacingOccurrences(of: "っ", with: ""), space))
        }
        let output = tokens.map { $0.surface + ($0.space ? " " : "") }.joined()
        let collapsed = Self.replace(#"\s+"#, in: output.trimmingCharacters(in: .whitespacesAndNewlines)) { _ in " " }
            .replacingOccurrences(of: "(", with: "«").replacingOccurrences(of: ")", with: "»")
        return Self.replace(#"(?<![!",.:;?»—…”]) (?=ʔ)|(?<=ʔ) (?!["«“])"#, in: collapsed) { _ in "" }
    }

    func analyze(_ text: String) throws -> [Word] {
        try lock.withLock {
            let collected = Collected(), context = Unmanaged.passUnretained(collected).toOpaque()
            var error = [CChar](repeating: 0, count: 1024)
            let ok = glade_mecab_tokens(tagger, text, { surface, length, features, type, unknown, context in
                guard let surface, let features, let context else { return }
                let collector = Unmanaged<Collected>.fromOpaque(context).takeUnretainedValue()
                let value = String(decoding: UnsafeRawBufferPointer(start: surface, count: length), as: UTF8.self)
                let fields = MisakiJapanese.csv(String(cString: features))
                let pron = fields.count > 9 ? fields[9] : ""
                let kana = fields.count > 17 ? fields[17] : ""
                collector.words.append(Word(surface: value, reading: MisakiJapanese.hiragana(pron.isEmpty ? (kana.isEmpty ? value : kana) : pron),
                    characterType: type == 7 || unknown == 0 ? 6 : Int(type)))
            }, context, &error, error.count)
            guard ok != 0 else { throw TTSError.invalidRequest("Japanese tokenizer: \(Self.errorMessage(error))") }
            return collected.words
        }
    }
    private func normalize(_ input: String) -> String {
        var result = Self.replace(#"[〜～](?=\d)"#, in: input) { _ in "から" }
        for (old, new) in extensions { result = result.replacingOccurrences(of: old, with: new) }
        result = result.precomposedStringWithCompatibilityMapping
        return Self.replace(#"\d+"#, in: result) { " " + MisakiJapaneseNumbers.convert($0) }
    }
    private func romanize(_ word: Word) -> String {
        if word.surface.unicodeScalars.allSatisfy(\.isASCII) { return word.surface }
        if word.characterType == 3 { return word.surface.map { table[String($0)] ?? String($0) }.joined() }
        guard word.characterType == 6 else { return "" }
        let reading = Array(word.reading)
        return reading.indices.map { mapping(previous: $0 > 0 ? reading[$0-1] : nil,
            current: reading[$0], next: $0+1 < reading.count ? reading[$0+1] : nil) }.joined()
    }
    private func mapping(previous: Character?, current: Character, next: Character?) -> String {
        if Self.repeatMarks.contains(current) {
            if "ゝヽ".contains(current) { return previous.map(String.init) ?? "" }
            if "ゞヾ".contains(current), let previous,
               let index = Array("かきくけこさしすせそたちつてとはひふへほ").firstIndex(of: previous) {
                return table[String(Array("がぎぐげござじずぜぞだぢづでどばびぶべぼ")[index])] ?? ""
            }
            return ""
        }
        if let previous, let pair = table[String([previous, current])] { return pair }
        if let next, table[String([current, next])] != nil { return "" }
        if let next, Self.small.contains(next) {
            if current == "っ" { return "" }
            return String((table[String(current)] ?? "").dropLast()) + (table[String(next)] ?? "")
        }
        if Self.small.contains(current) { return "" }
        if current == "ー" { return "ː" }
        if current == "っ" { return "ʔ" }
        if current == "ん" {
            let sound = next.flatMap { table[String($0)] } ?? ""
            if let first = sound.first {
                if "mpb".contains(first) { return "m" }
                if "kɡ".contains(first) { return "ŋ" }
                if ["ɲ", "ʨ", "ʥ"].contains(where: sound.hasPrefix) { return "ɲ" }
                if "ntdɾz".contains(first) { return "n" }
            }
            return "ɴ"
        }
        return table[String(current)] ?? ""
    }
    static func hiragana(_ input: String) -> String {
        String(String.UnicodeScalarView(input.unicodeScalars.map {
            (0x30A1...0x30F6).contains($0.value) ? UnicodeScalar($0.value - 0x60)! : $0
        }))
    }
    static func csv(_ input: String) -> [String] {
        var fields: [String] = [], current = "", quoted = false
        for character in input {
            if character == "\"" { quoted.toggle() }
            else if character == "," && !quoted { fields.append(current); current = "" }
            else { current.append(character) }
        }
        fields.append(current); return fields
    }
    private static func errorMessage(_ input: [CChar]) -> String {
        String(decoding: input.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
    static func replace(_ pattern: String, in input: String, transform: (String) -> String) -> String {
        let string = input as NSString
        guard let expression = try? NSRegularExpression(pattern: pattern) else { preconditionFailure("Invalid frontend expression") }
        var result = input
        for match in expression.matches(in: input, range: NSRange(location: 0, length: string.length)).reversed() {
            result = (result as NSString).replacingCharacters(in: match.range, with: transform(string.substring(with: match.range)))
        }
        return result
    }
}

enum MisakiJapaneseNumbers {
    private static let digits = ["ゼロ", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"]
    static func convert(_ input: String) -> String {
        guard input.count <= 9, let value = Int(input), value >= 0 else { return "Number length too long, choose less than 10 digits" }
        if value == 0 { return digits[0] }
        if value < 10_000 { return group(value, standalone: true) }
        var result = ""
        if value >= 100_000_000 { result += digits[value / 100_000_000] + "おく" }
        let middle = value / 10_000 % 10_000
        if middle > 0 { result += group(middle, standalone: false) + "まん" }
        return result + group(value % 10_000, standalone: false)
    }
    private static func group(_ value: Int, standalone: Bool) -> String {
        var result = ""
        let thousand = value / 1000, hundred = value / 100 % 10, ten = value / 10 % 10, unit = value % 10
        if thousand > 0 {
            result += [1: standalone ? "せん" : "いっせん", 3: "さんぜん", 8: "はっせん"][thousand] ?? digits[thousand] + "せん"
        }
        if hundred > 0 { result += [1: "ひゃく", 3: "さんびゃく", 6: "ろっぴゃく", 8: "はっぴゃく"][hundred] ?? digits[hundred] + "ひゃく" }
        if ten > 0 { result += (ten == 1 ? "" : digits[ten]) + "じゅう" }
        if unit > 0 { result += digits[unit] }
        return result
    }
}
