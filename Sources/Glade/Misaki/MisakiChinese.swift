import Foundation
import Compression

/// Kokoro v1 Mandarin: cn2an normalization, Jieba DAG/HMM segmentation and
/// pypinyin phrase readings mapped through Misaki's original IPA/tone inventory.
struct MisakiChinese: Sendable {
    private struct Configuration: Decodable {
        let characters, phrases: [String: String]
        let frequencies: [String: Int]
        let total: Int
        let hmm_start: [String: Double]
        let hmm_transition, hmm_emission: [String: [String: Double]]
    }
    private let data: Configuration
    private let wordPrefixes, phrasePrefixes: Set<String>
    private static let minimum = -3.14e100
    private static let states = ["B", "M", "E", "S"]
    private static let previous = [[2, 3], [1, 0], [0, 1], [3, 2]]

    init(directory: URL) throws {
        data = try JSONDecoder().decode(Configuration.self, from: Self.decode(directory.appending(path: "lexicon.json.zlib")))
        guard data.total > 0 else { throw TTSError.invalidRequest("Invalid Mandarin segmentation data") }
        wordPrefixes = Self.prefixes(data.frequencies.keys)
        phrasePrefixes = Self.prefixes(data.phrases.keys)
    }
    private static func prefixes(_ words: Dictionary<String, Int>.Keys) -> Set<String> {
        Set(words.flatMap { word -> [String] in
            let chars = Array(word); return chars.indices.map { String(chars[...$0]) }
        })
    }
    private static func prefixes(_ words: Dictionary<String, String>.Keys) -> Set<String> {
        Set(words.flatMap { word -> [String] in
            let chars = Array(word); return chars.indices.map { String(chars[...$0]) }
        })
    }
    private static func decode(_ url: URL) throws -> Data {
        let source = try Data(contentsOf: url)
        for limit in [16, 32, 64].map({ $0 * 1024 * 1024 }) {
            var result = [UInt8](repeating: 0, count: limit)
            let count = source.withUnsafeBytes { input in result.withUnsafeMutableBufferPointer { output in
                compression_decode_buffer(output.baseAddress!, limit, input.bindMemory(to: UInt8.self).baseAddress!, source.count, nil, COMPRESSION_ZLIB)
            } }
            if count > 0, count < limit { return Data(result.prefix(count)) }
        }
        throw TTSError.invalidRequest("Invalid Mandarin dictionary")
    }
    func phonemize(_ input: String) -> String {
        var text = MisakiChineseNumbers.normalize(input)
        for (old, new) in ["、": ", ", "，": ", ", "。": ". ", "．": ". ", "！": "! ",
            "：": ": ", "；": "; ", "？": "? ", "«": " “", "»": "” ", "《": " “", "》": "” ",
            "「": " “", "」": "” ", "【": " “", "】": "” ", "（": " (", "）": ") "] {
            text = text.replacingOccurrences(of: old, with: new)
        }
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let characters = Array(text)
        var result = "", first = 0
        while first < characters.count {
            let chinese = Self.isHan(characters[first]), end = characters[(first+1)...].firstIndex { Self.isHan($0) != chinese } ?? characters.count
            let segment = String(characters[first..<end])
            result += chinese ? segmentWords(segment).map(pronunciation).joined(separator: " ") : segment
            first = end
        }
        return result.replacingOccurrences(of: "\u{032f}", with: "")
    }
    private static func isHan(_ character: Character) -> Bool {
        character.unicodeScalars.count == 1 && (0x4E00...0x9FFF).contains(character.unicodeScalars.first!.value)
    }
    private func pronunciation(_ word: String) -> String {
        let characters = Array(word)
        var result = "", first = 0
        while first < characters.count {
            var fragment = "", end: Int?, sound: String?
            for index in first..<characters.count {
                fragment.append(characters[index])
                guard phrasePrefixes.contains(fragment) else { break }
                if let value = data.phrases[fragment] { end = index + 1; sound = value }
            }
            if let end, let sound { result += sound; first = end }
            else { result += data.characters[String(characters[first])] ?? String(characters[first]); first += 1 }
        }
        return result
    }
    func segmentWords(_ input: String) -> [String] {
        let characters = Array(input), count = characters.count
        guard count > 0 else { return [] }
        var scores = [Double](repeating: 0, count: count + 1), ends = [Int](repeating: 0, count: count)
        let total = log(Double(data.total))
        for first in stride(from: count - 1, through: 0, by: -1) {
            var fragment = "", choices: [(end: Int, frequency: Int)] = []
            for index in first..<count {
                fragment.append(characters[index])
                guard wordPrefixes.contains(fragment) else { break }
                if let frequency = data.frequencies[fragment], frequency > 0 { choices.append((index, frequency)) }
            }
            if choices.isEmpty { choices = [(first, 1)] }
            var best = -Double.infinity, end = first
            for choice in choices {
                let score = log(Double(choice.frequency)) - total + scores[choice.end + 1]
                if score > best || (score == best && choice.end > end) { best = score; end = choice.end }
            }
            scores[first] = best; ends[first] = end + 1
        }
        var words: [String] = [], buffer = "", first = 0
        func flush() {
            guard !buffer.isEmpty else { return }
            if buffer.count == 1 { words.append(buffer) }
            else if data.frequencies[buffer] == nil { words += hmm(buffer) }
            else { words += buffer.map(String.init) }
            buffer = ""
        }
        while first < count {
            let end = ends[first], word = String(characters[first..<end])
            if end == first + 1 { buffer += word }
            else { flush(); words.append(word) }
            first = end
        }
        flush(); return words
    }
    private func hmm(_ input: String) -> [String] {
        let characters = Array(input), count = characters.count
        guard count > 0 else { return [] }
        var scores = Self.states.map { (data.hmm_start[$0] ?? Self.minimum) + (data.hmm_emission[$0]?[String(characters[0])] ?? Self.minimum) }
        var previous = [[Int]](repeating: [Int](repeating: 0, count: 4), count: count)
        for position in 1..<count {
            var next = [Double](repeating: 0, count: 4)
            for state in 0..<4 {
                let emission = data.hmm_emission[Self.states[state]]?[String(characters[position])] ?? Self.minimum
                var best = -Double.infinity, parent = 0
                for prior in Self.previous[state] {
                    let score = scores[prior] + (data.hmm_transition[Self.states[prior]]?[Self.states[state]] ?? Self.minimum) + emission
                    if score > best || (score == best && Self.states[prior] > Self.states[parent]) { best = score; parent = prior }
                }
                previous[position][state] = parent; next[state] = best
            }
            scores = next
        }
        var labels = [Int](repeating: 0, count: count)
        labels[count - 1] = scores[2] > scores[3] ? 2 : 3
        if count > 1 { for position in stride(from: count - 1, through: 1, by: -1) { labels[position - 1] = previous[position][labels[position]] } }
        var result: [String] = [], first = 0, consumed = 0
        for position in 0..<count {
            if labels[position] == 0 { first = position }
            else if labels[position] == 2 { result.append(String(characters[first...position])); consumed = position + 1 }
            else if labels[position] == 3 { result.append(String(characters[position])); consumed = position + 1 }
        }
        if consumed < count { result.append(String(characters[consumed...])) }
        return result
    }
}

enum MisakiChineseNumbers {
    private static let digits = Array("零一二三四五六七八九")
    private static let units = ["", "十", "百", "千", "万", "十", "百", "千", "亿", "十", "百", "千", "万", "十", "百", "千"]
    static func number(_ input: String, direct: Bool = false) -> String {
        var value = input, sign = ""
        if value.hasPrefix("-") { sign = "负"; value.removeFirst() }
        guard value.allSatisfy({ $0.isASCII && ($0.isNumber || $0 == ".") }) else { return input }
        if direct { return sign + value.map { $0 == "." ? "点" : String(digits[$0.wholeNumberValue!]) }.joined() }
        let parts = value.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count <= 2 else { return input }
        var integer = String(parts[0].drop(while: { $0 == "0" }))
        if integer.isEmpty { integer = "0" }
        guard integer.count <= units.count else { return input }
        let characters = Array(integer)
        var result = ""
        for (index, character) in characters.enumerated() {
            let position = characters.count - index - 1, digit = character.wholeNumberValue!
            if digit != 0 { result += String(digits[digit]) + units[position] }
            else {
                if position.isMultiple(of: 4) { result += "零" + units[position] }
                if index > 0, result.last != "零" { result += "零" }
            }
        }
        for (old, new) in [("零零", "零"), ("零万", "万"), ("零亿", "亿"), ("亿万", "亿")] { result = result.replacingOccurrences(of: old, with: new) }
        result = String(result.drop(while: { $0 == "零" }).reversed().drop(while: { $0 == "零" }).reversed())
        result = MisakiJapanese.replace(#"([万亿])零(?=[一二三四五六七八九]千)"#, in: result) { String($0.prefix(1)) }
        if result.hasPrefix("一十") { result.removeFirst() }
        if result.isEmpty { result = "零" }
        if parts.count == 2, !parts[1].isEmpty { result += "点" + parts[1].prefix(16).map { String(digits[$0.wholeNumberValue!]) }.joined() }
        return sign + result
    }
    static func normalize(_ input: String) -> String {
        let measure = "斤|克|千克|公斤|吨|米|厘米|毫米|公里|升|毫升|元|角|分|个|只|条|张|块|瓶|杯|份|本|辆|台|匹|头|位|亩|小时|分钟|秒|天|半"
        var result = MisakiJapanese.replace(#"\d+(\.\d+)?-\d+(\.\d+)?(?=("# + measure + "))", in: input) {
            $0.split(separator: "-").map { number(String($0)) }.joined(separator: "到")
        }
        result = MisakiJapanese.replace(#"(\d{2,4}年)?(\d{1,2}月)?(\d{1,2}日)?"#, in: result) { date in
            let year = MisakiJapanese.replace(#"\d+(?=年)"#, in: date) { number($0, direct: true) }
            return MisakiJapanese.replace(#"\d+"#, in: year) { number($0) }
        }
        result = MisakiJapanese.replace(#"\d+/\d+"#, in: result) { fraction in
            let halves = fraction.split(separator: "/"); return number(String(halves[1])) + "分之" + number(String(halves[0]))
        }
        result = MisakiJapanese.replace(#"-?(\d+\.)?\d+%"#, in: result) { "百分之" + number(String($0.dropLast())) }
        result = MisakiJapanese.replace(#"\d+℃"#, in: result) { number(String($0.dropLast())) + "摄氏度" }
        return MisakiJapanese.replace(#"-?(\d+\.)?\d+"#, in: result) { number($0) }
    }
}
