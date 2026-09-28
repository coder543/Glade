import Foundation

/// Qwen's byte-level BPE and forced-alignment text convention. No generation.
struct QwenAlignmentTokenizer: Sendable {
    private let vocabulary: [String: Int]
    private let merges: [Pair: Merge]
    private let byteTokens: [Int]
    private let expression: NSRegularExpression
    private struct Pair: Hashable, Sendable { let left: Int; let right: Int }
    private struct Merge: Sendable { let rank: Int; let token: Int }

    init(data: Data) throws {
        struct Spec: Decodable {
            struct Model: Decodable {
                let type: String
                let vocab: [String: Int]
                let merges: [[String]]
            }
            let model: Model
        }
        let spec = try JSONDecoder().decode(Spec.self, from: data)
        guard spec.model.type == "BPE" else { throw GraniteError.invalidBundle("Qwen requires byte-level BPE") }
        vocabulary = spec.model.vocab
        var bytes = Array(33...126) + Array(161...172) + Array(174...255)
        var scalars = bytes
        for byte in 0...255 where !bytes.contains(byte) {
            bytes.append(byte); scalars.append(256 + scalars.count - 188)
        }
        var byteIDs = [Int](repeating: -1, count: 256)
        for (byte, scalar) in zip(bytes, scalars) {
            guard let id = vocabulary[String(UnicodeScalar(scalar)!)] else {
                throw GraniteError.invalidBundle("Qwen tokenizer is missing a byte")
            }
            byteIDs[byte] = id
        }
        byteTokens = byteIDs
        var pairs: [Pair: Merge] = [:]
        for (rank, pair) in spec.model.merges.enumerated() {
            guard pair.count == 2, let left = vocabulary[pair[0]], let right = vocabulary[pair[1]],
                  let token = vocabulary[pair[0] + pair[1]] else {
                throw GraniteError.invalidBundle("invalid Qwen BPE merge")
            }
            pairs[Pair(left: left, right: right)] = Merge(rank: rank, token: token)
        }
        merges = pairs
        expression = try NSRegularExpression(pattern:
            #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)
    }

    func encode(_ text: String) throws -> [Int] {
        let normalized = text.precomposedStringWithCanonicalMapping
        let string = normalized as NSString
        var result: [Int] = []
        for match in expression.matches(in: normalized, range: NSRange(location: 0, length: string.length)) {
            var tokens = string.substring(with: match.range).utf8.map { byteTokens[Int($0)] }
            while tokens.count > 1 {
                var best: (index: Int, merge: Merge)?
                for index in 0..<(tokens.count - 1) {
                    if let candidate = merges[Pair(left: tokens[index], right: tokens[index + 1])],
                       best == nil || candidate.rank < best!.merge.rank {
                        best = (index, candidate)
                    }
                }
                guard let best else { break }
                tokens[best.index] = best.merge.token
                tokens.remove(at: best.index + 1)
            }
            result.append(contentsOf: tokens)
        }
        guard !result.isEmpty else { throw GraniteError.invalidBundle("empty Qwen word tokenization") }
        return result
    }
}

enum QwenAlignmentText {
    /// Keep the caller's punctuation attached to the same alignment units.
    /// The network still receives exactly the source's stripped word sequence.
    static func displayWords(_ text: String) -> [String] {
        text.split(whereSeparator: \.isWhitespace).flatMap { part -> [String] in
            let chunk = String(part), units = words(chunk)
            guard !units.isEmpty else { return [] }
            if units.count == 1 { return [chunk] }
            let scalars = chunk.unicodeScalars
            let retained = scalars.indices.filter { index in
                let scalar = scalars[index]
                switch scalar.properties.generalCategory {
                case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter,
                     .otherLetter, .decimalNumber, .letterNumber, .otherNumber: return true
                default: return scalar == "'"
                }
            }
            var first = chunk.startIndex, consumed = 0
            return units.enumerated().map { index, unit in
                consumed += unit.unicodeScalars.count
                let end = index + 1 == units.count ? chunk.endIndex : retained[consumed]
                defer { first = end }
                return String(chunk[first..<end])
            }
        }
    }

    static func words(_ text: String) -> [String] {
        var words: [String] = [], word = ""
        func flush() { if !word.isEmpty { words.append(word); word = "" } }
        for scalar in text.unicodeScalars {
            let n = scalar.value
            let cjk = (0x4E00...0x9FFF).contains(n) || (0x3400...0x4DBF).contains(n)
                || (0x20000...0x2A6DF).contains(n) || (0x2A700...0x2B73F).contains(n)
                || (0x2B740...0x2B81F).contains(n) || (0x2B820...0x2CEAF).contains(n)
                || (0xF900...0xFAFF).contains(n) || (0x2F800...0x2FA1F).contains(n)
            if cjk { flush(); words.append(String(scalar)) }
            else if scalar.properties.isWhitespace { flush() }
            else {
                switch scalar.properties.generalCategory {
                case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter,
                     .otherLetter, .decimalNumber, .letterNumber, .otherNumber:
                    word.unicodeScalars.append(scalar)
                default:
                    if scalar == "'" { word.unicodeScalars.append(scalar) }
                }
            }
        }
        flush()
        return words
    }

    /// Preserve the source's nondecreasing-subsequence tie breaking and its
    /// integer-millisecond interpolation. Zero-duration words remain explicit.
    static func repairedMilliseconds(_ raw: [Int]) -> [Int] {
        guard !raw.isEmpty else { return [] }
        var lengths = [Int](repeating: 1, count: raw.count)
        var parent = [Int](repeating: -1, count: raw.count)
        for current in raw.indices.dropFirst() {
            for previous in 0..<current where raw[previous] <= raw[current] && lengths[previous] + 1 > lengths[current] {
                lengths[current] = lengths[previous] + 1; parent[current] = previous
            }
        }
        var index = lengths.firstIndex(of: lengths.max()!)!
        var normal = [Bool](repeating: false, count: raw.count)
        while index != -1 { normal[index] = true; index = parent[index] }
        var result = raw, first = 0
        while first < raw.count {
            if normal[first] { first += 1; continue }
            var end = first
            while end < raw.count && !normal[end] { end += 1 }
            let left: Int? = first > 0 ? result[first - 1] : nil
            let right: Int? = end < raw.count ? result[end] : nil
            for i in first..<end {
                if let left, let right {
                    if end - first <= 2 { result[i] = i - (first - 1) <= end - i ? left : right }
                    else { result[i] = Int(Double(left) + Double(right - left) / Double(end - first + 1) * Double(i - first + 1)) }
                } else { result[i] = left ?? right! }
            }
            first = end
        }
        return result
    }
}
