import Foundation

enum PocketText {
    static func prepare(_ input: String) throws -> (text: String, framesAfterEOS: Int) {
        var text = input.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "  ", with: " ")
        guard !text.isEmpty else { throw PocketError.invalidBundle("empty text") }
        let after = text.split(whereSeparator: \.isWhitespace).count <= 4 ? 5 : 3
        text = text.prefix(1).uppercased() + text.dropFirst()
        let closers = Set("\"'”’)]» "), ends = Set(".!?…"), weak = Set(",;:-–—")
        let core = String(text.reversed().drop(while: { closers.contains($0) }).reversed())
        if let last = core.last, !ends.contains(last) {
            if weak.contains(last) {
                let trimmed = String(core.reversed().drop(while: { weak.contains($0) || $0 == " " }).reversed())
                text = trimmed + "." + text.dropFirst(core.count)
            } else { text += "." }
        }
        return (text, after)
    }

    static func chunks(_ input: String, tokenizer: PocketTokenizer) throws -> [String] {
        let prepared = try prepare(input).text
        func segments(_ ids: [Int], boundaries: Set<Int>, decimals: Bool) -> [(Int, String)] {
            var cuts = [0], wasBoundary = false
            for i in ids.indices {
                if boundaries.contains(ids[i]) { wasBoundary = true }
                else if wasBoundary {
                    let prefix = tokenizer.decode(Array(ids[..<i])), suffix = tokenizer.decode(Array(ids[i...]))
                    let isDecimal = prefix.last == "." && prefix.dropLast().last?.isNumber == true && suffix.first?.isNumber == true
                    if !decimals || !isDecimal { cuts.append(i) }
                    wasBoundary = false
                }
            }
            cuts.append(ids.count)
            return zip(cuts, cuts.dropFirst()).map { ($1 - $0, tokenizer.decode(Array(ids[$0..<$1]))) }
        }
        let sentenceEnds = Set(tokenizer.encode(".!...?").dropFirst())
        let fallback = Set(tokenizer.encode(",;:").dropFirst())
        var refined = [(Int, String)]()
        for sentence in segments(tokenizer.encode(prepared), boundaries: sentenceEnds, decimals: true) {
            if sentence.0 > 50 {
                let parts = segments(tokenizer.encode(sentence.1.trimmingCharacters(in: .whitespaces)), boundaries: fallback, decimals: false)
                refined.append(contentsOf: parts.count > 1 ? parts : [sentence])
            } else { refined.append(sentence) }
        }
        var result = [String](), current = "", count = 0
        for (size, sentence) in refined where !sentence.isEmpty {
            if !current.isEmpty, count + size > 50 { result.append(current.trimmingCharacters(in: .whitespaces)); current = ""; count = 0 }
            current += (current.isEmpty ? "" : " ") + sentence; count += size
        }
        if !current.isEmpty { result.append(current.trimmingCharacters(in: .whitespaces)) }
        return result
    }
}
