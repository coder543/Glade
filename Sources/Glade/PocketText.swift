import Foundation

public struct PocketTextConfiguration: Codable, Sendable {
    public let pad_with_spaces_for_short_inputs, remove_semicolons: Bool
    public let append_terminal_punctuation, capitalize_first_letter: Bool
    public let replace_characters: [String:String]
    static let english = Self(pad_with_spaces_for_short_inputs:false,remove_semicolons:false,
        append_terminal_punctuation:true,capitalize_first_letter:true,replace_characters:[:])
}

enum PocketText {
    static func prepare(_ input: String, configuration: PocketTextConfiguration = .english) throws -> (text: String, framesAfterEOS: Int) {
        var text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        if !configuration.replace_characters.isEmpty {
            text = text.map { configuration.replace_characters[String($0)] ?? String($0) }.joined()
            text = text.split(whereSeparator: \.isWhitespace).joined(separator:" ")
            text = text.replacingOccurrences(of:"([.!?…])\\s*[,;:]",with:"$1",options:.regularExpression)
        }
        text = text.replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "  ", with: " ")
        guard !text.isEmpty else { throw PocketError.invalidBundle("empty text") }
        if configuration.remove_semicolons { text = text.replacingOccurrences(of:";",with:",") }
        let after = text.split(whereSeparator: \.isWhitespace).count <= 4 ? 5 : 3
        if configuration.capitalize_first_letter { text = text.prefix(1).uppercased() + text.dropFirst() }
        let closers = Set("\"'”’)]» "), ends = Set(".!?…"), weak = Set(",;:-–—")
        let core = String(text.reversed().drop(while: { closers.contains($0) }).reversed())
        if configuration.append_terminal_punctuation, let last = core.last, !ends.contains(last) {
            if weak.contains(last) {
                let trimmed = String(core.reversed().drop(while: { weak.contains($0) || $0 == " " }).reversed())
                text = trimmed + "." + text.dropFirst(core.count)
            } else { text += "." }
        }
        if configuration.pad_with_spaces_for_short_inputs, text.split(whereSeparator: \.isWhitespace).count < 5 { text = String(repeating:" ",count:8) + text }
        return (text, after)
    }

    static func chunks(_ input: String, tokenizer: PocketTokenizer, configuration: PocketTextConfiguration = .english) throws -> [String] {
        let prepared = try prepare(input,configuration:configuration).text.trimmingCharacters(in:.whitespacesAndNewlines)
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
