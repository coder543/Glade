import Foundation

/// A first-request planning estimate, independent of generated speech. Expanding
/// numbers/initialisms here only sizes the budget; it never rewrites model input.
public struct MOSSSpeechEstimate: Codable, Sendable {
    public let characters, writtenWords, spokenWords: Int
    public let expectedPositions, upperPositions: Int

    public init(text: String) {
        let normalized = (try? MOSSTextNormalization.normalize(text)) ?? text
        characters = normalized.unicodeScalars.count
        let expression = try! NSRegularExpression(pattern: #"[\p{L}]+(?:['’][\p{L}]+)*|[0-9]+(?:[,.][0-9]+)*"#)
        let source = normalized as NSString
        let tokens = expression.matches(in: normalized, range: NSRange(location: 0, length: source.length))
            .map { source.substring(with: $0.range) }
        writtenWords = tokens.count
        let numbers = NumberFormatter(); numbers.locale = Locale(identifier: "en_US"); numbers.numberStyle = .spellOut
        var spoken = 0
        for token in tokens {
            if token.first?.isNumber == true {
                let digits = token.filter(\.isNumber).count
                let value = Double(token.replacingOccurrences(of: ",", with: ""))
                let expanded = value.flatMap { numbers.string(from: NSNumber(value: $0)) } ?? ""
                let words = expanded.split { !$0.isLetter }.count
                // Account numbers, years and identifiers can be read digitwise.
                spoken += max(1, digits, words)
            } else if token.count >= 2, token == token.uppercased(), token.contains(where: \.isLetter) {
                spoken += token.reduce(0) { $0 + ($1 == "W" ? 3 : 1) }
            } else {
                let cjk = token.unicodeScalars.filter {
                    (0x3040...0x30ff).contains($0.value) || (0x3400...0x9fff).contains($0.value)
                        || (0xac00...0xd7af).contains($0.value)
                }.count
                spoken += max(1, cjk)
            }
        }
        spokenWords = spoken
        let expandedCharacters = characters + max(0, spoken - tokens.count) * 5
        expectedPositions = Int(ceil(max(Double(expandedCharacters) * 0.75, Double(spoken) * 4.5))) + 34
        upperPositions = Int(ceil(max(Double(expandedCharacters) * 0.95, Double(spoken) * 6.5))) + 34
    }
}
