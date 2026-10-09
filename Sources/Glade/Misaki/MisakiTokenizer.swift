import Foundation

struct MisakiToken: Sendable {
    var text: String
    var tag = ""
    var whitespace = ""
    var norm: String?
    var startUTF16: Int
    var phonemes: String?
    var alias: String?
    var stress: Double?
    var currency: String?
    var numberFlags = ""
    var isHead = true
    var prespace = false
    var rating: Int?
}

/// spaCy's English tokenizer data and token attributes. The trained tagger
/// consumes these exact tokens, rather than an Apple NLP approximation.
struct MisakiTokenizer: Sendable {
    struct Rule: Decodable, Sendable { let orth: String; let norm: String? }
    struct Configuration: Decodable, Sendable {
        let prefix, suffix, infix: String
        let url, tokenMatch: String?
        let exceptions: [String:[Rule]]
        let normExceptions, normHashExceptions: [String:String]
        let stringIDs: [String:Int]
        enum CodingKeys:String,CodingKey {
            case prefix,suffix,infix,url,exceptions
            case tokenMatch = "token_match",normExceptions = "norm_exceptions"
            case normHashExceptions = "norm_hash_exceptions",stringIDs = "string_ids"
        }
    }
    let configuration: Configuration
    private let prefix, suffix, infix: NSRegularExpression
    private let url, tokenMatch: NSRegularExpression?
    private let spans: NSRegularExpression
    init(configuration:Configuration) throws {
        self.configuration = configuration
        prefix = try NSRegularExpression(pattern:configuration.prefix)
        suffix = try NSRegularExpression(pattern:configuration.suffix)
        infix = try NSRegularExpression(pattern:configuration.infix)
        url = try configuration.url.map { try NSRegularExpression(pattern:$0) }
        tokenMatch = try configuration.tokenMatch.map { try NSRegularExpression(pattern:$0) }
        spans = try NSRegularExpression(pattern:#"\s+|\S+"#)
    }
    func tokenize(_ text:String) -> [MisakiToken] {
        let string = text as NSString
        var result: [MisakiToken] = []
        for match in spans.matches(in:text,range:NSRange(location:0,length:string.length)) {
            let value = string.substring(with:match.range)
            if value.first?.isWhitespace == true {
                var offset = match.range.location, remaining = value
                if remaining.hasPrefix(" "), !result.isEmpty {
                    result[result.count-1].whitespace = " "
                    remaining.removeFirst(); offset += 1
                }
                if !remaining.isEmpty { result.append(MisakiToken(text:remaining,startUTF16:offset)) }
            } else { result += split(value,offset:match.range.location) }
        }
        return result
    }
    private func special(_ text:String,offset:Int) -> [MisakiToken]? {
        guard let rules = configuration.exceptions[text] else { return nil }
        var first = offset
        return rules.map { rule in
            defer { first += rule.orth.utf16.count }
            return MisakiToken(text:rule.orth,norm:rule.norm,startUTF16:first)
        }
    }
    private func matches(_ expression:NSRegularExpression?,_ text:String) -> Bool {
        expression?.firstMatch(in:text,range:NSRange(location:0,length:text.utf16.count))?.range.location == 0
    }
    private func split(_ text:String,offset:Int) -> [MisakiToken] {
        var middle = text, first = offset
        var left: [MisakiToken] = [], right: [MisakiToken] = []
        while !middle.isEmpty {
            if let exception = special(middle,offset:first) { return left + exception + right.reversed() }
            if matches(tokenMatch,middle) { break }
            let string = middle as NSString, range = NSRange(location:0,length:string.length)
            if let hit = prefix.firstMatch(in:middle,range:range),hit.range.location == 0,hit.range.length > 0 {
                left.append(MisakiToken(text:string.substring(with:hit.range),startUTF16:first))
                first += hit.range.length; middle = string.substring(from:hit.range.length)
                continue
            }
            if let hit = suffix.firstMatch(in:middle,range:range),hit.range.length > 0,
               NSMaxRange(hit.range) == string.length {
                right.append(MisakiToken(text:string.substring(with:hit.range),startUTF16:first+hit.range.location))
                middle = string.substring(to:hit.range.location)
                continue
            }
            break
        }
        if middle.isEmpty { return left + right.reversed() }
        if let exception = special(middle,offset:first) { return left + exception + right.reversed() }
        if matches(tokenMatch,middle) || matches(url,middle) {
            return left + [MisakiToken(text:middle,startUTF16:first)] + right.reversed()
        }
        let string = middle as NSString
        var pieces: [MisakiToken] = [], position = 0
        for hit in infix.matches(in:middle,range:NSRange(location:0,length:string.length)) {
            if hit.range.location > position {
                let part = NSRange(location:position,length:hit.range.location-position)
                pieces.append(MisakiToken(text:string.substring(with:part),startUTF16:first+position))
            }
            if hit.range.length > 0 { pieces.append(MisakiToken(text:string.substring(with:hit.range),startUTF16:first+hit.range.location)) }
            position = NSMaxRange(hit.range)
        }
        if position < string.length { pieces.append(MisakiToken(text:string.substring(from:position),startUTF16:first+position)) }
        return left + pieces + right.reversed()
    }
    func stringID(_ value:String) -> UInt64 {
        if value.isEmpty { return 0 }
        return configuration.stringIDs[value].map(UInt64.init) ?? MisakiHash.string(value)
    }
    func features(_ token:MisakiToken) -> [UInt64] {
        let scalars = Array(token.text.unicodeScalars)
        let rawHash = MisakiHash.string(token.text)
        let norm = token.norm ?? configuration.normHashExceptions[String(rawHash)]
            ?? configuration.normExceptions[token.text] ?? token.text.lowercased()
        let prefix = String(String.UnicodeScalarView(scalars.prefix(1)))
        let suffix = String(String.UnicodeScalarView(scalars.suffix(3)))
        var shape = "", previous: String?, repeats = 0
        for scalar in scalars {
            let value: String
            if [.uppercaseLetter,.lowercaseLetter,.titlecaseLetter,.modifierLetter,.otherLetter].contains(scalar.properties.generalCategory) {
                value = scalar.properties.isUppercase ? "X" : "x"
            }
            else if [.decimal,.digit].contains(scalar.properties.numericType) { value = "d" }
            else { value = String(scalar) }
            if value == previous { repeats += 1 } else { previous = value; repeats = 1 }
            if repeats <= 4 { shape += value }
        }
        return [stringID(norm),stringID(prefix),stringID(suffix),stringID(shape),token.whitespace == " " ? 1 : 0,
            !token.text.isEmpty && token.text.allSatisfy(\.isWhitespace) ? 1 : 0]
    }
}
