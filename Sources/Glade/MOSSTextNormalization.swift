import Foundation

/// MOSS v1.5's text cleanup, ported from the Apache-2.0 upstream processor.
enum MOSSTextNormalization {
    static func normalize(_ input: String) throws -> String {
        func replace(_ text: String, _ pattern: String, _ replacement: String) throws -> String {
            try NSRegularExpression(pattern: pattern).stringByReplacingMatches(in: text,
                range: NSRange(text.startIndex..., in: text), withTemplate: replacement)
        }
        var text = input.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
            .replacingOccurrences(of: "\u{3000}", with: " ")
        text = String(String.UnicodeScalarView(text.unicodeScalars.filter { scalar in
            if [10,9,32].contains(scalar.value) { return true }
            if [0x200b,0x200c,0x200d,0xfeff].contains(scalar.value) { return false }
            switch scalar.properties.generalCategory {
            case .control, .format, .surrogate, .privateUse, .unassigned: return false
            default: return true
            }
        }))
        text = try replace(text, #"\[([^\[\]]+?)\]\((https?://[^)\s]+)\)"#, "$1 $2")
        text = try text.components(separatedBy: .newlines).compactMap { raw -> String? in
            var line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !line.isEmpty else { return nil }
            for pattern in [#"^#{1,6}\s+"#, #"^>\s+"#, #"^[-*+]\s+"#, #"^\d+[.)]\s+"#] { line = try replace(line, pattern, "") }
            return line
        }.joined(separator: "。")
        let protectedPatterns = [
            #"https?://[^\s\u3000\uff0c\u3002\uff01\uff1f\uff1b\u3001\uff09\u3011\u300b\u3009\u300d\u300f]+"#,
            #"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w.-])"#,
            #"(?<![A-Za-z0-9_])@[A-Za-z0-9_]{1,32}"#,
            #"(?<![A-Za-z0-9_])(?:u|r)/[A-Za-z0-9_]+"#,
            #"(?<![A-Za-z0-9_])#(?!\s)[^\s#]+"#,
            #"(?<![A-Za-z0-9_])\.(?=[A-Za-z0-9._-]*[A-Za-z0-9])[A-Za-z0-9._-]+"#,
            #"(?<![A-Za-z0-9_])(?=[A-Za-z0-9._/+:-]*[A-Za-z])(?=[A-Za-z0-9._/+:-]*[._/+:-])[A-Za-z0-9](?:[A-Za-z0-9._/+:-]*[A-Za-z0-9])?(?![A-Za-z0-9_])"#]
        var protected: [String] = []
        for pattern in protectedPatterns {
            let source = text as NSString
            let matches = try NSRegularExpression(pattern: pattern).matches(in: text, range: NSRange(location: 0, length: source.length))
            var replacements: [(NSRange, String)] = []
            for match in matches {
                replacements.append((match.range, "___PROT\(protected.count)___")); protected.append(source.substring(with: match.range))
            }
            for (range, value) in replacements.reversed() { text = (text as NSString).replacingCharacters(in: range, with: value) }
        }
        let cjk = #"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff]"#
        let latin = #"(?:___PROT\d+___|(?=[A-Za-z0-9._/+:-]*[A-Za-z])[A-Za-z0-9][A-Za-z0-9._/+:-]*)"#
        func spaces(_ source: String) throws -> String {
            var value = source
            let rules = [(#"[ \t\r\f\v]+"#, " "), ("(\(cjk))\\s+(?=\(cjk))", "$1"),
                         ("(\(cjk))\\s+(?=\\d)", "$1"), ("(\\d)\\s+(?=\(cjk))", "$1"),
                         ("(\(cjk))(?=(\(latin)))", "$1 "), ("((\(latin)))(?=\(cjk))", "$1 "),
                         (#" {2,}"#, " "), (#"\s+([，。！？；：、”’」』】）》])"#, "$1"),
                         (#"([（【「『《“‘])\s+"#, "$1"), (#"([，。！？；：、])\s*"#, "$1"), (#"\s+([,.;!?])"#, "$1")]
            for (pattern, replacement) in rules { value = try replace(value, pattern, replacement) }
            return try replace(value, #" {2,}"#, " ").trimmingCharacters(in: .whitespacesAndNewlines)
        }
        text = try spaces(text)
        for _ in 0..<2 { text = try replace(text, #"(^|[。！？!?；;]\s*)[【〖『「]([^】〗』」]+)[】〗』」]\s*"#, "$1$2。") }
        text = try replace(text, #"(^|[。！？!?；;]\s*)《([^》]+)》(?=\s*(?:___PROT\d+___|[—–―-]{2,}|$|[。！？!?；;,，]))"#, "$1$2")
        text = try replace(text, #"\s*(?:<[-=]+>|[-=]+>|<[-=]+|[→←↔⇒⇐⇔⟶⟵⟷⟹⟸⟺↦↤↪↩])\s*"#, "，")
        text = try replace(text, #"\s*(?:—|–|―|-){2,}\s*"#, "。")
        for (pattern, replacement) in [(#"(?:\.{3,}|…{2,}|……+)"#, "。"), (#"[。．]{2,}"#, "。"),
                                       (#"[，,]{2,}"#, "，"), (#"[!！]{2,}"#, "！"), (#"[?？]{2,}"#, "？")] {
            text = try replace(text, pattern, replacement)
        }
        let source = text as NSString
        let punctuation = try NSRegularExpression(pattern: #"[!?！？]{2,}"#).matches(in: text, range: NSRange(location: 0, length: source.length))
        for match in punctuation.reversed() {
            let value = source.substring(with: match.range), question = value.contains("?") || value.contains("？"), exclaim = value.contains("!") || value.contains("！")
            text = (text as NSString).replacingCharacters(in: match.range, with: question ? (exclaim ? "？！" : "？") : "！")
        }
        text = try spaces(text)
        for (i, value) in protected.enumerated() { text = text.replacingOccurrences(of: "___PROT\(i)___", with: value) }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
