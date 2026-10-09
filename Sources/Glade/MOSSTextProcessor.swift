import Foundation

/// Native text-only MOSS conditioning. Voice-reference encoding is separate.
public struct MOSSTextProcessor: Sendable {
    private let tokenizer: QwenAlignmentTokenizer
    public init(tokenizerURL: URL) throws { tokenizer = try QwenAlignmentTokenizer(data: Data(contentsOf: tokenizerURL)) }
    public func promptTokens(text: String, language: String = "English") throws -> [Int32] {
        try prompt(text: text, language: language).textTokens
    }
    public func textTokenCount(_ text: String) throws -> Int {
        try tokenizer.encode(MOSSTextNormalization.normalize(text)).count
    }
    public func prompt(text: String, language: String = "English", referenceCodes: [Int32] = []) throws -> MOSSPrompt {
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !language.contains("\n"), !text.contains("<|im_start|>"), !text.contains("<|im_end|>") else {
            throw TTSError.invalidRequest("Invalid MOSS text or language")
        }
        let normalized = try MOSSTextNormalization.normalize(text)
        guard !normalized.isEmpty, referenceCodes.count.isMultiple(of: 32), referenceCodes.allSatisfy({ (0..<1024).contains($0) }) else {
            throw TTSError.invalidRequest("Invalid MOSS reference or empty normalized text")
        }
        var rows: [Int32] = []
        func token(_ id: Int32) { rows.append(id); rows.append(contentsOf: repeatElement(Int32(1024), count: 32)) }
        func append(_ string: String) throws { for id in try tokenizer.encode(string) { token(Int32(id)) } }
        token(151644)
        if referenceCodes.isEmpty { try append("user\n<user_inst>\n- Reference(s):\nNone") }
        else {
            try append("user\n<user_inst>\n- Reference(s):\n[S1]:\n"); token(151652)
            let frames = referenceCodes.count / 32
            for position in 0..<(frames + 31) {
                rows.append(151654)
                for codebook in 0..<32 {
                    let frame = position - codebook
                    rows.append(frame >= 0 && frame < frames ? referenceCodes[frame*32+codebook] : 1024)
                }
            }
            token(151653)
        }
        try append("\n- Instruction:\nNone\n- Tokens:\nNone\n- Quality:\nNone\n- Sound Event:\nNone\n- Ambient Sound:\nNone\n- Language:\n\(language)\n- Text:\n\(normalized)\n</user_inst>")
        token(151645); try append("\n"); token(151644); try append("assistant\n")
        return MOSSPrompt(rows: rows)
    }
}

public struct MOSSPrompt: Sendable {
    public let rows: [Int32]
    public var positions: Int { rows.count / 33 }
    public var textTokens: [Int32] { stride(from: 0, to: rows.count, by: 33).map { rows[$0] } }
}
