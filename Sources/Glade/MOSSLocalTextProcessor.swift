import Foundation

/// Native Local Transformer prompts. Audio frames have no delayed-codebook
/// staggering, and upstream preserves the input text, including pause markup.
public struct MOSSLocalTextProcessor: Sendable {
  private let tokenizer: ByteLevelBPETokenizer
  public init(tokenizerURL: URL) throws {
    tokenizer = try ByteLevelBPETokenizer(
      data: Data(contentsOf: tokenizerURL), pattern: ByteLevelBPETokenizer.qwenPattern)
  }
  public func prompt(text: String, language: String = "English", referenceCodes: [Int32] = [])
    throws -> [Int32]
  {
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
      !language.contains("\n"), !text.contains("<|im_start|>"), !text.contains("<|im_end|>"),
      referenceCodes.count.isMultiple(of: 12),
      referenceCodes.allSatisfy({ (0..<1024).contains($0) })
    else {
      throw TTSError.invalidRequest("Invalid Local Transformer text or reference")
    }
    var rows: [Int32] = []
    func token(_ id: Int32) {
      rows.append(id)
      rows.append(contentsOf: repeatElement(Int32(1024), count: 12))
    }
    func append(_ string: String) throws {
      for id in try tokenizer.encode(string) { token(Int32(id)) }
    }
    token(151644)
    try append("user\n<user_inst>\n- Reference(s):\n")
    if referenceCodes.isEmpty {
      try append("None")
    } else {
      token(151669)
      for start in stride(from: 0, to: referenceCodes.count, by: 12) {
        rows.append(151654)
        rows.append(contentsOf: referenceCodes[start..<start + 12])
      }
      token(151670)
    }
    try append(
      "\n- Instruction:\nNone\n- Tokens:\nNone\n- Quality:\nNone\n- Sound Event:\nNone\n- Ambient Sound:\nNone\n- Language:\n\(language)\n- Text:\n"
    )
    try append(text)
    try append("\n</user_inst>")
    token(151645)
    try append("\n")
    token(151644)
    try append("assistant\n")
    token(151669)
    return rows
  }
}
