import Foundation

struct MOSSNanoTextProcessor: Sendable {
  let tokenizer: SentencePieceBPETokenizer
  func validate(_ request: TTSRequest) throws -> String {
    guard case .text(let text) = request.input, request.voice == nil, request.speed == 1,
      !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    else {
      throw TTSError.unsupportedInput(
        "Nano accepts ordinary text at its native speed; condition voices with reference audio")
    }
    // Language is an alignment hint. The native Nano prompt detects language
    // from the text instead of forcing a language token.
    return text
  }
  func prompt(_ text: String, reference: [Int32]) throws -> [Int32] {
    guard reference.count.isMultiple(of: 16), reference.allSatisfy({ (0..<1024).contains($0) })
    else {
      throw TTSError.invalidRequest("Invalid Nano voice conditioning")
    }
    var rows: [Int32] = []
    func tokens(_ ids: [Int]) {
      for id in ids { rows += [Int32(id)] + Array(repeating: 1024, count: 16) }
    }
    func string(_ value: String) throws { tokens(try tokenizer.encode(value)) }
    tokens([4])
    try string("user\n")
    try string("<user_inst>\n- Reference(s):\n")
    if reference.isEmpty {
      try string("None")
    } else {
      tokens([6])
      for frame in stride(from: 0, to: reference.count, by: 16) {
        rows += [8] + reference[frame..<frame + 16]
      }
      tokens([7])
    }
    try string(
      "\n- Instruction:\nNone\n- Tokens:\nNone\n- Quality:\nNone\n- Sound Event:\nNone\n- Ambient Sound:\nNone\n- Language:\nNone\n- Text:\n"
    )
    try string(text)
    try string("\n</user_inst>")
    tokens([5])
    try string("\n")
    tokens([4])
    try string("assistant\n")
    tokens([6])
    return rows
  }
  func units(_ text: String, maximumTokens: Int) throws -> [String] {
    guard maximumTokens > 0 else { throw TTSError.invalidRequest("Invalid text token budget") }
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw TTSError.invalidRequest("Supply nonempty Nano text")
    }
    let positions = Array(text.indices) + [text.endIndex]
    let lastSpoken = text.lastIndex(where: { !$0.isWhitespace })!
    var result: [String] = []
    var start = 0
    func count(_ end: Int) throws -> Int {
      try tokenizer.encode(String(text[positions[start]..<positions[end]])).count
    }
    while start < positions.count - 1 {
      var high = min(positions.count - 1, start + 1024)
      while high < positions.count - 1, try count(high) <= maximumTokens {
        high = min(positions.count - 1, start + (high - start) * 2)
      }
      var end = high
      if try count(high) > maximumTokens {
        var low = start + 1
        var upper = high
        end = start
        while low <= upper {
          let middle = low + (upper - low) / 2
          if try count(middle) <= maximumTokens {
            end = middle
            low = middle + 1
          } else {
            upper = middle - 1
          }
        }
      }
      guard end > start else {
        throw TTSError.invalidRequest("One text character exceeds Nano's token budget")
      }
      if end != positions.count - 1 {
        var sentence: Int?
        var space: Int?
        var spoken = false
        for index in start..<end {
          let character = text[positions[index]]
          if !character.isWhitespace { spoken = true }
          if spoken && ".!?;。！？；\n".contains(character) { sentence = index + 1 }
          if spoken && character.isWhitespace { space = index + 1 }
        }
        end = sentence ?? space ?? end
      }
      // Keep trailing whitespace with the preceding spoken unit.
      if positions[end] > lastSpoken { end = positions.count - 1 }
      guard !text[positions[start]..<positions[end]].allSatisfy(\.isWhitespace) else {
        throw TTSError.invalidRequest("One text character exceeds Nano's token budget")
      }
      result.append(String(text[positions[start]..<positions[end]]))
      start = end
    }
    return result
  }
}
