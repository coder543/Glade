import Foundation

/// Recover only capacity failures, before any PCM from that work unit is
/// delivered. Numerical/backend failures are never disguised as chunking.
enum TTSBoundedRenderer {
  static func isCapacityError(_ error: any Error) -> Bool {
    guard let error = error as? KokoroError else { return false }
    switch error {
    case .inputTooLong, .audioTooLong: return true
    default: return false
    }
  }
  static func render(
    _ request: TTSRequest,
    attempt: @escaping @Sendable (TTSRequest) async throws -> TTSAudio
  ) async throws -> TTSAudio {
    try Task.checkCancellation()
    do { return try await attempt(request) } catch {
      guard isCapacityError(error), let parts = try bisect(request) else { throw error }
      var pcm: [Float] = []
      var rate: Int?
      var channels: Int?
      for part in parts {
        try Task.checkCancellation()
        let audio = try await render(part, attempt: attempt)
        guard rate == nil || rate == audio.sampleRate, channels == nil || channels == audio.channels
        else { throw TTSError.invalidRequest("Capacity recovery changed audio format") }
        rate = audio.sampleRate
        channels = audio.channels
        pcm += audio.pcm
      }
      return try TTSAudio(pcm: pcm, sampleRate: rate!, channels: channels!)
    }
  }
  private static func bisect(_ request: TTSRequest) throws -> [TTSRequest]? {
    var value: String
    var text: Bool
    switch request.input {
    case .text(let input):
      value = input
      text = true
    case .phonemes(let input):
      value = input
      text = false
    }
    let indices = Array(value.indices)
    guard indices.count > 1 else { return nil }
    let middle = indices.count / 2
    let spaces = indices.indices.filter {
      value[indices[$0]].isWhitespace && $0 > 0 && $0 < indices.count - 1
    }
    if text && spaces.isEmpty {
      // A single long word has no text boundary. Preserve its pronunciation
      // and subdivide only when the model cannot represent it in one go.
      guard let prepared = request.preparedPhonemes else { return nil }
      value = prepared
      text = false
      var phonetic = request
      phonetic.input = .phonemes(value)
      return try bisect(phonetic)
    }
    let cut =
      spaces.min { abs($0 - middle) < abs($1 - middle) }.map { value.index(after: indices[$0]) }
      ?? indices[middle]
    let strings = [String(value[..<cut]), String(value[cut...])]
    guard strings.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
      return nil
    }
    return strings.enumerated().map { index, string in
      var part = request
      part.input = text ? .text(string) : .phonemes(string)
      part.preparedPhonemes = nil
      part.seed = request.seed &+ UInt64(index)
      return part
    }
  }
}
