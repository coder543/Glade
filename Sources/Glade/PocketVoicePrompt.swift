import Foundation

/// Kyutai's prompt-end normalization, performed before causal Mimi encoding.
enum PocketVoicePrompt {
  static func endingOnPause(_ samples: [Float], sampleRate: Int = 24000) throws -> [Float] {
    guard !samples.isEmpty, samples.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("The voice reference contains no valid audio.")
    }
    let frame = max(1, sampleRate / 50)
    let count = samples.count / frame
    guard count > 0 else { return samples }
    var levels = [Double]()
    for index in 0..<count {
      let energy = samples[(index * frame)..<((index + 1) * frame)].reduce(0.0) {
        $0 + Double($1) * Double($1)
      }
      levels.append(20 * log10(sqrt(energy / Double(frame)) + 1e-12))
    }
    let threshold = levels.max()! - 35
    let last = levels.lastIndex(where: { $0 > threshold })!
    let end = (last + 1) * frame
    var result = Array(samples.prefix(end))
    let fade = min(frame, end)
    for index in 0..<fade {
      result[end - fade + index] *= 1 - Float(index) / Float(max(1, fade - 1))
    }
    result.append(contentsOf: repeatElement(0, count: sampleRate * 8 / 100))
    return result
  }
}
