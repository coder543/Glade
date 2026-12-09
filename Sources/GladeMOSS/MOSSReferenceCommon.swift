import Foundation
import Glade

/// On-disk voice-encoding cache shared by the MOSS reference encoders
/// (schema versions differ per family and are checked at each use).
struct MOSSEncodedVoiceCache: Codable {
  let schemaVersion: Int
  let audioFingerprint, codecRevision: String
  let audioSeconds: Double
  let codes: [Int32]
}

enum MOSSReferenceMetering {
  /// Whole-reference RMS gain metering, limited to ±3 dB around a
  /// -20 dBFS target (the upstream processor's normalization). Reads
  /// twice-bounded: callers pass a fresh reader per pass.
  static func meteredGain(readNext: () throws -> [Float]?) throws -> (gain: Float, count: Int) {
    var energy = 0.0
    var count = 0
    while let pcm = try readNext() {
      try Task.checkCancellation()
      guard pcm.allSatisfy(\.isFinite) else {
        throw TTSError.invalidRequest("Nonfinite voice reference")
      }
      energy += pcm.reduce(0.0) { $0 + Double($1) * Double($1) }
      count += pcm.count
    }
    guard count > 0 else { throw TTSError.invalidRequest("Empty voice reference") }
    let decibels = 10 * log10(energy / Double(count) + 1e-9)
    let gain = Float(pow(10, min(3, max(-3, -20 - decibels)) / 20))
    return (gain, count)
  }
}
