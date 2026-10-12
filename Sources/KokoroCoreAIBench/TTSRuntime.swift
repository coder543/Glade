import Foundation
import Glade

/// Benchmark dispatch only; each model retains its own specialized runtime.
enum TTSRuntime: Sendable {
  case kokoro(KokoroSynthesizer)
  case paradee(ParadeeSynthesizer)
  var name: String {
    switch self {
    case .kokoro: "Kokoro"
    case .paradee: "Paradee"
    }
  }
  func prepare() async throws {
    switch self {
    case .kokoro(let m): try await m.prepare()
    case .paradee(let m): try await m.prepare()
    }
  }
  func unload() async throws {
    switch self {
    case .kokoro(let m): try await m.unload()
    case .paradee(let m): try await m.unload()
    }
  }
  func synthesize(
    phonemes: String, voice: String = "af_heart", speed: Float = 1, seed: UInt64 = 42,
    gaussianNoise: [Float]? = nil, tokenDurations: [Int]? = nil
  ) async throws -> KokoroSynthesis {
    switch self {
    case .kokoro(let m):
      return try await m.synthesize(
        phonemes: phonemes, voice: voice, speed: speed, seed: seed, gaussianNoise: gaussianNoise,
        tokenDurations: tokenDurations)
    case .paradee(let m):
      guard voice == "af_heart" else {
        throw KokoroError.invalidBundle("Paradee only supports af_heart")
      }
      return try await m.synthesize(
        phonemes: phonemes, speed: speed, seed: seed, gaussianNoise: gaussianNoise,
        tokenDurations: tokenDurations)
    }
  }
  func synthesizeBatch(phonemes: [String], seed: UInt64) async throws -> [KokoroSynthesis] {
    switch self {
    case .kokoro(let m): return try await m.synthesizeBatch(phonemes: phonemes, seed: seed)
    case .paradee: throw KokoroError.invalidBundle("Paradee batch export has not been qualified")
    }
  }
}
