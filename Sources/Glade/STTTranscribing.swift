import Foundation

#if canImport(CoreAI)
  import CoreAI
#endif

public struct STTTranscript: Sendable {
  public let text: String
  /// Pre-edit draft text. Only Granite NAR populates this (its CTC draft
  /// before editor refinement); every other family leaves it empty.
  public let draft: String
  public let tokenIDs: [Int]
  public let audioSeconds: Double
  /// Nil means the recognizer supplies no acoustic word alignment.
  public let wordTimings: [STTWordTiming]?
  public let tokenTimings: [STTTokenTiming]?

  public init(
    text: String, draft: String = "", tokenIDs: [Int] = [], audioSeconds: Double,
    wordTimings: [STTWordTiming]? = nil, tokenTimings: [STTTokenTiming]? = nil
  ) {
    self.text = text
    self.draft = draft
    self.tokenIDs = tokenIDs
    self.audioSeconds = audioSeconds
    self.wordTimings = wordTimings
    self.tokenTimings = tokenTimings
  }
}

/// Mono 16 kHz Float PCM with the format contract in the type:
/// construction rejects non-finite samples, so a value of this type
/// cannot silently be wrong-rate audio (the bare `[Float]` entry
/// points still exist for hot paths that already validated upstream).
public struct STTMono16kPCM: Sendable {
  public let samples: [Float]
  public init(samples: [Float]) throws {
    guard samples.allSatisfy(\.isFinite) else {
      throw STTError.invalidInput("non-finite PCM samples")
    }
    self.samples = samples
  }
  public var count: Int { samples.count }
  public var durationSeconds: Double { Double(samples.count) / 16_000 }
}

extension STTTranscribing {
  public func transcribe(pcm16k: STTMono16kPCM) async throws -> STTTranscript {
    try await transcribe(pcm: pcm16k.samples)
  }
}

/// One offline speech recognizer runtime. `transcribe(pcm:)` takes mono
/// 16 kHz Float PCM bounded by `maximumAudioSeconds`; shipped bundles
/// reject a second concurrent call with `STTError.busy`. `prepare()` is
/// idempotent and must precede or accompany first use per family (most
/// families also prepare lazily). `unload()` releases loaded graphs;
/// after unload the runtime may be prepared again.
public protocol STTTranscribing: Sendable {
  var maximumAudioSeconds: Double { get async }
  var maximumChunkSeconds: Double { get async }
  func prepare() async throws
  func unload() async throws
  func transcribe(pcm: [Float]) async throws -> STTTranscript
}

/// Asset-level progress, including every requested function within that asset.
/// Durations include cache recovery when needed; they do not identify cache hits.
public struct STTPreparationProgress: Sendable, Codable {
  public enum Phase: String, Sendable, Codable { case starting, retrying, ready }
  public let asset: String
  public let completedAssets: Int
  public let totalAssets: Int
  public let functionCount: Int
  public let phase: Phase
  public let seconds: Double
  public let detail: String?

  /// completedAssets / totalAssets; 0 when the asset total is not yet known.
  public var fractionCompleted: Double {
    totalAssets > 0 ? Double(completedAssets) / Double(totalAssets) : 0
  }

  init(
    asset: String, completedAssets: Int, totalAssets: Int, functionCount: Int,
    phase: Phase, seconds: Double, detail: String? = nil
  ) {
    self.asset = asset
    self.completedAssets = completedAssets
    self.totalAssets = totalAssets
    self.functionCount = functionCount
    self.phase = phase
    self.seconds = seconds
    self.detail = detail
  }
}
