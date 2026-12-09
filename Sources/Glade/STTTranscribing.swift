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

/// The one PCM format every Glade STT model consumes: mono 16 kHz
/// Float. Every shipped frontend is built for exactly this format
/// (160-sample hops, 16 kHz filterbanks, pinned 16 kHz VAD), so the
/// type carries the contract at every STT/VAD/aligner/diarizer
/// boundary. Construction rejects non-finite samples; the sample
/// rate itself cannot be encoded in the type and remains the
/// caller's obligation, as with any 16 kHz frontend. Empty samples
/// are allowed (streaming chunks may be empty). Internal hot paths
/// that already hold validated samples use the trusted initializer.
public struct STTMono16kPCM: Sendable {
  public let samples: [Float]
  public init(samples: [Float]) throws {
    guard samples.allSatisfy(\.isFinite) else {
      throw STTError.invalidInput("non-finite PCM samples")
    }
    self.samples = samples
  }
  init(trustedSamples: [Float]) { self.samples = trustedSamples }
  public var count: Int { samples.count }
  public var isEmpty: Bool { samples.isEmpty }
  public var durationSeconds: Double { Double(samples.count) / 16_000 }
  public func slice(_ range: Range<Int>) -> STTMono16kPCM {
    STTMono16kPCM(trustedSamples: Array(samples[range]))
  }
  public func appending(_ other: STTMono16kPCM) -> STTMono16kPCM {
    STTMono16kPCM(trustedSamples: samples + other.samples)
  }
}

/// One offline speech recognizer runtime. `transcribe(pcm:)` takes
/// mono 16 kHz PCM bounded by `maximumAudioSeconds`; shipped bundles
/// reject a second concurrent call with `STTError.busy`. `prepare()` is
/// idempotent and must precede or accompany first use per family (most
/// families also prepare lazily). `unload()` releases loaded graphs;
/// after unload the runtime may be prepared again.
public protocol STTTranscribing: Sendable {
  var maximumAudioSeconds: Double { get async }
  var maximumChunkSeconds: Double { get async }
  func prepare() async throws
  func unload() async throws
  func transcribe(pcm: STTMono16kPCM) async throws -> STTTranscript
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
