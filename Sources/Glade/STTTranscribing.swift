import Foundation
import os

#if canImport(CoreAI)
  import CoreAI
#endif

public struct STTTranscript: Sendable {
  public let text: String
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
