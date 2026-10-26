import Foundation
import os

/// Actual decoder attempts, excluding ordinary frontend chunk planning.
/// Counters include capped parents as well as their eventual successful retries.
public struct TTSGenerationStatistics: Codable, Sendable, Equatable {
  public private(set) var attempts = 0
  public private(set) var cappedAttempts = 0
  public private(set) var retrySplits = 0
  private var timedCappedSeconds = 0.0
  private var untimedCappedAttempts = 0
  /// Nil when a backend cannot attribute failed generation time independently
  /// of concurrent lanes. Never report unknown discarded work as zero seconds.
  public var cappedGenerationSeconds: Double? {
    untimedCappedAttempts == 0 ? timedCappedSeconds : nil
  }
  public init() {}

  private enum CodingKeys: String, CodingKey {
    case attempts, cappedAttempts, retrySplits, cappedGenerationSeconds
    case timedCappedSeconds, untimedCappedAttempts
  }
  public init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    attempts = try values.decode(Int.self, forKey: .attempts)
    cappedAttempts = try values.decode(Int.self, forKey: .cappedAttempts)
    retrySplits = try values.decode(Int.self, forKey: .retrySplits)
    timedCappedSeconds = try values.decode(Double.self, forKey: .timedCappedSeconds)
    untimedCappedAttempts = try values.decode(Int.self, forKey: .untimedCappedAttempts)
    guard attempts >= cappedAttempts, cappedAttempts >= untimedCappedAttempts,
      untimedCappedAttempts >= 0, retrySplits >= 0,
      timedCappedSeconds.isFinite, timedCappedSeconds >= 0
    else {
      throw DecodingError.dataCorrupted(
        .init(codingPath: decoder.codingPath, debugDescription: "Invalid generation counters"))
    }
  }
  public func encode(to encoder: any Encoder) throws {
    var values = encoder.container(keyedBy: CodingKeys.self)
    try values.encode(attempts, forKey: .attempts)
    try values.encode(cappedAttempts, forKey: .cappedAttempts)
    try values.encode(retrySplits, forKey: .retrySplits)
    try values.encode(cappedGenerationSeconds, forKey: .cappedGenerationSeconds)
    try values.encode(timedCappedSeconds, forKey: .timedCappedSeconds)
    try values.encode(untimedCappedAttempts, forKey: .untimedCappedAttempts)
  }

  package mutating func recordAttempt(completed: Bool, seconds: Double? = nil) {
    attempts += 1
    guard !completed else { return }
    cappedAttempts += 1
    if let seconds, seconds.isFinite, seconds >= 0 {
      timedCappedSeconds += seconds
    } else {
      untimedCappedAttempts += 1
    }
  }

  package mutating func recordRetrySplit() {
    retrySplits += 1
  }

  package func since(_ earlier: Self) -> Self {
    var result = Self()
    result.attempts = attempts - earlier.attempts
    result.cappedAttempts = cappedAttempts - earlier.cappedAttempts
    result.retrySplits = retrySplits - earlier.retrySplits
    result.timedCappedSeconds = timedCappedSeconds - earlier.timedCappedSeconds
    result.untimedCappedAttempts = untimedCappedAttempts - earlier.untimedCappedAttempts
    return result
  }
}

package protocol TTSGenerationReporting: Actor {
  var generationStatistics: TTSGenerationStatistics { get }
}

/// Durable capped-generation and recovery history alongside preparation logs.
/// Contains counts and timings only, never input text, reference audio or voices.
public enum TTSGenerationLog {
  private static let writer = DispatchQueue(label: "Glade.TTSGenerationHistory", qos: .utility)
  public static var fileURL: URL {
    ModelPreparationLog.fileURL.deletingPathExtension().appendingPathExtension(
      "tts-generation.jsonl")
  }
  public struct Event: Codable, Sendable {
    public let date: Date
    public let model, event: String
    public let statistics: TTSGenerationStatistics
  }
  package static func attempt(
    completed: Bool, model: String, statistics: inout TTSGenerationStatistics,
    seconds: Double? = nil
  ) {
    statistics.recordAttempt(completed: completed, seconds: seconds)
    if !completed { record(model: model, event: "generation_capped", statistics: statistics) }
  }
  package static func retrySplit(model: String, statistics: inout TTSGenerationStatistics) {
    statistics.recordRetrySplit()
    record(model: model, event: "retry_split", statistics: statistics)
  }
  package static func record(
    model: String, event: String, statistics: TTSGenerationStatistics, destination: URL? = nil
  ) {
    let record = Event(date: Date(), model: model, event: event, statistics: statistics)
    let url = destination ?? fileURL
    Logger(subsystem: "Glade", category: "TTSGeneration").notice(
      "\(model, privacy: .public): \(event, privacy: .public); \(statistics.cappedAttempts) capped attempts, \(statistics.retrySplits) retry splits"
    )
    writer.async {
      do {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        try ModelPreparationLog.append(encoder.encode(record) + Data([10]), to: url)
      } catch {
        Logger(subsystem: "Glade", category: "TTSGeneration").fault(
          "Cannot persist TTS generation history: \(error.localizedDescription, privacy: .public)")
      }
    }
  }
  public static func flush() async {
    await withCheckedContinuation { continuation in writer.async { continuation.resume() } }
  }
}
