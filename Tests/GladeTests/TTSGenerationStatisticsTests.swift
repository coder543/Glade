import Foundation
import Testing

@testable import Glade

private actor RetryReportingBackend: TTSSynthesizing, TTSGenerationReporting {
  var generationStatistics = TTSGenerationStatistics()
  func prepare() {}
  func unload() {}
  func synthesize(_ request: TTSRequest) throws -> TTSAudio {
    let seconds: Double? = request.input == .text("untimed") ? nil : 3
    generationStatistics.recordAttempt(completed: false, seconds: seconds)
    generationStatistics.recordRetrySplit()
    generationStatistics.recordAttempt(completed: true)
    generationStatistics.recordAttempt(completed: true)
    return try TTSAudio(pcm: [0, 0], sampleRate: 2)
  }
}

@Test func generationCountersExcludePreviousRunsAndRetainAllFailedParents() async throws {
  let backend = RetryReportingBackend()
  let session = TTSSynthesisSession(backend)
  let first = try await session.offline([TTSRequest(.text("untimed"))]) { _ in }
  #expect(first.generationStatistics?.attempts == 3)
  #expect(first.generationStatistics?.cappedAttempts == 1)
  #expect(first.generationStatistics?.retrySplits == 1)
  #expect(first.generationStatistics?.cappedGenerationSeconds == nil)
  let second = try await session.offline([TTSRequest(.text("timed")), TTSRequest(.text("timed"))]) {
    _ in
  }
  #expect(second.generationStatistics?.attempts == 6)
  #expect(second.generationStatistics?.cappedAttempts == 2)
  #expect(second.generationStatistics?.retrySplits == 2)
  #expect(second.generationStatistics?.cappedGenerationSeconds == 6)
  #expect(await backend.generationStatistics.attempts == 9)
}

@Test func onlineGenerationCountersUseTheSamePerRunAccounting() async throws {
  let session = TTSSynthesisSession(RetryReportingBackend())
  let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 1, highWaterSeconds: 5)
  let metrics = try await session.online([TTSRequest(.text("timed"))], buffer: buffer) { _ in }
  #expect(metrics.generationStatistics?.attempts == 3)
  #expect(metrics.generationStatistics?.cappedAttempts == 1)
  #expect(metrics.generationStatistics?.retrySplits == 1)
  #expect(metrics.generationStatistics?.cappedGenerationSeconds == 3)
}

@Test func generationStatisticsRoundTripPreservesUnknownTimingAndSuccessfulDenominator() throws {
  var statistics = TTSGenerationStatistics()
  statistics.recordAttempt(completed: true)
  statistics.recordAttempt(completed: false, seconds: 4)
  statistics.recordAttempt(completed: false)
  statistics.recordRetrySplit()
  let decoded = try JSONDecoder().decode(
    TTSGenerationStatistics.self, from: JSONEncoder().encode(statistics))
  #expect(decoded == statistics)
  #expect(decoded.attempts == 3)
  #expect(decoded.cappedAttempts == 2)
  #expect(decoded.retrySplits == 1)
  #expect(decoded.cappedGenerationSeconds == nil)
  let object = try #require(
    JSONSerialization.jsonObject(with: JSONEncoder().encode(statistics)) as? [String: Any])
  #expect(object["cappedGenerationSeconds"] is NSNull)
}

@Test func generationJournalPersistsDistinctFailuresAndRetriesWithNoSourceText() async throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let url = root.appending(path: "generation.jsonl")
  var statistics = TTSGenerationStatistics()
  statistics.recordAttempt(completed: false, seconds: 2.5)
  TTSGenerationLog.record(
    model: "fixture", event: "generation_capped", statistics: statistics, destination: url)
  statistics.recordRetrySplit()
  TTSGenerationLog.record(
    model: "fixture", event: "retry_split", statistics: statistics, destination: url)
  await TTSGenerationLog.flush()
  let data = try Data(contentsOf: url)
  let decoder = JSONDecoder()
  decoder.dateDecodingStrategy = .iso8601
  let events = try data.split(separator: 10).map {
    try decoder.decode(TTSGenerationLog.Event.self, from: Data($0))
  }
  #expect(events.map(\.event) == ["generation_capped", "retry_split"])
  #expect(events.last?.statistics.cappedAttempts == 1)
  #expect(events.last?.statistics.retrySplits == 1)
  #expect(events.last?.statistics.cappedGenerationSeconds == 2.5)
  let object = try #require(
    JSONSerialization.jsonObject(with: Data(data.split(separator: 10)[0])) as? [String: Any])
  #expect(Set(object.keys) == ["date", "model", "event", "statistics"])
}
