import Foundation
import Testing

@testable import Glade

private actor FallbackTestEvents {
  var values: [String] = []
  func append(_ event: String) { values.append(event) }
}

private actor FallbackTestAligner: STTForcedAligning {
  enum Failure: Error { case mismatch }
  nonisolated let maximumAudioSeconds = 3.0
  let name: String
  let events: FallbackTestEvents
  let fails: Bool
  let cancels: Bool
  let failsPreparation: Bool
  var calls = 0
  init(
    _ name: String, events: FallbackTestEvents, fails: Bool = false,
    cancels: Bool = false, failsPreparation: Bool = false
  ) {
    self.name = name
    self.events = events
    self.fails = fails
    self.cancels = cancels
    self.failsPreparation = failsPreparation
  }
  func prepare() async throws {
    await events.append("\(name) prepare")
    if failsPreparation { throw Failure.mismatch }
  }
  func unload() async { await events.append("\(name) unload") }
  func wordTimings(pcm: STTMono16kPCM, transcript: String, language: GladeLanguage) async throws
    -> [STTWordTiming]
  {
    calls += 1
    await events.append("\(name) align \(transcript)")
    if cancels { throw CancellationError() }
    if fails || transcript == "Fail." { throw Failure.mismatch }
    return [.init(text: transcript, startSeconds: 0.1, endSeconds: 0.2)]
  }
}

@Test func successfulPrimaryAlignmentNeverConstructsFallback() async throws {
  let events = FallbackTestEvents()
  let primary = FallbackTestAligner("primary", events: FallbackTestEvents())
  let aligner = STTFallbackWordAligner(
    primary: primary,
    fallback: {
      await events.append("construct fallback")
      return FallbackTestAligner("fallback", events: events)
    })
  let words = try await aligner.wordTimings(pcm: STTMono16kPCM(samples: [0]), transcript: "Keep!", language: .english)
  #expect(words.first?.text == "Keep!")
  #expect(await events.values.isEmpty)
  try await aligner.unload()
}

@Test(arguments: [false, true])
func failedMFAReleasesWeightsBeforePreparingBackup(failsPreparation: Bool) async throws {
  let events = FallbackTestEvents()
  let primary = FallbackTestAligner(
    "primary", events: events, fails: true, failsPreparation: failsPreparation)
  let aligner = STTFallbackWordAligner(
    primary: primary,
    fallback: {
      await events.append("construct fallback")
      return FallbackTestAligner("fallback", events: events)
    })
  try await aligner.prepare()
  let words = try await aligner.wordTimings(pcm: STTMono16kPCM(samples: [0]), transcript: "Keep!", language: .english)
  #expect(words.first?.text == "Keep!")
  let recorded = await events.values
  #expect(
    recorded.firstIndex(of: "primary unload")! < recorded.firstIndex(of: "construct fallback")!)
  #expect(recorded.last == "fallback unload")
  try await aligner.unload()
}

@Test(arguments: [false, true])
func alignmentFailuresRetainNativeTimingsOrTextOnly(hasNative: Bool) async throws {
  let events = FallbackTestEvents()
  let native: [STTWordTiming]? =
    hasNative ? [.init(text: "Keep!", startSeconds: 0.4, endSeconds: 0.9)] : nil
  let aligner = STTFallbackWordAligner(
    primary: FallbackTestAligner("primary", events: events, fails: true),
    fallback: {
      FallbackTestAligner("fallback", events: events, fails: true)
    })
  let words = try await aligner.boundedWordTimings(
    pcm: STTMono16kPCM(samples: [0]), transcript: "Keep!", native: native, language: .english)
  #expect(words.map(\.text) == (hasNative ? ["Keep!"] : []))
  #expect(words.first?.startSeconds == (hasNative ? 0.4 : nil))
  try await aligner.unload()
}

@Test func cancellationDoesNotRunFallbackOrReturnNativeTimings() async throws {
  let events = FallbackTestEvents()
  let aligner = STTFallbackWordAligner(
    primary: FallbackTestAligner("primary", events: events, cancels: true),
    fallback: {
      await events.append("construct fallback")
      return FallbackTestAligner("fallback", events: events)
    })
  await #expect(throws: CancellationError.self) {
    try await aligner.boundedWordTimings(
      pcm: STTMono16kPCM(samples: [0]), transcript: "Keep!",
      native: [.init(text: "Keep!", startSeconds: 0, endSeconds: 0.2)], language: .english)
  }
  #expect(await !events.values.contains("construct fallback"))
  try await aligner.unload()
}

@Test func oneFailedWindowKeepsEarlierAlignmentAndLaterWindowsStillTryMFA() async throws {
  let events = FallbackTestEvents()
  let primary = FallbackTestAligner("primary", events: events)
  let aligner: any STTForcedAligning = STTFallbackWordAligner(primary: primary)
  let native = [
    STTWordTiming(text: "First!", startSeconds: 1, endSeconds: 1.2),
    .init(text: "Fail.", startSeconds: 5, endSeconds: 5.2),
    .init(text: "Last!", startSeconds: 9, endSeconds: 9.2),
  ]
  let words = try await aligner.boundedWordTimings(
    pcm: try STTMono16kPCM(samples: [Float](repeating: 0, count: 10 * 16000)),
    transcript: "First! Fail. Last!", native: native, language: .english)
  #expect(words.map(\.text) == native.map(\.text))
  #expect(words.map(\.startSeconds) == [0.6, 5, 8.6])
  #expect(await primary.calls == 3)
  try await aligner.unload()
}
