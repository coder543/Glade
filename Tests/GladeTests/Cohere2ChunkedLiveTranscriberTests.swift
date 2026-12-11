@preconcurrency import AVFoundation
import Foundation
import Testing

@testable import Glade

private actor DeterministicBatchRuntime: STTBatchTranscribing {
  nonisolated let maximumAudioSeconds = 35.0
  nonisolated let maximumChunkSecondsValue: Double
  nonisolated var maximumChunkSeconds: Double { maximumChunkSecondsValue }
  nonisolated let recordingBatchSize = 64
  nonisolated let supportsRecordingVAD: Bool

  var busyFailuresRemaining = 0
  let providesModelChunker: Bool
  let failUnload: Bool
  let fixedChunks: Bool
  nonisolated var recordingFixedChunks: Bool { fixedChunks }

  init(supportsRecordingVAD: Bool = false, busyFailuresRemaining: Int = 0,
       providesModelChunker: Bool = false, failUnload: Bool = false,
       fixedChunks: Bool = false, maximumChunkSeconds: Double = 35) {
    self.maximumChunkSecondsValue = maximumChunkSeconds
    self.supportsRecordingVAD = supportsRecordingVAD
    self.busyFailuresRemaining = busyFailuresRemaining
    self.providesModelChunker = providesModelChunker
    self.failUnload = failUnload
    self.fixedChunks = fixedChunks
  }

  func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)? {
    providesModelChunker ? DummyModelChunker() : nil
  }
  nonisolated var recordingPauseDetectorDirectory: URL? { nil }

  var prepareCount = 0
  var failNextPrepare = false
  func setFailNextPrepare(_ value: Bool) { failNextPrepare = value }
  func prepare() async throws {
    if failNextPrepare {
      failNextPrepare = false
      throw STTError.stageFailed("prepare", "boom")
    }
    prepareCount += 1
  }
  var unloadCount = 0
  func unload() async throws {
    unloadCount += 1
    if failUnload { throw STTError.stageFailed("unload", "boom") }
  }
  func transcribe(pcm: STTMono16kPCM) async throws -> STTTranscript {
    throw STTError.invalidInput("batch path expected")
  }
  func transcribeBatch(pcm: [STTMono16kPCM]) async throws -> [STTTranscript] {
    if busyFailuresRemaining > 0 {
      busyFailuresRemaining -= 1
      throw STTError.busy
    }
    // Deterministic per-chunk result: identical solo or batched.
    return pcm.map { chunk in
      let seconds = Double(chunk.count) / 16_000
      let mean = chunk.samples.reduce(Float(0), +) / Float(max(1, chunk.count))
      return STTTranscript(
        text: "n=\(chunk.count) mean=\(mean)",
        audioSeconds: seconds,
        wordTimings: [.init(text: "w", startSeconds: 0.1, endSeconds: min(0.2, seconds))])
    }
  }
}

private func chunkedLiveFixture(seconds: Int) throws -> URL {
  let url = FileManager.default.temporaryDirectory
    .appendingPathComponent("chunked-live-\(UUID()).wav")
  let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
  let count = seconds * 16_000
  let buffer = try #require(
    AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
  buffer.frameLength = buffer.frameCapacity
  // Loud sine with quiet dips inside each possible search window so
  // quietBoundary() makes real, pattern-dependent choices.
  let channel = buffer.floatChannelData![0]
  for i in 0..<count {
    let second = Double(i) / 16_000
    let dip = [28.0, 63.0, 97.0, 131.0, 168.0].contains { abs(second - $0) < 0.7 }
    channel[i] = Float(sin(Double(i) * 0.11) * (dip ? 0.01 : 0.45))
  }
  let file = try AVAudioFile(forWriting: url, settings: format.settings)
  try file.write(from: buffer)
  file.close()
  return url
}

@Test func chunkedLiveMatchesOfflineBoundariesAndTranscripts() async throws {
  let url = try chunkedLiveFixture(seconds: 200)
  defer { try? FileManager.default.removeItem(at: url) }

  // Offline reference: the recording session over the whole file.
  let offlineRuntime = DeterministicBatchRuntime()
  let offlineSegments = try await STTRecordingTranscriber(runtime: offlineRuntime)
    .transcribe(fileURL: url)
  #expect(offlineSegments.count > 4)

  // Streaming: same samples fed in 4096-sample mic-style slices.
  let liveRuntime = DeterministicBatchRuntime()
  let live = try STTCohere2ChunkedLiveTranscriber(runtime: liveRuntime)
  try await live.prepare()
  let reader = try STTAudioFileReader(url: url)
  var updates: [STTChunkedLiveFinal] = []
  while let samples = try reader.readMono16k(seconds: 0.256) {
    updates += try await live.process(samples: samples)
  }
  updates += try await live.finish()
  try await live.unload()

  #expect(updates.map(\.startSample) == offlineSegments.map(\.startSample))
  #expect(updates.map(\.sampleCount) == offlineSegments.map(\.sampleCount))
  #expect(updates.map(\.text) == offlineSegments.map(\.text))
  #expect(updates.map(\.wordTimings) == offlineSegments.map(\.wordTimings))
}

private struct DummyModelChunker: STTModelChunking {
  func append(_ samples: STTMono16kPCM, final: Bool) async throws -> [STTAudioChunk] { [] }
}

@Test func chunkedLiveRetriesBusyRuntime() async throws {
  let url = try chunkedLiveFixture(seconds: 80)
  defer { try? FileManager.default.removeItem(at: url) }
  let runtime = DeterministicBatchRuntime(busyFailuresRemaining: 3)
  let live = try STTCohere2ChunkedLiveTranscriber(runtime: runtime)
  try await live.prepare()
  let reader = try STTAudioFileReader(url: url)
  var updates: [STTChunkedLiveFinal] = []
  while let samples = try reader.readMono16k(seconds: 0.256) {
    updates += try await live.process(samples: samples)
  }
  updates += try await live.finish()
  #expect(!updates.isEmpty)
  #expect(updates.first?.startSample == 0)
  try await live.unload()
}

@Test func chunkedLiveMakeRefusesModelChunker() async throws {
  var rejected = false
  do {
    _ = try await STTCohere2ChunkedLiveTranscriber.make(
      runtime: DeterministicBatchRuntime(providesModelChunker: true))
  } catch {
    if case STTError.unsupportedConfiguration = error { rejected = true }
  }
  #expect(rejected)
}

@Test func chunkedLiveRefusesVADRuntime() async throws {
  var rejected = false
  do {
    _ = try STTCohere2ChunkedLiveTranscriber(runtime: DeterministicBatchRuntime(supportsRecordingVAD: true))
  } catch {
    if case STTError.unsupportedConfiguration = error { rejected = true }
  }
  #expect(rejected)
}

@Test func chunkedLiveProcessAfterFinishThrowsUntilReset() async throws {
  let url = try chunkedLiveFixture(seconds: 80)
  defer { try? FileManager.default.removeItem(at: url) }
  let live = try STTCohere2ChunkedLiveTranscriber(runtime: DeterministicBatchRuntime())
  try await live.prepare()
  let reader = try STTAudioFileReader(url: url)
  let slice = try #require(try reader.readMono16k(seconds: 0.256))
  _ = try await live.process(samples: slice)
  _ = try await live.finish()
  // Second finish is idempotent; process after finish throws.
  #expect(try await live.finish().isEmpty)
  do {
    _ = try await live.process(samples: slice)
    Issue.record("process after finish should throw")
  } catch {
    guard case STTError.invalidState = error else {
      Issue.record("expected invalidState, got \(error)")
      return
    }
  }
  try await live.reset()
  _ = try await live.process(samples: slice)
  _ = try await live.finish()
  try await live.unload()
}

private actor BorrowReleaseCounter {
  private(set) var count = 0
  func increment() { count += 1 }
}

@Test func chunkedLiveUnloadReleasesBorrowExactlyOnceWhenRuntimeUnloadFails() async throws {
  let counter = BorrowReleaseCounter()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: DeterministicBatchRuntime(failUnload: true), ownsRuntime: true,
    onUnload: { await counter.increment() })
  do {
    try await live.unload()
    Issue.record("unload should rethrow the runtime failure")
  } catch {}
  #expect(await counter.count == 1)
  do {
    try await live.unload()
    Issue.record("second unload should rethrow again")
  } catch {}
  #expect(await counter.count == 1)
}

@Test func chunkedLivePrepareAfterFinishStreamsAgain() async throws {
  let live = try STTCohere2ChunkedLiveTranscriber(runtime: DeterministicBatchRuntime())
  try await live.prepare()
  let slice = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 16_000))
  _ = try await live.process(samples: slice)
  let firstFinish = try await live.finish()
  #expect(firstFinish.first?.startSample == 0)
  try await live.prepare()
  _ = try await live.process(samples: slice)
  let secondFinish = try await live.finish()
  #expect(secondFinish.first?.startSample == 16_000)
  try await live.unload()
}

@Test func chunkedLivePrepareAfterUnloadAdoptsReborrowedRuntime() async throws {
  let first = DeterministicBatchRuntime()
  let second = DeterministicBatchRuntime()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: first, ownsRuntime: false, onUnload: {}, onPrepare: { second })
  try await live.prepare()
  try await live.unload()
  try await live.prepare()
  // The re-borrowed generation is adopted, not the orphaned
  // original: only the adopted runtime is prepared again.
  #expect(await second.prepareCount == 1)
  #expect(await first.prepareCount == 1)
  let slice = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 16_000))
  _ = try await live.process(samples: slice)
  let tail = try await live.finish()
  #expect(!tail.isEmpty)
}

private final class AttemptBox: @unchecked Sendable { var count = 0 }

@Test func chunkedLiveReborrowThrowRetriesAdoption() async throws {
  let first = DeterministicBatchRuntime()
  let second = DeterministicBatchRuntime()
  let box = AttemptBox()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: first, ownsRuntime: false, onUnload: {},
    onPrepare: {
      box.count += 1
      if box.count == 1 { throw STTError.stageFailed("borrow", "boom") }
      return second
    })
  try await live.prepare()
  try await live.unload()
  do {
    try await live.prepare()
    Issue.record("prepare should rethrow the re-borrow failure")
  } catch let error as STTError {
    if case .stageFailed = error {} else { Issue.record("expected stageFailed, got \(error)") }
  }
  #expect(await second.prepareCount == 0)
  try await live.prepare()
  #expect(box.count == 2)
  #expect(await second.prepareCount == 1)
  #expect(await first.prepareCount == 1)
}

@Test func chunkedLiveAdoptedRuntimePrepareFailureDoesNotReborrow() async throws {
  let first = DeterministicBatchRuntime()
  let second = DeterministicBatchRuntime()
  await second.setFailNextPrepare(true)
  let box = AttemptBox()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: first, ownsRuntime: false, onUnload: {},
    onPrepare: {
      box.count += 1
      return second
    })
  try await live.prepare()
  try await live.unload()
  do {
    try await live.prepare()
    Issue.record("prepare should rethrow the adopted runtime failure")
  } catch let error as STTError {
    if case .stageFailed = error {} else { Issue.record("expected stageFailed, got \(error)") }
  }
  // Retry prepares the held adopted runtime without a
  // second borrow.
  try await live.prepare()
  #expect(box.count == 1)
  #expect(await second.prepareCount == 1)
}

@Test func chunkedLiveOwnedTierPrepareAfterUnloadWorks() async throws {
  let live = try STTCohere2ChunkedLiveTranscriber(runtime: DeterministicBatchRuntime())
  try await live.prepare()
  try await live.unload()
  try await live.prepare()
  let slice = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 16_000))
  _ = try await live.process(samples: slice)
  let tail = try await live.finish()
  #expect(!tail.isEmpty)
}

@Test func chunkedLiveAdoptionValidationFailureEndsBorrow() async throws {
  let first = DeterministicBatchRuntime()
  let bad = DeterministicBatchRuntime(supportsRecordingVAD: true)
  let good = DeterministicBatchRuntime()
  let box = AttemptBox()
  let ends = AttemptBox()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: first, ownsRuntime: false,
    onUnload: { ends.count += 1 },
    onPrepare: {
      box.count += 1
      return box.count == 1 ? bad : good
    })
  try await live.prepare()
  try await live.unload()
  #expect(ends.count == 1)
  do {
    try await live.prepare()
    Issue.record("prepare should reject the VAD-shaped adopted runtime")
  } catch let error as STTError {
    if case .unsupportedConfiguration = error {} else { Issue.record("expected unsupportedConfiguration, got \(error)") }
  }
  // The failed adoption ended its borrow exactly once.
  #expect(ends.count == 2)
  try await live.prepare()
  #expect(await good.prepareCount == 1)
  #expect(box.count == 2)
}

@Test func chunkedLiveSuspendRetainsChunkerTailAcrossReprepare() async throws {
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: DeterministicBatchRuntime(), maximumChunkSeconds: 2)
  try await live.prepare()
  let slice15 = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 24_000))
  // 1.5 s buffered: below the 2.2 s declaration threshold, so
  // the audio sits in the chunker as the undeclared tail.
  let early = try await live.process(samples: slice15)
  #expect(early.isEmpty)
  try await live.suspend()
  do {
    _ = try await live.process(samples: slice15)
    Issue.record("process while suspended should throw")
  } catch let error as STTError {
    if case .invalidState = error {} else { Issue.record("expected invalidState, got \(error)") }
  }
  try await live.prepare()
  let finals = try await live.process(samples: slice15)
  // The declared chunk starts at 0 and includes the
  // pre-suspend samples: boundaries continued uninterrupted.
  #expect(finals.first?.startSample == 0)
  #expect((finals.first?.sampleCount ?? 0) > 24_000)
  let tail = try await live.finish()
  let all = finals + tail
  #expect(all.last.map { $0.startSample + Int64($0.sampleCount) } == 48_000)
  try await live.unload()
}

@Test func chunkedLiveSuspendReleasesBorrowOnceAndResumeKeepsTail() async throws {
  let first = DeterministicBatchRuntime()
  let second = DeterministicBatchRuntime()
  let ends = AttemptBox()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: first, maximumChunkSeconds: 2, ownsRuntime: false,
    onUnload: { ends.count += 1 },
    onPrepare: { second })
  try await live.prepare()
  let slice15 = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 24_000))
  _ = try await live.process(samples: slice15)
  try await live.suspend()
  #expect(ends.count == 1)
  // Double suspend is idempotent: no second borrow release.
  try await live.suspend()
  #expect(ends.count == 1)
  try await live.prepare()
  #expect(await second.prepareCount == 1)
  #expect(ends.count == 1)
  let finals = try await live.process(samples: slice15)
  #expect(finals.first?.startSample == 0)
  #expect((finals.first?.sampleCount ?? 0) > 24_000)
  try await live.unload()
  #expect(ends.count == 2)
}

@Test func chunkedLiveSuspendResumeGeometryMismatchEndsBorrowAndRetryKeepsTail() async throws {
  let first = DeterministicBatchRuntime()
  let fixed = DeterministicBatchRuntime(fixedChunks: true)
  let good = DeterministicBatchRuntime()
  let box = AttemptBox()
  let ends = AttemptBox()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: first, maximumChunkSeconds: 2, ownsRuntime: false,
    onUnload: { ends.count += 1 },
    onPrepare: {
      box.count += 1
      return box.count == 1 ? fixed : good
    })
  try await live.prepare()
  let slice15 = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 24_000))
  _ = try await live.process(samples: slice15)
  try await live.suspend()
  #expect(ends.count == 1)
  do {
    try await live.prepare()
    Issue.record("prepare should reject the fixed-length generation for a suspended stream")
  } catch let error as STTError {
    if case .unsupportedConfiguration = error {} else { Issue.record("expected unsupportedConfiguration, got \(error)") }
  }
  #expect(ends.count == 2)
  // The retained tail survives the failed adoption: retrying
  // with a matching generation resumes the same stream.
  try await live.prepare()
  let finals = try await live.process(samples: slice15)
  #expect(finals.first?.startSample == 0)
  #expect((finals.first?.sampleCount ?? 0) > 24_000)
}

@Test func chunkedLiveSuspendDispatchesThroughExistential() async throws {
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: DeterministicBatchRuntime(), maximumChunkSeconds: 2)
  try await live.prepare()
  // Through the existential the wrapper holds, suspend must
  // reach the tier's own implementation (runtime released,
  // stream blocked) — not the extension's no-op default.
  let quality: any STTChunkedLiveQualityTier = live
  try await quality.suspend()
  let slice = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 16_000))
  do {
    _ = try await quality.process(samples: slice)
    Issue.record("process while suspended should throw")
  } catch let error as STTError {
    if case .invalidState = error {} else { Issue.record("expected invalidState, got \(error)") }
  }
  try await quality.prepare()
  let tail = try await quality.finish()
  #expect(tail.isEmpty)
}

@Test func chunkedLiveSuspendEmptyStreamAllowsGeometryChange() async throws {
  let first = DeterministicBatchRuntime()
  let fixed = DeterministicBatchRuntime(fixedChunks: true)
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: first, maximumChunkSeconds: 2, ownsRuntime: false,
    onUnload: {}, onPrepare: { fixed })
  try await live.prepare()
  // Suspended before any samples: the chunker is empty, so
  // adopting a different-geometry generation recreates it
  // instead of trapping preparation forever.
  try await live.suspend()
  try await live.prepare()
  let slice = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 16_000))
  _ = try await live.process(samples: slice)
  let tail = try await live.finish()
  #expect(tail.first?.startSample == 0)
}

@Test func chunkedLiveOwnedDoubleSuspendUnloadsOnce() async throws {
  let runtime = DeterministicBatchRuntime()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: runtime, maximumChunkSeconds: 2, ownsRuntime: true,
    onUnload: nil, onPrepare: nil)
  try await live.prepare()
  try await live.suspend()
  try await live.suspend()
  let unloads = await runtime.unloadCount
  #expect(unloads == 1)
  try await live.prepare()
  let slice = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 16_000))
  _ = try await live.process(samples: slice)
  let tail = try await live.finish()
  #expect(tail.first?.startSample == 0)
}

@Test func chunkedLiveSuspendMaximumChangeThrowsAndEndsBorrow() async throws {
  let first = DeterministicBatchRuntime()
  let smaller = DeterministicBatchRuntime(maximumChunkSeconds: 10)
  let ends = AttemptBox()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: first, maximumChunkSeconds: 30, ownsRuntime: false,
    onUnload: { ends.count += 1 }, onPrepare: { smaller })
  try await live.prepare()
  // Buffer a tail below the 30s declaration threshold, then
  // suspend: adopting a smaller-maximum generation must fail
  // loudly rather than respanning the retained tail.
  let slice = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 320_000))
  _ = try await live.process(samples: slice)
  try await live.suspend()
  do {
    try await live.prepare()
    Issue.record("prepare should reject the smaller adopted maximum")
  } catch let error as STTError {
    if case .unsupportedConfiguration = error {} else { Issue.record("expected unsupportedConfiguration, got \(error)") }
  }
  #expect(ends.count == 2)
}

@Test func chunkedLiveOwnedSuspendThenUnloadUnloadsOnce() async throws {
  let runtime = DeterministicBatchRuntime()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: runtime, maximumChunkSeconds: 2, ownsRuntime: true,
    onUnload: nil, onPrepare: nil)
  try await live.prepare()
  try await live.suspend()
  try await live.unload()
  let unloads = await runtime.unloadCount
  #expect(unloads == 1)
  try await live.prepare()
  let slice = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 16_000))
  _ = try await live.process(samples: slice)
  let tail = try await live.finish()
  #expect(tail.first?.startSample == 0)
}

@Test func chunkedLivePrepareAfterSuspendWithoutReborrowThrows() async throws {
  let runtime = DeterministicBatchRuntime()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: runtime, maximumChunkSeconds: 2, ownsRuntime: false,
    onUnload: {}, onPrepare: nil)
  try await live.prepare()
  try await live.suspend()
  do {
    try await live.prepare()
    Issue.record("prepare should reject a released borrow with no re-borrow closure")
  } catch let error as STTError {
    if case .unsupportedConfiguration = error {} else { Issue.record("expected unsupportedConfiguration, got \(error)") }
  }
}

@Test func chunkedLiveInitRejectsUnpairedBorrowClosures() async throws {
  let runtime = DeterministicBatchRuntime()
  do {
    _ = try STTCohere2ChunkedLiveTranscriber(
      runtime: runtime, maximumChunkSeconds: 2, ownsRuntime: false,
      onUnload: nil, onPrepare: { runtime })
    Issue.record("onPrepare without onUnload should throw")
  } catch let error as STTError {
    if case .unsupportedConfiguration = error {} else { Issue.record("expected unsupportedConfiguration, got \(error)") }
  }
  do {
    _ = try STTCohere2ChunkedLiveTranscriber(
      runtime: runtime, maximumChunkSeconds: 2, ownsRuntime: true,
      onUnload: {}, onPrepare: { runtime })
    Issue.record("owned tier with onPrepare should throw")
  } catch let error as STTError {
    if case .unsupportedConfiguration = error {} else { Issue.record("expected unsupportedConfiguration, got \(error)") }
  }
}

@Test func chunkedLiveOwnedFailedReprepareStillUnloadsOnUnload() async throws {
  let runtime = DeterministicBatchRuntime()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: runtime, maximumChunkSeconds: 2, ownsRuntime: true,
    onUnload: nil, onPrepare: nil)
  try await live.prepare()
  try await live.suspend()
  await runtime.setFailNextPrepare(true)
  do {
    try await live.prepare()
    Issue.record("prepare should surface the runtime failure")
  } catch let error as STTError {
    if case .stageFailed = error {} else { Issue.record("expected stageFailed, got \(error)") }
  }
  // The failed re-prepare cleared the suspend latch up
  // front, so unload still releases the partially prepared
  // runtime instead of skipping it.
  try await live.unload()
  let unloads = await runtime.unloadCount
  #expect(unloads == 2)
}

@Test func chunkedLiveSuspendResumeThreeCyclesKeepsTail() async throws {
  let generations = [DeterministicBatchRuntime(), DeterministicBatchRuntime(), DeterministicBatchRuntime()]
  let box = AttemptBox()
  let ends = AttemptBox()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: generations[0], maximumChunkSeconds: 2, ownsRuntime: false,
    onUnload: { ends.count += 1 },
    onPrepare: {
      box.count += 1
      return generations[min(box.count, generations.count - 1)]
    })
  try await live.prepare()
  let slice15 = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 24_000))
  var spans: [(start: Int64, count: Int)] = []
  for _ in 0 ..< 3 {
    let finals = try await live.process(samples: slice15)
    spans += finals.map { ($0.startSample, $0.sampleCount) }
    try await live.suspend()
    try await live.prepare()
  }
  spans += try await live.finish().map { ($0.startSample, $0.sampleCount) }
  // Three suspend/resume cycles: spans still tile the stream
  // from 0 with no overlap or hole.
  #expect(ends.count == 3)
  #expect(spans.first?.start == 0)
  #expect(spans.last.map { $0.start + Int64($0.count) } == 72_000)
  for (previous, next) in zip(spans, spans.dropFirst()) {
    #expect(next.start == previous.start + Int64(previous.count))
  }
  try await live.unload()
  #expect(ends.count == 4)
}

@Test func chunkedLiveSuspendEmptyStreamAllowsSmallerMaximum() async throws {
  let first = DeterministicBatchRuntime()
  let smaller = DeterministicBatchRuntime(maximumChunkSeconds: 10)
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: first, maximumChunkSeconds: 30, ownsRuntime: false,
    onUnload: {}, onPrepare: { smaller })
  try await live.prepare()
  // Suspended before any samples: the chunker is empty, so
  // adopting a smaller-maximum generation recreates it at
  // the new geometry instead of throwing on every retry.
  try await live.suspend()
  try await live.prepare()
  let slice = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 16_000))
  var declared: [STTChunkedLiveFinal] = []
  for _ in 0 ..< 11 {
    declared += try await live.process(samples: slice)
  }
  // Declaration happens inside process at the new 10 s
  // geometry; a retained stale 30 s chunker would not
  // declare until finish.
  #expect(!declared.isEmpty)
  #expect(declared.first?.startSample == 0)
  let tail = try await live.finish()
  #expect((tail.first?.startSample ?? 0) > 0)
}

@Test func chunkedLiveEndChunkFlushesPendingAndStreamContinues() async throws {
  let first = DeterministicBatchRuntime()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: first, maximumChunkSeconds: 2, ownsRuntime: false,
    onUnload: {}, onPrepare: { first })
  try await live.prepare()
  // Nothing pending: no-op.
  #expect(try await live.endChunk().isEmpty)
  let slice15 = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 24_000))
  #expect(try await live.process(samples: slice15).isEmpty)
  // Pause-triggered early end: pending span finalizes now.
  let flushed = try await live.endChunk()
  #expect(flushed.first?.startSample == 0)
  #expect(flushed.first?.sampleCount == 24_000)
  // Stream continues after the flushed span.
  #expect(try await live.process(samples: slice15).isEmpty)
  let tail = try await live.finish()
  #expect(tail.first?.startSample == 24_000)
  #expect(tail.first?.sampleCount == 24_000)
}

@Test func chunkedLivePreviewRecomputeDoesNotConsume() async throws {
  let first = DeterministicBatchRuntime()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: first, maximumChunkSeconds: 2, ownsRuntime: false,
    onUnload: {}, onPrepare: { first })
  try await live.prepare()
  // Nothing pending: preview is a no-op.
  #expect(try await live.endChunk(recompute: true).isEmpty)
  let slice15 = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 24_000))
  #expect(try await live.process(samples: slice15).isEmpty)
  // Preview decodes the pending span flagged temporary…
  let preview = try await live.endChunk(recompute: true)
  #expect(preview.first?.isPreview == true)
  #expect(preview.first?.startSample == 0)
  #expect(preview.first?.sampleCount == 24_000)
  // …without consuming it: a real flush re-decodes the same span
  // as a committed final, and the stream continues after it.
  let flushed = try await live.endChunk()
  #expect(flushed.first?.isPreview == false)
  #expect(flushed.first?.startSample == 0)
  #expect(flushed.first?.sampleCount == 24_000)
  #expect(try await live.process(samples: slice15).isEmpty)
  let tail = try await live.finish()
  #expect(tail.first?.startSample == 24_000)
  #expect(tail.first?.sampleCount == 24_000)
}

@Test func chunkerPendingChunkPeeksWithoutConsuming() async throws {
  var chunker = try STTChunker(maximumSeconds: 2)
  let slice = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 24_000))
  chunker.append(slice)
  let peeked = chunker.pendingChunk()
  #expect(peeked?.startSample == 0)
  #expect(peeked?.pcm.count == 24_000)
  #expect(chunker.bufferedSamples == 24_000)
  #expect(chunker.consumedSamples == 0)
  let consumed = chunker.next(final: true)
  #expect(consumed?.startSample == peeked?.startSample)
  #expect(consumed?.pcm.count == peeked?.pcm.count)
  #expect(chunker.consumedSamples == 24_000)
  #expect(chunker.pendingChunk() == nil)
}

@Test func chunkedLiveSuspendAfterUnloadDoesNotTrapPreparation() async throws {
  let good = DeterministicBatchRuntime()
  let fixed = DeterministicBatchRuntime(fixedChunks: true)
  let box = AttemptBox()
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: good, maximumChunkSeconds: 2, ownsRuntime: false, onUnload: {},
    onPrepare: {
      box.count += 1
      return box.count == 1 ? fixed : good
    })
  try await live.prepare()
  try await live.unload()
  // Suspend after unload: no borrow transition, so the fresh
  // chunker from unload is not retained — adopting a
  // different-geometry generation recreates it instead of
  // throwing forever.
  try await live.suspend()
  try await live.prepare()
  let slice = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 16_000))
  _ = try await live.process(samples: slice)
  let tail = try await live.finish()
  #expect(tail.first?.startSample == 0)
}

@Test func chunkedLiveResetAfterSuspendDiscardsRetainedTail() async throws {
  let live = try STTCohere2ChunkedLiveTranscriber(
    runtime: DeterministicBatchRuntime(), maximumChunkSeconds: 2)
  try await live.prepare()
  let slice15 = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 24_000))
  _ = try await live.process(samples: slice15)
  try await live.suspend()
  try await live.reset()
  try await live.prepare()
  let slice1 = try STTMono16kPCM(samples: Array(repeating: Float(0.01), count: 16_000))
  _ = try await live.process(samples: slice1)
  let tail = try await live.finish()
  #expect(tail.first?.startSample == 0)
  #expect(tail.first?.sampleCount == 16_000)
  try await live.unload()
}

@Test func chunkedLiveResetRestartsSpansAtZero() async throws {
  let url = try chunkedLiveFixture(seconds: 80)
  defer { try? FileManager.default.removeItem(at: url) }
  let live = try STTCohere2ChunkedLiveTranscriber(runtime: DeterministicBatchRuntime())
  try await live.prepare()
  let reader = try STTAudioFileReader(url: url)
  var first: [STTChunkedLiveFinal] = []
  while let samples = try reader.readMono16k(seconds: 0.256) {
    first += try await live.process(samples: samples)
  }
  first += try await live.finish()
  try await live.reset()
  var second: [STTChunkedLiveFinal] = []
  let reader2 = try STTAudioFileReader(url: url)
  while let samples = try reader2.readMono16k(seconds: 0.256) {
    second += try await live.process(samples: samples)
  }
  second += try await live.finish()
  #expect(second.map(\.startSample) == first.map(\.startSample))
  #expect(second.first?.startSample == 0)
  try await live.unload()
}
