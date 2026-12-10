@preconcurrency import AVFoundation
import Foundation
import Testing

@testable import Glade

private actor DeterministicBatchRuntime: STTBatchTranscribing {
  nonisolated let maximumAudioSeconds = 35.0
  nonisolated var maximumChunkSeconds: Double { 35 }
  nonisolated let recordingBatchSize = 64
  nonisolated let supportsRecordingVAD: Bool

  var busyFailuresRemaining = 0
  let providesModelChunker: Bool
  let failUnload: Bool

  init(supportsRecordingVAD: Bool = false, busyFailuresRemaining: Int = 0,
       providesModelChunker: Bool = false, failUnload: Bool = false) {
    self.supportsRecordingVAD = supportsRecordingVAD
    self.busyFailuresRemaining = busyFailuresRemaining
    self.providesModelChunker = providesModelChunker
    self.failUnload = failUnload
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
  func unload() async throws {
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
