import AVFoundation
import Foundation
import Testing

@testable import Glade

private actor BatchRuntime: STTBatchTranscribing {
  nonisolated let maximumAudioSeconds: Double
  let maximumChunkSeconds: Double
  nonisolated let recordingBatchSize: Int
  nonisolated let recordingFixedChunks: Bool
  let supportsRecordingVAD: Bool
  let recordingPauseDetectorDirectory: URL?
  let exhaustsDecoderCache: @Sendable (STTMono16kPCM) -> Bool
  let customChunks: Bool
  init(
    seconds: Double = 1, batch: Int = 3, fixed: Bool = false, customChunks: Bool = false,
    pauseDetectorDirectory: URL? = nil, supportsRecordingVAD: Bool = true,
    exhaustsDecoderCache: @escaping @Sendable (STTMono16kPCM) -> Bool = { _ in false }
  ) {
    maximumAudioSeconds = seconds
    maximumChunkSeconds = seconds
    recordingBatchSize = batch
    recordingFixedChunks = fixed
    recordingPauseDetectorDirectory = pauseDetectorDirectory
    self.supportsRecordingVAD = supportsRecordingVAD
    self.exhaustsDecoderCache = exhaustsDecoderCache
    self.customChunks = customChunks
  }
  func makeRecordingChunker(maximumSeconds: Double) -> (any STTModelChunking)? {
    customChunks ? TestModelChunker() : nil
  }
  var batchSizes: [Int] = []
  var sampleCount = 0
  var unloads = 0
  func prepare() {}
  func unload() { unloads += 1 }
  func transcribe(pcm: STTMono16kPCM) throws -> STTTranscript {
    throw STTError.invalidBundle("expected batched path")
  }
  func transcribeBatch(pcm: [STTMono16kPCM], onChunkEncoded: @escaping @Sendable (Int) async -> Void, onChunkCompleted: @escaping @Sendable (Int) async -> Void) async throws -> [STTTranscript] {
    let results = try await transcribeBatch(pcm: pcm)
    for index in results.indices { await onChunkEncoded(index) }
    for index in results.indices { await onChunkCompleted(index) }
    return results
  }
  func transcribeBatch(pcm: [STTMono16kPCM]) throws -> [STTTranscript] {
    batchSizes.append(pcm.count)
    if pcm.contains(where: exhaustsDecoderCache) {
      throw STTError.decoderCacheExhausted(capacity: 1024)
    }
    return pcm.map {
      sampleCount += $0.count
      return STTTranscript(
        text: "chunk", audioSeconds: Double($0.count) / 16000,
        wordTimings: [
          .init(text: "chunk", startSeconds: 0, endSeconds: min(0.04, Double($0.count) / 16000))
        ])
    }
  }
}

private actor TestModelChunker: STTModelChunking {
  private var pending: [Float] = []
  private var cursor: Int64 = 0
  func append(_ samples16k: STTMono16kPCM, final: Bool) -> [STTAudioChunk] {
    pending.append(contentsOf: samples16k.samples)
    var chunks: [STTAudioChunk] = []
    while pending.count >= 8000 || (final && !pending.isEmpty) {
      let count = min(8000, pending.count)
      chunks.append(.init(samples: Array(pending.prefix(count)), startSample: cursor))
      pending.removeFirst(count)
      cursor += Int64(count)
    }
    return chunks
  }
}

@Test func recordingHonorsModelChunkPlanAndFlushesItsTail() async throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(
    UUID().uuidString + ".wav")
  defer { try? FileManager.default.removeItem(at: url) }
  let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
  let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 20000))
  buffer.frameLength = 20000
  buffer.floatChannelData![0].initialize(repeating: 0.1, count: 20000)
  do {
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: buffer)
  }
  let runtime = BatchRuntime(batch: 2, customChunks: true)
  let segments = BatchSegments()
  try await STTRecordingTranscriber(runtime: runtime).transcribe(fileURL: url) {
    await segments.append($0)
  }
  #expect(await segments.values.map(\.sampleCount) == [8000, 8000, 4000])
  #expect(await segments.values.map(\.startSample) == [0, 8000, 16000])
  #expect(await runtime.sampleCount == 20000)
  #expect(await runtime.batchSizes == [2, 1])
}

private actor BatchSegments {
  var values: [STTTranscriptSegment] = []
  func append(_ value: STTTranscriptSegment) { values.append(value) }
}

@Test(arguments: [STTRecordingScheduling.automatic, .interleaved])
func recordingCanBypassModelPauseTrimmingWithoutSilero(scheduling: STTRecordingScheduling)
  async throws
{
  let url = try batchFixture(seconds: 3, firstValue: 0, secondValue: 0)
  defer { try? FileManager.default.removeItem(at: url) }
  let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    .appendingPathComponent("cohere-fixture")
  let runtime = BatchRuntime(batch: 2, fixed: true, pauseDetectorDirectory: directory)
  let segments = BatchSegments()
  let session = try STTRecordingTranscriber(
    runtime: runtime, scheduling: scheduling, usesModelPauseTrimming: false)
  try await session.transcribe(fileURL: url) { await segments.append($0) }
  #expect(await runtime.sampleCount == 48000)
  #expect(await segments.values.map(\.startSample) == [0, 16000, 32000])
  #expect(await runtime.batchSizes == (scheduling == .interleaved ? [1, 1, 1] : [2, 1]))
  #expect(await runtime.unloads == 1)
}

@Test func pauseTrimmingSplitsOneReadIntoOriginalRecordingRanges() async throws {
  let url = try batchFixture(seconds: 34, firstValue: 0, secondValue: 0.0001)
  defer { try? FileManager.default.removeItem(at: url) }
  let runtime = BatchRuntime(seconds: 35, batch: 2, fixed: true, pauseDetectorDirectory: url)
  let segments = BatchSegments()
  let session = try STTRecordingTranscriber(runtime: runtime, vad: ScriptedPauseDetector())
  try await session.transcribe(fileURL: url) { await segments.append($0) }
  let result = await segments.values
  #expect(result.map(\.startSample) == [0, 17 * 16_000])
  #expect(result.map(\.sampleCount) == [16 * 16_000, 17 * 16_000])
  #expect(await runtime.batchSizes == [2])
}

@Test(arguments: [STTRecordingScheduling.automatic, .interleaved])
func recordingSendsAllAudioWhenTheRuntimeDisablesVAD(scheduling: STTRecordingScheduling)
  async throws
{
  let url = try batchFixture(seconds: 34, firstValue: 0, secondValue: 0)
  defer { try? FileManager.default.removeItem(at: url) }
  let runtime = BatchRuntime(seconds: 17, batch: 2, fixed: true, supportsRecordingVAD: false)
  let detector = ScriptedPauseDetector()
  let segments = BatchSegments()
  try await STTRecordingTranscriber(runtime: runtime, vad: detector, scheduling: scheduling)
    .transcribe(fileURL: url) { await segments.append($0) }
  #expect(await detector.prepares == 0)
  #expect(await runtime.sampleCount == 34 * 16000)
  #expect(await segments.values.map(\.startSample) == [0, 17 * 16000])
  #expect(await runtime.batchSizes == (scheduling == .interleaved ? [1, 1] : [2]))
}

private actor ScriptedPauseDetector: VoiceActivityDetecting {
  private var received: Int64 = 0
  private var classified: Int64 = 0
  private(set) var prepares = 0

  func prepare() { prepares += 1 }
  func reset() {
    received = 0
    classified = 0
  }
  func unload() { reset() }

  func analyze(_ samples: STTMono16kPCM, final: Bool) -> [SpeechProbability] {
    received += Int64(samples.count)
    var frames: [SpeechProbability] = []
    while received - classified >= 16_000 || (final && classified < received) {
      let seconds = classified / 16_000
      let speech = (4..<6).contains(seconds) || (27..<29).contains(seconds)
      let count = min(16_000, received - classified)
      frames.append(
        .init(startSample: classified, sampleCount: Int(count), probability: speech ? 0.9 : 0.1))
      classified += count
    }
    return frames
  }
}

@Test func decoderCacheExhaustionRetriesShorterAudioAndKeepsSampleOffsets() async throws {
  let url = try batchFixture(seconds: 6, firstValue: 0.25, secondValue: 0.1)
  defer { try? FileManager.default.removeItem(at: url) }
  let runtime = BatchRuntime(seconds: 3, batch: 2, fixed: true) { samples in
    samples.count == 48_000 && (samples.samples.first ?? 0) > 0.2
  }
  let segments = BatchSegments()
  try await STTRecordingTranscriber(runtime: runtime).transcribe(fileURL: url) {
    await segments.append($0)
  }
  let result = await segments.values
  #expect(result.map(\.startSample).first == 0)
  #expect(result.count == 3)
  #expect(result.last?.startSample == 48_000)
  #expect(
    zip(result, result.dropFirst()).allSatisfy { first, second in
      first.startSample + Int64(first.sampleCount) == second.startSample
    })
  #expect(await runtime.sampleCount == 96_000)
  #expect(await runtime.batchSizes == [2, 1, 1, 1, 1])
}

@Test func cacheRetryDecodesSilentAndQuietAudioWithoutShiftingTimestamps() async throws {
  let url = try batchFixture(seconds: 8, firstValue: 0, secondValue: 0.0001)
  defer { try? FileManager.default.removeItem(at: url) }
  let runtime = BatchRuntime(seconds: 6, batch: 1, fixed: true) {
    $0.count == 96_000
  }
  let segments = BatchSegments()
  try await STTRecordingTranscriber(runtime: runtime).transcribe(fileURL: url) {
    await segments.append($0)
  }
  let result = await segments.values
  #expect(result.count == 3)
  let first = try #require(result.first)
  #expect(first.startSample == 0)
  #expect(first.sampleCount <= 64_000)
  #expect(
    zip(result, result.dropFirst()).allSatisfy { first, second in
      first.startSample + Int64(first.sampleCount) == second.startSample
    })
  #expect(await runtime.sampleCount == 128_000)
  #expect(await runtime.batchSizes == [1, 1, 1, 1])
}

private func batchFixture(seconds: Int, firstValue: Float, secondValue: Float) throws -> URL {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(
    UUID().uuidString + ".caf")
  let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
  let count = 16_000 * seconds
  let buffer = try #require(
    AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
  buffer.frameLength = AVAudioFrameCount(count)
  buffer.floatChannelData![0].initialize(repeating: firstValue, count: count / 2)
  (buffer.floatChannelData![0] + count / 2).initialize(repeating: secondValue, count: count / 2)
  let file = try AVAudioFile(forWriting: url, settings: format.settings)
  try file.write(from: buffer)
  file.close()
  return url
}

@Test func recordingBatchPreservesEverySampleAndFlushesTailInOrder() async throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(
    UUID().uuidString + ".wav")
  defer { try? FileManager.default.removeItem(at: url) }
  let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
  let count = 16_000 * 8 + 713
  let buffer = try #require(
    AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
  buffer.frameLength = AVAudioFrameCount(count)
  buffer.floatChannelData![0].initialize(repeating: 0.1, count: count)
  do {
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: buffer)
  }
  let runtime = BatchRuntime()
  let segments = BatchSegments()
  let session = try STTRecordingTranscriber(runtime: runtime)
  try await session.transcribe(fileURL: url) { await segments.append($0) }
  let result = await segments.values
  #expect(await runtime.sampleCount == count)
  #expect(await runtime.unloads == 1)
  #expect(await runtime.batchSizes.allSatisfy { (1...3).contains($0) })
  #expect(await runtime.batchSizes.count > 1)
  var cursor: Int64 = 0
  for segment in result {
    #expect(segment.startSample == cursor)
    cursor += Int64(segment.sampleCount)
  }
  #expect(cursor == count)
}

@Test func recordingUsesFixedLongProfileWithLargeBoundedBatch() async throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(
    UUID().uuidString + ".wav")
  defer { try? FileManager.default.removeItem(at: url) }
  let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
  let count = 300 * 16000 + 713
  let buffer = try #require(
    AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
  buffer.frameLength = AVAudioFrameCount(count)
  buffer.floatChannelData![0].initialize(repeating: 0.1, count: count)
  do {
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: buffer)
  }
  let runtime = BatchRuntime(seconds: 300, batch: 128, fixed: true)
  let segments = BatchSegments()
  try await STTRecordingTranscriber(runtime: runtime).transcribe(fileURL: url) {
    await segments.append($0)
  }
  let result = await segments.values
  #expect(result.map(\.sampleCount) == [300 * 16000, 713])
  #expect(result.map(\.startSample) == [0, 300 * 16000])
  #expect(result.allSatisfy { $0.wordTimings?.first?.startSeconds == 0 })
  #expect(result[1].startSeconds + result[1].wordTimings![0].endSeconds == 300.04)
  #expect(await runtime.sampleCount == count)
  #expect(await runtime.batchSizes == [2])
  #expect(await runtime.unloads == 1)
}

private actor FractionBox {
  var values: [Double] = []
  func append(_ value: Double) { values.append(value) }
}

@Test func largeRecordingBatchReportsProgressDuringBatch() async throws {
  let url = try batchFixture(seconds: 20, firstValue: 0.1, secondValue: 0.1)
  defer { try? FileManager.default.removeItem(at: url) }
  let runtime = BatchRuntime(seconds: 1, batch: 64, fixed: true)
  let fractions = FractionBox()
  let segments = BatchSegments()
  let session = try STTRecordingTranscriber(runtime: runtime)
  try await session.transcribe(fileURL: url, onProgress: { update in
    // Ignore the terminal 1.0 from the session wrapper itself.
    if update.fractionCompleted < 1 { await fractions.append(update.fractionCompleted) }
  }, onSegment: { await segments.append($0) })
  // Scheduling is unchanged (one 20-chunk batch); progress comes
  // from per-chunk completion callbacks during the batch.
  #expect(await runtime.batchSizes == [20])
  let values = await fractions.values
  #expect(values.contains { abs($0 - 0.4) < 0.001 })
  #expect(values.contains { abs($0 - 0.8) < 0.001 })
}
