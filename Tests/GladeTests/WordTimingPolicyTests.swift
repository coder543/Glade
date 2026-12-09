import AVFoundation
import Foundation
import Testing

@testable import Glade

private actor TimingRuntime: STTTranscribing {
  nonisolated let maximumAudioSeconds = 1.0, maximumChunkSeconds = 1.0
  let native: Bool
  var loaded = false
  var calls = 0
  init(native: Bool) { self.native = native }
  func prepare() { loaded = true }
  func unload() { loaded = false }
  func transcribe(pcm: STTMono16kPCM) -> STTTranscript {
    calls += 1
    return STTTranscript(
      text: "Hello!", audioSeconds: Double(pcm.count) / 16000,
      wordTimings: native ? [.init(text: "Hello!", startSeconds: 0, endSeconds: 0.1)] : nil)
  }
}

private actor TimingAligner: STTForcedAligning {
  let runtime: TimingRuntime
  var samples: [Float] = []
  var unloads = 0
  var calls = 0
  let qualified: Bool
  let progress: TimingProgress?
  init(runtime: TimingRuntime, qualified: Bool = true, progress: TimingProgress? = nil) {
    self.runtime = runtime
    self.qualified = qualified
    self.progress = progress
  }
  nonisolated func isLanguageQualified(_ language: GladeLanguage) -> Bool { qualified }
  func prepare() async {
    #expect(await !runtime.loaded)
    if let progress {
      #expect(await progress.values.last?.phase == .aligning)
      #expect(await progress.values.last?.passFractionCompleted == 0)
    }
  }
  func unload() { unloads += 1 }
  func wordTimings(pcm: STTMono16kPCM, transcript: String, language: GladeLanguage) async -> [STTWordTiming] {
    #expect(await !runtime.loaded)
    #expect(transcript == "Hello!")
    #expect(language == .english)
    calls += 1
    samples.append(contentsOf: pcm.samples)
    return [.init(text: "Hello!", startSeconds: 0.03, endSeconds: 0.12)]
  }
}

@Test(arguments: STTWordTimingPolicy.allCases, [false, true])
func unlistedLanguagesKeepNativeTimingsOrAttemptAlignment(policy: STTWordTimingPolicy, native: Bool)
  async throws
{
  let runtime = TimingRuntime(native: native)
  let aligner = TimingAligner(runtime: runtime, qualified: false)
  let result = try await runtime.transcribe(
    pcm: STTMono16kPCM(samples: [0]), wordTimings: policy,
    alignment: STTForcedAlignment { aligner })
  let aligns = policy != .notRequested && !native
  #expect(await aligner.calls == (aligns ? 1 : 0))
  #expect(result.wordTimings?.first?.startSeconds == (aligns ? 0.03 : (native ? 0 : nil)))
}

private actor TimingSegments {
  var values: [STTTranscriptSegment] = []
  func append(_ value: STTTranscriptSegment) { values.append(value) }
}

private actor TimingProgress {
  var values: [STTRecordingProgress] = []
  func append(_ value: STTRecordingProgress) { values.append(value) }
}

private actor FileTimingAligner: STTForcedAligning {
  nonisolated let maximumAudioSeconds = 2.0
  var inputs: [[Float]] = []
  var unloads = 0
  func prepare() {}
  func unload() { unloads += 1 }
  func wordTimings(pcm: STTMono16kPCM, transcript: String, language: GladeLanguage) -> [STTWordTiming] {
    inputs.append(pcm.samples)
    return transcript.split(separator: " ").map {
      .init(text: String($0), startSeconds: 0.1, endSeconds: 0.2)
    }
  }
}

@Test func independentFileAlignmentUsesBoundedOverlappingWindowsAndAbsoluteOffsets() async throws {
  let url = FileManager.default.temporaryDirectory.appending(path: "alignment-\(UUID()).wav")
  defer { try? FileManager.default.removeItem(at: url) }
  let pcm = (0..<80000).map { Float($0) / 80000 }
  let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
  let buffer = try #require(
    AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(pcm.count)))
  buffer.frameLength = buffer.frameCapacity
  pcm.withUnsafeBufferPointer {
    buffer.floatChannelData![0].update(from: $0.baseAddress!, count: pcm.count)
  }
  do {
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: buffer)
  }
  let native: [STTWordTiming] = [
    .init(text: "One", startSeconds: 0.5, endSeconds: 0.8),
    .init(text: "two", startSeconds: 1.1, endSeconds: 1.4),
    .init(text: "three", startSeconds: 1.5, endSeconds: 1.8),
    .init(text: "four", startSeconds: 2.4, endSeconds: 2.8),
  ]
  let segment = STTTranscriptSegment(
    text: "One two three four", startSample: 16000, sampleCount: 64000, wordTimings: native)
  let aligner = FileTimingAligner()
  let words = try await aligner.wordTimings(fileURL: url, segments: [segment], language: .english)
  #expect(words.map(\.text) == ["One", "two", "three", "four"])
  #expect(words.first?.startSeconds == 1.1)
  let windows = try STTAlignmentWindow.make(words: native, sampleCount: 64000, maximumSeconds: 2)
  let inputs = await aligner.inputs
  #expect(inputs.count == windows.count)
  for (input, window) in zip(inputs, windows) {
    #expect(input.count <= 32000)
    #expect(
      input == Array(pcm[(16000 + window.samples.lowerBound)..<(16000 + window.samples.upperBound)])
    )
  }
  #expect(await aligner.unloads == 1)
}

@Test(arguments: STTWordTimingPolicy.allCases, [false, true])
func requestedTimingsKeepRecognitionSchedulingAndUnloadBeforeAlignment(
  policy: STTWordTimingPolicy, native: Bool
) async throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(
    "timing-policy-\(UUID()).wav")
  defer { try? FileManager.default.removeItem(at: url) }
  let pcm = (0..<40_000).map { sin(Float($0) * 0.01) * 0.1 }
  let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
  let buffer = try #require(
    AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(pcm.count)))
  buffer.frameLength = buffer.frameCapacity
  pcm.withUnsafeBufferPointer {
    buffer.floatChannelData![0].update(from: $0.baseAddress!, count: pcm.count)
  }
  do {
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: buffer)
  }
  let runtime = TimingRuntime(native: native)
  let result = TimingSegments()
  let progress = TimingProgress()
  let aligner = TimingAligner(runtime: runtime, progress: progress)
  let session = try STTRecordingTranscriber(
    runtime: runtime, wordTimings: policy,
    alignment: STTForcedAlignment { aligner })
  try await session.transcribe(fileURL: url, onProgress: { await progress.append($0) }) {
    await result.append($0)
  }
  let segments = await result.values
  #expect(segments.count == 3)
  var end: Int64 = 0
  for segment in segments {
    #expect(segment.startSample == end)
    end += Int64(segment.sampleCount)
  }
  #expect(end == Int64(pcm.count))
  let needsAlignment = policy == .highQuality || (policy == .requested && !native)
  let updates = await progress.values
  #expect(updates.last?.phase == .finalizing)
  #expect(updates.last?.fractionCompleted == 1)
  #expect(
    zip(updates, updates.dropFirst()).allSatisfy { $0.fractionCompleted <= $1.fractionCompleted })
  let alignmentUpdates = updates.filter { $0.phase == .aligning }
  #expect(!alignmentUpdates.isEmpty == needsAlignment)
  if needsAlignment {
    #expect(alignmentUpdates.first?.completedChunks == 0)
    #expect(alignmentUpdates.first?.passFractionCompleted == 0)
    #expect(alignmentUpdates.last?.passFractionCompleted == 1)
    #expect(
      updates.contains {
        $0.phase == .transcribing && $0.passFractionCompleted == 1 && $0.fractionCompleted == 0.8
      })
  }
  #expect(await aligner.calls == (needsAlignment ? segments.count : 0))
  #expect(await aligner.unloads == (needsAlignment ? 1 : 0))
  #expect(await !runtime.loaded)
  if needsAlignment {
    #expect(await aligner.samples == pcm)
    #expect(segments.allSatisfy { $0.wordTimings?.first?.startSeconds == 0.03 })
  } else {
    #expect(segments.allSatisfy { $0.wordTimings?.first?.startSeconds == (native ? 0 : nil) })
  }
}

@Test func requestedTimingsFailClearlyWhenAnotherPassIsNeededButMissing() async throws {
  let runtime = TimingRuntime(native: false)
  await #expect(throws: STTError.self) {
    try await runtime.transcribe(pcm: STTMono16kPCM(samples: [0]), wordTimings: .requested)
  }
  let native = TimingRuntime(native: true)
  let result = try await native.transcribe(pcm: STTMono16kPCM(samples: [0]), wordTimings: .requested)
  #expect(result.wordTimings?.count == 1)
}

@Test func speechActivityRetainsShortOnsetsAndReleasesAfterSilence() throws {
  var activity = try STTSpeechActivity()
  let quiet = activity.consume([.init(startSample: 0, probability: 0.1)])
  #expect(!quiet)
  let speech = activity.consume([
    .init(startSample: 512, probability: 0.9), .init(startSample: 1024, probability: 0.1),
  ])
  #expect(speech)
  for frame in 0..<6 {
    let active = activity.consume([.init(startSample: Int64(1536 + frame * 512), probability: 0.1)])
    #expect(active)
  }
  let ended = activity.consume([.init(startSample: 4608, probability: 0.1)])
  #expect(!ended)
  _ = activity.consume([.init(startSample: 5120, probability: 0.9)])
  activity.reset()
  let reset = activity.consume([.init(startSample: 0, probability: 0.4)])
  #expect(!reset)
}
