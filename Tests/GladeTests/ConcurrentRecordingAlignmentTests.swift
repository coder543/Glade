import AVFoundation
import Foundation
import Testing

@testable import Glade

private actor AlignmentOverlapGate {
  let started = AsyncStream<Void>.makeStream()
  let finishedPrimary = AsyncStream<Void>.makeStream()
  let released = AsyncStream<Void>.makeStream()
  var events: [String] = []
  var segments: [STTTranscriptSegment] = []
  var phases: [STTRecordingProgress.Phase] = []
  func event(_ value: String) { events.append(value) }
  func beginBackup() {
    events.append("backup prepare")
    started.continuation.finish()
  }
  func waitForBackup() async throws {
    for await _ in started.stream {}
    try Task.checkCancellation()
  }
  func waitForPrimary() async throws {
    for await _ in finishedPrimary.stream {}
    try Task.checkCancellation()
  }
  func waitForRelease() async throws {
    for await _ in released.stream {}
    try Task.checkCancellation()
  }
  func release() { released.continuation.finish() }
  func progress(_ update: STTRecordingProgress) {
    phases.append(update.phase)
    if update.phase == .preparingAlignmentFallback { finishedPrimary.continuation.finish() }
  }
  func append(_ segment: STTTranscriptSegment) { segments.append(segment) }
}

private actor OverlapAligner: STTForcedAligning {
  enum Failure: Error { case mismatch }
  nonisolated let maximumAudioSeconds = 3.0
  let gate: AlignmentOverlapGate
  let backup: Bool
  let blockPreparation: Bool
  let failPreparation: Bool
  let failCleanup: Bool
  init(
    _ gate: AlignmentOverlapGate, backup: Bool = false, blockPreparation: Bool = false,
    failPreparation: Bool = false, failCleanup: Bool = false
  ) {
    self.gate = gate
    self.backup = backup
    self.blockPreparation = blockPreparation
    self.failPreparation = failPreparation
    self.failCleanup = failCleanup
  }
  func prepare() async throws {
    if backup {
      await gate.beginBackup()
      if blockPreparation { try await gate.waitForRelease() }
      if failPreparation { throw Failure.mismatch }
    }
  }
  func unload() async throws {
    await gate.event(backup ? "backup unload" : "primary unload")
    if failCleanup { throw Failure.mismatch }
  }
  func wordTimings(pcm: STTMono16kPCM, transcript: String, language: GladeLanguage) async throws
    -> [STTWordTiming]
  {
    if !backup && transcript == "Last!" && blockPreparation { try await gate.waitForBackup() }
    await gate.event("\(backup ? "backup" : "primary") align \(transcript)")
    if !backup && transcript == "Fail." { throw Failure.mismatch }
    #expect(pcm.count == 16000)
    #expect(pcm.samples.first == (transcript == "First!" ? 0 : transcript == "Fail." ? 0.25 : 0.5))
    return [
      .init(text: transcript, startSeconds: backup ? 0.3 : 0.1, endSeconds: backup ? 0.4 : 0.2)
    ]
  }
}

private func overlapAudio() throws -> URL {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(
    UUID().uuidString + ".caf")
  let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!
  let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 48000)!
  buffer.frameLength = 48000
  for i in 0..<48000 { buffer.floatChannelData![0][i] = Float(i / 16000) * 0.25 }
  let file = try AVAudioFile(forWriting: url, settings: format.settings)
  try file.write(from: buffer)
  return url
}

private func overlapSegments(native: Bool = false) -> [STTTranscriptSegment] {
  ["First!", "Fail.", "Last!"].enumerated().map { index, text in
    .init(
      text: text, startSample: Int64(index * 16000), sampleCount: 16000,
      wordTimings: native ? [.init(text: text, startSeconds: 0.5, endSeconds: 0.8)] : nil)
  }
}

@Test(.timeLimit(.minutes(1)))
func cpuPrimaryContinuesWhileBackupPreparesAndResultsRemainOrdered() async throws {
  let url = try overlapAudio()
  defer { try? FileManager.default.removeItem(at: url) }
  let gate = AlignmentOverlapGate()
  let aligner = STTFallbackWordAligner(
    primary: OverlapAligner(gate, blockPreparation: true),
    fallback: { OverlapAligner(gate, backup: true, blockPreparation: true) },
    overlapsRecordingFallback: true)
  let recording = STTRecordingAlignment()
  for segment in overlapSegments() { await recording.append(segment) }
  let task = Task {
    try await recording.finish(
      fileURL: url, policy: .highQuality,
      configuration: STTForcedAlignment { aligner },
      onProgress: { await gate.progress($0) }, onSegment: { await gate.append($0) })
  }
  try await gate.waitForPrimary()
  let beforeRelease = await gate.events
  #expect(beforeRelease.contains("primary align Last!"))
  #expect(beforeRelease.contains("backup prepare"))
  #expect(!beforeRelease.contains("backup align Fail."))
  await gate.release()
  try await task.value
  let segments = await gate.segments
  #expect(segments.map(\.text) == ["First!", "Fail.", "Last!"])
  #expect(segments.map { $0.wordTimings?.first?.startSeconds } == [0.1, 0.3, 0.1])
  #expect(await gate.phases.contains(.aligningFallback))
  #expect(await gate.events.filter { $0 == "backup prepare" }.count == 1)
  #expect(await gate.events.contains("primary unload"))
  #expect(await gate.events.contains("backup unload"))
}

@Test(arguments: [false, true])
func overlappingBackupFailureKeepsTextAndNativeTimings(failsPreparation: Bool) async throws {
  let url = try overlapAudio()
  defer { try? FileManager.default.removeItem(at: url) }
  let gate = AlignmentOverlapGate()
  let aligner = STTFallbackWordAligner(
    primary: OverlapAligner(gate),
    fallback: {
      OverlapAligner(
        gate, backup: true, failPreparation: failsPreparation, failCleanup: !failsPreparation)
    },
    overlapsRecordingFallback: true)
  let recording = STTRecordingAlignment()
  for segment in overlapSegments(native: true) { await recording.append(segment) }
  try await recording.finish(
    fileURL: url, policy: .highQuality,
    configuration: STTForcedAlignment { aligner }, onProgress: { _ in },
    onSegment: { await gate.append($0) })
  let segments = await gate.segments
  #expect(segments.map(\.text) == ["First!", "Fail.", "Last!"])
  #expect(
    segments.map { $0.wordTimings?.first?.startSeconds } == [
      0.1, failsPreparation ? 0.5 : 0.3, 0.1,
    ])
}

@Test(.timeLimit(.minutes(1)))
func unreadableRecordingDoesNotLeaveBackupWaitingForever() async throws {
  let gate = AlignmentOverlapGate()
  let aligner = STTFallbackWordAligner(
    primary: OverlapAligner(gate), overlapsRecordingFallback: true)
  let recording = STTRecordingAlignment()
  for segment in overlapSegments() { await recording.append(segment) }
  await #expect(throws: (any Error).self) {
    try await recording.finish(
      fileURL: URL(filePath: "/missing-\(UUID()).caf"), policy: .highQuality,
      configuration: STTForcedAlignment { aligner }, onProgress: { _ in }, onSegment: { _ in })
  }
}

@Test(.timeLimit(.minutes(1)))
func cancellingOverlapCancelsWaitingBackupAndUnloadsBothModels() async throws {
  let url = try overlapAudio()
  defer { try? FileManager.default.removeItem(at: url) }
  let gate = AlignmentOverlapGate()
  let aligner = STTFallbackWordAligner(
    primary: OverlapAligner(gate, blockPreparation: true),
    fallback: { OverlapAligner(gate, backup: true, blockPreparation: true) },
    overlapsRecordingFallback: true)
  let recording = STTRecordingAlignment()
  for segment in overlapSegments() { await recording.append(segment) }
  let task = Task {
    try await recording.finish(
      fileURL: url, policy: .highQuality,
      configuration: STTForcedAlignment { aligner }, onProgress: { await gate.progress($0) },
      onSegment: { _ in })
  }
  try await gate.waitForPrimary()
  task.cancel()
  await #expect(throws: CancellationError.self) { try await task.value }
  #expect(await gate.events.contains("backup unload"))
  #expect(await gate.events.contains("primary unload"))
}
