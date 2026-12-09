import AVFoundation
import Foundation
import Testing

@testable import Glade

private func reliabilityWords(_ middle: Double) -> [STTWordTiming] {
  [
    .init(text: "First", startSeconds: 0.1, endSeconds: 0.3),
    .init(text: "middle", startSeconds: middle, endSeconds: middle + 0.2),
    .init(text: "last.", startSeconds: 2.5, endSeconds: 2.7),
  ]
}

@Test func acousticSearchDisagreementIdentifiesOnlyUnstableWords() throws {
  #expect(
    try STTUncertainWordAlignment(narrow: reliabilityWords(1), wide: reliabilityWords(1.1)) == nil)
  let uncertain = try #require(
    try STTUncertainWordAlignment(narrow: reliabilityWords(0.5), wide: reliabilityWords(1.5)))
  #expect(uncertain.uncertainIndices == [1])
  let backup = [
    STTWordTiming(text: "First", startSeconds: 0.2, endSeconds: 0.4),
    .init(text: "middle", startSeconds: 1.4, endSeconds: 1.6),
    .init(text: "last.", startSeconds: 2.4, endSeconds: 2.8),
  ]
  let merged = uncertain.merging(backup, duration: 3)
  #expect(merged.map(\.startSeconds) == [0.1, 1.4, 2.5])
  #expect(merged.map(\.endSeconds) == [0.3, 1.6, 2.7])
  #expect(uncertain.merging(nil, duration: 3).isEmpty)
}

@Test func reliabilityMergeExpandsBackupOnlyAtCrossedBoundaries() throws {
  let uncertain = try #require(
    try STTUncertainWordAlignment(narrow: reliabilityWords(0.5), wide: reliabilityWords(1.5)))
  let backup = [
    STTWordTiming(text: "First", startSeconds: 0.01, endSeconds: 0.05),
    .init(text: "middle", startSeconds: 0.1, endSeconds: 0.4),
    .init(text: "last.", startSeconds: 2.4, endSeconds: 2.8),
  ]
  #expect(uncertain.merging(backup, duration: 3).map(\.startSeconds) == [0.01, 0.1, 2.5])
  let differentTokens = [
    STTWordTiming(text: "First middle", startSeconds: 0.1, endSeconds: 1.6), backup[2],
  ]
  #expect(uncertain.merging(differentTokens, duration: 3) == differentTokens)
  #expect(uncertain.merging([backup[2]], duration: 3).isEmpty)
  #expect(
    uncertain.merging(
      [backup[0], .init(text: "altered", startSeconds: 0.1, endSeconds: 0.4), backup[2]],
      duration: 3
    ).isEmpty)
  #expect(
    uncertain.merging([.init(text: "bad", startSeconds: .nan, endSeconds: 1)], duration: 3).isEmpty)
}

private actor ReliabilityTestAligner: STTForcedAligning {
  nonisolated let maximumAudioSeconds = 3.0
  let primary: Bool
  let badBackup: Int
  init(primary: Bool, badBackup: Int = 0) {
    self.primary = primary
    self.badBackup = badBackup
  }
  func prepare() {}
  func unload() {}
  func wordTimings(pcm: STTMono16kPCM, transcript: String, language: GladeLanguage) throws -> [STTWordTiming] {
    if primary {
      throw try STTUncertainWordAlignment(
        narrow: reliabilityWords(0.5), wide: reliabilityWords(1.5))!
    }
    let result: [STTWordTiming] = [
      .init(text: "First", startSeconds: 0.2, endSeconds: 0.4),
      .init(text: "middle", startSeconds: 1.4, endSeconds: 1.6),
      .init(text: "last.", startSeconds: 2.4, endSeconds: 2.8),
    ]
    if badBackup == 1 { return Array(result.suffix(1)) }
    if badBackup == 2 {
      return [result[0], .init(text: "altered", startSeconds: 1.4, endSeconds: 1.6), result[2]]
    }
    return result
  }
}

@Test(arguments: [false, true])
func partialOrAlteredBackupNeverPublishesAMissingWordTranscript(concurrent: Bool) async throws {
  let url = try reliabilityAudio()
  defer { try? FileManager.default.removeItem(at: url) }
  for variant in 0..<4 {
    let badBackup = variant % 2 + 1
    let native = variant < 2 ? nil : reliabilityWords(1.3)
    let aligner = STTFallbackWordAligner(
      primary: ReliabilityTestAligner(primary: true),
      fallback: { ReliabilityTestAligner(primary: false, badBackup: badBackup) },
      overlapsRecordingFallback: concurrent)
    let recording = STTRecordingAlignment()
    await recording.append(
      .init(
        text: "First middle last.", startSample: 0, sampleCount: 48000,
        wordTimings: native))
    let result = ReliabilityResults()
    try await recording.finish(
      fileURL: url, policy: .highQuality,
      configuration: STTForcedAlignment { aligner }, onProgress: { _ in },
      onSegment: { await result.append($0) })
    let segment = try #require(await result.segments.first)
    #expect(segment.text == "First middle last.")
    #expect(segment.wordTimings?.map(\.text) == ["First", "middle", "last."])
    #expect(
      segment.wordTimings?.map { $0.isEstimated == true }
        == (native == nil ? [false, true, false] : [false, false, false]))
    #expect(
      segment.wordTimings?.map(\.startSeconds)
        == (native == nil ? [0.1, 1.5, 2.5] : [0.1, 1.3, 2.5]))
  }
}

private func reliabilityAudio() throws -> URL {
  let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".caf")
  let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!
  let file = try AVAudioFile(forWriting: url, settings: format.settings)
  let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 48000)!
  buffer.frameLength = buffer.frameCapacity
  buffer.floatChannelData![0].initialize(repeating: 0, count: 48000)
  try file.write(from: buffer)
  file.close()
  return url
}

private actor ReliabilityResults {
  var segments: [STTTranscriptSegment] = []
  func append(_ segment: STTTranscriptSegment) { segments.append(segment) }
}

@Test(arguments: [false, true])
func uncertainRecordingAlignmentKeepsStableWordsAndUsesBackupOnlyForDisputedWords(concurrent: Bool)
  async throws
{
  let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".caf")
  defer { try? FileManager.default.removeItem(at: url) }
  let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!
  let file = try AVAudioFile(forWriting: url, settings: format.settings)
  let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 48000)!
  buffer.frameLength = buffer.frameCapacity
  buffer.floatChannelData![0].initialize(repeating: 0, count: 48000)
  try file.write(from: buffer)
  file.close()
  let aligner = STTFallbackWordAligner(
    primary: ReliabilityTestAligner(primary: true),
    fallback: { ReliabilityTestAligner(primary: false) }, overlapsRecordingFallback: concurrent)
  let recording = STTRecordingAlignment()
  await recording.append(.init(text: "First middle last.", startSample: 0, sampleCount: 48000))
  let result = ReliabilityResults()
  try await recording.finish(
    fileURL: url, policy: .highQuality,
    configuration: STTForcedAlignment { aligner }, onProgress: { _ in },
    onSegment: { await result.append($0) })
  let segment = try #require(await result.segments.first)
  #expect(segment.text == "First middle last.")
  #expect(segment.wordTimings?.map(\.startSeconds) == [0.1, 1.4, 2.5])
}
