import AVFoundation
import Foundation
import Glade
import Testing

@testable import GladeTools

@Test func stereoOutputPreservesFramesChannelsAndSamples() async throws {
  let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".wav")
  defer { try? FileManager.default.removeItem(at: url) }
  let writer = try AudioOutput(url: url)
  try await writer.append(TTSAudio(pcm: [0.1, 0.9, 0.2, 0.8], sampleRate: 48000, channels: 2))
  try await writer.append(TTSAudio(pcm: [0.3, 0.7], sampleRate: 48000, channels: 2))
  #expect(await writer.duration == 3.0 / 48000)
  await writer.finish()
  let file = try AVAudioFile(forReading: url)
  #expect(file.length == 3)
  #expect(file.processingFormat.channelCount == 2)
  let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 3))
  try file.read(into: buffer)
  let samples = try #require(buffer.floatChannelData)
  #expect(abs(samples[0][0] - 0.1) < 0.00001)
  #expect(abs(samples[0][2] - 0.3) < 0.00001)
  #expect(abs(samples[1][0] - 0.9) < 0.00001)
  #expect(abs(samples[1][2] - 0.7) < 0.00001)
}

@Test func outputRejectsPartialStereoFramesAndFormatChanges() async throws {
  let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".wav")
  defer { try? FileManager.default.removeItem(at: url) }
  let writer = try AudioOutput(url: url)
  // Partial stereo frames are now rejected at TTSAudio construction.
  await #expect(throws: TTSError.self) {
    try await writer.append(TTSAudio(pcm: [0.1], sampleRate: 48000, channels: 2))
  }
  #expect(!FileManager.default.fileExists(atPath: url.path))
  try await writer.append(TTSAudio(pcm: [0.1, 0.2], sampleRate: 48000, channels: 2))
  await #expect(throws: GladeCatalogError.self) {
    try await writer.append(TTSAudio(pcm: [0.1], sampleRate: 48000))
  }
  #expect(await writer.duration == 1.0 / 48000)
  await writer.finish()
}
