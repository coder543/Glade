import AVFoundation
import Foundation
import Testing

@testable import Glade

@Suite struct AudioCaptureSpoolTests {
  private func sourceBuffer(
    format: AVAudioFormat, seconds: [Float]
  ) -> AVAudioPCMBuffer {
    let frames = seconds.count
    let buffer = AVAudioPCMBuffer(
      pcmFormat: format, frameCapacity: AVAudioFrameCount(frames))!
    buffer.frameLength = buffer.frameCapacity
    seconds.withUnsafeBufferPointer {
      buffer.floatChannelData![0].update(from: $0.baseAddress!, count: frames)
    }
    return buffer
  }

  @Test func spoolDualWritesAndReadsBackBothLegs() throws {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent("spool-\(UUID())", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let format = try #require(
      AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let spool = try STTAudioCaptureSpool(directory: directory, sourceFormat: format)
    // Two seconds: 0.1 then 0.3 constants identify segments.
    try spool.append(sourceBuffer(format: format, seconds: Array(repeating: 0.1, count: 16_000)))
    try spool.append(sourceBuffer(format: format, seconds: Array(repeating: 0.3, count: 16_000)))
    #expect(spool.liveSampleCount == 32_000)
    #expect(abs(spool.liveSeconds - 2) < 0.001)

    var reader = spool.makeLiveReader()
    #expect(abs(reader.pendingSeconds - 2) < 0.001)
    let first = try #require(try reader.readChunk(maxSeconds: 1))
    #expect(first.count == 16_000)
    #expect(first.samples.allSatisfy { abs($0 - 0.1) < 0.001 })

    // Stateless seekable read of the second segment.
    let second = try #require(try spool.readLiveChunk(startingAt: 16_000))
    #expect(second.samples.allSatisfy { abs($0 - 0.3) < 0.001 })
    #expect(try spool.readLiveChunk(startingAt: 32_000) == nil)

    try spool.finish()
    // Readers stay usable after finish; appends become no-ops.
    try spool.append(sourceBuffer(format: format, seconds: Array(repeating: 0.9, count: 100)))
    #expect(spool.liveSampleCount == 32_000)
    let tail = try #require(try reader.readChunk(maxSeconds: 1))
    #expect(tail.samples.allSatisfy { abs($0 - 0.3) < 0.001 })

    // Durable leg is a readable recording of the same audio.
    let recording = try STTAudioFileReader(url: spool.recordingURL)
    #expect(abs(recording.duration - 2) < 0.01)
  }

  @Test func spoolSnapshotCopiesLiveRanges() throws {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent("spool-\(UUID())", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let format = try #require(
      AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let spool = try STTAudioCaptureSpool(directory: directory, sourceFormat: format)
    for value in [Float(0.1), 0.3, 0.5] {
      try spool.append(sourceBuffer(format: format, seconds: Array(repeating: value, count: 16_000)))
    }
    try spool.finish()

    let snapshotURL = directory.appendingPathComponent("preview.caf")
    _ = try spool.snapshot(
      to: snapshotURL, fromSeconds: 1, throughSeconds: 2.5)
    let reader = try STTAudioFileReader(url: snapshotURL)
    #expect(abs(reader.duration - 1.5) < 0.01)
    let samples = try #require(try reader.readMono16k(seconds: 2))
    #expect(samples.count >= 16_000)
    #expect(samples.samples.allSatisfy { $0 > 0.25 })

    spool.discard()
    #expect(!FileManager.default.fileExists(atPath: directory.path))
  }

  @Test func liveOnlySpoolSkipsRecordingLeg() throws {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent("spool-\(UUID())", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let format = try #require(
      AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let spool = try STTAudioCaptureSpool(
      directory: directory, sourceFormat: format, writesRecording: false)
    try spool.append(sourceBuffer(format: format, seconds: Array(repeating: 0.2, count: 8_000)))
    try spool.finish()
    #expect(!FileManager.default.fileExists(atPath: spool.recordingURL.path))
    let read = try #require(try spool.readLiveChunk(startingAt: 0))
    #expect(read.count == 8_000)
  }

  @Test func snapshotBeyondCapturedAudioThrowsAndLeavesNoPartialFile() throws {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent("spool-\(UUID())", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let format = try #require(
      AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let spool = try STTAudioCaptureSpool(directory: directory, sourceFormat: format)
    try spool.append(sourceBuffer(format: format, seconds: Array(repeating: 0.2, count: 8_000)))
    let destination = directory.appendingPathComponent("too-far.caf")
    #expect(throws: STTError.self) {
      try spool.snapshot(to: destination, throughSeconds: 5)
    }
    #expect(throws: STTError.self) {
      try spool.snapshot(to: destination, fromSeconds: 5)
    }
    #expect(!FileManager.default.fileExists(atPath: destination.path))
    var reader = spool.makeLiveReader()
    #expect(throws: STTError.self) { try reader.readChunk(maxSeconds: .nan) }
    #expect(try spool.readLiveChunk(startingAt: Int64.max, maxSamples: Int.max) == nil)
  }

  @Test func snapshotThroughSampleDerivedSecondsIsSampleExact() throws {
    // Double(1001)/16000 * 16000 lands just below 1001 in IEEE-754;
    // truncation would silently drop the last sample.
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent("spool-\(UUID())", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let format = try #require(
      AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let spool = try STTAudioCaptureSpool(directory: directory, sourceFormat: format)
    try spool.append(sourceBuffer(format: format, seconds: Array(repeating: 0.2, count: 1_001)))
    try spool.finish()
    let destination = directory.appendingPathComponent("exact.caf")
    _ = try spool.snapshot(to: destination, throughSeconds: Double(1_001) / 16_000)
    let reader = try STTAudioFileReader(url: destination)
    let samples = try #require(try reader.readMono16k(seconds: 1))
    #expect(samples.count == 1_001)
  }

  @Test func spoolConvertsSourceRateOnAppend() throws {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent("spool-\(UUID())", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let format = try #require(
      AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1))
    let spool = try STTAudioCaptureSpool(directory: directory, sourceFormat: format)
    try spool.append(sourceBuffer(format: format, seconds: Array(repeating: 0.25, count: 48_000)))
    try spool.finish()
    #expect(abs(spool.liveSeconds - 1) < 0.01)
    let read = try #require(try spool.readLiveChunk(startingAt: 0, maxSamples: 16_000))
    // Past the resampler priming ramp the settled tail carries the
    // level (edge ringing makes per-sample bounds brittle).
    let tail = read.samples.suffix(8_000)
    let mean = tail.reduce(Float(0), +) / Float(tail.count)
    #expect(abs(mean - 0.25) < 0.01)
  }
}
