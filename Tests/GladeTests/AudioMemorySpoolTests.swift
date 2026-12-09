@preconcurrency import AVFoundation
import Foundation
import Testing

@testable import Glade

@Suite struct AudioMemorySpoolTests {
  private func sourceBuffer(format: AVAudioFormat, samples: [Float]) -> AVAudioPCMBuffer {
    let buffer = AVAudioPCMBuffer(
      pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))!
    buffer.frameLength = buffer.frameCapacity
    samples.withUnsafeBufferPointer {
      buffer.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count)
    }
    return buffer
  }

  @Test func memorySpoolReadsBackConvertedAudioAndRanges() throws {
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1))
    let spool = STTAudioMemorySpool()
    try spool.append(sourceBuffer(format: format, samples: Array(repeating: 0.25, count: 48_000)))
    #expect(abs(spool.liveSeconds - 1) < 0.01)

    var reader = spool.makeLiveReader()
    let first = try #require(try reader.readChunk(maxSeconds: 0.5))
    #expect(first.count == 8_000)
    #expect(abs(reader.pendingSeconds - 0.5) < 0.01)

    // Window reads are sample-exact and need no snapshot file.
    let window = try spool.readRange(fromSample: 1_001, throughSample: 2_002)
    #expect(window.count == 1_001)
    let all = try spool.readRange(fromSample: 0, throughSample: .max)
    #expect(abs(all.count - 16_000) <= 160)
    #expect(throws: STTError.self) {
      try spool.readRange(fromSample: 0, throughSample: Int64(all.count) + 1)
    }

    try spool.finish()
    let drained = try #require(try reader.readChunk(maxSeconds: 1))
    #expect(drained.count > 0)
  }

  @Test func memorySpoolFinishSealsAndDiscardReadsEmpty() throws {
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let spool = STTAudioMemorySpool()
    try spool.append(sourceBuffer(format: format, samples: Array(repeating: 0.1, count: 2_000)))
    try spool.finish()
    // Appends after finish are no-ops; finish is idempotent.
    try spool.append(sourceBuffer(format: format, samples: Array(repeating: 0.9, count: 2_000)))
    try spool.finish()
    #expect(spool.liveSampleCount == 2_000)
    #expect(throws: STTError.self) {
      try spool.readRange(fromSample: .max, throughSample: .max)
    }
    spool.discard()
    var reader = spool.makeLiveReader()
    #expect(try reader.readChunk() == nil)
    #expect(try spool.readLiveChunk(startingAt: 0) == nil)
  }

  @Test func memorySpoolDiscardReleasesSamples() throws {
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let spool = STTAudioMemorySpool()
    try spool.append(sourceBuffer(format: format, samples: Array(repeating: 0.1, count: 4_000)))
    spool.discard()
    #expect(spool.liveSampleCount == 0)
    #expect(throws: STTError.self) {
      try spool.readRange(fromSample: 0, throughSample: 1)
    }
  }
}

private actor EchoRuntime: STTTranscribing {
  nonisolated let maximumAudioSeconds = 120.0
  nonisolated let maximumChunkSeconds = 60.0
  func prepare() async throws {}
  func unload() async throws {}
  func transcribe(pcm: STTMono16kPCM) async throws -> STTTranscript {
    STTTranscript(text: "\(pcm.count)", audioSeconds: pcm.durationSeconds)
  }
}

@Test func recordingTranscriberRunsFromPCMWithoutAFile() async throws {
  let session = try STTRecordingTranscriber(runtime: EchoRuntime())
  let pcm = try STTMono16kPCM(samples: Array(repeating: 0.2, count: 2_500))
  let segments = try await session.transcribe(pcm: pcm)
  #expect(segments.map(\.text) == ["2500"])
  #expect(segments.first?.sampleCount == 2_500)
}
