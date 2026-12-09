import AVFoundation
import Foundation
import Testing

@testable import Glade

@Test func longChunkSpeechBoundaryRespectsShorteningLimitAndPreservesAudio() throws {
  var samples = [Float](repeating: 0.2, count: 241 * 16_000 + 17)
  // Silence outside the five-second search must not steal a minute of context.
  for i in (230 * 16_000)..<(234 * 16_000) { samples[i] = 0 }
  var chunker = try STTChunker(maximumSeconds: 240, boundarySearchSeconds: 5)
  chunker.append(try STTMono16kPCM(samples: samples))
  chunker.appendSpeech(
    stride(from: 0, to: samples.count, by: 512).map { start in
      SpeechProbability(
        startSample: Int64(start),
        probability: (236 * 16_000..<238 * 16_000).contains(start) ? 0.01 : 0.95)
    })
  let firstValue = chunker.next()
  let first = try #require(firstValue)
  #expect((236 * 16_000..<238 * 16_000).contains(first.pcm.count))
  let tailValue = chunker.next(final: true)
  let tail = try #require(tailValue)
  #expect(tail.startSample == first.pcm.count)
  #expect(first.pcm.samples + tail.pcm.samples == samples)
  #expect(chunker.bufferedSamples == 0)
}

@Test func zeroBoundarySearchCannotShortenChunkForMissingLookahead() throws {
  var chunker = try STTChunker(maximumSeconds: 1, boundarySearchSeconds: 0)
  chunker.append(try STTMono16kPCM(samples: [Float](repeating: 0, count: 16_001)))
  let first = chunker.next()
  let tail = chunker.next(final: true)
  #expect(first?.pcm.count == 16_000)
  #expect(tail?.pcm.count == 1)
}

@Test func speechProbabilityBeatsNoiseEnergyWithoutDiscardingAudio() throws {
  // Quiet speech at 50s and noisy non-speech at 55s. The latter is the cut.
  var samples = [Float](repeating: 0.2, count: 65 * 16_000)
  for i in (49 * 16_000)..<(52 * 16_000) { samples[i] = 0.001 }
  var chunker = try STTChunker()
  chunker.append(try STTMono16kPCM(samples: samples))
  chunker.appendSpeech(
    stride(from: 0, to: samples.count, by: 512).map { start in
      SpeechProbability(
        startSample: Int64(start),
        probability: (54 * 16_000..<56 * 16_000).contains(start) ? 0.01 : 0.95)
    })
  let firstValue = chunker.next()
  let first = try #require(firstValue)
  #expect((54 * 16_000..<56 * 16_000).contains(first.pcm.count))
  let tailValue = chunker.next(final: true)
  let tail = try #require(tailValue)
  #expect(first.pcm.samples + tail.pcm.samples == samples)
}

@Test func resamplingIsIndependentOfReadWindowAndDrainsEOF() throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent("stt-audio-\(UUID()).wav")
  defer { try? FileManager.default.removeItem(at: url) }
  let rate = 44_100.0
  let frames = 44_100 * 3 + 317
  let format = try #require(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2))
  let buffer = try #require(
    AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
  buffer.frameLength = AVAudioFrameCount(frames)
  for i in 0..<frames {
    buffer.floatChannelData![0][i] = sin(Float(i) * 0.04) * 0.3
    buffer.floatChannelData![1][i] = cos(Float(i) * 0.01) * 0.2
  }
  do {
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: buffer)
  }
  func read(_ seconds: Double) throws -> [Float] {
    let reader = try STTAudioFileReader(url: url)
    var result: [Float] = []
    while let samples = try reader.read(seconds: seconds) { result += samples }
    return result
  }
  let small = try read(0.127)
  let large = try read(15)
  #expect(small.count == large.count)
  #expect(abs(Double(small.count) - Double(frames) * 16_000 / rate) <= 2)
  #expect(zip(small, large).allSatisfy { abs($0 - $1) < 0.000001 })
}

@Test(arguments: [false, true], [false, true])
func recordingFailureRespectsRuntimeOwnership(cancel: Bool, retainsRuntime: Bool) async throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(
    "stt-failure-\(UUID()).wav")
  defer { try? FileManager.default.removeItem(at: url) }
  let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
  let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1600))
  buffer.frameLength = 1600
  buffer.floatChannelData![0].initialize(repeating: 0, count: 1600)
  do {
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: buffer)
  }
  let runtime = FailingRuntime(cancel: cancel)
  let vad = FakeVAD()
  let session = try STTRecordingTranscriber(
    runtime: runtime, vad: vad, retainsRuntime: retainsRuntime)
  do {
    try await session.transcribe(fileURL: url) { _ in }
    Issue.record("Expected recording error")
  } catch {
    if cancel { #expect(error is CancellationError) } else { #expect(error is STTError) }
  }
  #expect(await runtime.unloads == (retainsRuntime ? 0 : 1))
  #expect(await vad.unloads == 1)
}

private actor FailingRuntime: STTTranscribing {
  nonisolated let maximumAudioSeconds = 120.0, maximumChunkSeconds = 60.0
  var unloads = 0
  let cancel: Bool
  init(cancel: Bool) { self.cancel = cancel }
  func prepare() {}
  func unload() { unloads += 1 }
  func transcribe(pcm: STTMono16kPCM) throws -> STTTranscript {
    if cancel { throw CancellationError() }
    throw STTError.nonfiniteOutput
  }
}
private actor FakeVAD: VoiceActivityDetecting {
  var unloads = 0
  func prepare() {}
  func reset() {}
  func unload() { unloads += 1 }
  func analyze(_ samples: STTMono16kPCM, final: Bool) -> [SpeechProbability] { [] }
}

@Test func capacityRetryPreservesSamplesOffsetsAndOriginalVAD() async throws {
  let offset: Int64 = 7_000_000
  var samples = [Float](repeating: 0.2, count: 8 * 16_000 + 17)
  // Quiet speech near 3s must lose to noisier non-speech near 4s.
  for i in (3 * 16_000)..<(Int(3.4 * 16_000)) { samples[i] = 0.001 }
  let speech = stride(from: 0, to: samples.count, by: 512).map {
    SpeechProbability(
      startSample: offset + Int64($0),
      probability: (Int(3.6 * 16_000)..<Int(4.4 * 16_000)).contains($0) ? 0.01 : 0.95)
  }
  let runtime = CapacityRuntime(limit: 4 * 16_000)
  let chunk = STTAudioChunk(samples: samples, startSample: offset, speech: speech)
  let result = try await STTChunkInference.transcribe(chunk, runtime: runtime)
  #expect(result.capacityRetries >= 1)
  #expect(result.segments[0].sampleCount >= Int(3.8 * 16_000))
  #expect(await runtime.accepted.flatMap { $0 } == samples)
  var end = offset
  for segment in result.segments {
    #expect(segment.startSample == end)
    #expect(segment.sampleCount <= 4 * 16_000)
    end += Int64(segment.sampleCount)
  }
  #expect(end == offset + Int64(samples.count))
}

@Test func recursiveCapacityRetryAndTerminalFailureAreBounded() async throws {
  let runtime = CapacityRuntime(limit: 4000)
  let samples = (0..<32017).map { Float($0 % 97) / 97 }
  let result = try await STTChunkInference.transcribe(
    .init(samples: samples, startSample: 0), runtime: runtime)
  #expect(result.capacityRetries > 2)
  #expect(await runtime.accepted.flatMap { $0 } == samples)
  let impossible = CapacityRuntime(limit: 0)
  await #expect(throws: STTError.self) {
    try await STTChunkInference.transcribe(
      .init(samples: [Float](repeating: 0, count: 3200), startSample: 0), runtime: impossible)
  }
  #expect(await impossible.attempts == 2)
}

@Test func capacityRetryDoesNotSplitAnAlreadyFittingRemainder() async throws {
  var samples = [Float](repeating: 0.2, count: 8 * 16_000)
  for i in Int(3.2 * 16_000)..<Int(3.6 * 16_000) { samples[i] = 0 }
  let runtime = CapacityRuntime(limit: Int(4.8 * 16_000))
  let result = try await STTChunkInference.transcribe(
    .init(samples: samples, startSample: 0), runtime: runtime)
  #expect(result.capacityRetries == 1)
  #expect(result.segments.count == 2)
  #expect(result.segments.last!.sampleCount > 4 * 16_000)
  #expect(await runtime.accepted.flatMap { $0 } == samples)
}

@Test func unrelatedFailureAndCancellationDoNotSplitChunks() async throws {
  for cancel in [false, true] {
    let runtime = CapacityRuntime(
      limit: 0, failure: cancel ? CancellationError() : STTError.nonfiniteOutput)
    do {
      _ = try await STTChunkInference.transcribe(
        .init(samples: [Float](repeating: 0, count: 64000), startSample: 0), runtime: runtime)
      Issue.record("Expected original error")
    } catch {
      if cancel {
        #expect(error is CancellationError)
      } else {
        guard case STTError.nonfiniteOutput = error else {
          Issue.record("Wrong error: \(error)")
          return
        }
      }
    }
    #expect(await runtime.attempts == 1)
  }
}

private actor CapacityRuntime: STTTranscribing {
  nonisolated let maximumAudioSeconds = 120.0, maximumChunkSeconds = 60.0
  let limit: Int
  let failure: (any Error)?
  var attempts = 0
  var accepted: [[Float]] = []
  init(limit: Int, failure: (any Error)? = nil) {
    self.limit = limit
    self.failure = failure
  }
  func prepare() {}
  func unload() {}
  func transcribe(pcm: STTMono16kPCM) throws -> STTTranscript {
    attempts += 1
    if let failure { throw failure }
    guard pcm.count <= limit else {
      throw STTError.editorCapacityExceeded(required: 2048, capacity: 1024)
    }
    accepted.append(pcm.samples)
    return STTTranscript(text: "ok", audioSeconds: Double(pcm.count) / 16000)
  }
}
