import Foundation
import OSLog

/// Bounded chunk batching is a runtime capability, not a shared model graph.
public protocol STTBatchTranscribing: GraniteTranscribing {
  var recordingFixedChunks: Bool { get async }
  var recordingBatchSize: Int { get async }
  var recordingSkipsDigitalSilence: Bool { get async }
  func transcribeBatch(pcm: [[Float]]) async throws -> [GraniteTranscript]
  func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)?
}

extension STTBatchTranscribing {
  public var recordingFixedChunks: Bool { false }
  public var recordingSkipsDigitalSilence: Bool { false }
  public func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)? {
    nil
  }
}

public protocol STTModelChunking: Sendable {
  func append(_ samples: [Float], final: Bool) async throws -> [GraniteAudioChunk]
}

enum STTBatchRecording {
  private static let logger = Logger(subsystem: "Glade", category: "BatchTranscription")

  private static func recognize(
    _ input: ArraySlice<GraniteAudioChunk>, runtime: any STTBatchTranscribing,
    skipsDigitalSilence: Bool
  ) async throws -> [STTTranscriptSegment] {
    // Keep nonzero samples, including very quiet speech and windows that straddle speech onset.
    let chunks = skipsDigitalSilence ? input.filter { $0.samples.contains { $0 != 0 } }[...] : input
    guard !chunks.isEmpty else { return [] }
    try Task.checkCancellation()
    do {
      let results = try await runtime.transcribeBatch(pcm: chunks.map(\.samples))
      guard results.count == chunks.count else {
        throw GraniteError.invalidBundle("incomplete batch output")
      }
      return zip(chunks, results).map { chunk, transcript in
        STTTranscriptSegment(
          text: transcript.text, startSample: chunk.startSample,
          sampleCount: chunk.samples.count, draft: transcript.draft,
          tokenIDs: transcript.tokenIDs, wordTimings: transcript.wordTimings,
          tokenTimings: transcript.tokenTimings)
      }
    } catch GraniteError.decoderCacheExhausted(let capacity) {
      try Task.checkCancellation()
      if chunks.count > 1 {
        let midpoint = chunks.index(chunks.startIndex, offsetBy: chunks.count / 2)
        logger.notice(
          "Decoder exhausted \(capacity, privacy: .public) positions in a batch of \(chunks.count, privacy: .public); retrying smaller groups"
        )
        let first = try await recognize(
          chunks[..<midpoint], runtime: runtime, skipsDigitalSilence: skipsDigitalSilence)
        let second = try await recognize(
          chunks[midpoint...], runtime: runtime, skipsDigitalSilence: skipsDigitalSilence)
        return first + second
      }
      let chunk = chunks.first!
      // Bound retries for degenerate audio that keeps generating without EOS.
      guard chunk.samples.count >= 32_000,
        let parts = try GraniteChunkInference.bisect(chunk)
      else { throw GraniteError.decoderCacheExhausted(capacity: capacity) }
      logger.notice(
        "Decoder exhausted \(capacity, privacy: .public) positions; retrying a shorter audio window"
      )
      var segments: [STTTranscriptSegment] = []
      for part in parts {
        segments += try await recognize(
          [part][...], runtime: runtime, skipsDigitalSilence: skipsDigitalSilence)
      }
      return segments
    }
  }

  static func transcribe(
    fileURL: URL, runtime: any STTBatchTranscribing,
    vad: (any VoiceActivityDetecting)?, maximum: Double,
    onPrepared: @Sendable () async -> Void,
    onProgress: @Sendable (STTRecordingProgress) async -> Void,
    onSegment: @Sendable (STTTranscriptSegment) async throws -> Void
  ) async throws {
    let batchSize = await runtime.recordingBatchSize
    guard (1...128).contains(batchSize) else {
      throw GraniteError.invalidBundle("invalid recording batch size")
    }
    let reader = try STTAudioFileReader(url: fileURL)
    let skipsDigitalSilence = await runtime.recordingSkipsDigitalSilence
    var chunker = try GraniteChunker(
      maximumSeconds: maximum, fixedLength: await runtime.recordingFixedChunks)
    let modelChunker =
      try await (vad == nil ? runtime.makeRecordingChunker(maximumSeconds: maximum) : nil)
    var pending: [GraniteAudioChunk] = []
    var completed = 0
    let duration = max(reader.duration, 0.001)
    try await runtime.prepare()
    try await vad?.prepare()
    await vad?.reset()
    await onPrepared()
    func flush() async throws {
      guard !pending.isEmpty else { return }
      try Task.checkCancellation()
      let results = try await recognize(
        pending[...], runtime: runtime, skipsDigitalSilence: skipsDigitalSilence)
      for segment in results {
        try Task.checkCancellation()
        try await onSegment(segment)
        completed += 1
        await reportProgress(through: segment.startSample + Int64(segment.sampleCount))
      }
      let last = pending.last!
      let end = last.startSample + Int64(last.samples.count)
      if results.last.map({ $0.startSample + Int64($0.sampleCount) }) != end {
        await reportProgress(through: end)
      }
      pending.removeAll(keepingCapacity: true)
    }
    func reportProgress(through sample: Int64) async {
      await onProgress(
        .init(
          phase: .transcribing, completedChunks: completed, totalChunks: nil,
          fractionCompleted: min(1, Double(sample) / 16000 / duration)))
    }
    while let samples = try reader.read() {
      try Task.checkCancellation()
      if let modelChunker {
        for chunk in try await modelChunker.append(samples, final: false) {
          pending.append(chunk)
          if pending.count == batchSize { try await flush() }
        }
        continue
      }
      chunker.append(samples)
      if let vad { chunker.appendSpeech(try await vad.analyze(samples, final: false)) }
      while let chunk = chunker.next() {
        pending.append(chunk)
        if pending.count == batchSize { try await flush() }
      }
    }
    if let vad { chunker.appendSpeech(try await vad.analyze([], final: true)) }
    if let modelChunker {
      for chunk in try await modelChunker.append([], final: true) {
        pending.append(chunk)
        if pending.count == batchSize { try await flush() }
      }
    }
    while let chunk = chunker.next(final: true) {
      pending.append(chunk)
      if pending.count == batchSize { try await flush() }
    }
    try await flush()
    await onProgress(
      .init(
        phase: .transcribing, completedChunks: completed, totalChunks: completed,
        fractionCompleted: 1))
  }
}
