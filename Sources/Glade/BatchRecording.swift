import Foundation
import Synchronization
import OSLog

/// Bounded chunk batching is a runtime capability, not a shared model graph.
public protocol STTBatchTranscribing: STTTranscribing {
  var recordingFixedChunks: Bool { get }
  var recordingBatchSize: Int { get }
  var supportsRecordingVAD: Bool { get }
  var recordingPauseDetectorDirectory: URL? { get }
  func transcribeBatch(pcm: [STTMono16kPCM]) async throws -> [STTTranscript]
  /// Progress within one batch call: invoked with each chunk index
  /// (into the `pcm` array) as that chunk finishes encoding, then
  /// again as it finishes decoding. Reporting only — runtimes
  /// must not change scheduling for it, and must not await
  /// consumer latency in their pipelines (schedule callbacks
  /// asynchronously). Runtimes that do not override this keep
  /// end-of-batch progress only.
  func transcribeBatch(
    pcm: [STTMono16kPCM],
    onChunkEncoded: @escaping @Sendable (Int) async -> Void,
    onChunkCompleted: @escaping @Sendable (Int) async -> Void
  ) async throws -> [STTTranscript]
  func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)?
}

extension STTBatchTranscribing {
  public func transcribeBatch(
    pcm: [STTMono16kPCM],
    onChunkEncoded: @escaping @Sendable (Int) async -> Void,
    onChunkCompleted: @escaping @Sendable (Int) async -> Void
  ) async throws -> [STTTranscript] {
    try await transcribeBatch(pcm: pcm)
  }
  public var recordingFixedChunks: Bool { false }
  public var supportsRecordingVAD: Bool { true }
  public var recordingPauseDetectorDirectory: URL? { nil }
  public func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)? {
    nil
  }
}

/// Stateful chunk planner fed mono 16 kHz PCM. Call `append`
/// with `final: true` (an empty chunk is fine) to flush the tail.
public protocol STTModelChunking: Sendable {
  func append(_ samples: STTMono16kPCM, final: Bool) async throws -> [STTAudioChunk]
}

/// Audio source for a recording session: a file (seekable, the
/// pause-trimming plan can scan it) or an in-memory PCM window
/// (no pause-trimming plan; chunking/progress are identical).
enum STTRecordingSource {
  case file(URL)
  case pcm(STTMono16kPCM)

  var durationSeconds: Double? {
    switch self {
    case .file: nil
    case .pcm(let pcm): pcm.durationSeconds
    }
  }
}

enum STTBatchRecording {
  private static let logger = Logger(subsystem: "Glade", category: "BatchTranscription")

  static func recognize(
    _ chunks: ArraySlice<STTAudioChunk>, runtime: any STTBatchTranscribing,
    onChunkEncoded: (@Sendable (Int) async -> Void)? = nil,
    onChunkCompleted: (@Sendable (Int) async -> Void)? = nil
  ) async throws -> [STTTranscriptSegment] {
    try Task.checkCancellation()
    do {
      let results = try await runtime.transcribeBatch(
        pcm: chunks.map(\.pcm),
        onChunkEncoded: onChunkEncoded ?? { _ in },
        onChunkCompleted: onChunkCompleted ?? { _ in })
      guard results.count == chunks.count else {
        throw STTError.stageFailed("batch transcription", "incomplete batch output")
      }
      return zip(chunks, results).map { chunk, transcript in
        STTTranscriptSegment(
          text: transcript.text, startSample: chunk.startSample,
          sampleCount: chunk.pcm.count, draft: transcript.draft,
          tokenIDs: transcript.tokenIDs, wordTimings: transcript.wordTimings,
          tokenTimings: transcript.tokenTimings)
      }
    } catch STTError.decoderCacheExhausted(let capacity) {
      try Task.checkCancellation()
      if chunks.count > 1 {
        let midpoint = chunks.index(chunks.startIndex, offsetBy: chunks.count / 2)
        logger.notice(
          "Decoder exhausted \(capacity, privacy: .public) positions in a batch of \(chunks.count, privacy: .public); retrying smaller groups"
        )
        let first = try await recognize(chunks[..<midpoint], runtime: runtime)
        let second = try await recognize(chunks[midpoint...], runtime: runtime)
        return first + second
      }
      let chunk = chunks.first!
      // Bound retries for degenerate audio that keeps generating without EOS.
      guard chunk.pcm.count >= 32_000,
        let parts = try STTChunkInference.bisect(chunk)
      else { throw STTError.decoderCacheExhausted(capacity: capacity) }
      logger.notice(
        "Decoder exhausted \(capacity, privacy: .public) positions; retrying a shorter audio window"
      )
      var segments: [STTTranscriptSegment] = []
      for part in parts {
        segments += try await recognize([part][...], runtime: runtime)
      }
      return segments
    }
  }

  static func transcribe(
    source: STTRecordingSource, runtime: any STTBatchTranscribing,
    vad: (any VoiceActivityDetecting)?, trimLongPauses: Bool, interleaved: Bool, maximum: Double,
    onPrepared: @Sendable () async -> Void,
    onProgress: @escaping @Sendable (STTRecordingProgress) async -> Void,
    onSegment: @Sendable (STTTranscriptSegment) async throws -> Void
  ) async throws {
    let batchSize = interleaved ? 1 : runtime.recordingBatchSize
    guard (1...128).contains(batchSize) else {
      throw STTError.invalidInput("invalid recording batch size")
    }
    let ranges: [Range<Int64>]?
    if trimLongPauses, let vad, case .file(let fileURL) = source {
      await onProgress(
        .init(phase: .planning, completedChunks: 0, totalChunks: nil, fractionCompleted: 0))
      ranges = try await RecordingPausePlan.scan(fileURL: fileURL, vad: vad)
      if ranges?.isEmpty == true {
        await onPrepared()
        await onProgress(
          .init(phase: .transcribing, completedChunks: 0, totalChunks: 0, fractionCompleted: 1))
        return
      }
      await onProgress(
        .init(phase: .loading, completedChunks: 0, totalChunks: nil, fractionCompleted: 0))
    } else {
      ranges = nil
    }
    let reader: STTAudioFileReader?
    let sourceDuration: Double
    switch source {
    case .file(let fileURL):
      let fileReader = try STTAudioFileReader(url: fileURL)
      reader = fileReader
      sourceDuration = fileReader.duration
    case .pcm(let pcm):
      reader = nil
      sourceDuration = pcm.durationSeconds
    }
    let fixedLength = runtime.recordingFixedChunks
    var chunker = try STTChunker(
      maximumSeconds: maximum, fixedLength: fixedLength)
    let modelChunker =
      try await (vad == nil ? runtime.makeRecordingChunker(maximumSeconds: maximum) : nil)
    var pending: [STTAudioChunk] = []
    var completed = 0
    var completedSamples: Int64 = 0
    let duration = max(sourceDuration, 0.001)
    var pcmOffset = 0
    func nextSamples() throws -> STTMono16kPCM? {
      if let reader { return try reader.readMono16k() }
      guard case .pcm(let pcm) = source, pcmOffset < pcm.count else { return nil }
      let end = min(pcmOffset + 240_000, pcm.count)
      defer { pcmOffset = end }
      return pcm.slice(pcmOffset..<end)
    }
    let plannedSamples = ranges?.reduce(Int64(0)) { $0 + ($1.upperBound - $1.lowerBound) }
    try await runtime.prepare()
    if ranges == nil {
      try await vad?.prepare()
      try await vad?.reset()
    }
    await onPrepared()
    func flush() async throws {
      guard let last = pending.last else { return }
      try Task.checkCancellation()
      let batch = pending
      let completedBefore = completed
      let encoded = Mutex<Set<Int>>([])
      let decoded = Mutex<Set<Int>>([])
      let encodedSamples = Mutex<Int64>(completedSamples)
      let decodedSamples = Mutex<Int64>(completedSamples)
      // Split credit: half a chunk's progress lands when its lane
      // finishes encoding, the rest when it finishes decoding.
      // Monotonic in both events; reporting only, no scheduling change.
      // Reports are serialized through a chain task so concurrent
      // runtime callbacks cannot deliver out-of-order fractions.
      let reportChain = Mutex<Task<Void, Never>?>(nil)
      @Sendable func scheduleReport() {
        // Snapshot fraction and completed count atomically (one
        // lock order: decoded set, decoded samples, encoded
        // samples): chained delivery may run long after the
        // counters moved on, so the pair must agree.
        let (fraction, completedChunks) = decoded.withLock { decodedSet in
          decodedSamples.withLock { decodedTotal in
            encodedSamples.withLock { encodedTotal in
              let credited = Double(decodedTotal) + 0.5 * Double(encodedTotal - decodedTotal)
              let fraction =
                plannedSamples.map { credited / Double($0) }
                ?? (credited / 16_000 / duration)
              return (fraction, completedBefore + decodedSet.count)
            }
          }
        }
        // Read-previous, create, and store-tail under one lock
        // acquisition: separate acquisitions let concurrent
        // callbacks fork the chain onto the same predecessor.
        reportChain.withLock { chain in
          let previous = chain
          chain = Task {
            await previous?.value
            await onProgress(
              .init(
                phase: .transcribing, completedChunks: completedChunks,
                totalChunks: nil, fractionCompleted: min(1, fraction)))
          }
        }
      }
      let results = try await recognize(batch[...], runtime: runtime,
        onChunkEncoded: { index in
          guard batch.indices.contains(index) else { return }
          guard encoded.withLock({ $0.insert(index).inserted }) else { return }
          let chunk = batch[batch.index(batch.startIndex, offsetBy: index)]
          encodedSamples.withLock { $0 += Int64(chunk.pcm.count) }
          scheduleReport()
        },
        onChunkCompleted: { index in
          guard batch.indices.contains(index) else { return }
          guard decoded.withLock({ $0.insert(index).inserted }) else { return }
          let chunk = batch[batch.index(batch.startIndex, offsetBy: index)]
          decodedSamples.withLock { $0 += Int64(chunk.pcm.count) }
          scheduleReport()
        })
      for segment in results {
        try Task.checkCancellation()
        try await onSegment(segment)
        completed += 1
        completedSamples += Int64(segment.sampleCount)
      }
      // Drain chained reports so the final update below cannot
      // overtake (and then be regressed by) in-batch progress.
      await reportChain.withLock { $0 }?.value
      // The runtime finishes these chunks together. Report one throughput
      // sample for the batch instead of a burst of apparent individual advances.
      let end = last.startSample + Int64(last.pcm.count)
      let fraction =
        plannedSamples.map { Double(completedSamples) / Double($0) }
        ?? (Double(end) / 16_000 / duration)
      await onProgress(
        .init(
          phase: .transcribing, completedChunks: completed, totalChunks: nil,
          fractionCompleted: min(1, fraction)))
      pending.removeAll(keepingCapacity: true)
    }
    func enqueue(_ chunk: STTAudioChunk) async throws {
      pending.append(chunk)
      if pending.count == batchSize { try await flush() }
    }
    if let ranges, let reader {
      try await readKeptAudio(reader, ranges: ranges) { samples, start, endsRange in
        if let start {
          chunker = try STTChunker(
            maximumSeconds: maximum, startSample: start, fixedLength: fixedLength)
        }
        chunker.append(try STTMono16kPCM(samples: samples))
        while let chunk = chunker.next(final: endsRange) { try await enqueue(chunk) }
      }
    } else {
      while let samples = try nextSamples() {
        try Task.checkCancellation()
        if let modelChunker {
          for chunk in try await modelChunker.append(samples, final: false) {
            try await enqueue(chunk)
          }
        } else {
          chunker.append(samples)
          if let vad { chunker.appendSpeech(try await vad.analyze(samples, final: false)) }
          while let chunk = chunker.next() { try await enqueue(chunk) }
        }
      }
      if let vad {
        chunker.appendSpeech(try await vad.analyze(STTMono16kPCM(trustedSamples: []), final: true))
      }
      if let modelChunker {
        for chunk in try await modelChunker.append(STTMono16kPCM(trustedSamples: []), final: true) {
          try await enqueue(chunk)
        }
      }
      while let chunk = chunker.next(final: true) { try await enqueue(chunk) }
    }
    try await flush()
    await onProgress(
      .init(
        phase: .transcribing, completedChunks: completed, totalChunks: completed,
        fractionCompleted: 1))
  }

  private static func readKeptAudio(
    _ reader: STTAudioFileReader, ranges: [Range<Int64>],
    append: ([Float], Int64?, Bool) async throws -> Void
  ) async throws {
    var position: Int64 = 0
    var nextRange = ranges.startIndex
    while nextRange < ranges.endIndex, let samples = try reader.read() {
      try Task.checkCancellation()
      let end = position + Int64(samples.count)
      while nextRange < ranges.endIndex, ranges[nextRange].lowerBound < end {
        let range = ranges[nextRange]
        let first = max(position, range.lowerBound)
        let last = min(end, range.upperBound)
        let startsRange = first == range.lowerBound
        let endsRange = last == range.upperBound
        try await append(
          Array(samples[Int(first - position)..<Int(last - position)]),
          startsRange ? first : nil, endsRange)
        if endsRange { nextRange += 1 } else { break }
      }
      position = end
    }
    guard nextRange == ranges.endIndex else {
      throw STTError.invalidState("recording ended before its speech ranges")
    }
  }
}
