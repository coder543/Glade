import Foundation

/// One CPU primary worker and one independent backup worker. Queues contain
/// recording offsets and text, never audio. Each worker has its own bounded
/// sequential reader, so backup preparation cannot hold up the primary pass.
enum STTConcurrentRecordingAlignment {
  private struct Job: Sendable {
    let segment: Int
    let samples: Range<Int64>
    let text: String
    let native: [STTWordTiming]?
  }

  static func run(
    fileURL: URL, segments: [STTTranscriptSegment], aligner: STTFallbackWordAligner,
    policy: STTWordTimingPolicy, language: GladeLanguage, qualified: Bool,
    onProgress: @Sendable (STTRecordingProgress) async -> Void,
    onSegment: @Sendable (STTTranscriptSegment) async throws -> Void
  ) async throws {
    let maximum = aligner.maximumAudioSeconds
    var jobs: [Job] = []
    var previousEnd: Int64 = 0
    for (index, segment) in segments.enumerated() {
      try Task.checkCancellation()
      guard segment.startSample >= previousEnd, segment.sampleCount >= 0,
        segment.startSample <= Int64.max - Int64(segment.sampleCount)
      else {
        throw STTError.invalidInput("alignment segments must be in recording order")
      }
      previousEnd = segment.startSample + Int64(segment.sampleCount)
      guard
        policy.needsAlignment(
          native: segment.wordTimings, text: segment.text,
          languageIsQualified: qualified)
      else { continue }
      if Double(segment.sampleCount) / 16000 <= maximum {
        jobs.append(
          Job(
            segment: index, samples: segment.startSample..<previousEnd,
            text: segment.text, native: segment.wordTimings))
      } else {
        do {
          let windows = try STTAlignmentWindow.make(
            words: segment.wordTimings ?? [],
            sampleCount: segment.sampleCount, maximumSeconds: maximum)
          jobs += windows.map { window in
            Job(
              segment: index,
              samples: (segment.startSample + Int64(window.samples.lowerBound))..<(segment
                .startSample + Int64(window.samples.upperBound)),
              text: window.text, native: window.words)
          }
        } catch {
          try Task.checkCancellation()
          await aligner.recordingDiagnostic(
            "Cannot delimit alignment windows: \(error.localizedDescription)")
        }
      }
    }
    let inputs = jobs
    let pending = AsyncStream<Int>.makeStream()
    let updates = AsyncStream<STTRecordingProgress>.makeStream()
    let state = State(count: inputs.count, updates: updates.continuation)
    async let reporting: Void = report(updates.stream, onProgress: onProgress)
    do {
      try await withThrowingTaskGroup(of: Void.self) { group in
        group.addTask {
          defer { pending.continuation.finish() }
          var reader = try AudioCursor(url: fileURL)
          await state.begin()
          for (index, job) in inputs.enumerated() {
            try Task.checkCancellation()
            let primary = try await aligner.recordingPrimary(
              pcm: reader.read(job.samples),
              transcript: job.text, native: job.native, language: language)
            await state.primary(index, words: primary.words, uncertainty: primary.uncertainty)
            if primary.words == nil { pending.continuation.yield(index) }
          }
        }
        group.addTask {
          var reader: AudioCursor?
          var backup: (any STTForcedAligning)?
          var attemptedPreparation = false
          do {
            for await index in pending.stream {
              try Task.checkCancellation()
              let job = inputs[index]
              if !attemptedPreparation {
                attemptedPreparation = true
                do {
                  backup = try await aligner.makeRecordingFallback()
                  try await backup?.prepare()
                  await state.backupPrepared()
                } catch {
                  try rethrowCancellation(error)
                  try? await backup?.unload()
                  backup = nil
                  await aligner.recordingDiagnostic(
                    "Fallback preparation failed: \(error.localizedDescription)")
                }
              }
              var words = job.native ?? []
              if let backup {
                do {
                  if reader == nil { reader = try AudioCursor(url: fileURL) }
                  words = try await backup.boundedWordTimings(
                    pcm: try STTMono16kPCM(samples: reader!.read(job.samples)),
                    transcript: job.text, native: job.native, language: language)
                  guard !words.isEmpty else {
                    throw STTError.stageFailed("fallback alignment", "aligner returned no words")
                  }
                } catch {
                  try rethrowCancellation(error)
                  words = job.native ?? []
                  await aligner.recordingDiagnostic(
                    "Fallback alignment failed: \(error.localizedDescription)")
                }
              }
              if let uncertain = await state.uncertainty(index) {
                let resolved = uncertain.merging(words, duration: Double(job.samples.count) / 16000)
                words =
                  resolved.isEmpty
                  ? uncertain.resolving(job.native, duration: Double(job.samples.count) / 16000)
                  : resolved
              }
              await state.backup(index, words: words)
            }
            try Task.checkCancellation()
            do { try await backup?.unload() } catch {
              try rethrowCancellation(error)
              await aligner.recordingDiagnostic(
                "Could not release fallback aligner: \(error.localizedDescription)")
            }
          } catch {
            try? await backup?.unload()
            throw error
          }
        }
        do { while (try await group.next()) != nil {} } catch {
          pending.continuation.finish()
          group.cancelAll()
          throw error
        }
      }
      updates.continuation.finish()
      await reporting
    } catch {
      pending.continuation.finish()
      updates.continuation.finish()
      await reporting
      throw error
    }
    try Task.checkCancellation()
    let results = await state.results
    // Backup may finish out of order. Publish each original segment exactly
    // once, in recording order, retaining every successful primary window.
    var bySegment: [Int: [STTWordTiming]] = [:]
    for (index, job) in inputs.enumerated() {
      let offset = Double(job.samples.lowerBound - segments[job.segment].startSample) / 16000
      bySegment[job.segment, default: []] += (results[index] ?? job.native ?? []).map {
        .init(
          text: $0.text, startSeconds: offset + $0.startSeconds, endSeconds: offset + $0.endSeconds,
          isEstimated: $0.isEstimated)
      }
    }
    for (index, segment) in segments.enumerated() {
      try Task.checkCancellation()
      try await onSegment(
        .init(
          text: segment.text, startSample: segment.startSample,
          sampleCount: segment.sampleCount, draft: segment.draft, tokenIDs: segment.tokenIDs,
          wordTimings: bySegment[index] ?? segment.wordTimings, tokenTimings: segment.tokenTimings))
    }
    await onProgress(
      .init(
        phase: .finalizing, completedChunks: segments.count,
        totalChunks: segments.count, fractionCompleted: 1))
  }

  private static func rethrowCancellation(_ error: any Error) throws {
    if error is CancellationError { throw error }
    try Task.checkCancellation()
  }

  private static func report(
    _ stream: AsyncStream<STTRecordingProgress>,
    onProgress: @Sendable (STTRecordingProgress) async -> Void
  ) async {
    for await progress in stream { await onProgress(progress) }
  }

  private actor State {
    let count: Int
    let updates: AsyncStream<STTRecordingProgress>.Continuation
    var results: [Int: [STTWordTiming]] = [:]
    var uncertainties: [Int: STTUncertainWordAlignment] = [:]
    var primaryDone = 0
    var failures = 0
    var backupDone = 0
    var prepared = false
    init(count: Int, updates: AsyncStream<STTRecordingProgress>.Continuation) {
      self.count = count
      self.updates = updates
    }
    func begin() { publish() }
    func uncertainty(_ index: Int) -> STTUncertainWordAlignment? { uncertainties[index] }
    func primary(_ index: Int, words: [STTWordTiming]?, uncertainty: STTUncertainWordAlignment?) {
      primaryDone += 1
      uncertainties[index] = uncertainty
      if let words { results[index] = words } else { failures += 1 }
      publish()
    }
    func backupPrepared() {
      prepared = true
      publish()
    }
    func backup(_ index: Int, words: [STTWordTiming]) {
      results[index] = words
      backupDone += 1
      publish()
    }
    private func publish() {
      let waiting = primaryDone == count && backupDone < failures
      let fraction =
        waiting
        ? Double(backupDone) / Double(failures) : Double(primaryDone) / Double(max(1, count))
      updates.yield(
        .init(
          phase: waiting ? (prepared ? .aligningFallback : .preparingAlignmentFallback) : .aligning,
          completedChunks: waiting ? backupDone : primaryDone,
          totalChunks: waiting ? failures : count,
          fractionCompleted: 0.8 + 0.2 * Double(primaryDone - failures + backupDone)
            / Double(max(1, count)),
          passFractionCompleted: fraction))
    }
  }

  private struct AudioCursor {
    let reader: STTAudioFileReader
    var buffer: [Float] = []
    var start: Int64 = 0
    init(url: URL) throws { reader = try STTAudioFileReader(url: url) }
    mutating func read(_ samples: Range<Int64>) throws -> [Float] {
      guard samples.lowerBound >= start else {
        throw STTError.invalidInput("alignment windows must be in recording order")
      }
      func skipCount(_ count: Int, _ start: Int64) -> Int {
        Int(min(Int64(count), samples.lowerBound - start))
      }
      let skip = skipCount(buffer.count, start)
      buffer.removeFirst(skip)
      start += Int64(skip)
      while start + Int64(buffer.count) < samples.upperBound {
        try Task.checkCancellation()
        guard let part = try reader.read() else {
          throw STTError.invalidState("audio ended before its transcription segment")
        }
        buffer += part
        let skip = skipCount(buffer.count, start)
        buffer.removeFirst(skip)
        start += Int64(skip)
      }
      let first = Int(samples.lowerBound - start)
      return Array(buffer[first..<(first + Int(samples.count))])
    }
  }
}
