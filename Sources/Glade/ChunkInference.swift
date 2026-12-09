import Foundation

struct STTChunkResult: Sendable {
  let transcript: STTTranscript
  let startSample: Int64
  let sampleCount: Int
  let seconds: Double
}

/// Shared by the file-transcription API and explicit benchmarks. A capacity
/// miss retries the audio, never truncates the draft or the attention context.
enum STTChunkInference {
  static func transcribe(_ chunk: STTAudioChunk, runtime: any STTTranscribing) async throws
    -> (segments: [STTChunkResult], capacityRetries: Int)
  {
    try Task.checkCancellation()
    let begin = ProcessInfo.processInfo.systemUptime
    do {
      let transcript = try await runtime.transcribe(pcm: chunk.pcm)
      try Task.checkCancellation()
      return (
        [
          STTChunkResult(
            transcript: transcript, startSample: chunk.startSample,
            sampleCount: chunk.pcm.count,
            seconds: ProcessInfo.processInfo.systemUptime - begin)
        ], 0
      )
    } catch STTError.editorCapacityExceeded(let required, let capacity) {
      try Task.checkCancellation()
      let parts = try split(chunk, required: required, capacity: capacity)
      var segments: [STTChunkResult] = []
      var retries = 1
      for part in parts {
        let result = try await transcribe(part, runtime: runtime)
        segments.append(contentsOf: result.segments)
        retries += result.capacityRetries
      }
      return (segments, retries)
    }
  }

  /// Shared by interleaved and two-pass retries, including the original VAD
  /// probabilities. Retry only after a real capacity miss, without truncation.
  static func split(_ chunk: STTAudioChunk, required: Int, capacity: Int) throws
    -> [STTAudioChunk]
  {
    // Splitting shrinks both children even when a dense draft does not
    // scale with duration. A 200-ms chunk can make two 100-ms parts.
    guard let parts = try bisect(chunk) else {
      throw STTError.editorCapacityExceeded(required: required, capacity: capacity)
    }
    return parts
  }

  static func bisect(_ chunk: STTAudioChunk) throws -> [STTAudioChunk]? {
    guard chunk.pcm.count >= 3200 else { return nil }
    var splitter = try STTChunker(
      maximumSeconds: min(60, Double(chunk.pcm.count) / 32_000),
      startSample: chunk.startSample)
    splitter.append(chunk.pcm)
    splitter.appendSpeech(chunk.speech)
    guard let first = splitter.next(final: true) else { return nil }
    let remainderStart = first.startSample + Int64(first.pcm.count)
    let remainder = STTAudioChunk(
      samples: Array(chunk.pcm.samples.dropFirst(first.pcm.count)), startSample: remainderStart,
      speech: chunk.speech.filter { $0.startSample + Int64($0.sampleCount) > remainderStart })
    // Try the whole remainder even if it exceeds the nominal half.
    // Only another actual capacity miss justifies another boundary.
    return [first, remainder]
  }
}
