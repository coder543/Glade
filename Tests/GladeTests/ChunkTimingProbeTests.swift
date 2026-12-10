import Foundation
import Testing

@testable import Glade

/// Manual probe (not a routine test): feeds a long recording
/// through the Cohere 2.x chunked live tier in 1 s slices with
/// a forced batch-1 runtime, and reports per-chunk processing
/// times (the `process` calls that declare + decode a chunk).
/// Enable with GLADE_CHUNK_TIMING_PROBE=1 and set
/// GLADE_CHUNK_TIMING_BUNDLE / GLADE_CHUNK_TIMING_AUDIO.
@Test(.enabled(if: ProcessInfo.processInfo.environment["GLADE_CHUNK_TIMING_PROBE"] == "1"))
func chunkTimingProbe() async throws {
  let env = ProcessInfo.processInfo.environment
  let bundleURL = URL(fileURLWithPath: try #require(env["GLADE_CHUNK_TIMING_BUNDLE"]))
  let bundle = try CohereModelBundle(directory: bundleURL)
  let audioURL = URL(fileURLWithPath: try #require(env["GLADE_CHUNK_TIMING_AUDIO"]))
  let label = env["GLADE_CHUNK_TIMING_LABEL"] ?? bundleURL.lastPathComponent

  let runtime = try CohereTranscriber(
    bundle: bundle, language: .english, style: .verbatim,
    batchSize: 1, encoderConcurrency: 1)
  let tier = try await STTCohere2ChunkedLiveTranscriber.make(runtime: runtime)
  try await tier.prepare()

  let reader = try STTAudioFileReader(url: audioURL)
  var chunkSeconds: [Double] = []
  var chunkDurations: [Double] = []
  var fedSeconds = 0.0
  let feedStart = Date()
  while let slice = try reader.readMono16k(seconds: 1) {
    let sliceStart = Date()
    let finals = try await tier.process(samples: slice)
    let elapsed = Date().timeIntervalSince(sliceStart)
    fedSeconds += Double(slice.count) / 16_000
    if !finals.isEmpty {
      // One timing per declaring call (a call returns at
      // most one chunk in practice; guard against double
      // counting if that ever changes).
      chunkDurations.append(elapsed)
      chunkSeconds.append(contentsOf: finals.map { Double($0.sampleCount) / 16_000 })
    }
  }
  let finishStart = Date()
  let tail = try await tier.finish()
  let finishElapsed = Date().timeIntervalSince(finishStart)
  let totalWall = Date().timeIntervalSince(feedStart)
  try? await tier.unload()

  func stats(_ values: [Double]) -> (avg: Double, median: Double, min: Double, max: Double) {
    guard !values.isEmpty else { return (0, 0, 0, 0) }
    let sorted = values.sorted()
    let mid = sorted.count / 2
    let median = sorted.count.isMultiple(of: 2)
      ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid]
    return (values.reduce(0, +) / Double(values.count), median, sorted[0], sorted[sorted.count - 1])
  }
  let all = stats(chunkDurations)
  let steady = stats(Array(chunkDurations.dropFirst()))
  var lines: [String] = []
  lines.append("CHUNK_TIMING label=\(label)")
  lines.append("audio_seconds=\(fedSeconds) chunks=\(chunkDurations.count) tail_chunks=\(tail.count)")
  lines.append("chunk_audio_seconds=\(chunkSeconds)")
  lines.append("all avg=\(all.avg) median=\(all.median) min=\(all.min) max=\(all.max)")
  lines.append("steady(excl first) avg=\(steady.avg) median=\(steady.median) min=\(steady.min) max=\(steady.max)")
  lines.append("first=\(chunkDurations.first ?? -1) finish_tail_seconds=\(finishElapsed) total_wall=\(totalWall)")
  lines.append("durations=\(chunkDurations)")
  let report = lines.joined(separator: "\n") + "\n"
  print(report)
  if let output = env["GLADE_CHUNK_TIMING_OUTPUT"] {
    try report.write(toFile: output, atomically: true, encoding: .utf8)
  }
}
