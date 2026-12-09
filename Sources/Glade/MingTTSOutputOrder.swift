import Foundation

/// Later jobs can decode alongside the current job. Spool their completed PCM
/// to disk until source-order delivery reaches them, keeping RAM bounded.
final class MingTTSOutputOrder {
  private struct Saved {
    let order: [Int]
    let input: TTSInput
    let rate, channels: Int
    let file: URL
  }
  private let root: URL
  private var pending: [[Saved]]
  private var finished: [Bool]
  private var nextRequest = 0

  init(requestCount: Int, directory: URL = FileManager.default.temporaryDirectory) {
    root = directory.appending(
      path: "glade-ming-audio-" + UUID().uuidString, directoryHint: .isDirectory)
    pending = Array(repeating: [], count: requestCount)
    finished = Array(repeating: false, count: requestCount)
  }
  deinit { try? FileManager.default.removeItem(at: root) }

  func receive(_ chunk: TTSOutputChunk) throws -> TTSOutputChunk? {
    let index = chunk.order[0]
    if index == nextRequest { return chunk }
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    let file = root.appending(path: UUID().uuidString)
    try chunk.audio.pcm.withUnsafeBytes { try Data($0).write(to: file) }
    pending[index].append(
      Saved(
        order: chunk.order, input: chunk.input, rate: chunk.audio.sampleRate,
        channels: chunk.audio.channels, file: file))
    return nil
  }
  func update(finished: [Bool]) { self.finished = finished }
  func next() throws -> TTSOutputChunk? {
    while nextRequest < pending.count {
      if !pending[nextRequest].isEmpty {
        let saved = pending[nextRequest].removeFirst()
        let data = try Data(contentsOf: saved.file)
        guard data.count.isMultiple(of: MemoryLayout<Float>.size) else {
          throw TTSError.invalidRequest("Invalid Ming audio spool")
        }
        var pcm = [Float](repeating: 0, count: data.count / MemoryLayout<Float>.size)
        pcm.withUnsafeMutableBytes { _ = data.copyBytes(to: $0) }
        try FileManager.default.removeItem(at: saved.file)
        return TTSOutputChunk(
          order: saved.order, input: saved.input,
          audio: try TTSAudio(pcm: pcm, sampleRate: saved.rate, channels: saved.channels))
      }
      if !finished[nextRequest] { break }
      nextRequest += 1
    }
    return nil
  }
}
