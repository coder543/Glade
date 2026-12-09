import Foundation
import Glade
import TranscribeCpp

/// Benchmark-only adapter for Lexeme's exact packaged transcribe.cpp build.
/// Both engines receive the same recording chunker, samples and callbacks.
actor NativeBenchmarkRuntime: STTTranscribing {
  private let url: URL
  private var session: TranscribeCpp.Session?
  nonisolated var maximumAudioSeconds: Double { 60 }
  nonisolated var maximumChunkSeconds: Double { 60 }

  init(url: URL) { self.url = url }
  func prepare() throws {
    guard session == nil else { return }
    let model = try TranscribeCpp.Model(path: url.path, options: .init(backend: .metal))
    session = try model.session(.init(nThreads: 4))
  }
  func unload() { session = nil }
  func transcribe(pcm: STTMono16kPCM) throws -> STTTranscript {
    try Task.checkCancellation()
    try prepare()
    let result = try session!.run(pcm.samples)
    return STTTranscript(
      text: result.text, tokenIDs: result.tokens.map { Int($0.id) },
      audioSeconds: Double(pcm.count) / 16000)
  }
}
