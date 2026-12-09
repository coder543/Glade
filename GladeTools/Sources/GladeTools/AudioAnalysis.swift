import Foundation
import Glade

public struct AudioRegion: Identifiable, Codable, Sendable {
  public var id = UUID()
  public var startSeconds, endSeconds: Double
  public let speaker: Int?
  public init(startSeconds: Double, endSeconds: Double, speaker: Int? = nil) {
    self.startSeconds = startSeconds
    self.endSeconds = endSeconds
    self.speaker = speaker
  }
}
public enum AudioAnalysis {
  /// A separate, explicitly named timing pass over the same ASR output.
  public static func align(
    directory: URL, file: URL, segments: [STTTranscriptSegment], language: GladeLanguage,
    progress: @escaping @Sendable (Double) async -> Void = { _ in }
  ) async throws -> [STTWordTiming] {
    let aligner: any STTForcedAligning
    if FileManager.default.fileExists(atPath: directory.appending(path: "acoustic/meta.json").path)
    {
      aligner = MFAForcedAligner(bundle: try MFAForcedAlignerBundle(directory: directory))
    } else {
      #if canImport(CoreAI)
        aligner = try QwenForcedAligner(bundle: QwenForcedAlignerBundle(directory: directory))
      #else
        throw STTError.unsupportedPlatform
      #endif
    }
    return try await aligner.wordTimings(
      fileURL: file, segments: segments, language: language, onProgress: progress)
  }

  public static func diarize(
    directory: URL, file: URL,
    progress: @escaping @Sendable (Double?) async -> Void = { _ in }
  ) async throws -> [AudioRegion] {
    #if canImport(CoreAI)
      let runtime = try NemotronDiarizer(
        bundle: NemotronDiarizationModelBundle(directory: directory))
      var regions: [AudioRegion] = []
      func consume(_ updates: [NemotronDiarizationUpdate]) {
        for update in updates {
          for frame in 0..<update.frameCount {
            let scores = Array(update.probabilities[frame * 8..<frame * 8 + 8])
            let best = scores.indices.max(by: { scores[$0] < scores[$1] })!
            let speaker = scores[best] >= 0.5 ? best : nil
            let start = Double(update.startFrame + frame) * 0.01
            let end = start + 0.01
            if let last = regions.last, last.speaker == speaker, abs(last.endSeconds - start) < 0.02
            {
              regions[regions.count - 1].endSeconds = end
            } else {
              regions.append(.init(startSeconds: start, endSeconds: end, speaker: speaker))
            }
          }
        }
      }
      do {
        await progress(nil)
        try await runtime.prepare()
        let reader = try STTAudioFileReader(url: file)
        var processed = 0.0
        while let pcm = try reader.readMono16k(seconds: 2.56) {
          try Task.checkCancellation()
          consume(try await runtime.process(pcm: pcm))
          processed += Double(pcm.count) / 16000
          await progress(min(1, processed / max(0.001, reader.duration)))
        }
        consume(try await runtime.finish())
        try await runtime.unload()
        return regions
      } catch {
        try? await runtime.unload()
        throw error
      }
    #else
      throw STTError.unsupportedPlatform
    #endif
  }
  public static func speech(directory: URL, file: URL) async throws -> [AudioRegion] {
    #if canImport(CoreAI)
      let runtime = try SileroVAD(directory: directory)
      var regions: [AudioRegion] = []
      func consume(_ values: [SpeechProbability]) {
        for value in values where value.probability >= 0.5 {
          let start = Double(value.startSample) / 16000
          let end = start + Double(value.sampleCount) / 16000
          if let last = regions.last, start - last.endSeconds < 0.2 {
            regions[regions.count - 1].endSeconds = end
          } else {
            regions.append(.init(startSeconds: start, endSeconds: end))
          }
        }
      }
      do {
        try await runtime.prepare()
        let reader = try STTAudioFileReader(url: file)
        while let pcm = try reader.readMono16k() {
          try Task.checkCancellation()
          consume(try await runtime.analyze(pcm, final: false))
        }
        consume(try await runtime.analyze(try STTMono16kPCM(samples: []), final: true))
        await runtime.unload()
        return regions
      } catch {
        await runtime.unload()
        throw error
      }
    #else
      throw STTError.unsupportedPlatform
    #endif
  }
}
