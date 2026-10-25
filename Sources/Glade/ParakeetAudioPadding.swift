import Foundation

/// The publisher's leading silence is model input, not part of the recording.
enum ParakeetAudioPadding {
  static func prepend(to pcm: [Float], samples: Int) -> [Float] {
    guard samples > 0, !pcm.isEmpty else { return pcm }
    return [Float](repeating: 0, count: samples) + pcm
  }

  static func remove(
    from timings: [STTTokenTiming], samples: Int, audioSeconds: Double
  ) -> [STTTokenTiming] {
    guard samples > 0 else { return timings }
    let offset = Double(samples) / 16000
    return timings.map {
      .init(
        tokenID: $0.tokenID, startSeconds: max(0, min(audioSeconds, $0.startSeconds - offset)),
        endSeconds: max(0, min(audioSeconds, $0.endSeconds - offset)))
    }
  }
}
