@preconcurrency import AVFoundation
import Foundation

/// Stateful downmixing/resampling to mono 16 kHz using public Apple APIs.
/// Confine an instance to one caller, and finish/reset between recordings.
public final class STTAudioBufferConverter {
  private var converter: AVAudioConverter?
  private var source: AVAudioFormat?
  private let target = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!
  private var ended = false
  public init() {}

  public func reset() {
    converter = nil
    source = nil
    ended = false
  }

  public func convert(_ input: AVAudioPCMBuffer) throws -> STTMono16kPCM {
    guard !ended else {
      throw STTError.audioConversionFailed("audio conversion has ended; reset before a new stream")
    }
    guard input.frameLength > 0 else { return STTMono16kPCM(trustedSamples: []) }
    guard source == nil || source == input.format else {
      throw STTError.audioConversionFailed("audio input format changed within a stream")
    }
    source = input.format
    // Already-normalized buffers need no converter priming or draining.
    // Preserve their samples and exact length, including short live tails.
    if input.format == target {
      return try STTMono16kPCM(
        samples: Array(
          UnsafeBufferPointer(start: input.floatChannelData![0], count: Int(input.frameLength))))
    }
    if converter == nil {
      converter = AVAudioConverter(from: input.format, to: target)
      converter?.downmix = true
    }
    guard let converter, source == input.format else {
      throw STTError.audioConversionFailed("audio input format changed within a stream")
    }
    let count = max(64, Int(ceil(Double(input.frameLength) * 16000 / input.format.sampleRate)) + 64)
    return try STTMono16kPCM(samples: try drain(converter, input: input, capacity: count, final: false))
  }

  public func finish() throws -> STTMono16kPCM {
    guard !ended else { return STTMono16kPCM(trustedSamples: []) }
    ended = true
    guard let converter else { return STTMono16kPCM(trustedSamples: []) }
    return try STTMono16kPCM(samples: try drain(converter, input: nil, capacity: 4096, final: true))
  }

  private func drain(
    _ converter: AVAudioConverter, input: AVAudioPCMBuffer?, capacity: Int, final: Bool
  ) throws -> [Float] {
    var supplied = false
    var result: [Float] = []
    while true {
      guard
        let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: AVAudioFrameCount(capacity))
      else {
        throw STTError.audioConversionFailed("audio buffer allocation failed")
      }
      var error: NSError?
      let status = converter.convert(to: output, error: &error) { _, state in
        if !supplied, let input {
          supplied = true
          state.pointee = .haveData
          return input
        }
        state.pointee = final ? .endOfStream : .noDataNow
        return nil
      }
      if let error { throw error }
      if status == .error { throw STTError.audioConversionFailed("audio buffer conversion failed") }
      if output.frameLength > 0 {
        result += UnsafeBufferPointer(
          start: output.floatChannelData![0], count: Int(output.frameLength))
      }
      if status == .endOfStream || status == .inputRanDry { break }
      guard output.frameLength > 0 else {
        throw STTError.audioConversionFailed("audio converter made no progress")
      }
    }
    return result
  }
}
