import AVFoundation
import Foundation

/// Incremental decoding, downmixing and stateful resampling.
/// The converter remains alive through EOF, including its final delayed samples.
/// Seekable: `seek(toFrame:)`/`seek(toSeconds:)` reposition the input
/// and recreate the converter, discarding priming state; the first
/// read after a seek therefore starts cleanly at the seek point
/// (within the resampler's own delay for rate-converting seeks).
/// Confine each reader to one caller at a time (mutable converter state).
public final class STTAudioFileReader {
  private let file: AVAudioFile
  private var converter: AVAudioConverter
  private let format: AVAudioFormat
  private var ended = false
  public let channels: Int
  public let sampleRate: Double
  public let duration: Double

  public init(url: URL, sampleRate: Double = 16_000, channels: Int = 1) throws {
    file = try AVAudioFile(forReading: url)
    guard sampleRate.isFinite, (8000...192000).contains(sampleRate), (1...2).contains(channels),
      let format = AVAudioFormat(
        standardFormatWithSampleRate: sampleRate, channels: AVAudioChannelCount(channels)),
      let converter = AVAudioConverter(from: file.processingFormat, to: format)
    else {
      throw STTError.audioConversionFailed(
        "unable to convert audio to the requested format")
    }
    self.format = format
    self.converter = converter
    self.channels = channels
    self.sampleRate = sampleRate
    if channels == 1 {
      converter.downmix = true
    } else if file.processingFormat.channelCount == 1 {
      converter.channelMap = [0, 0]
    }
    duration = Double(file.length) / file.processingFormat.sampleRate
  }

  private func makeConverter() throws -> AVAudioConverter {
    guard let converter = AVAudioConverter(from: file.processingFormat, to: format) else {
      throw STTError.audioConversionFailed("unable to convert audio to the requested format")
    }
    if channels == 1 {
      converter.downmix = true
    } else if file.processingFormat.channelCount == 1 {
      converter.channelMap = [0, 0]
    }
    return converter
  }

  /// Total source frames in the file.
  public var frameLength: Int64 { file.length }

  /// Input-side position in seconds: source frames consumed by the
  /// converter so far divided by the source rate. Rate conversion
  /// may buffer input ahead of output, so this can run slightly
  /// ahead of the samples already returned by `read`.
  public var positionSeconds: Double {
    Double(file.framePosition) / file.processingFormat.sampleRate
  }

  /// Reposition to a source frame (clamped to the file) and recreate
  /// the converter so no priming/delayed samples from the previous
  /// position leak into the next read. Clears the EOF latch.
  public func seek(toFrame frame: Int64) throws {
    // Recreate first: a failure here leaves position and converter
    // consistent with each other instead of half-seeked.
    let newConverter = try makeConverter()
    file.framePosition = min(max(frame, 0), file.length)
    converter = newConverter
    ended = false
  }

  /// Reposition to a time in seconds (clamped to the file).
  public func seek(toSeconds seconds: Double) throws {
    guard seconds.isFinite else {
      throw STTError.invalidInput("seek position must be finite")
    }
    let rate = file.processingFormat.sampleRate
    if seconds <= 0 {
      try seek(toFrame: 0)
    } else if seconds >= Double(file.length) / rate {
      try seek(toFrame: file.length)
    } else {
      try seek(toFrame: Int64(seconds * rate))
    }
  }

  /// Reposition to the start of the file.
  public func reset() throws { try seek(toFrame: 0) }

  /// Mono 16 kHz samples for STT entry points. Requires this reader
  /// to have been created with `sampleRate: 16_000, channels: 1`
  /// (the defaults); other configurations use `read(seconds:)`.
  public func readMono16k(seconds: Double = 15) throws -> STTMono16kPCM? {
    guard sampleRate == 16_000, channels == 1 else {
      throw STTError.invalidInput("readMono16k requires a mono 16 kHz reader")
    }
    guard let samples = try read(seconds: seconds) else { return nil }
    return try STTMono16kPCM(samples: samples)
  }

  /// First-channel samples (mono when `channels == 1`).
  public func read(seconds: Double = 15) throws -> [Float]? {
    guard let interleaved = try readInterleaved(seconds: seconds) else { return nil }
    if channels == 1 { return interleaved }
    return stride(from: 0, to: interleaved.count, by: channels).map { interleaved[$0] }
  }

  /// All `channels` planes interleaved frame-major.
  public func readInterleaved(seconds: Double = 15) throws -> [Float]? {
    guard seconds.isFinite, seconds > 0, seconds <= 60 else {
      throw STTError.invalidInput("audio read duration must be between 0 and 60 seconds")
    }
    guard !ended else { return nil }
    guard
      let buffer = AVAudioPCMBuffer(
        pcmFormat: format, frameCapacity: AVAudioFrameCount(max(1, seconds * format.sampleRate)))
    else {
      throw CocoaError(.fileReadUnknown)
    }
    var inputError: Error?
    var error: NSError?
    let status = converter.convert(to: buffer, error: &error) { count, status in
      guard self.file.framePosition < self.file.length else {
        status.pointee = .endOfStream
        return nil
      }
      do {
        guard
          let input = AVAudioPCMBuffer(pcmFormat: self.file.processingFormat, frameCapacity: count)
        else {
          throw CocoaError(.fileReadUnknown)
        }
        try self.file.read(into: input, frameCount: count)
        guard input.frameLength > 0 else { throw CocoaError(.fileReadCorruptFile) }
        status.pointee = .haveData
        return input
      } catch {
        inputError = error
        status.pointee = .endOfStream
        return nil
      }
    }
    if let inputError { throw inputError }
    if let error { throw error }
    if status == .error { throw CocoaError(.fileReadUnknown) }
    if status == .endOfStream { ended = true }
    guard buffer.frameLength > 0 else {
      if ended { return nil }
      throw STTError.audioConversionFailed("audio converter made no progress")
    }
    if channels == 1 {
      return Array(
        UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
    }
    var output: [Float] = []
    output.reserveCapacity(Int(buffer.frameLength) * channels)
    for frame in 0..<Int(buffer.frameLength) {
      for channel in 0..<channels {
        output.append(buffer.floatChannelData![channel][frame])
      }
    }
    return output
  }
}
