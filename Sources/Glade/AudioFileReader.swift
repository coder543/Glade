import AVFoundation
import Foundation

/// Incremental decoding, downmixing and stateful resampling to mono audio.
/// The converter remains alive through EOF, including its final delayed samples.
public final class STTAudioFileReader {
    private let file: AVAudioFile
    private let converter: AVAudioConverter
    private let format: AVAudioFormat
    private var ended = false
    public let duration: Double

    public init(url: URL, sampleRate: Double = 16_000) throws {
        file = try AVAudioFile(forReading: url)
        guard sampleRate.isFinite, (8000...192000).contains(sampleRate),
              let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1),
              let converter = AVAudioConverter(from: file.processingFormat, to: format) else {
            throw GraniteError.invalidBundle("unable to convert audio to the requested mono sample rate")
        }
        self.format = format
        self.converter = converter
        converter.downmix = true
        duration = Double(file.length) / file.processingFormat.sampleRate
    }

    public func read(seconds: Double = 15) throws -> [Float]? {
        guard seconds.isFinite, seconds > 0, seconds <= 60 else {
            throw GraniteError.invalidBundle("audio read duration must be between 0 and 60 seconds")
        }
        guard !ended else { return nil }
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(max(1, seconds * format.sampleRate))) else {
            throw CocoaError(.fileReadUnknown)
        }
        var inputError: Error?
        var error: NSError?
        let status = converter.convert(to: buffer, error: &error) { count, status in
            guard self.file.framePosition < self.file.length else { status.pointee = .endOfStream; return nil }
            do {
                guard let input = AVAudioPCMBuffer(pcmFormat: self.file.processingFormat, frameCapacity: count) else {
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
            throw GraniteError.invalidBundle("audio converter made no progress")
        }
        return Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
    }
}
