import AVFoundation
import Foundation
import Testing
@testable import STTCoreAI

@Test func normalizedAudioKeepsExactSamplesAndShortTailLengths() throws {
    let converter = STTAudioBufferConverter()
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
    var first = 0
    for count in [4096, 4196, 100] {
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
        buffer.frameLength = buffer.frameCapacity
        let expected = (first..<(first + count)).map { sin(Float($0) * 0.02) * 0.2 }
        expected.withUnsafeBufferPointer {
            buffer.floatChannelData![0].update(from: $0.baseAddress!, count: count)
        }
        #expect(try converter.convert(buffer) == expected)
        first += count
    }
    #expect(try converter.finish().isEmpty)
}

@Test(arguments: [44100.0, 48000.0]) func streamingAudioConversionPreservesTheWholeSignalAcrossInputSizes(rate: Double) throws {
    let frames = 49_713
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2))
    func convert(chunk: Int) throws -> [Float] {
        let converter = STTAudioBufferConverter()
        var result: [Float] = []
        for first in stride(from: 0, to: frames, by: chunk) {
            let count = min(chunk, frames - first)
            let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
            buffer.frameLength = buffer.frameCapacity
            for i in 0..<count {
                buffer.floatChannelData![0][i] = sin(Float(first + i) * 0.02) * 0.2
                buffer.floatChannelData![1][i] = cos(Float(first + i) * 0.04) * 0.3
            }
            result += try converter.convert(buffer)
        }
        result += try converter.finish()
        #expect(try converter.finish().isEmpty)
        return result
    }
    let whole = try convert(chunk: frames), small = try convert(chunk: 777)
    #expect(whole.count == small.count)
    #expect(abs(Double(whole.count) - Double(frames) * 16000 / rate) <= 2)
    #expect(zip(whole, small).allSatisfy { abs($0 - $1) < 0.000001 })
}
