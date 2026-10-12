import AVFoundation
import Foundation
import XCTest
@testable import GladeMOSS

final class MOSSLocalReferenceReaderTests: XCTestCase {
    func testResampledShortTailRetainsDurationAndChannels() throws {
        for rate in [16000.0,44100.0] {
            let url = FileManager.default.temporaryDirectory.appending(path:UUID().uuidString+".wav")
            defer { try? FileManager.default.removeItem(at:url) }
            let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate:rate,channels:1))
            let frames = Int(rate*1.28)+42
            do {
                let file = try AVAudioFile(forWriting:url,settings:format.settings)
                let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat:format,frameCapacity:AVAudioFrameCount(frames)))
                buffer.frameLength = buffer.frameCapacity
                for frame in 0..<frames { buffer.floatChannelData![0][frame] = 0.25 }
                try file.write(from:buffer)
            }
            let reader = try MOSSLocalReferenceReader(url)
            var samples: [Float] = []
            while let block = try reader.read() { samples += block }
            XCTAssertEqual(samples.count%2,0)
            XCTAssertEqual(Double(samples.count/2),Double(frames)*48000/rate,accuracy:1)
            for frame in 0..<samples.count/2 { XCTAssertEqual(samples[frame*2],samples[frame*2+1]) }
            XCTAssertEqual(samples[samples.count/2],0.25,accuracy:0.001)
            XCTAssertNil(try reader.read())
        }
    }
    func testShortFinalBlockFlushesAtEOFAndDuplicatesMono() throws {
        let url = FileManager.default.temporaryDirectory.appending(path:UUID().uuidString+".wav")
        defer { try? FileManager.default.removeItem(at:url) }
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate:48000,channels:1))
        let frames = 61440+42
        do {
            let file = try AVAudioFile(forWriting:url,settings:format.settings)
            let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat:format,frameCapacity:AVAudioFrameCount(frames)))
            buffer.frameLength = buffer.frameCapacity
            for frame in 0..<frames { buffer.floatChannelData![0][frame] = Float(frame%101)/101 }
            try file.write(from:buffer)
        }
        let reader = try MOSSLocalReferenceReader(url)
        var samples: [Float] = []
        while let block = try reader.read() { samples += block }
        XCTAssertEqual(samples.count,frames*2)
        for frame in 0..<frames {
            XCTAssertEqual(samples[frame*2],samples[frame*2+1])
            XCTAssertEqual(samples[frame*2],Float(frame%101)/101,accuracy:0.00001)
        }
        XCTAssertNil(try reader.read())
    }
}
