import AVFoundation
import Foundation
import Testing

@testable import Glade

@Suite struct AudioFileReaderSeekTests {
  private func fixture() throws -> URL {
    let url = FileManager.default.temporaryDirectory
      .appendingPathComponent("seek-\(UUID()).wav")
    let format = try #require(
      AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let frames = 16_000 * 3
    let buffer = try #require(
      AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
    buffer.frameLength = AVAudioFrameCount(frames)
    for i in 0..<frames {
      // Per-second constants identify the segment a read came from.
      buffer.floatChannelData![0][i] = Float(i / 16_000) * 0.2
    }
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: buffer)
    return url
  }

  private func readAll(_ reader: STTAudioFileReader) throws -> [Float] {
    var result: [Float] = []
    while let samples = try reader.read(seconds: 0.5) { result += samples }
    return result
  }

  @Test func seekReReadsFromTheSeekPoint() throws {
    let url = try fixture()
    defer { try? FileManager.default.removeItem(at: url) }
    let reader = try STTAudioFileReader(url: url)
    #expect(reader.frameLength == 48_000)
    #expect(abs(reader.duration - 3) < 0.001)

    let firstSecond = try #require(try reader.read(seconds: 1))
    #expect(firstSecond.allSatisfy { abs($0) < 0.001 })
    #expect(abs(reader.positionSeconds - 1) < 0.05)

    try reader.seek(toSeconds: 2)
    #expect(abs(reader.positionSeconds - 2) < 0.001)
    let thirdSecond = try #require(try reader.read(seconds: 1))
    #expect(thirdSecond.allSatisfy { abs($0 - 0.4) < 0.01 })

    // Seeking back to zero reproduces the forward read exactly at
    // equal rates (converter recreated, no priming leakage).
    try reader.reset()
    let reread = try #require(try reader.read(seconds: 1))
    #expect(zip(reread, firstSecond).allSatisfy { abs($0 - $1) < 0.000001 })
  }

  @Test func seekClampsBeyondEOFAndClearsEOF() throws {
    let url = try fixture()
    defer { try? FileManager.default.removeItem(at: url) }
    let reader = try STTAudioFileReader(url: url)
    _ = try readAll(reader)
    #expect(try reader.read() == nil)

    try reader.seek(toSeconds: 60)
    #expect(try reader.read() == nil)

    try reader.seek(toFrame: -100)
    let head = try #require(try reader.read(seconds: 0.25))
    #expect(head.allSatisfy { abs($0) < 0.001 })
  }

  @Test func seekClampsHugeFinitePositionsWithoutTrapping() throws {
    let url = try fixture()
    defer { try? FileManager.default.removeItem(at: url) }
    let reader = try STTAudioFileReader(url: url)
    try reader.seek(toSeconds: 1e300)
    #expect(try reader.read() == nil)
    try reader.seek(toSeconds: -1e300)
    let head = try #require(try reader.read(seconds: 0.25))
    #expect(head.allSatisfy { abs($0) < 0.001 })
  }

  @Test func seekRejectsNonFinitePositions() throws {
    let url = try fixture()
    defer { try? FileManager.default.removeItem(at: url) }
    let reader = try STTAudioFileReader(url: url)
    #expect(throws: STTError.self) { try reader.seek(toSeconds: .nan) }
    #expect(throws: STTError.self) { try reader.seek(toSeconds: .infinity) }
  }
}
