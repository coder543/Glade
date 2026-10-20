import Foundation
import Testing

@testable import Glade

@Test func mingBF16SpectrumMatchesOriginalHostArithmetic() throws {
  struct Fixture: Decodable {
    let frames: Int
    let spectrum, window, waveform: Data
  }
  let url = try #require(
    Bundle.module.url(forResource: "ming-tiny-signal", withExtension: "json"))
  let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
  func floats(_ data: Data) throws -> [Float] {
    #expect(data.count.isMultiple(of: 4))
    return data.withUnsafeBytes { raw in
      stride(from: 0, to: data.count, by: 4).map {
        Float(
          bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0, as: UInt32.self)))
      }
    }
  }
  let spectrum = try floats(fixture.spectrum)
  let window = try floats(fixture.window)
  let expected = try floats(fixture.waveform)
  let actual = try MingTTSSignal(window: window, spectrumPrecision: .bfloat16)
    .overlap(spectrum: spectrum, frames: fixture.frames)
  #expect(actual.count == fixture.frames * 882)
  #expect(actual.count == expected.count)
  let squaredError = zip(actual, expected).reduce(0.0) { sum, pair in
    sum + pow(Double(pair.0) - Double(pair.1), 2)
  }
  let energy = expected.reduce(0.0) { $0 + Double($1) * Double($1) }
  #expect(sqrt(squaredError / energy) < 0.00002)
  #expect(zip(actual, expected).allSatisfy { abs($0 - $1) < 0.000005 })
}

@Test func mingSignalRejectsInvalidCustomWindows() {
  for window in [
    [Float](repeating: 1, count: 3527),
    [Float](repeating: 0, count: 3528),
    [Float](repeating: -1, count: 3528),
    [Float](repeating: .nan, count: 3528),
    [Float](repeating: .infinity, count: 3528),
  ] {
    #expect(throws: TTSError.self) { try MingTTSSignal(window: window) }
  }
}
