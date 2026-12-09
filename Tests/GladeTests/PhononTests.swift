import Foundation
import Testing

@testable import Glade

private let pausePolicy = PhononChunkingConfiguration(
  minimumSeconds: 1, maximumSeconds: 3, targetSeconds: 2,
  blockSeconds: 0.05, noiseFloorRMS: 0.004, gateRatio: 0.18, silencePeakThreshold: 0.0001)

@Test func phononFiveValueStoragePreservesRowsSignsMagnitudesAndPartialTritGroups() throws {
  let signs = [[-1, 0, 1, -1, 1, 0, 1], [0, 1, -1, 0, -1, 1, -1]]
  let high = [
    [true, false, false, false, true, false, false],
    [false, true, false, false, true, false, true],
  ]
  let lo: [Float16] = [0.25, 0.5]
  let hi: [Float16] = [2, 4]
  var codes: [UInt8] = []
  var magnitude: [Bool] = []
  var expected: [Float16] = []
  for row in signs.indices {
    for start in stride(from: 0, to: 7, by: 5) {
      var word = 0
      var factor = 1
      for i in 0..<min(5, 7 - start) {
        let column = start + i
        let sign = signs[row][column]
        word += (sign + 1) * factor
        factor *= 3
        if sign != 0 { magnitude.append(high[row][column]) }
        expected.append(Float16(sign) * (high[row][column] ? hi[row] : lo[row]))
      }
      codes.append(UInt8(word))
    }
  }
  var bytes = codes + [UInt8](repeating: 0, count: (magnitude.count + 7) / 8)
  for (i, high) in magnitude.enumerated() where high { bytes[codes.count + i / 8] |= 1 << (i % 8) }
  for value in lo + hi { bytes += [UInt8(value.bitPattern & 255), UInt8(value.bitPattern >> 8)] }
  let actual = try PhononEncoderWeights.unpack(Data(bytes), rows: 2, columns: 7)
  #expect(actual.map(\.bitPattern) == expected.map(\.bitPattern))
  var badCode = bytes
  badCode[0] = 255
  #expect(throws: (any Error).self) {
    try PhononEncoderWeights.unpack(Data(badCode), rows: 2, columns: 7)
  }
  var truncated = bytes
  truncated.remove(at: codes.count)
  #expect(throws: (any Error).self) {
    try PhononEncoderWeights.unpack(Data(truncated), rows: 2, columns: 7)
  }
  #expect(throws: (any Error).self) {
    try PhononEncoderWeights.unpack(Data(bytes), rows: Int.max, columns: 7)
  }
}

@Test func phononINT6PreservesSignsScalesAndPartialPackingGroups() {
  let codes = [-32, -1, 0, 1, 31, -16, 7, -7, 17]
  let scales: [Float16] = [0.25, 0.5, 2]
  var bytes: [UInt8] = [255]  // Deliberately unaligned tensor offset.
  for first in stride(from: 0, to: codes.count, by: 4) {
    var word: UInt32 = 0
    for i in 0..<min(4, codes.count - first) { word |= UInt32(codes[first + i] + 32) << (6 * i) }
    bytes += [UInt8(word & 255), UInt8((word >> 8) & 255), UInt8((word >> 16) & 255)]
  }
  for scale in scales { bytes += [UInt8(scale.bitPattern & 255), UInt8(scale.bitPattern >> 8)] }
  let actual = bytes.withUnsafeBytes {
    ParakeetPackedDecoderWeights.unpack($0.baseAddress! + 1, rows: 3, columns: 3)
  }
  #expect(actual == codes.indices.map { Float(codes[$0]) * Float(scales[$0 / 3]) })
}

@Test func phononPauseCutsKeepTheGlobalRMSGridAcrossFragmentedInput() async throws {
  var audio = [Float](repeating: 0.1, count: 132000)  // 8.25 seconds.
  for range in [24000..<29600, 57600..<60800, 83200..<91200] {
    for i in range { audio[i] = 0 }
  }
  let whole = PhononChunker(configuration: pausePolicy)
  let expected = try await whole.append(try STTMono16kPCM(samples: audio), final: true)
  #expect(expected.map(\.startSample) == [0, 26800, 59200, 87200])
  let fragmented = PhononChunker(configuration: pausePolicy)
  var actual: [STTAudioChunk] = []
  for start in stride(from: 0, to: audio.count, by: 1733) {
    actual += try await fragmented.append(try STTMono16kPCM(samples: Array(audio[start..<min(audio.count, start + 1733)])))
  }
  actual += try await fragmented.append(try STTMono16kPCM(samples: []), final: true)
  #expect(actual.map(\.startSample) == expected.map(\.startSample))
  #expect(actual.flatMap(\.pcm.samples) == audio)
}

@Test func phononPauseCutsUseTheTargetOrLaterEquidistantPause() async throws {
  let continuous = PhononChunker(configuration: pausePolicy)
  let chunks = try await continuous.append(try STTMono16kPCM(samples: [Float](repeating: 0.1, count: 112000)), final: true)
  #expect(chunks.map { $0.pcm.count } == [32000, 32000, 48000])
  let short = PhononChunker(configuration: pausePolicy)
  #expect(try await short.append(try STTMono16kPCM(samples: [Float](repeating: 0.1, count: 48000))).isEmpty)
  #expect(try await short.append(try STTMono16kPCM(samples: []), final: true).map { $0.pcm.count } == [48000])
  var audio = [Float](repeating: 0.1, count: 64000)
  for range in [20000..<28000, 36000..<44000] { for i in range { audio[i] = 0 } }
  let tied = PhononChunker(configuration: pausePolicy)
  #expect(try await tied.append(try STTMono16kPCM(samples: audio), final: true).first?.pcm.count == 40000)
}
