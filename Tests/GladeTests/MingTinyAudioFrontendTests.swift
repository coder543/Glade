import Foundation
import Testing

@testable import Glade

@Test func mingTinySpeakerFrontendMatchesOriginalTorchAudioFixture() throws {
  struct Fixture: Decodable {
    struct Case: Decodable {
      struct Point: Decodable {
        let index: Int
        let value: Float
      }
      struct Frame: Decodable {
        let frame: Int
        let values: [Float]
      }
      let rate, channels, samples, resampled_count, feature_frames: Int
      let resampled: [Point]
      let features: [Frame]
    }
    let cases: [Case]
  }
  let url = try #require(
    Bundle.module.url(forResource: "ming-tiny-speaker-frontend", withExtension: "json"))
  let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
  #expect(fixture.cases.count == 3)
  for sample in fixture.cases {
    let mono = (0..<sample.samples).map { i -> Float in
      let time = Double(i) / Double(sample.rate)
      let left = Float(
        0.2 * sin(2 * Double.pi * (183 * time + 41 * time * time))
          + 0.07 * sin(2 * Double.pi * 1273 * time) + 0.009)
      let right = Float(0.13 * cos(2 * Double.pi * 307 * time) - 0.017)
      return sample.channels == 1 ? left : (left + right) / 2
    }
    let resampled = try MingTinyReferenceAudio.resample(mono, from: sample.rate, to: 16000)
    #expect(resampled.count == sample.resampled_count)
    for point in sample.resampled {
      #expect(abs(resampled[point.index] - point.value) < 0.0000002)
    }
    let result = try MingTinyReferenceAudio.speakerFeatures(resampled)
    #expect(result.frames == sample.feature_frames)
    for row in sample.features {
      for bin in 0..<80 {
        #expect(abs(result.values[row.frame * 80 + bin] - row.values[bin]) < 0.002)
      }
    }
  }
}

@Test func mingTinyReferenceRejectsInvalidSamplesAndBounds() throws {
  #expect(throws: TTSError.self) {
    try MingTinyReferenceAudio.resample([], from: 44100, to: 16000)
  }
  #expect(throws: TTSError.self) {
    try MingTinyReferenceAudio.resample([.nan], from: 44100, to: 44100)
  }
  #expect(throws: TTSError.self) {
    try MingTinyReferenceAudio.resample([0], from: 0, to: 16000)
  }
  #expect(throws: TTSError.self) {
    try MingTinyReferenceAudio.resample([0], from: 191999, to: 192000)
  }
  #expect(throws: TTSError.self) { try MingTinyReferenceAudio.speakerFeatures([0]) }
  #expect(throws: TTSError.self) {
    try MingTinyReferenceAudio.speakerFeatures(Array(repeating: .infinity, count: 400))
  }
}

@Test func mingTinyReferenceResamplerPreservesLengthAndIdentity() throws {
  let pcm = (0..<4411).map { Float(sin(Double($0) * 0.037) * 0.25) }
  #expect(try MingTinyReferenceAudio.resample(pcm, from: 44100, to: 44100) == pcm)
  let down = try MingTinyReferenceAudio.resample(pcm, from: 44100, to: 16000)
  #expect(down.count == 1601)
  #expect(down.allSatisfy { $0.isFinite })
  // A constant signal is unchanged in the interior, with native zero-padding
  // transients confined to the beginning/end of the reference.
  let constant = try MingTinyReferenceAudio.resample(
    Array(repeating: Float(0.25), count: 4800), from: 48000, to: 16000)
  #expect(constant.count == 1600)
  #expect(constant[20..<1580].allSatisfy { abs($0 - 0.25) < 0.0002 })
}

@Test func mingTinySpeakerFeaturesKeepWholeReferenceAndNormalizeEachBin() throws {
  let silence = try MingTinyReferenceAudio.speakerFeatures(Array(repeating: 0, count: 3200))
  #expect(silence.frames == 18)
  #expect(silence.values.allSatisfy { abs($0) < 0.00001 })
  let pcm = (0..<16481).map { i in
    Float(sin(Double(i) * 0.07) * (0.01 + Double(i) / 30000))
  }
  let result = try MingTinyReferenceAudio.speakerFeatures(pcm)
  #expect(result.frames == 101)
  #expect(result.values.count == 101 * 80)
  #expect(result.values.allSatisfy { $0.isFinite })
  for bin in 0..<80 {
    let mean =
      (0..<result.frames).reduce(0.0) { $0 + Double(result.values[$1 * 80 + bin]) }
      / Double(result.frames)
    #expect(abs(mean) < 0.00001)
  }
}
