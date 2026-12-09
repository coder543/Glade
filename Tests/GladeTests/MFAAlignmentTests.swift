import Foundation
import Testing

@testable import Glade

@Test func mfaTextPreservesDisplayTextAndNormalizesDictionaryUnits() {
  let text = MFAAlignmentText(transcript: "Hello, don’t café well-known 21 ...")
  #expect(text.words.map(\.text) == ["Hello,", "don’t", "café", "well-known", "21"])
  #expect(text.units == ["hello", "don't", "cafe", "well", "known", "twenty", "one"])
  #expect(text.words[3].units == 3..<5)
  #expect(text.words[4].units == 5..<7)
}

@Test func mfaRecoveryUsesWindowPercentageRatherThanAFixedWordCap() throws {
  let text = MFAAlignmentText(transcript: (0..<100).map { "word\($0)" }.joined(separator: " "))
  let spans: [Range<Int>?] =
    (0..<90).map { ($0 * 50)..<($0 * 50 + 50) } + Array(repeating: nil, count: 10)
  let recovered = try text.wordTimings(spans: spans, duration: 50, allowsPartial: true)
  #expect(recovered.map(\.text) == text.words.map(\.text))
  #expect(recovered.count == 100)
  #expect(recovered[89].startSeconds == 44.5)
  #expect(recovered[89].endSeconds == 45)
  #expect(recovered[90].startSeconds == 45)
  #expect(recovered.last?.endSeconds == 50)
  #expect(recovered.last?.isEstimated == true)
  #expect(recovered[89].isEstimated == nil)
}

@Test func mfaRecoveryRejectsLargeOrUnanchoredGapsAndIncompleteInteriorWords() {
  let text = MFAAlignmentText(transcript: (0..<20).map { "word\($0)" }.joined(separator: " "))
  let good: [Range<Int>?] = (0..<18).map { ($0 * 50)..<($0 * 50 + 50) } + [nil, nil]
  #expect(throws: STTError.self) {
    try text.wordTimings(spans: good, duration: 20, allowsPartial: true)
  }
  #expect(throws: STTError.self) {
    try text.wordTimings(spans: good, duration: 10, allowsPartial: false)
  }
  let tooMany: [Range<Int>?] = (0..<17).map { ($0 * 50)..<($0 * 50 + 50) } + [nil, nil, nil]
  #expect(throws: STTError.self) {
    try text.wordTimings(spans: tooMany, duration: 9, allowsPartial: true)
  }
  var interior = good
  interior[17] = nil
  interior[19] = 950..<1000
  #expect(throws: STTError.self) {
    try text.wordTimings(spans: interior, duration: 10, allowsPartial: true)
  }
}

@Test func mfaRecoveryCountsDisplayWordsInsteadOfExpandedNumbers() throws {
  let text = MFAAlignmentText(transcript: "one two three four five six seven eight nine 21")
  let spans: [Range<Int>?] = (0..<9).map { ($0 * 100)..<($0 * 100 + 100) } + [nil, nil]
  let words = try text.wordTimings(spans: spans, duration: 10, allowsPartial: true)
  #expect(words.last?.text == "21")
  #expect(words.last?.startSeconds == 9)
  #expect(words.last?.endSeconds == 10)
}

@Test func longAlignmentWindowsKeepEveryWordAndBoundAudio() throws {
  let words = (0..<100).map {
    STTWordTiming(
      text: "word\($0)", startSeconds: Double($0) * 2,
      endSeconds: Double($0) * 2 + 0.4)
  }
  let windows = try STTAlignmentWindow.make(
    words: words, sampleCount: 200 * 16000, maximumSeconds: 60)
  #expect(windows.count == 4)
  #expect(
    windows.allSatisfy {
      $0.samples.count <= 60 * 16000 && $0.samples.lowerBound >= 0
        && $0.samples.upperBound <= 200 * 16000
    })
  #expect(windows.map(\.text).joined(separator: " ") == words.map(\.text).joined(separator: " "))
  #expect(windows.first?.samples.lowerBound == 0)
}

@Test func invalidCoarseAlignmentBoundsFailBeforeInference() {
  #expect(throws: STTError.self) {
    try STTAlignmentWindow.make(words: [], sampleCount: 100 * 16000, maximumSeconds: 60)
  }
  #expect(throws: STTError.self) {
    try STTAlignmentWindow.make(
      words: [.init(text: "bad", startSeconds: .nan, endSeconds: 2)], sampleCount: 100 * 16000,
      maximumSeconds: 60)
  }
  #expect(throws: STTError.self) {
    try STTAlignmentWindow.make(
      words: [.init(text: "huge", startSeconds: 0, endSeconds: 70)], sampleCount: 100 * 16000,
      maximumSeconds: 60)
  }
}

private actor BoundedTestAligner: STTForcedAligning {
  nonisolated let maximumAudioSeconds = 3.0
  var calls: [(Int, String)] = []
  func prepare() {}
  func unload() {}
  func wordTimings(pcm: STTMono16kPCM, transcript: String, language: GladeLanguage) -> [STTWordTiming] {
    calls.append((pcm.count, transcript))
    return transcript.split(separator: " ").map {
      .init(text: String($0), startSeconds: 0.25, endSeconds: 0.5)
    }
  }
}

@Test func boundedAlignmentRestoresSegmentRelativeOffsets() async throws {
  let aligner = BoundedTestAligner()
  let native = [
    STTWordTiming(text: "First!", startSeconds: 1, endSeconds: 1.2),
    STTWordTiming(text: "Last.", startSeconds: 8, endSeconds: 8.2),
  ]
  let words = try await aligner.boundedWordTimings(
    pcm: try STTMono16kPCM(samples: [Float](repeating: 0, count: 10 * 16000)),
    transcript: "First! Last.", native: native, language: .english)
  #expect(words.map(\.text) == ["First!", "Last."])
  #expect(words[0].startSeconds == 0.75)
  #expect(words[1].startSeconds == 7.75)
  #expect(await aligner.calls.count == 2)
  #expect(await aligner.calls.allSatisfy { $0.0 <= 3 * 16000 })
}

@Test func liveAlignmentUsesNewAudioRefinesSmallTailAndRetainsEarlierWords() async throws {
  let fake = BoundedTestAligner()
  let live = try STTLiveWordAligner(aligner: fake, windowSeconds: 3)
  let native = (0..<4).map {
    STTWordTiming(
      text: "Word\($0)", startSeconds: Double($0) * 0.2,
      endSeconds: Double($0) * 0.2 + 0.1)
  }
  try await live.append(pcm: try STTMono16kPCM(samples: [Float](repeating: 0, count: 16000)))
  let first = try await live.align(words: native)
  let unchanged = try await live.align(words: native)
  #expect(unchanged.map(\.startSeconds) == first.map(\.startSeconds))
  #expect(await fake.calls.count == 1)
  try await live.append(pcm: try STTMono16kPCM(samples: [Float](repeating: 0, count: 16000)))
  let extended = native + [.init(text: "Last.", startSeconds: 1.2, endSeconds: 1.5)]
  let second = try await live.align(words: extended)
  #expect(second.prefix(2).map(\.startSeconds) == first.prefix(2).map(\.startSeconds))
  #expect(second.map(\.text) == extended.map(\.text))
  #expect(await fake.calls.count == 2)
  #expect(await fake.calls.allSatisfy { $0.0 <= 3 * 16000 })
  try await live.unload()
}
@Test func mfaPrefixDoesNotInventTheUnspokenRemainder() throws {
  let text = MFAAlignmentText(transcript: "  Hello, world. The rest is not spoken.")
  let spans: [Range<Int>?] = [0..<10, 12..<40] + Array(repeating: nil, count: text.units.count - 2)
  let prefix = try text.verifiedPrefix(spans: spans, duration: 0.5)
  #expect(prefix.map(\.text) == ["Hello,", "world."])
  #expect(text.words[1].sourceEndUTF16 == 15)
  #expect(throws: (any Error).self) {
    try text.wordTimings(spans: spans, duration: 0.5, allowsPartial: true)
  }
}
