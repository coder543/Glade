import Foundation
import Testing

@testable import Glade

@Test func ctcAlignmentRetainsBlankSeparatedRepeatsAndRunEnds() throws {
  let ids = [0, 2, 2, 0, 2, 3, 3, 0]
  let aligned = GraniteCTC.alignedCollapse(ids, blank: 0)
  #expect(aligned.tokens == GraniteCTC.collapse(ids, blank: 0))
  #expect(aligned.tokens == [2, 2, 3])
  #expect(aligned.starts == [1, 4, 5])
  #expect(aligned.ends == [3, 5, 7])
  let times = try STTWordAlignment.tokens(
    ids: aligned.tokens, starts: aligned.starts,
    ends: aligned.ends, frameSeconds: 0.08, audioSeconds: 0.51)
  #expect(times[0].startSeconds == 0.08)
  #expect(times.last?.endSeconds == 0.51)
  #expect(GraniteCTC.alignedCollapse([0, 0], blank: 0).tokens.isEmpty)
}

@Test func wordTimingJoinsUTF8AcrossTokensAndPreservesPunctuation() throws {
  let pieces: [[UInt8]] = [[32, 104, 0xC3], [0xA9, 108, 108, 111], Array(", world!".utf8)]
  let tokens = try STTWordAlignment.tokens(
    ids: [1, 2, 3], starts: [2, 3, 7], ends: [3, 5, 8],
    frameSeconds: 0.08, audioSeconds: 1)
  let words = try #require(try STTWordAlignment.words(pieces: pieces, timings: tokens))
  #expect(words.map(\.text) == ["héllo,", "world!"])
  #expect(words[0].startSeconds == 0.16)
  #expect(words[0].endSeconds == 0.64)
  #expect(words[1].startSeconds == 0.56)
  #expect(try STTWordAlignment.words(pieces: [[0xC3]], timings: [tokens[0]]) == nil)
}

@Test func tdtPunctuationDoesNotStretchWordsAcrossSilence() throws {
  let tokens = try STTWordAlignment.tokens(
    ids: [1, 2, 3], starts: [2, 14, 20], ends: [5, 15, 20],
    frameSeconds: 0.08, audioSeconds: 2)
  let words = try #require(
    try STTWordAlignment.words(
      pieces: [Array(" hello".utf8), Array(",".utf8), Array(" world".utf8)],
      timings: tokens, refineTDTPunctuation: true))
  #expect(words[0].text == "hello,")
  #expect(words[0].endSeconds == 0.4)
  // Retain a zero-duration TDT decision instead of shifting the following word.
  #expect(words[1].startSeconds == words[1].endSeconds)
  #expect(tokens[1].startSeconds > words[0].endSeconds)
}

@Test func segmentJSONRetainsRelativeTimingAndAbsenceOfAlignment() throws {
  let word = STTWordTiming(text: "moon", startSeconds: 1.2, endSeconds: 1.52, isEstimated: true)
  let token = STTTokenTiming(tokenID: 7, startSeconds: 1.2, endSeconds: 1.52)
  let segment = STTTranscriptSegment(
    text: "moon", startSample: 300 * 16000, sampleCount: 30 * 16000,
    tokenIDs: [7], wordTimings: [word], tokenTimings: [token])
  let copy = try JSONDecoder().decode(
    STTTranscriptSegment.self, from: JSONEncoder().encode(segment))
  #expect(copy.wordTimings == [word])
  #expect(word.shifted(by: 300).isEstimated == true)
  #expect(copy.tokenTimings == [token])
  #expect(copy.startSeconds + copy.wordTimings![0].startSeconds == 301.2)
  #expect(GraniteTranscript(text: "no alignment", audioSeconds: 3).wordTimings == nil)
}
