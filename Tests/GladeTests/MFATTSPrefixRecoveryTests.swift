import XCTest

@testable import Glade

final class MFATTSPrefixRecoveryTests: XCTestCase {
  func testRecoveryDoesNotBorrowTimingForUnspokenSentences() throws {
    let spoken = "One two three four five. "
    let text = spoken + "The last sentence was not actually spoken."
    let words = MFAAlignmentText(transcript: text).words
    let aligned = words.prefix(5).enumerated().map { index, word in
      (
        sourceEnd: word.sourceEndUTF16,
        word: STTWordTiming(
          text: word.text, startSeconds: Double(index), endSeconds: Double(index + 1))
      )
    }
    let cut = try XCTUnwrap(
      MFATTSPrefixRecovery.sentenceCut(transcript: text, aligned: aligned, audioSeconds: 8))
    XCTAssertEqual(cut.sourceEnd, spoken.utf16.count)
    XCTAssertEqual(cut.seconds, 5)
  }
  func testRecoveryRejectsSentenceTouchingTheIncompleteAudioEdge() {
    let text = "One two three four five."
    let aligned = MFAAlignmentText(transcript: text).words.enumerated().map { index, word in
      (
        sourceEnd: word.sourceEndUTF16,
        word: STTWordTiming(
          text: word.text, startSeconds: Double(index), endSeconds: Double(index + 1))
      )
    }
    XCTAssertNil(
      MFATTSPrefixRecovery.sentenceCut(transcript: text, aligned: aligned, audioSeconds: 5.1))
  }
  func testStreamingCutCannotCrossDeliveredAudio() {
    let text = "One two three four five. Six seven eight nine ten."
    let aligned = MFAAlignmentText(transcript: text).words.enumerated().map { index, word in
      (
        sourceEnd: word.sourceEndUTF16,
        word: STTWordTiming(
          text: word.text, startSeconds: Double(index), endSeconds: Double(index + 1))
      )
    }
    XCTAssertNil(
      MFATTSPrefixRecovery.sentenceCut(
        transcript: text, aligned: Array(aligned.prefix(8)),
        audioSeconds: 9, minimumAudioSeconds: 6))
    XCTAssertEqual(
      MFATTSPrefixRecovery.wordCut(
        aligned: Array(aligned.prefix(8)),
        audioSeconds: 9, minimumAudioSeconds: 6)?.seconds, 8)
    XCTAssertNil(
      MFATTSPrefixRecovery.wordCut(
        aligned: Array(aligned.prefix(8)),
        audioSeconds: 9, minimumAudioSeconds: 8.1))
  }
}
