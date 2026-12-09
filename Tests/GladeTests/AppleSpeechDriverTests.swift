import Foundation
import Testing

#if canImport(Speech)
  import CoreMedia
  import Speech

@testable import Glade

@Suite struct AppleSpeechDriverTests {
  @Test func automaticLanguageIsRejectedBeforeTouchingSpeechFramework() async {
    // Automatic detection is meaningless for SpeechTranscriber, which
    // is constructed per locale; prepare must refuse it up front on
    // every platform (including where SpeechAnalyzer is unavailable).
    let live = AppleSpeechLiveTranscriber(language: .automatic)
    do {
      try await live.prepare()
      Issue.record("expected unsupportedLanguage")
    } catch STTError.unsupportedLanguage {
      // Expected.
    } catch {
      Issue.record("expected unsupportedLanguage, got \(error)")
    }

    let final = AppleSpeechTranscriber(language: .automatic)
    do {
      try await final.prepare()
      Issue.record("expected unsupportedLanguage")
    } catch STTError.unsupportedLanguage {
      // Expected.
    } catch {
      Issue.record("expected unsupportedLanguage, got \(error)")
    }
  }

  @Test func wordTimingsSplitUnrangedTextEvenly() {
    let words = AppleSpeechSessionCore.wordTimings(
      text: AttributedString("one two three"), start: 10, end: 13)
    #expect(words.map(\.text) == ["one", "two", "three"])
    #expect(words.allSatisfy { $0.isEstimated == true })
    #expect(abs((words.first?.startSeconds ?? -1) - 10) < 0.001)
    #expect(abs((words.last?.endSeconds ?? -1) - 13) < 0.001)
  }

  @Test func wordTimingsShiftAcousticRangesByResumeOffset() {
    var text = AttributedString("one two")
    let first = text.range(of: "one")!
    text[first].audioTimeRange = CMTimeRange(
      start: CMTime(seconds: 0.2, preferredTimescale: 1000),
      end: CMTime(seconds: 0.7, preferredTimescale: 1000))
    let second = text.range(of: "two")!
    text[second].audioTimeRange = CMTimeRange(
      start: CMTime(seconds: 0.8, preferredTimescale: 1000),
      end: CMTime(seconds: 1.3, preferredTimescale: 1000))
    let words = AppleSpeechSessionCore.wordTimings(
      text: text, start: 10.2, end: 11.3, rangeOffset: 10)
    #expect(words.map(\.text) == ["one", "two"])
    #expect(words.allSatisfy { $0.isEstimated == false })
    #expect(abs((words.first?.startSeconds ?? -1) - 10.2) < 0.001)
    #expect(abs((words.first?.endSeconds ?? -1) - 10.7) < 0.001)
    #expect(abs((words.last?.startSeconds ?? -1) - 10.8) < 0.001)
    #expect(abs((words.last?.endSeconds ?? -1) - 11.3) < 0.001)
  }

  @Test func wordTimingsRejectNonFiniteRanges() {
    #expect(
      AppleSpeechSessionCore.wordTimings(text: AttributedString("one"), start: .nan, end: 1)
        .isEmpty)
  }
}
#endif
