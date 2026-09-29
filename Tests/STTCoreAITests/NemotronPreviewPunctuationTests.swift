#if canImport(CoreAI)
import Foundation
import Testing
@testable import STTCoreAI

struct NemotronPreviewPunctuationTests {
    private let pieces = ["▁Are", "▁we", "▁ready", "?", ".", ",", "▁now", "!", "▁can", "'", "t",
                          "▁re", "-", "enter", "▁3", "14", "▁12", ":", "30", "▁U", "S", "▁next"]

    private func update(_ ids: [Int], timed: Bool = false, frames: [Int]? = nil) throws -> NemotronStreamingUpdate {
        let frames = frames ?? Array(ids.indices)
        let decoded = ids.map { Array(pieces[$0].replacingOccurrences(of: "▁", with: " ").utf8) }
        let words = timed ? try STTWordAlignment.words(pieces: decoded,
            timings: STTWordAlignment.tokens(ids: ids, starts: frames, ends: frames.map { $0+1 },
                frameSeconds: 0.08, audioSeconds: 20)) : nil
        return .init(text: ids.map { pieces[$0] }.joined().replacingOccurrences(of: "▁", with: " ").trimmingCharacters(in: .whitespaces),
                     tokenIDs: ids, tokenFrames: frames, samplesReceived: 320000, encoderUpdates: 1, wordTimings: words)
    }

    @Test func punctuationDoesNotBlinkAcrossRepeatedSilentQualityUpdates() throws {
        let policy = NemotronPreviewPunctuation(pieces: pieces)
        let quality = try update([0,1,2])
        for mark in [3,4,7] {
            let preview = try update([0,1,2,mark])
            for _ in 0..<4 {
                // Alternate the speculative and authoritative snapshots exactly
                // as a quiet live stream does. No animation is involved.
                let shown = try policy.display(preview: preview, quality: quality)
                #expect(shown.text == quality.text)
                #expect(shown.tokenIDs == quality.tokenIDs)
                #expect(shown.tokenFrames == quality.tokenFrames)
                #expect(preview.tokenIDs.last == mark) // Decoder output is untouched.
            }
        }
        let confirmed = try update([0,1,2,3], timed: true)
        let shown = try policy.display(preview: confirmed, quality: confirmed)
        #expect(shown.text == "Are we ready?")
        #expect(shown.tokenIDs == confirmed.tokenIDs)
        #expect(shown.wordTimings == confirmed.wordTimings)
    }

    @Test func confirmedPunctuationAndSpeculativeWordsStayVisible() throws {
        let policy = NemotronPreviewPunctuation(pieces: pieces)
        let quality = try update([0,1,2,5], timed: true)
        let preview = try update([0,1,2,5,6,3], timed: true, frames: [0,1,2,3,10,18])
        let shown = try policy.display(preview: preview, quality: quality)
        #expect(shown.text == "Are we ready, now")
        #expect(shown.tokenIDs == [0,1,2,5,6])
        #expect(shown.tokenFrames == [0,1,2,3,10])
        #expect(shown.wordTimings?.map(\.text) == ["Are", "we", "ready,", "now"])
        #expect(shown.wordTimings?.last?.startSeconds == 0.8)
        #expect(shown.wordTimings?.last?.endSeconds == 0.88)
        #expect(shown.samplesReceived == preview.samplesReceived)
        #expect(shown.encoderUpdates == preview.encoderUpdates)
    }

    @Test func punctuationCannotReappearBehindANewSpeculativeWord() throws {
        let policy = NemotronPreviewPunctuation(pieces: pieces)
        let quality = try update([0,1])
        let shown = try policy.display(preview: update([0,1,2,3,6,7]), quality: quality)
        #expect(shown.text == "Are we ready now")
        #expect(shown.tokenIDs == [0,1,2,6])
        #expect(shown.wordTimings == nil)
    }

    @Test func lexicalApostrophesHyphensNumbersAndInteriorDotsArePreserved() throws {
        let policy = NemotronPreviewPunctuation(pieces: pieces)
        let quality = try update([])
        let preview = try update([8,9,10,11,12,13,14,4,15,16,17,18,19,4,20,4,21,3])
        let shown = try policy.display(preview: preview, quality: quality)
        #expect(shown.text == "can't re-enter 3.14 12:30 U.S next")
        #expect(shown.tokenIDs == [8,9,10,11,12,13,14,4,15,16,17,18,19,4,20,21])
    }

    @Test func visiblePrefixMustComeFromQuality() throws {
        let policy = NemotronPreviewPunctuation(pieces: pieces)
        #expect(throws: GraniteError.self) {
            try policy.display(preview: update([0,2,3]), quality: update([0,1]))
        }
    }
}
#endif
