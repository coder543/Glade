import Testing
@testable import GladeMOSS

struct MOSSStreamingTests {
    @Test func fullBufferDrainsAdmittedWorkButDoesNotAdmitFutureUnits() {
        #expect(!MOSSOnlineAdmission.permits(canAdmit: false, earliest: [0], outstanding: [[0], [1]]))
        #expect(!MOSSOnlineAdmission.permits(canAdmit: false, earliest: [2], outstanding: []))
        #expect(MOSSOnlineAdmission.permits(canAdmit: true, earliest: [2], outstanding: []))
    }
    @Test func recoveryGapIsCompletedBeforeAlreadyAdmittedLaterAudioCanBeBuffered() {
        #expect(MOSSOnlineAdmission.permits(canAdmit: false, earliest: [0, 1], outstanding: [[1]]))
        #expect(!MOSSOnlineAdmission.permits(canAdmit: false, earliest: [0, 1], outstanding: [[0, 1], [1]]))
        #expect(MOSSOnlineAdmission.permits(canAdmit: false, earliest: [0, 1, 1], outstanding: [[0, 2], [1]]))
    }
    @Test func partialCodebooksAreNeverEmitted() throws {
        let start: Int32 = 151652
        var rows = [[start] + Array(repeating: Int32(1024), count: 32)]
        var delivered: [Int32] = [], firstFrame = 0
        for row in 1...35 {
            rows.append([151656] + (0..<32).map { book in
                let frame = row-1-book
                return frame >= 0 && frame < 4 ? Int32(frame*32+book) : 1024
            })
            let update = try MOSSCodeFrames.completed(rows: rows, audioStartToken: start, from: firstFrame)
            if row < 32 { #expect(update.codes.isEmpty) }
            firstFrame = update.nextFrame; delivered += update.codes
        }
        #expect(delivered == (0..<128).map(Int32.init))
        #expect(delivered == (try MOSSCodeFrames.completed(rows: rows, audioStartToken: start).codes))
    }

    @Test func recoveryCannotRetractCommittedAudio() throws {
        var audio = MOSSStreamingAudio()
        audio.append((0..<100).map(Float.init))
        let first = audio.pending(keeping: 20)
        #expect(first.count == 80); audio.commit(first.count)
        #expect(throws: MOSSError.self) { try audio.trim(to: 79) }
        try audio.trim(to: 90)
        #expect(audio.pending(keeping: 0) == (80..<90).map(Float.init))
        audio.commit(10)
        #expect(audio.pending(keeping: 0).isEmpty)
    }

    @Test func reserveGrowsNearTheCapWithoutReducingTheGenerationBudget() throws {
        let options = try MOSSStreamingOptions()
        #expect(options.retainedSamples(generatedPositions: 1000, limit: 5000) == 8*24000)
        #expect(options.retainedSamples(generatedPositions: 5000, limit: 5000) == 8*24000+512*1920)
        // Once the reserve begins growing, its growth matches new audio frames.
        let first = options.retainedSamples(generatedPositions: 4500, limit: 5000)
        let next = options.retainedSamples(generatedPositions: 4501, limit: 5000)
        #expect(next-first == 1920)
    }
}
