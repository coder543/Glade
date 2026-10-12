import Foundation
import Testing
@testable import Glade

private actor TimingLog {
    var updates: [TTSWordTimingUpdate] = []
    func append(_ update: TTSWordTimingUpdate) { updates.append(update) }
}
private actor TimingFixture: TTSPrefixAligning {
    enum Behavior: Sendable { case normal, fails, invalid }
    let behavior: Behavior
    var maximumAudioSeconds: Double { 2 }
    var largestWindow = 0, unloads = 0
    init(_ behavior: Behavior = .normal) { self.behavior = behavior }
    func unload() { unloads += 1 }
    func alignedPrefix(pcm: [Float], transcript: String, language: String) throws -> MFAAlignedPrefix {
        largestWindow = max(largestWindow, pcm.count)
        if behavior == .fails { throw TTSError.invalidRequest("Fixture cannot align") }
        let source = MFAAlignmentText(transcript: transcript).words
        let count = min(source.count, pcm.count/8000)
        let words = source.prefix(count).enumerated().map { index, word in
            STTWordTiming(text: word.text, startSeconds: Double(index)*0.5,
                endSeconds: behavior == .invalid ? .infinity : Double(index+1)*0.5)
        }
        return MFAAlignedPrefix(words: words, sourceEndUTF16: count == 0 ? 0 : source[count-1].sourceEndUTF16)
    }
}

private actor TimingSynthesisFixture: TTSSynthesizing, TTSIncrementalUnitBackend {
    func prepare() {}
    func unload() {}
    func synthesize(_ request: TTSRequest) -> TTSAudio { TTSAudio(pcm: Array(repeating: 0, count: 20000), sampleRate: 16000) }
    func streamUnit(_ request: TTSRequest, receive: @escaping @Sendable (TTSAudio) async throws -> Void) async throws {
        for _ in 0..<5 { try await receive(TTSAudio(pcm: Array(repeating: 0, count: 4000), sampleRate: 16000)) }
    }
}

struct TTSWordAlignmentTests {
    @Test func completionOrderRespectsExplicitSpokenText() async throws {
        let log = TimingLog()
        let options = try TTSWordAlignment(engine: TimingFixture(), interval: 1) { await log.append($0) }
        _ = try await TTSSynthesisSession(TimingSynthesisFixture()).offline([
            TTSRequest(.text("Hello [pause 1s] world."),spokenText:"Hello world.")
        ], delivery:.completionOrder,wordAlignment:options) { _ in }
        #expect(await log.updates.flatMap(\.words).map(\.text) == ["Hello","world."])
        #expect(await log.updates.last?.complete == true)
    }
    @Test func sessionUsesOriginalPhonemeTextAndOffsetsForTapToSeekAcrossRequests() async throws {
        let log = TimingLog()
        let options = try TTSWordAlignment(engine: TimingFixture(), interval: 1) { await log.append($0) }
        let buffer = try TTSPlaybackBuffer()
        let report = try await TTSSynthesisSession(TimingSynthesisFixture()).online([
            TTSRequest(.phonemes("həloʊ bʊk"), spokenText: "Hello book. "),
            TTSRequest(.text("Turn page."))
        ], buffer: buffer, wordAlignment: options) { _ in }
        let updates = await log.updates
        #expect(report.audioSeconds == 2.5)
        #expect(updates.filter(\.isFinal).allSatisfy { $0.complete })
        #expect(updates.filter { $0.order == [1] }.allSatisfy { $0.audioOffsetSeconds == 1.25 })
        let second = updates.filter { $0.order == [1] }.flatMap(\.words)
        #expect(second.map(\.text) == ["Turn", "page."])
        #expect(second.first?.sourceRangeUTF16 == 0..<4)
        #expect(second.first?.startSeconds == 0)
        #expect(await buffer.status.bufferedRange == 0..<2.5)
    }

    @Test func timingConsumerFailureStopsSynthesisAndReleasesAligner() async throws {
        let engine = TimingFixture()
        let options = try TTSWordAlignment(engine: engine, interval: 1) { _ in throw TTSError.invalidRequest("Consumer stopped") }
        let buffer = try TTSPlaybackBuffer()
        await #expect(throws: TTSError.self) {
            try await TTSSynthesisSession(TimingSynthesisFixture()).online([TTSRequest(.text("Two words."))],
                buffer: buffer, wordAlignment: options) { _ in }
        }
        #expect(await engine.unloads == 1)
        // PCM already acknowledged by the audio consumer remains accounted for.
        #expect(await buffer.status.bufferedRange.upperBound == 1)
    }
    @Test func incrementalWordsHaveExactUnicodeSourceRangesAndStableAudioPositions() async throws {
        let engine = TimingFixture(), log = TimingLog()
        let collector = TTSWordTimingCollector(try TTSWordAlignment(engine: engine, interval: 1) { await log.append($0) })
        let text = "🚀 Café, 42 words. Turn the next page now please."
        let source = MFAAlignmentText(transcript: text).words
        for _ in 0..<10 {
            try await collector.append(TTSAudio(pcm: Array(repeating: 0, count: 8000), sampleRate: 16000),
                order: [0], text: text, language: "English", offset: 12)
        }
        try await collector.endScope(); await collector.close()
        let updates = await log.updates, words = updates.flatMap(\.words)
        #expect(words.count == source.count)
        #expect(words.map(\.text) == source.map(\.text))
        for word in words {
            let range = NSRange(location: word.sourceRangeUTF16.lowerBound, length: word.sourceRangeUTF16.count)
            #expect((text as NSString).substring(with: range) == word.text)
            #expect(word.endSeconds > word.startSeconds)
        }
        #expect(zip(words, words.dropFirst()).allSatisfy { $0.endSeconds <= $1.startSeconds })
        #expect(Set(words.map(\.sourceRangeUTF16)).count == words.count)
        #expect(updates.allSatisfy { $0.audioOffsetSeconds == 12 })
        #expect(updates.last?.isFinal == true && updates.last?.complete == true)
        #expect(await engine.largestWindow <= 32000)
        #expect(await engine.unloads == 1)
    }

    @Test func completeWaveformIsAlignedWithBoundedWindows() async throws {
        let engine = TimingFixture(), log = TimingLog()
        let collector = TTSWordTimingCollector(try TTSWordAlignment(engine: engine, interval: 1) { await log.append($0) })
        let text = (0..<40).map { "word\($0)" }.joined(separator: " ")
        try await collector.append(TTSAudio(pcm: Array(repeating: 0, count: 20*16000), sampleRate: 16000),
            order: [2, 1], text: text, language: "en-US", offset: nil)
        try await collector.endScope(); await collector.close()
        #expect(await log.updates.flatMap(\.words).count == 40)
        #expect(await log.updates.last?.complete == true)
        #expect(await log.updates.allSatisfy { $0.order == [2, 1] && $0.audioOffsetSeconds == nil })
        #expect(await engine.largestWindow <= 32000)
    }

    @Test func requestTransitionResetsSourceCursorAndReportsPreviousCompletion() async throws {
        let log = TimingLog()
        let collector = TTSWordTimingCollector(try TTSWordAlignment(engine: TimingFixture(), interval: 1) { await log.append($0) })
        let audio = TTSAudio(pcm: Array(repeating: 0, count: 16000), sampleRate: 16000)
        try await collector.append(audio, order: [0], text: "First phrase.", language: "en", offset: 0)
        try await collector.append(audio, order: [1], text: "Next phrase.", language: "en", offset: 1)
        try await collector.endScope(); await collector.close()
        let updates = await log.updates
        #expect(updates.filter(\.isFinal).map(\.order) == [[0], [1]])
        #expect(updates.filter(\.isFinal).allSatisfy { $0.complete })
        #expect(updates.flatMap(\.words).map(\.text) == ["First", "phrase.", "Next", "phrase."])
        #expect(updates.filter { $0.order == [1] }.flatMap(\.words).first?.startSeconds == 0)
    }

    @Test(arguments: [TimingFixture.Behavior.fails, .invalid])
    fileprivate func failedAlignmentReportsUnavailableWithoutInventingWordTimes(_ behavior: TimingFixture.Behavior) async throws {
        let log = TimingLog()
        let collector = TTSWordTimingCollector(try TTSWordAlignment(engine: TimingFixture(behavior), interval: 1) { await log.append($0) })
        try await collector.append(TTSAudio(pcm: Array(repeating: 0, count: 4*16000), sampleRate: 16000),
            order: [0], text: "Some words.", language: "en", offset: 0)
        try await collector.endScope(); await collector.close()
        #expect(await log.updates.flatMap(\.words).isEmpty)
        #expect(await log.updates.last?.isFinal == true)
        #expect(await log.updates.last?.complete == false)
        #expect(await log.updates.last?.unavailableReason != nil)
    }

    @Test func missingSourceTextAndUnsupportedLanguageAreExplicit() async throws {
        for (text, language) in [(nil as String?, "en"), ("Bonjour", "fr")] {
            let log = TimingLog(), engine = TimingFixture()
            let collector = TTSWordTimingCollector(try TTSWordAlignment(engine: engine, interval: 1) { await log.append($0) })
            try await collector.append(TTSAudio(pcm: [0], sampleRate: 16000), order: [0], text: text, language: language, offset: 0)
            try await collector.endScope(); await collector.close()
            #expect(await engine.largestWindow == 0)
            #expect(await log.updates.last?.unavailableReason != nil)
        }
    }
}
