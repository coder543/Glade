import Foundation
import Testing
@testable import STTCoreAI

@Test func ultraPlannerPreservesAllSamplesAcrossSourceBlocks() throws {
    var planner = try ParakeetUltraAudioPlanner(maximumSeconds: 30)
    let samples = (0..<(120*16000+10000)).map { Float($0) }
    planner.append(samples)
    var chunks: [GraniteAudioChunk] = []
    while let block = planner.nextBlock(final: true) {
        let frames = (block.count/160+7)/8
        chunks += planner.accept(block, probabilities: [Float](repeating: 1, count: frames))
    }
    chunks += planner.finish()
    #expect(chunks.map(\.samples).flatMap { $0 } == samples)
    #expect(chunks.allSatisfy { $0.samples.count <= 30*16000 })
    var cursor: Int64 = 0
    for chunk in chunks {
        #expect(chunk.startSample == cursor)
        cursor += Int64(chunk.samples.count)
    }
    #expect(cursor == Int64(samples.count))
}

@Test func ultraPlannerUsesLatestNativePauseWithoutDroppingSilence() throws {
    var planner = try ParakeetUltraAudioPlanner(maximumSeconds: 30)
    planner.append([Float](repeating: 0.2, count: 40*16000))
    let nextBlock = planner.nextBlock(final: true)
    let block = try #require(nextBlock)
    var probabilities = [Float](repeating: 1, count: 500)
    for i in 300..<325 { probabilities[i] = 0 } // 24–26 seconds.
    for i in 50..<75 { probabilities[i] = 0 } // An earlier usable pause.
    let chunks = planner.accept(block, probabilities: probabilities) + planner.finish()
    #expect(chunks.map(\.samples.count) == [25*16000, 15*16000])
    #expect(chunks.map(\.startSample) == [0,25*16000])
}

@Test func ultraPlannerBypassesSpeechHeadForOneShortRecording() throws {
    var planner = try ParakeetUltraAudioPlanner(maximumSeconds: 30)
    let samples = [Float](repeating: 0.4, count: 20*16000)
    planner.append(samples)
    let short = planner.finishShortRecording()
    let chunks = try #require(short)
    #expect(chunks.count == 1)
    #expect(chunks[0].samples == samples)
    let remainingBlock = planner.nextBlock(final: true)
    #expect(remainingBlock == nil)
    let remainingChunks = planner.finish()
    #expect(remainingChunks.isEmpty)
}

@Test func ultraSpeechRegionsMergeOnlySourcePolicyGaps() {
    let probabilities: [Float] = [1,1,0,1,1,0,0,1,1]
    let regions = ParakeetUltraAudioPlanner.speechRegions(probabilities, sampleCount: 9*1280)
    #expect(regions.map(\.start) == [0,7*1280])
    #expect(regions.map(\.end) == [5*1280,9*1280])
}
