import AVFoundation
import Foundation
import Testing
@testable import STTCoreAI

private actor BatchRuntime: STTBatchTranscribing {
    let maximumAudioSeconds: Double
    let maximumChunkSeconds: Double
    let recordingBatchSize: Int
    let recordingFixedChunks: Bool
    init(seconds: Double = 1, batch: Int = 3, fixed: Bool = false) {
        maximumAudioSeconds = seconds; maximumChunkSeconds = seconds
        recordingBatchSize = batch; recordingFixedChunks = fixed
    }
    var batchSizes: [Int] = []
    var sampleCount = 0
    var unloads = 0
    func prepare() {}
    func unload() { unloads += 1 }
    func transcribe(pcm: [Float]) throws -> GraniteTranscript {
        throw GraniteError.invalidBundle("expected batched path")
    }
    func transcribeBatch(pcm: [[Float]]) -> [GraniteTranscript] {
        batchSizes.append(pcm.count)
        return pcm.map {
            sampleCount += $0.count
            return GraniteTranscript(text: "chunk", audioSeconds: Double($0.count)/16000,
                wordTimings: [.init(text: "chunk", startSeconds: 0, endSeconds: min(0.04, Double($0.count)/16000))])
        }
    }
}

private actor BatchSegments {
    var values: [STTTranscriptSegment] = []
    func append(_ value: STTTranscriptSegment) { values.append(value) }
}

@Test func recordingBatchPreservesEverySampleAndFlushesTailInOrder() async throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString+".wav")
    defer { try? FileManager.default.removeItem(at: url) }
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
    let count = 16_000*8+713
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
    buffer.frameLength = AVAudioFrameCount(count)
    buffer.floatChannelData![0].initialize(repeating: 0.1, count: count)
    do { let file = try AVAudioFile(forWriting: url, settings: format.settings); try file.write(from: buffer) }
    let runtime = BatchRuntime(), segments = BatchSegments()
    let session = try STTRecordingTranscriber(runtime: runtime)
    try await session.transcribe(fileURL: url) { await segments.append($0) }
    let result = await segments.values
    #expect(await runtime.sampleCount == count)
    #expect(await runtime.unloads == 1)
    #expect(await runtime.batchSizes.allSatisfy { (1...3).contains($0) })
    #expect(await runtime.batchSizes.count > 1)
    var cursor: Int64 = 0
    for segment in result {
        #expect(segment.startSample == cursor)
        cursor += Int64(segment.sampleCount)
    }
    #expect(cursor == count)
}


@Test func recordingUsesFixedLongProfileWithLargeBoundedBatch() async throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString+".wav")
    defer { try? FileManager.default.removeItem(at: url) }
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
    let count = 300*16000+713
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
    buffer.frameLength = AVAudioFrameCount(count)
    buffer.floatChannelData![0].initialize(repeating: 0.1, count: count)
    do { let file = try AVAudioFile(forWriting: url, settings: format.settings); try file.write(from: buffer) }
    let runtime = BatchRuntime(seconds: 300, batch: 128, fixed: true)
    let segments = BatchSegments()
    try await STTRecordingTranscriber(runtime: runtime).transcribe(fileURL: url) { await segments.append($0) }
    let result = await segments.values
    #expect(result.map(\.sampleCount) == [300*16000, 713])
    #expect(result.map(\.startSample) == [0, 300*16000])
    #expect(result.allSatisfy { $0.wordTimings?.first?.startSeconds == 0 })
    #expect(result[1].startSeconds + result[1].wordTimings![0].endSeconds == 300.04)
    #expect(await runtime.sampleCount == count)
    #expect(await runtime.batchSizes == [2])
    #expect(await runtime.unloads == 1)
}
