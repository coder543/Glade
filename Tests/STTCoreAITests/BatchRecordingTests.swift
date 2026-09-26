import AVFoundation
import Foundation
import Testing
@testable import STTCoreAI

private actor BatchRuntime: STTBatchTranscribing {
    let maximumAudioSeconds = 1.0
    let maximumChunkSeconds = 1.0
    let recordingBatchSize = 3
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
            return GraniteTranscript(text: "chunk", audioSeconds: Double($0.count)/16000)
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
