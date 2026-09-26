import AVFoundation
import Foundation
import Testing
@testable import STTCoreAI

private actor StageFake: GraniteStagedTranscribing {
    let supportsStagedTranscription = true
    let maximumAudioSeconds = 60.0, maximumChunkSeconds = 1.0
    let capacity: Int
    let failEditing: Bool
    var stage: GraniteExecutionStage = .all
    var events: [String] = []
    var accepted: [[Float]] = []
    init(capacity: Int = 960_000, failEditing: Bool = false) { self.capacity = capacity; self.failEditing = failEditing }
    func prepare() { events.append("prepare.all") }
    func prepare(stage: GraniteExecutionStage) { self.stage = stage; events.append("prepare.\(stage.rawValue)") }
    func unload() { events.append("unload"); stage = .all }
    func transcribe(pcm: [Float]) -> GraniteTranscript {
        events.append("interleaved")
        return .init(text: "interleaved", audioSeconds: Double(pcm.count) / 16000)
    }
    func encodeChunk(pcm: [Float]) throws -> GraniteEncodedChunk {
        #expect(stage == .acoustic)
        guard pcm.count <= capacity else { throw GraniteError.editorCapacityExceeded(required: pcm.count, capacity: capacity) }
        events.append("encode"); accepted.append(pcm)
        return .init(audio: GraniteTileTensor(2048, pcm.count < 320 ? 0 : 1), draft: [accepted.count], sampleCount: pcm.count)
    }
    func editChunk(_ chunk: GraniteEncodedChunk) throws -> GraniteTranscript {
        #expect(stage == .editor)
        events.append("edit")
        if failEditing { throw GraniteError.nonfiniteOutput }
        return .init(text: "chunk \(chunk.draft[0])", draft: "draft", tokenIDs: chunk.draft, audioSeconds: Double(chunk.sampleCount) / 16000)
    }
}
private actor StageCollector {
    var segments: [STTTranscriptSegment] = []
    var progress: [Double] = []
    func append(_ segment: STTTranscriptSegment) { segments.append(segment) }
    func update(_ value: STTRecordingProgress) { progress.append(value.fractionCompleted) }
}
private func stageAudio(_ samples: [Float]) throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("stt-stages-\(UUID()).wav")
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)))
    buffer.frameLength = AVAudioFrameCount(samples.count)
    samples.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count) }
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: buffer)
    return url
}

@Test(arguments: [STTHandoffStorage.memory, .disk])
func stagedRecordingDefaultsPreserveAudioAndRetryBeforeEditing(storage: STTHandoffStorage) async throws {
    let samples = (0..<32_017).map { Float($0 % 17) / 17 }
    let url = try stageAudio(samples)
    defer { try? FileManager.default.removeItem(at: url) }
    let runtime = StageFake(capacity: 6000), collector = StageCollector()
    let recording = try STTRecordingTranscriber(runtime: runtime, handoffStorage: storage)
    try await recording.transcribe(fileURL: url, onProgress: { await collector.update($0) }) { await collector.append($0) }
    #expect(await runtime.accepted.flatMap { $0 } == samples)
    let events = await runtime.events
    #expect(!events.contains("prepare.all") && !events.contains("interleaved"))
    let switchIndex = try #require(events.firstIndex(of: "prepare.editor"))
    #expect(events[..<switchIndex].filter { $0 == "encode" }.count == events.filter { $0 == "encode" }.count)
    #expect(!events[switchIndex...].contains("encode"))
    #expect(events[switchIndex - 1] == "unload")
    #expect(events.last == "unload")
    let segments = await collector.segments
    var end: Int64 = 0
    for (index, segment) in segments.enumerated() {
        #expect(segment.startSample == end)
        #expect(segment.tokenIDs == [index + 1])
        #expect(segment.draft == "draft")
        end += Int64(segment.sampleCount)
    }
    #expect(end == samples.count)
    let progress = await collector.progress
    #expect(progress == progress.sorted())
    #expect(progress.last == 1)
}

@Test(arguments: [false, true])
func stagedRecordingUnloadsOnEditorOrCallbackFailure(callbackFailure: Bool) async throws {
    let url = try stageAudio([Float](repeating: 0, count: 16_017))
    defer { try? FileManager.default.removeItem(at: url) }
    let runtime = StageFake(failEditing: !callbackFailure)
    let recording = try STTRecordingTranscriber(runtime: runtime)
    do {
        try await recording.transcribe(fileURL: url) { _ in throw CancellationError() }
        Issue.record("expected failure")
    } catch {
        if callbackFailure { #expect(error is CancellationError) }
        else { #expect(error is GraniteError) }
    }
    #expect(await runtime.events.last == "unload")
}

@Test func stagedShortTailAndExplicitInterleavedPolicy() async throws {
    let url = try stageAudio([Float](repeating: 0.1, count: 100))
    defer { try? FileManager.default.removeItem(at: url) }
    let runtime = StageFake(), collector = StageCollector()
    try await STTRecordingTranscriber(runtime: runtime).transcribe(fileURL: url) { await collector.append($0) }
    #expect(await collector.segments.first?.sampleCount == 100)
    let alternate = StageFake()
    try await STTRecordingTranscriber(runtime: alternate, scheduling: .interleaved).transcribe(fileURL: url) { _ in }
    #expect(await alternate.events.contains("interleaved"))
    #expect(await !alternate.events.contains("prepare.acoustic"))
}
