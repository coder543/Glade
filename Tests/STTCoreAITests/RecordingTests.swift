import AVFoundation
import Foundation
import Testing
@testable import STTCoreAI

@Test func speechProbabilityBeatsNoiseEnergyWithoutDiscardingAudio() throws {
    // Quiet speech at 50s and noisy non-speech at 55s. The latter is the cut.
    var samples = [Float](repeating: 0.2, count: 65 * 16_000)
    for i in (49 * 16_000)..<(52 * 16_000) { samples[i] = 0.001 }
    var chunker = try GraniteChunker()
    chunker.append(samples)
    chunker.appendSpeech(stride(from: 0, to: samples.count, by: 512).map { start in
        SpeechProbability(startSample: Int64(start), probability: (54 * 16_000..<56 * 16_000).contains(start) ? 0.01 : 0.95)
    })
    let firstValue = chunker.next()
    let first = try #require(firstValue)
    #expect((54 * 16_000..<56 * 16_000).contains(first.samples.count))
    let tailValue = chunker.next(final: true)
    let tail = try #require(tailValue)
    #expect(first.samples + tail.samples == samples)
}

@Test func resamplingIsIndependentOfReadWindowAndDrainsEOF() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("stt-audio-\(UUID()).wav")
    defer { try? FileManager.default.removeItem(at: url) }
    let rate = 44_100.0, frames = 44_100 * 3 + 317
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
    buffer.frameLength = AVAudioFrameCount(frames)
    for i in 0..<frames {
        buffer.floatChannelData![0][i] = sin(Float(i) * 0.04) * 0.3
        buffer.floatChannelData![1][i] = cos(Float(i) * 0.01) * 0.2
    }
    do { let file = try AVAudioFile(forWriting: url, settings: format.settings); try file.write(from: buffer) }
    func read(_ seconds: Double) throws -> [Float] {
        let reader = try STTAudioFileReader(url: url)
        var result: [Float] = []
        while let samples = try reader.read(seconds: seconds) { result += samples }
        return result
    }
    let small = try read(0.127), large = try read(15)
    #expect(small.count == large.count)
    #expect(abs(Double(small.count) - Double(frames) * 16_000 / rate) <= 2)
    #expect(zip(small, large).allSatisfy { abs($0 - $1) < 0.000001 })
}

@Test func recordingFailureUnloadsBothRuntimes() async throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("stt-failure-\(UUID()).wav")
    defer { try? FileManager.default.removeItem(at: url) }
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1600))
    buffer.frameLength = 1600
    buffer.floatChannelData![0].initialize(repeating: 0, count: 1600)
    do { let file = try AVAudioFile(forWriting: url, settings: format.settings); try file.write(from: buffer) }
    let runtime = FailingRuntime(), vad = FakeVAD()
    let session = try STTRecordingTranscriber(runtime: runtime, vad: vad)
    await #expect(throws: GraniteError.self) { try await session.transcribe(fileURL: url) { _ in } }
    #expect(await runtime.unloads == 1)
    #expect(await vad.unloads == 1)
}

private actor FailingRuntime: GraniteTranscribing {
    let maximumAudioSeconds = 120.0, maximumChunkSeconds = 60.0
    var unloads = 0
    func prepare() {}
    func unload() { unloads += 1 }
    func transcribe(pcm: [Float]) throws -> GraniteTranscript { throw GraniteError.nonfiniteOutput }
}
private actor FakeVAD: VoiceActivityDetecting {
    var unloads = 0
    func prepare() {}
    func reset() {}
    func unload() { unloads += 1 }
    func analyze(_ samples: [Float], final: Bool) -> [SpeechProbability] { [] }
}
