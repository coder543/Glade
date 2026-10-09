@preconcurrency import AVFoundation
import Foundation
import Glade

/// Append bounded PCM packets to a WAV, with a stable format for the entire run.
public actor AudioOutput {
    public nonisolated let url: URL
    private var file: AVAudioFile?
    private var rate: Int?
    private var samples = 0
    public init(url: URL) throws {
        guard !FileManager.default.fileExists(atPath: url.path) else { throw ToolError.invalid("Output file already exists: \(url.lastPathComponent)") }
        self.url = url
    }
    public func append(_ audio: TTSAudio) throws {
        try Task.checkCancellation()
        guard audio.sampleRate > 0, !audio.pcm.isEmpty, audio.pcm.allSatisfy(\.isFinite),
              rate == nil || rate == audio.sampleRate else { throw ToolError.invalid("Invalid or changing output audio format") }
        let format = AVAudioFormat(standardFormatWithSampleRate: Double(audio.sampleRate), channels: 1)!
        if file == nil { file = try AVAudioFile(forWriting: url, settings: format.settings); rate = audio.sampleRate }
        // Large completed units must not allocate an additional full PCM copy.
        for first in stride(from: 0, to: audio.pcm.count, by: 65536) {
            let count = min(65536, audio.pcm.count-first)
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
            buffer.frameLength = buffer.frameCapacity
            audio.pcm.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!+first, count: count) }
            try file!.write(from: buffer)
        }
        samples += audio.pcm.count
    }
    public var duration: Double { rate.map { Double(samples) / Double($0) } ?? 0 }
    public func finish() { file = nil }
    public func discard() throws { file = nil; if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) } }
}

public enum ToolText {
    public static func load(_ url: URL, maximumBytes: Int = 16 * 1024 * 1024) throws -> String {
        let count = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
        guard count <= maximumBytes else { throw ToolError.invalid("The text file is too large") }
        let data = try Data(contentsOf: url)
        guard let text = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .utf16),
              !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw ToolError.invalid("Choose a nonempty UTF-8 or UTF-16 text file") }
        return text
    }
    /// Explicit submissions make batching visible without splitting sentences
    /// arbitrarily; model-native planners still handle long paragraphs.
    public static func paragraphs(_ text: String) -> [String] {
        text.components(separatedBy: "\n\n").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
    }
}
