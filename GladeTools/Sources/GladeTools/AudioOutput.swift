@preconcurrency import AVFoundation
import Foundation
import Glade

/// Append bounded PCM packets to a WAV, with a stable format for the entire run.
public actor AudioOutput {
    public nonisolated let url: URL
    private var file: AVAudioFile?
    private var rate: Int?
    private var channels: Int?
    private var samples = 0
    public init(url: URL) throws {
        guard !FileManager.default.fileExists(atPath: url.path) else { throw ToolError.invalid("Output file already exists: \(url.lastPathComponent)") }
        self.url = url
    }
    public func append(_ audio: TTSAudio) throws {
        try Task.checkCancellation()
        guard audio.sampleRate > 0, (1...2).contains(audio.channels), !audio.pcm.isEmpty,
              audio.pcm.count.isMultiple(of: audio.channels), audio.pcm.allSatisfy(\.isFinite),
              rate == nil || rate == audio.sampleRate, channels == nil || channels == audio.channels else {
            throw ToolError.invalid("Invalid or changing output audio format")
        }
        let format = AVAudioFormat(standardFormatWithSampleRate: Double(audio.sampleRate), channels: AVAudioChannelCount(audio.channels))!
        if file == nil {
            var settings = format.settings; settings[AVLinearPCMIsNonInterleaved] = false
            file = try AVAudioFile(forWriting:url,settings:settings); rate = audio.sampleRate; channels = audio.channels
        }
        // Large completed units must not allocate an additional full PCM copy.
        for first in stride(from: 0, to: audio.frameCount, by: 65536) {
            let count = min(65536, audio.frameCount-first)
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
            buffer.frameLength = buffer.frameCapacity
            for channel in 0..<audio.channels { for frame in 0..<count {
                buffer.floatChannelData![channel][frame] = audio.pcm[(first+frame)*audio.channels+channel]
            } }
            try file!.write(from: buffer)
        }
        samples += audio.frameCount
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
