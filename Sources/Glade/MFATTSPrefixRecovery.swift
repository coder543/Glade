@preconcurrency import AVFoundation
import Foundation

public struct TTSPreservedPrefix: Sendable {
    public let audio: TTSAudio
    public let sourceEndUTF16: Int
    public let alignmentSeconds: Double
}

/// Optional recovery for an interrupted English TTS generation. The acoustic
/// decoder may stop anywhere in the transcript; unspoken words are never timed
/// by interpolation. Only a completed sentence with trailing audio is retained.
public actor MFATTSPrefixRecovery {
    private let aligner: MFAForcedAligner
    public init(bundle: MFAForcedAlignerBundle) { aligner = MFAForcedAligner(bundle: bundle) }
    public func unload() async { await aligner.unload() }

    public func recover(audio: TTSAudio, transcript: String, minimumAudioSeconds: Double = 0,
                        allowsWordBoundary: Bool = false) async throws -> TTSPreservedPrefix? {
        guard audio.audioSeconds >= 5, (8000...192000).contains(audio.sampleRate),
              (1...2).contains(audio.channels), audio.pcm.count.isMultiple(of:audio.channels),
              audio.pcm.allSatisfy(\.isFinite), minimumAudioSeconds.isFinite,
              minimumAudioSeconds >= 0 else { return nil }
        let start = ProcessInfo.processInfo.systemUptime
        let converter = STTAudioBufferConverter()
        let format = AVAudioFormat(standardFormatWithSampleRate: Double(audio.sampleRate), channels: 1)!
        var pcm: [Float] = []
        for first in stride(from: 0, to: audio.frameCount, by: 65536) {
            try Task.checkCancellation()
            let count = min(65536, audio.frameCount-first)
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
            buffer.frameLength = buffer.frameCapacity
            for frame in 0..<count {
                var value:Float = 0
                for channel in 0..<audio.channels { value += audio.pcm[(first+frame)*audio.channels+channel] }
                buffer.floatChannelData![0][frame] = value/Float(audio.channels)
            }
            pcm.append(contentsOf: try converter.convert(buffer))
        }
        pcm.append(contentsOf: try converter.finish())
        let source = transcript as NSString
        var cursor = 0, frame = 0
        var aligned: [(sourceEnd: Int, word: STTWordTiming)] = []
        let window = Int(await aligner.maximumAudioSeconds * 16000)
        while frame < pcm.count - 1600, cursor < source.length {
            try Task.checkCancellation()
            let text = source.substring(from: cursor)
            let prefix: MFAAlignedPrefix
            do { prefix = try await aligner.alignedPrefix(pcm: Array(pcm[frame..<min(pcm.count,frame+window)]), transcript: text) }
            catch is CancellationError { throw CancellationError() }
            catch {
                // A short trailing fragment may not complete a phone or word.
                // Previously verified words still establish a safe earlier cut.
                if aligned.isEmpty { throw error }
                break
            }
            guard let last = prefix.words.last, last.endSeconds >= 0.1, prefix.sourceEndUTF16 > 0 else { break }
            let mapped = MFAAlignmentText(transcript: text)
            for (index, word) in prefix.words.enumerated() {
                aligned.append((cursor+mapped.words[index].sourceEndUTF16,
                    STTWordTiming(text: word.text, startSeconds: Double(frame)/16000+word.startSeconds,
                                  endSeconds: Double(frame)/16000+word.endSeconds)))
            }
            cursor += prefix.sourceEndUTF16
            frame += Int((last.endSeconds * 16000).rounded())
        }
        let sentence = Self.sentenceCut(transcript: transcript, aligned: aligned, audioSeconds: audio.audioSeconds,
                                        minimumAudioSeconds: minimumAudioSeconds)
        let word = allowsWordBoundary ? Self.wordCut(aligned: aligned, audioSeconds: audio.audioSeconds,
                                                     minimumAudioSeconds: minimumAudioSeconds) : nil
        guard let cut = sentence ?? word else { return nil }
        let count = min(audio.frameCount, Int((cut.seconds * Double(audio.sampleRate)).rounded())) * audio.channels
        return TTSPreservedPrefix(audio: TTSAudio(pcm: Array(audio.pcm.prefix(count)), sampleRate: audio.sampleRate,channels:audio.channels),
            sourceEndUTF16: cut.sourceEnd, alignmentSeconds: ProcessInfo.processInfo.systemUptime-start)
    }

    nonisolated static func sentenceCut(transcript: String, aligned: [(sourceEnd: Int, word: STTWordTiming)],
                            audioSeconds: Double, minimumAudioSeconds: Double = 0) -> (sourceEnd: Int, seconds: Double)? {
        let source = transcript as NSString
        let expression = try! NSRegularExpression(pattern: #"[.!?]["'”’)]*(?:\s+|$)"#)
        for boundary in expression.matches(in: transcript, range: NSRange(location: 0, length: source.length)).reversed() {
            let end = NSMaxRange(boundary.range)
            guard let index = aligned.lastIndex(where: { $0.sourceEnd <= end }), index >= 4 else { continue }
            let word = aligned[index]
            // The punctuation must belong to the last fully aligned word. A
            // later unspoken sentence cannot borrow an earlier word's timestamp.
            guard source.substring(with: NSRange(location: word.sourceEnd, length: end-word.sourceEnd))
                    .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  word.word.endSeconds >= max(5, minimumAudioSeconds), word.word.endSeconds <= audioSeconds-0.25,
                  aligned[...index].allSatisfy({ $0.word.endSeconds > $0.word.startSeconds }) else { continue }
            let nextStart = index+1 < aligned.count ? aligned[index+1].word.startSeconds : word.word.endSeconds
            let seconds = word.word.endSeconds + min(0.2, max(0, nextStart-word.word.endSeconds)/2)
            return (end, seconds)
        }
        return nil
    }

    nonisolated static func wordCut(aligned: [(sourceEnd: Int, word: STTWordTiming)], audioSeconds: Double,
                                    minimumAudioSeconds: Double) -> (sourceEnd: Int, seconds: Double)? {
        guard let index = aligned.indices.last(where: {
            $0 >= 4 && aligned[$0].word.endSeconds >= max(5, minimumAudioSeconds)
                && aligned[$0].word.endSeconds <= audioSeconds-0.25
        }), aligned[...index].allSatisfy({ $0.word.endSeconds > $0.word.startSeconds }) else { return nil }
        let item = aligned[index]
        let nextStart = index+1 < aligned.count ? aligned[index+1].word.startSeconds : item.word.endSeconds
        return (item.sourceEnd, item.word.endSeconds + min(0.2, max(0, nextStart-item.word.endSeconds)/2))
    }
}
