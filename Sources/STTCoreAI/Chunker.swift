import Foundation

public struct GraniteAudioChunk: Sendable {
    public let samples: [Float]
    public let startSample: Int64
}

/// Bounded, contiguous chunks. Prefer a quiet 400-ms window in the final
/// quarter of each chunk; keep the remainder for the next chunk, including
/// silence. No overlap, transcript deduplication, or dropped input samples.
public struct GraniteChunker: Sendable {
    private var pending: [Float] = []
    private var speech: [SpeechProbability] = []
    private let maximum: Int
    private let minimum: Int
    public private(set) var consumedSamples: Int64 = 0
    public var bufferedSamples: Int { pending.count }

    public init(maximumSeconds: Double = 60) throws {
        guard maximumSeconds.isFinite, maximumSeconds >= 0.1, maximumSeconds <= 60 else {
            throw GraniteError.invalidBundle("chunk capacity must be between 0.1 and 60 seconds")
        }
        maximum = Int(maximumSeconds * 16_000) / 320 * 320
        minimum = max(320, maximum * 3 / 4 / 320 * 320)
    }

    public mutating func append(_ samples: [Float]) { pending.append(contentsOf: samples) }

    public mutating func appendSpeech(_ probabilities: [SpeechProbability]) {
        speech.append(contentsOf: probabilities)
    }

    public mutating func next(final: Bool = false) -> GraniteAudioChunk? {
        guard !pending.isEmpty, final || pending.count > maximum else { return nil }
        let count: Int
        if final && pending.count <= maximum {
            count = pending.count
        } else {
            count = speechBoundary() ?? quietBoundary()
        }
        let result = GraniteAudioChunk(samples: Array(pending.prefix(count)), startSample: consumedSamples)
        pending.removeFirst(count)
        consumedSamples += Int64(count)
        speech.removeAll { $0.startSample + Int64($0.sampleCount) <= consumedSamples - 3200 }
        return result
    }

    private func speechBoundary() -> Int? {
        // Prefer 400 ms of confidently non-speech. Noise power does not enter
        // this score. If continuous speech reaches the cap, use the quiet cut.
        guard !speech.isEmpty else { return nil }
        var best: Int?, lowest: Double = 0.35
        for center in stride(from: maximum, through: minimum, by: -320) {
            let start = consumedSamples + Int64(center - 3200), end = start + 6400
            var total = 0, score = 0.0
            for frame in speech {
                let overlap = max(0, min(end, frame.startSample + Int64(frame.sampleCount)) - max(start, frame.startSample))
                total += Int(overlap); score += Double(overlap) * Double(frame.probability)
            }
            if total == 6400, score / 6400 < lowest { lowest = score / 6400; best = center }
        }
        return best
    }

    private func quietBoundary() -> Int {
        let step = 320, radius = 10 // 20-ms frames; 400-ms analysis window.
        let frames = maximum / step
        guard frames >= 2 * radius else { return maximum }
        let analysisFrames = min(pending.count / step, frames + radius)
        var power = [Double](repeating: 0, count: analysisFrames + 1)
        for frame in 0..<analysisFrames {
            var sum = 0.0
            for sample in pending[(frame * step)..<((frame + 1) * step)] {
                sum += Double(sample) * Double(sample)
            }
            power[frame + 1] = power[frame] + sum
        }
        let last = min(frames, analysisFrames - radius)
        let first = min(last, max(radius, minimum / step))
        var best = maximum, lowest = Double.infinity
        for center in stride(from: last, through: first, by: -1) {
            let energy = power[center + radius] - power[center - radius]
            if energy < lowest { lowest = energy; best = center * step }
        }
        return best
    }
}
