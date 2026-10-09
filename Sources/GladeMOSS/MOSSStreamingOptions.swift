import Foundation
import Glade

public struct MOSSStreamingOptions: Sendable {
    public let codeFramesPerBlock: Int
    public let retainedAudioSeconds: Double
    public let reserveBeforeLimitPositions: Int
    public static let standard = try! MOSSStreamingOptions()

    public init(codeFramesPerBlock: Int = 16, retainedAudioSeconds: Double = 8,
                reserveBeforeLimitPositions: Int = 512) throws {
        guard (1...125).contains(codeFramesPerBlock), retainedAudioSeconds.isFinite,
              (0...60).contains(retainedAudioSeconds), (0...2000).contains(reserveBeforeLimitPositions) else {
            throw TTSError.invalidRequest("Invalid MOSS audio streaming options")
        }
        self.codeFramesPerBlock = codeFramesPerBlock
        self.retainedAudioSeconds = retainedAudioSeconds
        self.reserveBeforeLimitPositions = reserveBeforeLimitPositions
    }

    func retainedSamples(generatedPositions: Int, limit: Int) -> Int {
        let guardPositions = min(reserveBeforeLimitPositions, limit / 4)
        let additional = max(0, guardPositions - max(0, limit-generatedPositions))
        return Int(ceil(retainedAudioSeconds * 24000)) + additional * 1920
    }
}

/// Retains only one logical unit's waveform, bounded by its generation cap.
/// A recovery cut is never permitted to retract audio delivered to the client.
struct MOSSStreamingAudio {
    private(set) var pcm: [Float] = []
    private(set) var deliveredSamples = 0
    mutating func append(_ samples: [Float]) { pcm.append(contentsOf: samples) }
    func pending(keeping tail: Int) -> [Float] {
        let end = max(deliveredSamples, pcm.count-max(0, tail))
        return Array(pcm[deliveredSamples..<end])
    }
    mutating func commit(_ count: Int) { deliveredSamples += count }
    mutating func trim(to count: Int) throws {
        guard count >= deliveredSamples, count <= pcm.count else { throw MOSSError.streamingRecoveryUnavailable }
        pcm.removeSubrange(count...)
    }
}
