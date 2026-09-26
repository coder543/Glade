import Foundation

/// TurboCTC uses static + delta log-mels and stacks pairs of frames. Its final
/// partial pair is padded, unlike Granite 4.1's floor-to-pair frontend.
public struct TurboCTCFeatures: Sendable {
    private let spectral = GraniteFeatures()
    public init() {}

    /// Time-major [frames, 320]. Inputs shorter than one output CTC frame
    /// produce no features; both stride-2 blocks would discard those frames.
    public func extract(_ pcm: [Float]) throws -> [Float] {
        guard pcm.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        let frameCount = 2 * ((pcm.count / 160 + 1) / 2)
        guard frameCount >= 8 else { return [] }
        let needed = (frameCount - 1) * 160 + 1
        var samples = pcm
        if samples.count < needed { samples += Array(repeating: 0, count: needed - samples.count) }
        let mel = try spectral.logMel(samples, frameCount: frameCount, matrixBatch: 64)
        var features = [Float](repeating: 0, count: frameCount * 160)
        for frame in 0..<frameCount {
            let previous = max(0, frame - 1), next = min(frameCount - 1, frame + 1)
            for channel in 0..<80 {
                features[frame * 160 + channel] = mel[frame * 80 + channel]
                features[frame * 160 + 80 + channel] = (mel[next * 80 + channel] - mel[previous * 80 + channel]) * 0.5
            }
        }
        return features
    }
}
