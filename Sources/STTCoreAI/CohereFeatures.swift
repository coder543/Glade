import Foundation

/// Cohere uses the same deterministic Slaney frontend math as Parakeet, with
/// per-utterance seeded 1e-5 dither before preemphasis. Preserve that difference.
public struct CohereFeatures: Sendable {
    private let frontend: ParakeetFeatures
    public init(directory: URL) throws { frontend = try ParakeetFeatures(directory: directory) }
    public func extract(_ pcm: [Float]) throws -> [Float] {
        guard pcm.count >= 320, pcm.allSatisfy(\.isFinite) else {
            throw GraniteError.invalidBundle("Cohere requires at least 20 ms of finite audio")
        }
        let noise = Self.normal(count: pcm.count)
        var audio = pcm
        for i in audio.indices { audio[i] += 1e-5 * noise[i] }
        return try frontend.extract(audio)
    }

    /// MT19937 plus the CPU Torch contiguous-float Box-Muller convention.
    /// The final partial block is redrawn, as in upstream normal_fill.
    static func normal(count: Int) -> [Float] {
        precondition(count >= 16)
        var rng = MT19937(seed: UInt32(truncatingIfNeeded: count))
        var result = (0..<count).map { _ in Float(rng.next() & 0x00ffffff) / 16777216 }
        func transform(_ offset: Int) {
            for j in 0..<8 {
                let radius = sqrtf(-2 * logf(1-result[offset+j]))
                let angle = Float(2 * Double.pi * Double(result[offset+j+8]))
                result[offset+j] = radius * cosf(angle)
                result[offset+j+8] = radius * sinf(angle)
            }
        }
        for i in stride(from: 0, through: count-16, by: 16) { transform(i) }
        if count % 16 != 0 {
            for i in (count-16)..<count { result[i] = Float(rng.next() & 0x00ffffff) / 16777216 }
            transform(count-16)
        }
        return result
    }
}

private struct MT19937 {
    var state = [UInt32](repeating: 0, count: 624)
    var index = 624
    init(seed: UInt32) {
        state[0] = seed
        for i in 1..<624 { state[i] = 1812433253 &* (state[i-1] ^ (state[i-1] >> 30)) &+ UInt32(i) }
    }
    mutating func next() -> UInt32 {
        if index == 624 {
            for i in 0..<624 {
                let bits = (state[i] & 0x80000000) | (state[(i+1)%624] & 0x7fffffff)
                state[i] = state[(i+397)%624] ^ (bits >> 1) ^ (bits & 1 == 0 ? 0 : 0x9908b0df)
            }
            index = 0
        }
        var y = state[index]; index += 1
        y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680
        y ^= (y << 15) & 0xefc60000; y ^= y >> 18
        return y
    }
}
