import Accelerate
import Foundation
import STTAccelerate

/// Kokoro's original harmonic source and 20-point Hann STFT/iSTFT. A batched
/// small DFT avoids a runtime dispatch for every five waveform samples.
struct KokoroSignal: Sendable {
    let sourceWeight: [Float]
    let sourceBias: Float
    private let basis: [Float]
    private let inverseBasis: [Float]
    private let window: [Float]

    init(cpu: KokoroCPU) throws {
        let weight = try cpu.tensor("decoder.generator.m_source.l_linear.weight", shape: [1, 9])
        let bias = try cpu.tensor("decoder.generator.m_source.l_linear.bias", shape: [1])
        self.init(sourceWeight: Array(cpu.weights[weight.offset..<weight.offset+9]), sourceBias: cpu.weights[bias.offset])
    }

    init(sourceWeight: [Float], sourceBias: Float) {
        precondition(sourceWeight.count == 9)
        self.sourceWeight = sourceWeight; self.sourceBias = sourceBias
        window = (0..<20).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / 20)) }
        var forward: [Float] = [], inverse: [Float] = []
        for component in 0..<22 {
            let k = component % 11
            for n in 0..<20 {
                let phase = 2 * Double.pi * Double(k*n) / 20
                forward.append(Float(component < 11 ? cos(phase) : -sin(phase)))
            }
        }
        for n in 0..<20 {
            for component in 0..<22 {
                let k = component % 11, factor = (k == 0 || k == 10) ? 1.0 : 2.0
                let phase = 2 * Double.pi * Double(k*n) / 20
                inverse.append(Float(factor * (component < 11 ? cos(phase) : -sin(phase)) / 20))
            }
        }
        basis = forward; inverseBasis = inverse
    }

    func harmonics(f0: [Float], seed: UInt64, gaussian: [Float]? = nil) throws -> [Float] {
        try spectrum(source(f0: f0, seed: seed, gaussian: gaussian))
    }

    func source(f0: [Float], seed: UInt64, gaussian: [Float]? = nil, compactNoise: Bool = false) throws -> [Float] {
        let sampleCount = f0.count * 300
        guard !f0.isEmpty, f0.allSatisfy(\.isFinite) else { throw KokoroError.nonfiniteOutput }
        var source = [Float](repeating: 0, count: sampleCount)
        let compact = compactNoise && gaussian == nil
        let noiseCount = sampleCount*(compact ? 1 : 9)
        let noise = gaussian ?? Self.gaussian(count: noiseCount, seed: seed)
        guard noise.count == noiseCount, noise.allSatisfy(\.isFinite) else { throw KokoroError.invalidBundle("source noise length or values are invalid") }
        // The learned source projects independent Gaussian channels to one
        // scalar before tanh. Their weighted sum is exactly Gaussian with
        // variance sigma² * sum(weight²). Preserve its distribution with one
        // draw per sample; explicit nine-channel reference fixtures stay exact.
        let noiseGain = sqrtf(sourceWeight.reduce(Float(0)) {$0+$1*$1})
        var phase = [Float](repeating: 0, count: f0.count*9)
        for harmonic in 0..<9 {
            var accumulated: Double = 0
            for frame in 0..<f0.count {
                var radians = (f0[frame] * Float(harmonic+1) / 24000).truncatingRemainder(dividingBy: 1)
                if radians < 0 { radians += 1 }
                accumulated += Double(radians)
                phase[frame*9+harmonic] = Float(accumulated) * (2 * Float.pi) * 300
            }
        }
        let batchSize = 4096
        var angles = [Float](repeating: 0, count: batchSize*9), sines = angles
        for first in stride(from: 0, to: sampleCount, by: batchSize) {
            try Task.checkCancellation()
            let count = min(batchSize, sampleCount-first)
            for offset in 0..<count {
                let t = first+offset
                let position = max(0, min(Float(f0.count-1), (Float(t)+0.5)/300 - 0.5))
                let lo = Int(position), hi = min(f0.count-1, lo+1), mix = position-Float(lo)
                for h in 0..<9 { angles[offset*9+h] = phase[lo*9+h]*(1-mix) + phase[hi*9+h]*mix }
            }
            var length = Int32(count*9)
            vvsinf(&sines, angles, &length)
            for offset in 0..<count {
                let t = first+offset, voiced = f0[t/300] > 10
                let amplitude: Float = voiced ? 0.003 : 0.1/3
                var sum = sourceBias + (compact ? amplitude*noiseGain*noise[t] : 0)
                for h in 0..<9 {
                    let value = (voiced ? sines[offset*9+h] * 0.1 : 0) + (compact ? 0 : amplitude * noise[t*9+h])
                    sum += value * sourceWeight[h]
                }
                source[t] = sum
            }
        }
        var length = Int32(source.count)
        vvtanhf(&source, source, &length)
        return source
    }

    func spectrum(_ source: [Float]) throws -> [Float] {
        guard source.count >= 20, source.allSatisfy(\.isFinite) else { throw KokoroError.nonfiniteOutput }
        let spectrumFrames = source.count/5+1
        var frames = [Float](repeating: 0, count: spectrumFrames*20)
        for t in 0..<spectrumFrames { for n in 0..<20 {
            var sample = t*5+n-10
            if sample < 0 { sample = -sample }
            if sample >= source.count { sample = 2*source.count-2-sample }
            frames[t*20+n] = source[sample]*window[n]
        } }
        var transformed = [Float](repeating: 0, count: spectrumFrames*22)
        stt_sgemm(false, true, Int32(spectrumFrames), 22, 20, 1, frames, 20, basis, 20, 0, &transformed, 22)
        var result = [Float](repeating: 0, count: spectrumFrames*22)
        for t in 0..<spectrumFrames { for k in 0..<11 {
            let real = transformed[t*22+k]
            let imaginary: Float = (k == 0 || k == 10) ? 0 : transformed[t*22+11+k]
            result[k*spectrumFrames+t] = hypotf(real, imaginary)
            result[(11+k)*spectrumFrames+t] = atan2f(imaginary, real)
        } }
        return result
    }

    func inverse(spectrum: [Float], frames: Int) throws -> [Float] {
        guard spectrum.count == frames*22, frames > 1, spectrum.allSatisfy(\.isFinite) else { throw KokoroError.nonfiniteOutput }
        let sampleCount = (frames-1)*5
        var complex = [Float](repeating: 0, count: spectrum.count)
        for t in 0..<frames { for k in 0..<11 {
            let magnitude = expf(spectrum[k*frames+t]), phase = sinf(spectrum[(11+k)*frames+t])
            complex[t*22+k] = magnitude*cosf(phase)
            complex[t*22+11+k] = magnitude*sinf(phase)
        } }
        var waveFrames = [Float](repeating: 0, count: frames*20)
        stt_sgemm(false, true, Int32(frames), 20, 22, 1, complex, 22, inverseBasis, 22, 0, &waveFrames, 20)
        var output = [Float](repeating: 0, count: sampleCount), envelope = output
        for t in 0..<frames { for n in 0..<20 {
            let sample = t*5+n-10
            if sample >= 0 && sample < sampleCount {
                output[sample] += waveFrames[t*20+n]*window[n]
                envelope[sample] += window[n]*window[n]
            }
        } }
        for i in output.indices { output[i] /= envelope[i] }
        guard output.allSatisfy(\.isFinite) else { throw KokoroError.nonfiniteOutput }
        return output
    }

    static func gaussian(count: Int, seed: UInt64) -> [Float] {
        var state = seed == 0 ? 1 : seed
        func uniform() -> Float {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17
            return max(Float.leastNormalMagnitude, min(1 - Float.ulpOfOne, Float(Double(state >> 11) / 9007199254740992)))
        }
        var result = [Float](repeating: 0, count: count)
        let batch = 4096
        var u = [Float](repeating: 0, count: batch), theta = u, radius = u, sine = u, cosine = u
        for first in stride(from: 0, to: count, by: batch*2) {
            let pairs = min(batch, (count-first+1)/2)
            for i in 0..<pairs { u[i] = uniform(); theta[i] = uniform()*(2 * Float.pi) }
            var n = Int32(pairs), minusTwo: Float = -2
            vvlogf(&radius, u, &n)
            vDSP_vsmul(radius, 1, &minusTwo, &radius, 1, vDSP_Length(pairs))
            vvsqrtf(&radius, radius, &n)
            vvsincosf(&sine, &cosine, theta, &n)
            for i in 0..<pairs {
                result[first+i*2] = radius[i]*cosine[i]
                if first+i*2+1 < count { result[first+i*2+1] = radius[i]*sine[i] }
            }
        }
        return result
    }
}
