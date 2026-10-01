import Accelerate
import STTAccelerate
import Foundation

/// Parakeet's checkpoint-specific 80/128-bin frontend: preemphasis, symmetric Hann, zero-padded STFT, Slaney
/// mel filters from the checkpoint, and per-feature sample standard deviation.
public struct ParakeetFeatures: Sendable {
    private let filters: [Float]
    private let window: [Float]
    public let melBins: Int

    public init(directory: URL, melBins: Int = 128) throws {
        guard [80, 128].contains(melBins) else { throw GraniteError.invalidBundle("unsupported Parakeet mel bins") }
        self.melBins = melBins
        filters = try Self.floats(directory.appendingPathComponent("mel-filter.f32"))
        window = try Self.floats(directory.appendingPathComponent("window.f32"))
        guard filters.count == melBins * 257, window.count == 400 else {
            throw GraniteError.invalidBundle("invalid Parakeet frontend weights")
        }
    }

    static func floats(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        guard data.count % 4 == 0 else { throw GraniteError.invalidBundle("unaligned float file") }
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    public func extract(_ pcm: [Float]) throws -> [Float] {
        guard pcm.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        let valid = pcm.count / 160, frames = valid + 1
        guard valid > 1 else { return [] }
        guard let fft = vDSP_create_fftsetup(9, FFTRadix(kFFTRadix2)) else { return [] }
        defer { vDSP_destroy_fftsetup(fft) }
        var emphasized = pcm
        pcm.withUnsafeBufferPointer { input in
            emphasized.withUnsafeMutableBufferPointer { output in
                var coefficient: Float = -0.97
                vDSP_vsma(input.baseAddress!, 1, &coefficient, input.baseAddress! + 1, 1,
                          output.baseAddress! + 1, 1, vDSP_Length(pcm.count - 1))
            }
        }
        let powerPitch = 257
        let fftElements = 256
        let real = UnsafeMutablePointer<Float>.allocate(capacity: fftElements)
        let imaginary = UnsafeMutablePointer<Float>.allocate(capacity: fftElements)
        defer { real.deallocate(); imaginary.deallocate() }
        var split = DSPSplitComplex(realp: real, imagp: imaginary)
        var frame = [Float](repeating: 0, count: 2*fftElements)
        var power = [Float](repeating: 0, count: 64*powerPitch)
        var mel = [Float](repeating: 0, count: 64 * melBins)
        var result = [Float](repeating: 0, count: frames * melBins)
        for first in stride(from: 0, to: valid, by: 64) {
            let count = min(64, valid-first)
            for offset in 0..<count {
                let firstSample = (first+offset)*160-200
                let begin = max(0, -firstSample), end = min(400, pcm.count-firstSample)
                emphasized.withUnsafeBufferPointer { input in
                    window.withUnsafeBufferPointer { coefficients in
                        frame.withUnsafeMutableBufferPointer { output in
                            // Only edge frames require zero filling; the 56-sample FFT
                            // padding stays zero throughout this extraction.
                            if begin > 0 {
                                vDSP_vclr(output.baseAddress! + 56, 1, vDSP_Length(begin))
                            }
                            if end < 400 {
                                vDSP_vclr(output.baseAddress! + 56 + end, 1, vDSP_Length(400-end))
                            }
                            vDSP_vmul(input.baseAddress! + (firstSample+begin), 1,
                                      coefficients.baseAddress! + begin, 1,
                                      output.baseAddress! + 56 + begin, 1, vDSP_Length(end-begin))
                        }
                    }
                }
                frame.withUnsafeBufferPointer { buffer in
                    buffer.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: 256) {
                        vDSP_ctoz($0, 2, &split, 1, 256)
                    }
                }
                vDSP_fft_zrip(fft, &split, 1, 9, FFTDirection(FFT_FORWARD))
                let base = offset*powerPitch
                power.withUnsafeMutableBufferPointer { output in
                    var scale: Float = 0.25
                    vDSP_zvmags(&split, 1, output.baseAddress! + base, 1, 256)
                    vDSP_vsmul(output.baseAddress! + base, 1, &scale,
                               output.baseAddress! + base, 1, 256)
                    output[base] = 0.25 * real[0] * real[0]
                    output[base+256] = 0.25 * imaginary[0] * imaginary[0]
                }
            }
            stt_sgemm(false, true, Int32(count), Int32(melBins), 257,
                        1, power, Int32(powerPitch), filters, 257, 0, &mel, Int32(melBins))
            mel.withUnsafeMutableBufferPointer { input in
                result.withUnsafeMutableBufferPointer { output in
                    var floor: Float = 0x1p-24
                    var length = Int32(count*melBins)
                    vDSP_vsadd(input.baseAddress!, 1, &floor, input.baseAddress!, 1, vDSP_Length(length))
                    vvlogf(output.baseAddress! + first*melBins, input.baseAddress!, &length)
                }
            }
        }
        // Walk contiguous rows while retaining the original Double accumulation
        // order within each channel and its sample (valid - 1) standard deviation.
        var means = [Double](repeating: 0, count: melBins)
        var variances = [Double](repeating: 0, count: melBins)
        for t in 0..<valid {
            for channel in 0..<melBins { means[channel] += Double(result[t*melBins+channel]) }
        }
        for channel in 0..<melBins { means[channel] /= Double(valid) }
        for t in 0..<valid {
            for channel in 0..<melBins {
                let delta = Double(result[t*melBins+channel])-means[channel]
                variances[channel] += delta*delta
            }
        }
        let offsets = means.map(Float.init)
        let denominators = variances.map { Float(sqrt($0/Double(valid-1)))+1e-5 }
        result.withUnsafeMutableBufferPointer { output in
            for t in 0..<valid {
                let row = output.baseAddress! + t*melBins
                vDSP_vsub(offsets, 1, row, 1, row, 1, vDSP_Length(melBins))
                vDSP_vdiv(denominators, 1, row, 1, row, 1, vDSP_Length(melBins))
            }
        }
        return result
    }
}
