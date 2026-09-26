import Accelerate
import Foundation

/// IBM's frontend: HTK mel, unnormalized triangular filters, periodic Hann,
/// reflected STFT boundaries, log10 clipping, and pairs of 80-band frames.
public struct GraniteFeatures: Sendable {
    private let window: [Float]
    private let filters: [Float]

    public init() {
        window = (0..<400).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / 400)) }
        let maxMel = 2595 * log10(1 + 8000.0 / 700)
        let frequencies = (0..<82).map { 700 * (pow(10, (Double($0) * maxMel / 81) / 2595) - 1) }
        var weights = [Float](repeating: 0, count: 80 * 257)
        for mel in 0..<80 {
            for bin in 0..<257 {
                let frequency = Double(bin) * 16000 / 512
                let rising = (frequency - frequencies[mel]) / (frequencies[mel + 1] - frequencies[mel])
                let falling = (frequencies[mel + 2] - frequency) / (frequencies[mel + 2] - frequencies[mel + 1])
                weights[mel * 257 + bin] = Float(max(0, min(rising, falling)))
            }
        }
        filters = weights
    }

    /// Returns time-major [frames, 160], matching the reference before BC1S packing.
    public func extract(_ pcm: [Float]) throws -> [Float] {
        guard pcm.count > 256 else { return [] }
        guard pcm.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        let frameCount = 2 * (pcm.count / 320)
        return try logMel(pcm, frameCount: frameCount)
    }

    /// Shared spectral arithmetic only. Each model owns its framing/stacking.
    func logMel(_ pcm: [Float], frameCount: Int, matrixBatch: Int = 1) throws -> [Float] {
        guard frameCount > 0, let fft = vDSP_create_fftsetup(9, FFTRadix(kFFTRadix2)) else { return [] }
        defer { vDSP_destroy_fftsetup(fft) }
        let real = UnsafeMutablePointer<Float>.allocate(capacity: 256)
        let imaginary = UnsafeMutablePointer<Float>.allocate(capacity: 256)
        defer { real.deallocate(); imaginary.deallocate() }
        var split = DSPSplitComplex(realp: real, imagp: imaginary)
        var frame = [Float](repeating: 0, count: 512)
        let batch = max(1, matrixBatch)
        var power = [Float](repeating: 0, count: batch * 257)
        var mel = [Float](repeating: 0, count: batch * 80)
        var result = [Float](repeating: 0, count: frameCount * 80)
        var peak = -Float.infinity
        for first in stride(from: 0, to: frameCount, by: batch) {
            let count = min(batch, frameCount - first)
            for offset in 0..<count {
                let t = first + offset
                for i in 0..<400 {
                    var sample = t * 160 - 200 + i
                    if sample < 0 { sample = -sample }
                    if sample >= pcm.count { sample = 2 * pcm.count - 2 - sample }
                    frame[56 + i] = pcm[sample] * window[i]
                }
                frame.withUnsafeBufferPointer { buffer in
                    buffer.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: 256) { complex in
                        vDSP_ctoz(complex, 2, &split, 1, 256)
                    }
                }
                vDSP_fft_zrip(fft, &split, 1, 9, FFTDirection(FFT_FORWARD))
                let base = offset * 257
                power[base] = 0.25 * real[0] * real[0]
                power[base + 256] = 0.25 * imaginary[0] * imaginary[0]
                for i in 1..<256 { power[base + i] = 0.25 * (real[i] * real[i] + imaginary[i] * imaginary[i]) }
            }
            if batch == 1 {
                // Keep the NAR frontend's established reduction order.
                cblas_sgemv(CblasRowMajor, CblasNoTrans, 80, 257, 1, filters, 257, power, 1, 0, &mel, 1)
            } else {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(count), 80, 257,
                            1, power, 257, filters, 257, 0, &mel, 80)
            }
            for i in 0..<(count * 80) {
                let value = log10(max(1e-10, mel[i]))
                result[first * 80 + i] = value
                peak = max(peak, value)
            }
        }
        for i in result.indices { result[i] = max(result[i], peak - 8) / 4 + 1 }
        return result
    }
}
