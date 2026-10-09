import Foundation
import STTAccelerate

/// Qwen's 400-point reflected STFT, periodic Hann and 128 Slaney mel bands.
/// There is no preemphasis, dither or per-channel standardization.
struct QwenAlignmentFeatures: Sendable {
    struct Output: Sendable {
        let values: [Float] // mel-major, right-padded to 100-frame CNN windows
        let validFrames: Int
        let paddedFrames: Int
        var audioPositions: Int { (validFrames / 100) * 13 + (validFrames % 100 + 7) / 8 }
    }
    private let filters: [Float]
    private let window: [Float]
    private let fourier: [Float]

    init(directory: URL) throws {
        filters = try ParakeetFeatures.floats(directory.appendingPathComponent("mel-filter.f32"))
        window = try ParakeetFeatures.floats(directory.appendingPathComponent("window.f32"))
        guard filters.count == 128 * 201, window.count == 400 else {
            throw GraniteError.invalidBundle("invalid Qwen frontend coefficients")
        }
        // A bounded batched DFT uses public Accelerate and preserves the exact
        // 400-point transform. Never substitute a zero-padded 512-point FFT.
        var coefficients = [Float](repeating: 0, count: 402 * 400)
        for frequency in 0..<201 { for sample in 0..<400 {
            let phase = 2 * Double.pi * Double(frequency * sample) / 400
            coefficients[frequency * 400 + sample] = Float(cos(phase))
            coefficients[(frequency + 201) * 400 + sample] = Float(-sin(phase))
        } }
        fourier = coefficients
    }

    func extract(_ pcm: [Float]) throws -> Output {
        guard !pcm.isEmpty, pcm.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        var audio = pcm
        if audio.count < 8000 { audio += repeatElement(0, count: 8000 - audio.count) }
        let valid = audio.count / 160, padded = ((valid + 99) / 100) * 100
        var frames = [Float](repeating: 0, count: 64 * 400)
        var spectrum = [Float](repeating: 0, count: 64 * 402)
        var power = [Float](repeating: 0, count: 64 * 201)
        var mel = [Float](repeating: 0, count: 64 * 128)
        var result = [Float](repeating: 0, count: padded * 128)
        var peak = -Float.infinity
        for first in stride(from: 0, to: valid, by: 64) {
            let count = min(64, valid - first)
            for t in 0..<count { for i in 0..<400 {
                var sample = (first + t) * 160 - 200 + i
                if sample < 0 { sample = -sample }
                if sample >= audio.count { sample = 2 * audio.count - 2 - sample }
                frames[t * 400 + i] = audio[sample] * window[i]
            } }
            stt_sgemm(false, true, Int32(count), 402, 400, 1, frames, 400, fourier, 400, 0, &spectrum, 402)
            for t in 0..<count { for frequency in 0..<201 {
                let real = spectrum[t * 402 + frequency], imag = spectrum[t * 402 + frequency + 201]
                power[t * 201 + frequency] = real * real + imag * imag
            } }
            stt_sgemm(false, true, Int32(count), 128, 201, 1, power, 201, filters, 201, 0, &mel, 128)
            for t in 0..<count { for c in 0..<128 {
                let value = log10f(max(1e-10, mel[t * 128 + c]))
                result[c * padded + first + t] = value; peak = max(peak, value)
            } }
        }
        for c in 0..<128 { for t in 0..<valid {
            result[c * padded + t] = (max(result[c * padded + t], peak - 8) + 4) / 4
        } }
        return Output(values: result, validFrames: valid, paddedFrames: padded)
    }
}
