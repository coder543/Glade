import Accelerate
import STTAccelerate
import Foundation

/// Continuous log-mel frames without utterance normalization. Keeps only the
/// samples needed by the next centered window, including preemphasis history.
struct NemotronFeatures: Sendable {
    private let filters: [Float]
    private let window: [Float]
    private var samples: [Float] = []
    private var previous: Float = 0
    private var bufferStart = 0
    private var nextFrame = 0
    private(set) var sampleCount = 0

    init(directory: URL) throws {
        filters = try ParakeetFeatures.floats(directory.appendingPathComponent("mel-filter.f32"))
        window = try ParakeetFeatures.floats(directory.appendingPathComponent("window.f32"))
        guard filters.count == 128*257, window.count == 400,
              filters.allSatisfy(\.isFinite), window.allSatisfy(\.isFinite) else {
            throw GraniteError.invalidBundle("invalid Nemotron frontend weights")
        }
    }

    mutating func reset() {
        samples.removeAll(keepingCapacity: true)
        previous = 0; bufferStart = 0; nextFrame = 0; sampleCount = 0
    }

    mutating func append(_ pcm: ArraySlice<Float>, final: Bool = false) throws -> [Float] {
        guard pcm.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        for value in pcm {
            samples.append(sampleCount == 0 ? value : value-0.97*previous)
            previous = value; sampleCount += 1
        }
        guard sampleCount > 0 else { return [] }
        let endFrame = final ? sampleCount/160+1 : (sampleCount >= 200 ? (sampleCount-200)/160+1 : 0)
        guard endFrame > nextFrame else { return [] }
        guard let fft = vDSP_create_fftsetup(9, FFTRadix(kFFTRadix2)) else {
            throw GraniteError.invalidBundle("cannot allocate Nemotron FFT")
        }
        defer { vDSP_destroy_fftsetup(fft) }
        let real = UnsafeMutablePointer<Float>.allocate(capacity: 256)
        let imaginary = UnsafeMutablePointer<Float>.allocate(capacity: 256)
        defer { real.deallocate(); imaginary.deallocate() }
        var split = DSPSplitComplex(realp: real, imagp: imaginary)
        var frame = [Float](repeating: 0, count: 512)
        var power = [Float](repeating: 0, count: 64*257)
        var mel = [Float](repeating: 0, count: 64*128)
        var result = [Float](repeating: 0, count: (endFrame-nextFrame)*128)
        let firstFrame = nextFrame
        for first in stride(from: firstFrame, to: endFrame, by: 64) {
            let count = min(64, endFrame-first)
            for offset in 0..<count {
                let firstSample = (first+offset)*160-200
                for i in 0..<400 {
                    let index = firstSample+i
                    frame[56+i] = index >= 0 && index < sampleCount
                        ? samples[index-bufferStart]*window[i] : 0
                }
                frame.withUnsafeBufferPointer { buffer in
                    buffer.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: 256) {
                        vDSP_ctoz($0, 2, &split, 1, 256)
                    }
                }
                vDSP_fft_zrip(fft, &split, 1, 9, FFTDirection(FFT_FORWARD))
                let base = offset*257
                power.withUnsafeMutableBufferPointer { output in
                    var scale: Float = 0.25
                    vDSP_zvmags(&split, 1, output.baseAddress!+base, 1, 256)
                    vDSP_vsmul(output.baseAddress!+base, 1, &scale, output.baseAddress!+base, 1, 256)
                    output[base] = 0.25*real[0]*real[0]
                    output[base+256] = 0.25*imaginary[0]*imaginary[0]
                }
            }
            stt_sgemm(false, true, Int32(count), 128, 257, 1, power, 257, filters, 257, 0, &mel, 128)
            mel.withUnsafeMutableBufferPointer { input in
                result.withUnsafeMutableBufferPointer { output in
                    var floor: Float = 0x1p-24, length = Int32(count*128)
                    vDSP_vsadd(input.baseAddress!, 1, &floor, input.baseAddress!, 1, vDSP_Length(length))
                    vvlogf(output.baseAddress!+(first-firstFrame)*128, input.baseAddress!, &length)
                }
            }
        }
        if final {
            // The source feature extractor masks its final centered STFT frame.
            let index = sampleCount/160-firstFrame
            if index >= 0 {
                for i in 0..<128 { result[index*128+i] = 0 }
            }
        }
        nextFrame = endFrame
        let retainFrom = max(0, min(sampleCount, nextFrame*160-200))
        samples.removeFirst(retainFrom-bufferStart)
        bufferStart = retainFrom
        return result
    }
}
