import Accelerate
#if canImport(CoreAI)
import CoreAI
#endif
import Foundation

struct GraniteTileTensor: Sendable {
    var values: [Float16]
    let channels: Int
    let count: Int
    init(_ channels: Int, _ count: Int) {
        self.channels = channels; self.count = count
        values = .init(repeating: 0, count: channels * count)
    }
    init(_ values: [Float16], _ channels: Int, _ count: Int) {
        precondition(values.count == channels * count)
        self.values = values; self.channels = channels; self.count = count
    }
    func tile(_ start: Int, _ width: Int) -> GraniteTileTensor {
        var result = GraniteTileTensor(channels, width)
        let lower = max(start, 0), upper = min(start + width, count)
        if upper > lower {
            result.values.withUnsafeMutableBufferPointer { target in
                values.withUnsafeBufferPointer { source in
                    for c in 0..<channels {
                        target.baseAddress!.advanced(by: c * width + lower - start)
                            .update(from: source.baseAddress!.advanced(by: c * count + lower), count: upper - lower)
                    }
                }
            }
        }
        return result
    }
    mutating func copy(_ source: GraniteTileTensor, from: Int = 0, to: Int, count n: Int, channelOffset: Int = 0) {
        precondition(from >= 0 && from + n <= source.count && to >= 0 && to + n <= count)
        precondition(channelOffset + source.channels <= channels)
        guard n > 0 else { return }
        values.withUnsafeMutableBufferPointer { target in
            source.values.withUnsafeBufferPointer { input in
                for c in 0..<source.channels {
                    target.baseAddress!.advanced(by: (c + channelOffset) * count + to)
                        .update(from: input.baseAddress!.advanced(by: c * source.count + from), count: n)
                }
            }
        }
    }
    #if canImport(CoreAI)
    func array(shape: [Int]? = nil) -> NDArray {
        var result = NDArray(shape: shape ?? [1, channels, 1, count], scalarType: .float16)
        let view = result.mutableView(as: Float16.self)
        view.withUnsafeMutablePointer { target, dims, strides in
            precondition(dims.count == 4 && dims[0] * dims[1] * dims[2] * dims[3] == values.count)
            values.withUnsafeBufferPointer { source in
                for b in 0..<dims[0] { for c in 0..<dims[1] { for h in 0..<dims[2] {
                    let to = b * strides[0] + c * strides[1] + h * strides[2]
                    let from = ((b * dims[1] + c) * dims[2] + h) * dims[3]
                    if strides[3] == 1 {
                        target.advanced(by: to).update(from: source.baseAddress! + from, count: dims[3])
                    } else {
                        for w in 0..<dims[3] { target[to + w * strides[3]] = source[from + w] }
                    }
                } } }
            }
        }
        return result
    }

    /// Copy directly to a runtime array, avoiding a zero-filled intermediate
    /// Swift tile and a second copy. Padding and logical layout stay identical.
    func arrayTile(_ start: Int, _ width: Int) -> NDArray {
        var result = NDArray(shape: [1, channels, 1, width], scalarType: .float16)
        let view = result.mutableView(as: Float16.self)
        let lower = max(start, 0), upper = min(start + width, count)
        view.withUnsafeMutablePointer { target, _, strides in
            values.withUnsafeBufferPointer { source in
                for c in 0..<channels {
                    let row = target + c * strides[1]
                    if strides[3] == 1 && upper > lower {
                        let offset = lower - start, valid = upper - lower
                        row.update(repeating: 0, count: offset)
                        (row + offset).update(from: source.baseAddress! + c * count + lower, count: valid)
                        (row + offset + valid).update(repeating: 0, count: width - offset - valid)
                    } else {
                        for t in 0..<width {
                            row[t * strides[3]] = (0..<count).contains(start + t) ? values[c * count + start + t] : 0
                        }
                    }
                }
            }
        }
        return result
    }
    init(_ array: NDArray) {
        let shape = array.shape
        channels = shape[1]; count = shape[3]
        values = array.view(as: Float16.self).withUnsafePointer { p, dims, strides in
            precondition(dims[0] == 1 && dims[2] == 1)
            return [Float16](unsafeUninitializedCapacity: dims[1] * dims[3]) { buffer, initialized in
                for c in 0..<dims[1] {
                    if strides[3] == 1 {
                        buffer.baseAddress!.advanced(by: c * dims[3]).initialize(from: p + c * strides[1], count: dims[3])
                    } else {
                        for t in 0..<dims[3] { buffer[c * dims[3] + t] = p[c * strides[1] + t * strides[3]] }
                    }
                }
                initialized = buffer.count
            }
        }
    }
    #endif
}

// Online FP32 softmax across all key tiles. No attention-window approximation.
struct GraniteAttentionMerger {
    let width: Int
    var mean: [Float] = []
    var maximum: [Float] = []
    var mass: [Float] = []
    static func selfTest() {
        let width = 5, keys = 7
        func score(_ h: Int, _ q: Int, _ k: Int) -> Float { sin(Float(h * 37 + q * 11 + k * 19)) * 3 }
        func value(_ h: Int, _ c: Int, _ k: Int) -> Float { cos(Float((h / 4) * 53 + c * 7 + k * 3)) }
        var merger = GraniteAttentionMerger(width: width)
        for left in stride(from: 0, to: keys, by: 3) {
            let positions = left..<min(left + 3, keys)
            var means = [Float16](repeating: 0, count: 2048 * width)
            var maxima = [Float16](repeating: 0, count: 16 * width), masses = maxima
            for h in 0..<16 { for q in 0..<width {
                let m = positions.map { score(h, q, $0) }.max()!
                let mass = positions.reduce(Float(0)) { $0 + exp(score(h, q, $1) - m) }
                maxima[h * width + q] = Float16(m); masses[h * width + q] = Float16(mass)
                for c in 0..<128 {
                    let sum = positions.reduce(Float(0)) { $0 + exp(score(h, q, $1) - m) * value(h, c, $1) }
                    means[(h * 128 + c) * width + q] = Float16(sum / mass)
                }
            } }
            merger.add(mean: means, maximum: maxima, mass: masses)
        }
        var maximumError: Float = 0
        for h in 0..<16 { for q in 0..<width {
            let mass = (0..<keys).reduce(Float(0)) { $0 + exp(score(h, q, $1)) }
            for c in 0..<128 {
                let sum = (0..<keys).reduce(Float(0)) { $0 + exp(score(h, q, $1)) * value(h, c, $1) }
                maximumError = max(maximumError, abs(merger.mean[(h * 128 + c) * width + q] - sum / mass))
            }
        } }
        precondition(maximumError < 0.002, "Merged attention differs from full-context softmax")
        print("Native all-key attention merge passed; max absolute FP16-statistics error", maximumError)
    }
    mutating func add(mean incoming: [Float16], maximum nextMaximum: [Float16], mass nextMass: [Float16]) {
        let next = GraniteFloatPacking.promote(incoming)
        if mean.isEmpty {
            mean = next; maximum = nextMaximum.map(Float.init); mass = nextMass.map(Float.init)
            return
        }
        var a = [Float](repeating: 0, count: maximum.count), b = a
        for i in maximum.indices {
            let m = max(maximum[i], Float(nextMaximum[i]))
            let old = mass[i] * exp(maximum[i] - m)
            let new = Float(nextMass[i]) * exp(Float(nextMaximum[i]) - m)
            let total = old + new
            a[i] = old / total; b[i] = new / total
            maximum[i] = m; mass[i] = total
        }
        mean.withUnsafeMutableBufferPointer { target in
            next.withUnsafeBufferPointer { source in
                a.withUnsafeBufferPointer { ap in b.withUnsafeBufferPointer { bp in
                    for c in 0..<2048 {
                        let offset = c * width, group = (c / 128) * width
                        vDSP_vmul(target.baseAddress! + offset, 1, ap.baseAddress! + group, 1,
                                  target.baseAddress! + offset, 1, vDSP_Length(width))
                        vDSP_vma(source.baseAddress! + offset, 1, bp.baseAddress! + group, 1,
                                 target.baseAddress! + offset, 1, target.baseAddress! + offset, 1, vDSP_Length(width))
                    }
                } }
            }
        }
    }
}
