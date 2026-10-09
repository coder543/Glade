import Accelerate
import Foundation
import STTAccelerate

/// Original bidirectional LSTMs. Input projections use sequence-wide GEMM;
/// only the small hidden-to-hidden recurrences remain sequential on the CPU.
struct KokoroCPU: Sendable {
    struct Tensor: Decodable { let offset, count: Int; let shape: [Int] }
    let weights: [Float]
    let layout: [String: Tensor]

    init(directory: URL, float16Storage: Bool = false) throws {
        if float16Storage {
            let bytes = try Data(contentsOf:directory.appendingPathComponent("cpu.f16"))
            guard bytes.count.isMultiple(of:2) else {throw KokoroError.invalidBundle("misaligned CPU weight storage")}
            weights = bytes.withUnsafeBytes {$0.bindMemory(to:Float16.self).map(Float.init)}
        } else { weights = try ParakeetFeatures.floats(directory.appendingPathComponent("cpu.f32")) }
        layout = try JSONDecoder().decode([String: Tensor].self, from: Data(contentsOf: directory.appendingPathComponent("cpu.json")))
        guard weights.count <= 30_000_000, layout.values.allSatisfy({ tensor in
            tensor.offset >= 0 && tensor.count > 0 && tensor.offset <= weights.count - tensor.count
                && Self.elementCount(tensor.shape) == tensor.count
        }) else { throw KokoroError.invalidBundle("invalid CPU tensor ranges") }
    }

    private static func elementCount(_ shape: [Int]) -> Int? {
        guard !shape.isEmpty else { return nil }
        var count = 1
        for dimension in shape {
            guard dimension > 0 else { return nil }
            let product = count.multipliedReportingOverflow(by: dimension)
            guard !product.overflow else { return nil }
            count = product.partialValue
        }
        return count
    }

    func tensor(_ name: String, shape: [Int]? = nil) throws -> Tensor {
        guard let result = layout[name], shape == nil || shape == result.shape else {
            throw KokoroError.invalidBundle("invalid tensor \(name)")
        }
        return result
    }

    func linear(_ prefix: String, input: [Float], rows: Int, columns: Int) throws -> [Float] {
        let matrix = try tensor(prefix + ".weight")
        guard matrix.shape.count == 2, matrix.shape[1] == columns, input.count == rows * columns else {
            throw KokoroError.invalidBundle("linear shape mismatch")
        }
        let outputColumns = matrix.shape[0], bias = try tensor(prefix + ".bias", shape: [matrix.shape[0]])
        var result = [Float](repeating: 0, count: rows * outputColumns)
        weights.withUnsafeBufferPointer { source in
            stt_sgemm(false, true, Int32(rows), Int32(outputColumns), Int32(columns), 1,
                      input, Int32(columns), source.baseAddress! + matrix.offset, Int32(columns),
                      0, &result, Int32(outputColumns))
            for row in 0..<rows { for c in 0..<outputColumns { result[row*outputColumns+c] += source[bias.offset+c] } }
        }
        return result
    }

    func bidirectional(_ prefix: String, input: [Float], frames: Int) throws -> [Float] {
        let first = try tensor(prefix + ".weight_hh_l0")
        guard first.shape.count == 2, first.shape[0] == first.shape[1]*4, frames > 0 else {
            throw KokoroError.invalidBundle("invalid recurrent dimensions")
        }
        let hiddenSize = first.shape[1], gateSize = 4 * hiddenSize
        let inputMatrix = try tensor(prefix + ".weight_ih_l0")
        guard inputMatrix.shape.count == 2, inputMatrix.shape[0] == gateSize else {
            throw KokoroError.invalidBundle("invalid recurrent input matrix")
        }
        let inputSize = inputMatrix.shape[1]
        guard input.count == frames * inputSize else { throw KokoroError.invalidBundle("invalid recurrent input") }
        var result = [Float](repeating: 0, count: frames * hiddenSize * 2)
        for reverse in [false, true] {
            let suffix = reverse ? "_l0_reverse" : "_l0"
            let ih = try tensor(prefix + ".weight_ih" + suffix, shape: [gateSize, inputSize])
            let hh = try tensor(prefix + ".weight_hh" + suffix, shape: [gateSize, hiddenSize])
            let bi = try tensor(prefix + ".bias_ih" + suffix, shape: [gateSize])
            let bh = try tensor(prefix + ".bias_hh" + suffix, shape: [gateSize])
            var projected = [Float](repeating: 0, count: frames * gateSize)
            var hidden = [Float](repeating: 0, count: hiddenSize), cell = hidden, tanhCell = hidden
            var recurrent = [Float](repeating: 0, count: gateSize), gates = recurrent
            try weights.withUnsafeBufferPointer { source in
                stt_sgemm(false, true, Int32(frames), Int32(gateSize), Int32(inputSize), 1,
                          input, Int32(inputSize), source.baseAddress! + ih.offset, Int32(inputSize),
                          0, &projected, Int32(gateSize))
                for position in 0..<frames {
                    try Task.checkCancellation()
                    let t = reverse ? frames - position - 1 : position
                    stt_sgemv(false, Int32(gateSize), Int32(hiddenSize), 1,
                              source.baseAddress! + hh.offset, Int32(hiddenSize), hidden, 1, 0, &recurrent, 1)
                    for j in 0..<gateSize { gates[j] = projected[t*gateSize+j] + recurrent[j] + source[bi.offset+j] + source[bh.offset+j] }
                    gates.withUnsafeMutableBufferPointer { p in
                        var n = Int32(hiddenSize)
                        vvtanhf(p.baseAddress! + hiddenSize*2, p.baseAddress! + hiddenSize*2, &n)
                        for range in [0..<hiddenSize*2, hiddenSize*3..<hiddenSize*4] {
                            Self.sigmoid(p.baseAddress! + range.lowerBound, count: range.count)
                        }
                    }
                    for j in 0..<hiddenSize { cell[j] = gates[hiddenSize+j] * cell[j] + gates[j] * gates[hiddenSize*2+j] }
                    var count = Int32(hiddenSize)
                    vvtanhf(&tanhCell, cell, &count)
                    for j in 0..<hiddenSize {
                        hidden[j] = gates[hiddenSize*3+j] * tanhCell[j]
                        result[t*hiddenSize*2 + (reverse ? hiddenSize : 0) + j] = hidden[j]
                    }
                }
            }
        }
        return result
    }

    static func sigmoid(_ pointer: UnsafeMutablePointer<Float>, count: Int) {
        var n = Int32(count), minus: Float = -1, one: Float = 1
        vDSP_vsmul(pointer, 1, &minus, pointer, 1, vDSP_Length(count))
        vvexpf(pointer, pointer, &n)
        vDSP_vsadd(pointer, 1, &one, pointer, 1, vDSP_Length(count))
        vDSP_svdiv(&one, pointer, 1, pointer, 1, vDSP_Length(count))
    }

    func durationEncoding(bert: [Float], frames: Int, style: [Float]) throws -> [Float] {
        var x = Self.appendStyle(bert, frames: frames, style: style)
        for layer in 0..<3 {
            x = try bidirectional("predictor.text_encoder.lstms.\(layer*2)", input: x, frames: frames)
            let affine = try linear("predictor.text_encoder.lstms.\(layer*2+1).fc", input: style, rows: 1, columns: 128)
            for t in 0..<frames {
                let start = t * 512
                var mean: Double = 0
                for c in 0..<512 { mean += Double(x[start+c]) }
                mean /= 512
                var variance: Double = 0
                for c in 0..<512 { let delta = Double(x[start+c]) - mean; variance += delta * delta }
                let scale = Float(1 / sqrt(variance / 512 + 1e-5))
                for c in 0..<512 { x[start+c] = (x[start+c] - Float(mean)) * scale * (1+affine[c]) + affine[512+c] }
            }
            x = Self.appendStyle(x, frames: frames, style: style)
        }
        return x
    }

    static func appendStyle(_ x: [Float], frames: Int, style: [Float]) -> [Float] {
        var result = [Float](); result.reserveCapacity(frames*640)
        for t in 0..<frames { result += x[t*512..<(t+1)*512]; result += style }
        return result
    }

    func durations(encoding: [Float], tokens: Int, speed: Float, capacity: Int) throws -> [Int] {
        let hidden = try bidirectional("predictor.lstm", input: encoding, frames: tokens)
        var logits = try linear("predictor.duration_proj.linear_layer", input: hidden, rows: tokens, columns: 512)
        logits.withUnsafeMutableBufferPointer { Self.sigmoid($0.baseAddress!, count: $0.count) }
        return try (0..<tokens).map { t in
            let sum = logits[t*50..<(t+1)*50].reduce(Float(0), +)
            let rounded = (sum/speed).rounded(.toNearestOrEven)
            guard rounded.isFinite, rounded <= Float(capacity) else { throw KokoroError.audioTooLong }
            return max(1, Int(rounded))
        }
    }
}
