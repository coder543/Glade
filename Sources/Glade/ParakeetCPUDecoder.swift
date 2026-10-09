import Accelerate
import STTAccelerate
import Foundation

/// Small sequential prediction/joint network. The encoder remains on ANE.
/// The first input projection is precomputed for every vocabulary embedding.
struct ParakeetCPUDecoder: Sendable {
    struct Tensor: Decodable { let offset: Int; let count: Int; let shape: [Int] }
    private let weights: [Float]
    private let layout: [String: Tensor]
    private let vocabulary: [String]
    let layerCount: Int
    var blankID: Int { vocabulary.count }
    var vocabularySize: Int { vocabulary.count+1 }
    private var outputSize: Int { vocabulary.count+6 }

    init(directory: URL, storage: String = "float32", layerCount: Int = 2) throws {
        guard [1, 2].contains(layerCount) else { throw GraniteError.invalidBundle("unsupported predictor layer count") }
        self.layerCount = layerCount
        if storage == "phonon-int6-v1" {
            let expanded = try PhononDecoderWeights.load(directory: directory)
            weights = expanded.0
            layout = expanded.1
        } else {
            guard storage == "float32" else { throw GraniteError.invalidBundle("unsupported decoder storage") }
            weights = try ParakeetFeatures.floats(directory.appendingPathComponent("decoder.f32"))
            layout = try JSONDecoder().decode([String: Tensor].self,
                from: Data(contentsOf: directory.appendingPathComponent("decoder.json")))
        }
        vocabulary = try JSONDecoder().decode([String].self,
            from: Data(contentsOf: directory.appendingPathComponent("vocabulary.json")))
        let vocabularySize = vocabulary.count+1
        let outputSize = vocabularySize+5
        var sizes = ["embedding_gates":vocabularySize*2560, "hh0":2560*640, "ih1":2560*640,
            "hh1":2560*640, "bias1":2560, "project":640*640, "project_bias":640,
            "head":outputSize*640, "head_bias":outputSize]
        if layerCount == 1 {
            for name in ["ih1", "hh1", "bias1"] { sizes.removeValue(forKey: name) }
        }
        for (name, count) in sizes {
            guard let tensor = layout[name], tensor.count == count, tensor.offset >= 0,
                  tensor.offset <= weights.count-count else {
                throw GraniteError.invalidBundle("invalid Parakeet decoder tensor \(name)")
            }
        }
        guard [1024, 8192].contains(vocabulary.count) else { throw GraniteError.invalidBundle("invalid Parakeet vocabulary") }
    }

    func embeddingGates(_ token: Int) -> [Float] {
        let first = layout["embedding_gates"]!.offset+token*2560
        return Array(weights[first..<first+2560])
    }

    /// Cache the graph decoder's conversion once, instead of allocating and
    /// converting a 2,560-element array for every emitted token in every lane.
    func halfEmbeddingGates() -> [Float16] {
        let tensor = layout["embedding_gates"]!
        return weights[tensor.offset..<tensor.offset+tensor.count].map(Float16.init)
    }

    func text(_ tokens: [Int]) -> String {
        tokens.map { vocabulary[$0] }.joined().replacingOccurrences(of: "▁", with: " ")
            .trimmingCharacters(in: .whitespaces)
    }

    func transcript(_ result: (text: String, tokens: [Int], times: [Int], durations: [Int]),
                    sampleCount: Int) throws -> GraniteTranscript {
        guard result.times.count == result.durations.count else { throw GraniteError.invalidBundle("missing TDT durations") }
        let duration = Double(sampleCount)/16000
        let timings = try STTWordAlignment.tokens(ids: result.tokens, starts: result.times,
            ends: zip(result.times, result.durations).map(+), frameSeconds: 0.08, audioSeconds: duration)
        let pieces = result.tokens.map { Array(vocabulary[$0].replacingOccurrences(of: "▁", with: " ").utf8) }
        return GraniteTranscript(text: result.text, tokenIDs: result.tokens, audioSeconds: duration,
            wordTimings: try STTWordAlignment.words(pieces: pieces, timings: timings, refineTDTPunctuation: true),
            tokenTimings: timings)
    }

    /// Batches separate, already chunked utterances without sharing their
    /// recurrent states. SGEMM reuses decoder weights across active rows.
    func decodeBatch(_ inputs: [(encoded: [Float], frames: Int, capacity: Int)]) throws
        -> [(text: String, tokens: [Int], times: [Int], durations: [Int])] {
        let batch = inputs.count
        guard (1...32).contains(batch), inputs.allSatisfy({ $0.frames <= $0.capacity && $0.encoded.count == 640*$0.capacity }) else {
            throw GraniteError.invalidBundle("invalid Parakeet decoder batch")
        }
        var h0 = [Float](repeating: 0, count: batch*640), h1 = h0, c0 = h0, c1 = h0
        var prediction = h0, projected = h0, joint = h0
        var gates0 = [Float](repeating: 0, count: batch*2560), gates1 = gates0
        var logits = [Float](repeating: 0, count: batch*outputSize)
        var previous = [Int](repeating: blankID, count: batch), frame = [Int](repeating: 0, count: batch), atFrame = frame
        var tokens = [[Int]](repeating: [], count: batch), times = tokens, tokenDurations = tokens
        var predict = [Bool](repeating: true, count: batch), first = true
        try weights.withUnsafeBufferPointer { weights in
            let base = weights.baseAddress!
            func tensor(_ name: String) -> UnsafePointer<Float> { base+layout[name]!.offset }
            func multiply(_ name: String, _ input: [Float], _ output: inout [Float], add: Bool = false) {
                let width = output.count/batch
                stt_sgemm(false, true, Int32(batch), Int32(width), 640,
                    1, input, 640, tensor(name), 640, add ? 1 : 0, &output, Int32(width))
            }
            func lstm(_ gates: inout [Float], _ h: inout [Float], _ c: inout [Float]) {
                gates.withUnsafeMutableBufferPointer { buffer in
                    let p = buffer.baseAddress!
                    for b in 0..<batch where predict[b] {
                        let g = p+b*2560, offset = b*640
                        var n: Int32 = 640
                        vvtanhf(g+1280, g+1280, &n)
                        for range in [0..<1280, 1920..<2560] {
                            var count = Int32(range.count), minus: Float = -1, one: Float = 1
                            let start = g+range.lowerBound
                            vDSP_vsmul(start, 1, &minus, start, 1, vDSP_Length(count))
                            vvexpf(start, start, &count)
                            vDSP_vsadd(start, 1, &one, start, 1, vDSP_Length(count))
                            vDSP_svdiv(&one, start, 1, start, 1, vDSP_Length(count))
                        }
                        for i in 0..<640 { c[offset+i] = g[640+i]*c[offset+i]+g[i]*g[1280+i] }
                        c.withUnsafeBufferPointer { cell in
                            h.withUnsafeMutableBufferPointer { hidden in
                                vvtanhf(hidden.baseAddress!+offset, cell.baseAddress!+offset, &n)
                            }
                        }
                        for i in 0..<640 { h[offset+i] *= g[1920+i] }
                    }
                }
            }
            while inputs.indices.contains(where: { frame[$0] < inputs[$0].frames }) {
                try Task.checkCancellation()
                for b in 0..<batch { predict[b] = frame[b] < inputs[b].frames && (first || previous[b] != blankID) }
                if predict.contains(true) {
                    multiply("hh0", h0, &gates0)
                    for b in 0..<batch where predict[b] {
                        let embedding = tensor("embedding_gates")+previous[b]*2560
                        for i in 0..<2560 { gates0[b*2560+i] += embedding[i] }
                    }
                    lstm(&gates0, &h0, &c0)
                    if layerCount == 2 {
                        multiply("ih1", h0, &gates1)
                        multiply("hh1", h1, &gates1, add: true)
                        for b in 0..<batch where predict[b] {
                            for i in 0..<2560 { gates1[b*2560+i] += tensor("bias1")[i] }
                        }
                        lstm(&gates1, &h1, &c1)
                    }
                    multiply("project", layerCount == 2 ? h1 : h0, &projected)
                    for b in 0..<batch where predict[b] {
                        for i in 0..<640 { prediction[b*640+i] = projected[b*640+i]+tensor("project_bias")[i] }
                    }
                }
                first = false
                for b in 0..<batch where frame[b] < inputs[b].frames {
                    for i in 0..<640 { joint[b*640+i] = max(0, inputs[b].encoded[i*inputs[b].capacity+frame[b]]+prediction[b*640+i]) }
                }
                multiply("head", joint, &logits)
                for b in 0..<batch where frame[b] < inputs[b].frames {
                    let offset = b*outputSize
                    for i in 0..<outputSize { logits[offset+i] += tensor("head_bias")[i] }
                    previous[b] = 0
                    for i in 1..<vocabularySize where logits[offset+i] > logits[offset+previous[b]] { previous[b] = i }
                    var durationIndex = vocabularySize
                    for i in (vocabularySize+1)..<outputSize where logits[offset+i] > logits[offset+durationIndex] { durationIndex = i }
                    var advance = durationIndex-vocabularySize
                    if previous[b] != blankID { tokens[b].append(previous[b]); times[b].append(frame[b]); tokenDurations[b].append(advance) }
                    else if advance == 0 { advance = 1 }
                    atFrame[b] += 1
                    if atFrame[b] >= 10 && advance == 0 { advance = 1 }
                    if advance > 0 { atFrame[b] = 0 }
                    frame[b] += advance
                }
            }
        }
        return inputs.indices.map { (text(tokens[$0]), tokens[$0], times[$0], tokenDurations[$0]) }
    }

    func decode(encoded: [Float], frames: Int, capacity: Int) throws -> (text: String, tokens: [Int], times: [Int], durations: [Int]) {
        guard frames <= capacity, encoded.count == capacity*640 else {
            throw GraniteError.invalidBundle("invalid Parakeet encoder output")
        }
        var h0 = [Float](repeating: 0, count: 640), h1 = h0, c0 = h0, c1 = h0
        var prediction = h0, joint = h0, tanhCell = h0
        var gates0 = [Float](repeating: 0, count: 2560), gates1 = gates0
        var logits = [Float](repeating: 0, count: outputSize)
        var previous = blankID, frame = 0, initial = true, atFrame = 0, steps = 0
        var tokens: [Int] = [], times: [Int] = [], tokenDurations: [Int] = []
        try weights.withUnsafeBufferPointer { weights in
            let base = weights.baseAddress!
            func tensor(_ name: String) -> UnsafePointer<Float> { base + layout[name]!.offset }
            func multiply(_ name: String, _ input: [Float], _ output: inout [Float], add: Bool = false) {
                stt_sgemv(false, Int32(output.count), 640,
                    1, tensor(name), 640, input, 1, add ? 1 : 0, &output, 1)
            }
            func lstm(_ gates: inout [Float], _ h: inout [Float], _ c: inout [Float]) {
                gates.withUnsafeMutableBufferPointer { buffer in
                    let p = buffer.baseAddress!
                    var n: Int32 = 640
                    vvtanhf(p+1280, p+1280, &n)
                    for range in [0..<1280, 1920..<2560] {
                        var count = Int32(range.count)
                        let start = p+range.lowerBound
                        var minus: Float = -1, one: Float = 1
                        vDSP_vsmul(start, 1, &minus, start, 1, vDSP_Length(count))
                        vvexpf(start, start, &count)
                        vDSP_vsadd(start, 1, &one, start, 1, vDSP_Length(count))
                        vDSP_svdiv(&one, start, 1, start, 1, vDSP_Length(count))
                    }
                    for i in 0..<640 { c[i] = p[640+i]*c[i]+p[i]*p[1280+i] }
                    vvtanhf(&tanhCell, c, &n)
                    for i in 0..<640 { h[i] = p[1920+i]*tanhCell[i] }
                }
            }
            while frame < frames {
                if steps % 64 == 0 { try Task.checkCancellation() }
                if initial || previous != blankID {
                    multiply("hh0", h0, &gates0)
                    let embedding = tensor("embedding_gates")+previous*2560
                    vDSP_vadd(gates0, 1, embedding, 1, &gates0, 1, 2560)
                    lstm(&gates0, &h0, &c0)
                    if layerCount == 2 {
                        multiply("ih1", h0, &gates1)
                        multiply("hh1", h1, &gates1, add: true)
                        vDSP_vadd(gates1, 1, tensor("bias1"), 1, &gates1, 1, 2560)
                        lstm(&gates1, &h1, &c1)
                    }
                    multiply("project", layerCount == 2 ? h1 : h0, &prediction)
                    vDSP_vadd(prediction, 1, tensor("project_bias"), 1, &prediction, 1, 640)
                    initial = false
                }
                for i in 0..<640 { joint[i] = max(0, encoded[i*capacity+frame]+prediction[i]) }
                multiply("head", joint, &logits)
                vDSP_vadd(logits, 1, tensor("head_bias"), 1, &logits, 1, vDSP_Length(outputSize))
                previous = 0
                for i in 1..<vocabularySize where logits[i] > logits[previous] { previous = i }
                var durationIndex = vocabularySize
                for i in (vocabularySize+1)..<outputSize where logits[i] > logits[durationIndex] { durationIndex = i }
                var advance = durationIndex-vocabularySize
                if previous != blankID { tokens.append(previous); times.append(frame); tokenDurations.append(advance) }
                else if advance == 0 { advance = 1 }
                atFrame += 1
                if atFrame >= 10 && advance == 0 { advance = 1 }
                if advance > 0 { atFrame = 0 }
                frame += advance
                steps += 1
            }
        }
        return (text(tokens), tokens, times, tokenDurations)
    }
}
