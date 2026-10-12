import Foundation
import STTAccelerate

/// Original FP32 residual LFQ for importing a reference voice. Codebook lookup
/// during encoding uses normalized vectors; residual reconstruction uses the
/// original learned vectors, exactly as waveform decoding does.
public struct MOSSReferenceQuantizer: Sendable {
    private struct Tensor: Decodable, Sendable { let offset, count: Int; let shape: [Int] }
    private let weights: [Float]
    private let tensors: [String: Tensor]
    private let normalizedBooks: [[Float]]
    private let bookNorms: [[Float]]
    private let codebooks: Int

    public init(codecDirectory: URL, codebooks: Int = 32) throws {
        guard (1...32).contains(codebooks) else { throw TTSError.invalidRequest("Invalid reference RVQ depth") }
        self.codebooks = codebooks
        let weights = try ParakeetFeatures.floats(codecDirectory.appending(path: "boundary.f32"))
        let tensors = try JSONDecoder().decode([String: Tensor].self, from: Data(contentsOf: codecDirectory.appending(path: "boundary.json")))
        guard tensors.values.allSatisfy({ $0.offset >= 0 && $0.count > 0 && $0.offset <= weights.count - $0.count }) else {
            throw TTSError.invalidRequest("Invalid MOSS reference quantizer weights")
        }
        var books: [[Float]] = [], norms: [[Float]] = []
        for index in 0..<codebooks {
            guard let book = tensors["quantizer.quantizers.\(index).codebook.weight"], book.shape == [1024,8] else {
                throw TTSError.invalidRequest("Invalid MOSS reference codebook")
            }
            var normalized = Array(weights[book.offset..<book.offset+book.count]), squared = [Float](repeating: 0, count: 1024)
            for row in 0..<1024 {
                let scale = 1 / max(1e-12, sqrtf(normalized[row*8..<row*8+8].reduce(Float(0)) { $0+$1*$1 }))
                for d in 0..<8 { normalized[row*8+d] *= scale; squared[row] += normalized[row*8+d] * normalized[row*8+d] }
            }
            books.append(normalized); norms.append(squared)
        }
        self.weights = weights; self.tensors = tensors
        normalizedBooks = books; bookNorms = norms
    }
    private func project(_ name: String, input: [Float], frames: Int) throws -> [Float] {
        guard let matrix = tensors[name + ".weight"], matrix.shape.count == 2,
              matrix.shape[1] * frames == input.count else { throw TTSError.invalidRequest("Invalid reference projection \(name)") }
        let rows = matrix.shape[0], columns = matrix.shape[1]
        var result = [Float](repeating: 0, count: rows*frames)
        weights.withUnsafeBufferPointer { w in
            stt_sgemm(false, false, Int32(rows), Int32(frames), Int32(columns), 1,
                      w.baseAddress! + matrix.offset, Int32(columns), input, Int32(frames), 0, &result, Int32(frames))
        }
        if let bias = tensors[name + ".bias"] {
            for c in 0..<rows { for t in 0..<frames { result[c*frames+t] += weights[bias.offset+c] } }
        }
        return result
    }
    public func encode(latent: [Float], frames: Int) throws -> [Int32] {
        guard frames > 0, latent.count == frames*768, latent.allSatisfy(\.isFinite) else {
            throw TTSError.invalidRequest("Invalid MOSS reference latent")
        }
        var residual = try project("quantizer.input_proj", input: latent, frames: frames)
        var output = [Int32](repeating: 0, count: frames*codebooks)
        for index in 0..<codebooks {
            let name = "quantizer.quantizers.\(index)"
            var encoded = try project(name + ".in_proj", input: residual, frames: frames)
            for t in 0..<frames {
                var magnitude: Float = 0
                for d in 0..<8 { magnitude += encoded[d*frames+t] * encoded[d*frames+t] }
                let scale = 1 / max(sqrtf(magnitude), 1e-12)
                for d in 0..<8 { encoded[d*frames+t] *= scale }
            }
            var scores = [Float](repeating: 0, count: 1024*frames)
            stt_sgemm(false, false, 1024, Int32(frames), 8, 2,
                      normalizedBooks[index], 8, encoded, Int32(frames), 0, &scores, Int32(frames))
            let book = tensors[name + ".codebook.weight"]!
            var selected = [Float](repeating: 0, count: 8*frames)
            for t in 0..<frames {
                var best = 0, value = -Float.infinity
                for code in 0..<1024 {
                    let candidate = scores[code*frames+t] - bookNorms[index][code]
                    if candidate > value { best = code; value = candidate }
                }
                output[t*codebooks+index] = Int32(best)
                for d in 0..<8 { selected[d*frames+t] = weights[book.offset+best*8+d] }
            }
            let decoded = try project(name + ".out_proj", input: selected, frames: frames)
            for i in residual.indices { residual[i] -= decoded[i] }
        }
        return output
    }
}
