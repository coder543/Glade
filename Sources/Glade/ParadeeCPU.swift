import Foundation

/// The student's original 192-wide recurrent network and learned constant voice.
/// Reuses the generic Accelerate LSTM math, not Kokoro's larger architecture.
struct ParadeeCPU: Sendable {
    let engine: KokoroCPU
    let textStyle: [Float]
    let decoderStyle: [Float]
    let affine: [[Float]]
    init(directory: URL, float16Storage: Bool = false) throws {
        let weights = try KokoroCPU(directory: directory, float16Storage:float16Storage)
        let ts = try weights.tensor("style", shape: [1,32])
        let ds = try weights.tensor("decoder.style", shape: [1,16])
        let style = Array(weights.weights[ts.offset..<ts.offset+32])
        engine = weights; textStyle = style
        decoderStyle = Array(weights.weights[ds.offset..<ds.offset+16])
        affine = try (0..<3).map { try weights.linear("predictor.text_encoder.lstms.\($0*2+1).fc", input: style, rows: 1, columns: 32) }
    }
    func durationEncoding(bert: [Float], frames: Int) throws -> [Float] {
        func styled(_ values: [Float]) -> [Float] {
            var output = [Float](); output.reserveCapacity(frames*224)
            for t in 0..<frames { output += values[t*192..<(t+1)*192]; output += textStyle }
            return output
        }
        var x = styled(bert)
        for layer in 0..<3 {
            x = try engine.bidirectional("predictor.text_encoder.lstms.\(layer*2)", input: x, frames: frames)
            for t in 0..<frames {
                let start = t*192
                let mean = x[start..<start+192].reduce(Double(0)) { $0+Double($1) }/192
                let variance = x[start..<start+192].reduce(Double(0)) { $0+pow(Double($1)-mean,2) }/192
                let scale = Float(1/sqrt(variance+1e-5))
                for c in 0..<192 { x[start+c] = (x[start+c]-Float(mean))*scale*(1+affine[layer][c])+affine[layer][192+c] }
            }
            x = styled(x)
        }
        return x
    }
    func durations(_ encoding: [Float], tokens: Int, speed: Float, capacity: Int) throws -> [Int] {
        let hidden = try engine.bidirectional("predictor.lstm", input: encoding, frames: tokens)
        var logits = try engine.linear("predictor.duration_proj.linear_layer", input: hidden, rows: tokens, columns: 192)
        logits.withUnsafeMutableBufferPointer { KokoroCPU.sigmoid($0.baseAddress!, count: $0.count) }
        return try (0..<tokens).map { t in
            let value = (logits[t*50..<(t+1)*50].reduce(Float(0),+)/speed).rounded(.toNearestOrEven)
            guard value.isFinite, value <= Float(capacity) else { throw KokoroError.audioTooLong }
            return max(1,Int(value))
        }
    }
    func asrTokens(_ cnn: [Float], tokens: Int) throws -> [Float] {
        let text = try engine.bidirectional("text_encoder.lstm", input: cnn, frames: tokens)
        var hidden = try engine.linear("asr_proj.0", input: text, rows: tokens, columns: 192)
        for i in hidden.indices { hidden[i] = hidden[i]*0.5*(1+erff(hidden[i]/sqrtf(2))) }
        return try engine.linear("asr_proj.2", input: hidden, rows: tokens, columns: 512)
    }
}
