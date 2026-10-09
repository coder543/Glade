import Foundation

/// Original en_core_web_sm tok2vec and tagger, evaluated with CPU Accelerate.
/// Width 96, six four-bucket embeddings and four residual maxout convolutions.
struct MisakiPOSTagger: Sendable {
    let labels: [String]
    let seeds: [UInt64]
    private let embeds: [MisakiTensor]
    private let maxouts, biases, gains, normBiases: [MisakiTensor]
    private let head, headBias: MisakiTensor
    init(tensors:MisakiTensors,labels:[String],seeds:[UInt64]) throws {
        guard labels.count == 50,seeds.count == 6 else { throw TTSError.invalidRequest("Unsupported Misaki POS configuration") }
        self.labels = labels; self.seeds = seeds
        embeds = try [5000,1000,2500,2500,50,50].enumerated().map { try tensors.tensor("pos.embed.\($0.offset)",shape:[$0.element,96]) }
        maxouts = try (0..<5).map { try tensors.tensor("pos.maxout.\($0).W",shape:[96,3,$0 == 0 ? 576 : 288]) }
        biases = try (0..<5).map { try tensors.tensor("pos.maxout.\($0).b",shape:[96,3]) }
        gains = try (0..<5).map { try tensors.tensor("pos.norm.\($0).G",shape:[96]) }
        normBiases = try (0..<5).map { try tensors.tensor("pos.norm.\($0).b",shape:[96]) }
        head = try tensors.tensor("pos.head.W",shape:[50,96]); headBias = try tensors.tensor("pos.head.b",shape:[50])
    }
    func tag(_ tokens:[MisakiToken],tokenizer:MisakiTokenizer) -> [String] {
        // Four width-three convolutions have a four-token receptive radius.
        // Haloed blocks bound memory while preserving the exact full-doc tags.
        if tokens.count > 512 {
            var result: [String] = []
            for first in stride(from:0,to:tokens.count,by:512) {
                let end = min(tokens.count,first+512),lower = max(0,first-4),upper = min(tokens.count,end+4)
                let tags = tagBlock(Array(tokens[lower..<upper]),tokenizer:tokenizer)
                result += tags[(first-lower)..<(end-lower)]
            }
            return result
        }
        return tagBlock(tokens,tokenizer:tokenizer)
    }
    private func tagBlock(_ tokens:[MisakiToken],tokenizer:MisakiTokenizer) -> [String] {
        guard !tokens.isEmpty else { return [] }
        let rows = tokens.count
        var x = [Float](repeating:0,count:rows*576)
        for (row,token) in tokens.enumerated() {
            for (column,id) in tokenizer.features(token).enumerated() {
                let embed = embeds[column]
                for bucket in MisakiHash.buckets(id,seed:seeds[column],rows:embed.shape[0]) {
                    for c in 0..<96 { x[row*576+column*96+c] += embed.values[bucket*96+c] }
                }
            }
        }
        x = maxout(x,rows:rows,layer:0)
        // Thinc pads the full residual stack once, allowing learned biases in
        // those context rows to propagate through successive convolutions.
        x = [Float](repeating:0,count:4*96) + x + [Float](repeating:0,count:4*96)
        let paddedRows = rows+8
        for layer in 1..<5 {
            var windows = [Float](repeating:0,count:paddedRows*288)
            for row in 0..<paddedRows {
                for delta in -1...1 where (0..<paddedRows).contains(row+delta) {
                    for c in 0..<96 { windows[row*288+(delta+1)*96+c] = x[(row+delta)*96+c] }
                }
            }
            let y = maxout(windows,rows:paddedRows,layer:layer)
            for i in x.indices { x[i] += y[i] }
        }
        x = Array(x[(4*96)..<((4+rows)*96)])
        let logits = MisakiNumerics.linear(x,rows:rows,input:96,weight:head,bias:headBias.values)
        return (0..<rows).map { row in
            let best = (0..<labels.count).max { logits[row*labels.count+$0] < logits[row*labels.count+$1] }!
            return labels[best]
        }
    }
    private func maxout(_ x:[Float],rows:Int,layer:Int) -> [Float] {
        let width = maxouts[layer].shape.last!
        let projected = MisakiNumerics.linear(x,rows:rows,input:width,weight:maxouts[layer],bias:biases[layer].values)
        var result = [Float](repeating:0,count:rows*96)
        for i in result.indices { result[i] = max(projected[i*3],projected[i*3+1],projected[i*3+2]) }
        return MisakiNumerics.layerNorm(result,width:96,gain:gains[layer].values,bias:normBiases[layer].values,epsilon:1e-8)
    }
}
