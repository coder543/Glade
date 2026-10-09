import Accelerate
import STTAccelerate
import Foundation

/// Stateful RNN-T prediction/joint network. Blank emissions advance one frame;
/// the recurrent prediction persists across every 1.12-second update.
struct NemotronCPUDecoder: Sendable {
    private struct Tensor: Decodable { let offset: Int; let count: Int; let shape: [Int] }
    private let weights: [Float]
    private let layout: [String: Tensor]
    private let vocabulary: [String]
    private let blank: Int
    private let maximumSymbols: Int
    private let jointBatchSize: Int
    private var h0 = [Float](repeating: 0, count: 640)
    private var h1 = [Float](repeating: 0, count: 640)
    private var c0 = [Float](repeating: 0, count: 640)
    private var c1 = [Float](repeating: 0, count: 640)
    private var prediction = [Float](repeating: 0, count: 640)
    private var previous: Int
    private var initial = true
    private(set) var tokenIDs: [Int] = []
    private(set) var tokenFrames: [Int] = []
    private var framesProcessed = 0

    init(directory: URL, blank: Int, vocabularySize: Int, maximumSymbols: Int, jointBatchSize: Int = 1) throws {
        self.blank = blank; previous = blank; self.maximumSymbols = maximumSymbols
        guard (1...14).contains(jointBatchSize) else { throw GraniteError.invalidBundle("invalid Nemotron joint batch size") }
        self.jointBatchSize = jointBatchSize
        weights = try ParakeetFeatures.floats(directory.appendingPathComponent("decoder.f32"))
        layout = try JSONDecoder().decode([String: Tensor].self,
            from: Data(contentsOf: directory.appendingPathComponent("decoder.json")))
        vocabulary = try JSONDecoder().decode([String].self,
            from: Data(contentsOf: directory.appendingPathComponent("vocabulary.json")))
        guard vocabulary.count == vocabularySize, (0..<vocabularySize).contains(blank), maximumSymbols > 0 else {
            throw GraniteError.invalidBundle("invalid Nemotron vocabulary")
        }
        let counts = ["embedding_gates":vocabularySize*2560, "hh0":2560*640, "ih1":2560*640,
            "hh1":2560*640, "bias1":2560, "project":640*640, "project_bias":640,
            "head":vocabularySize*640, "head_bias":vocabularySize]
        for (name, count) in counts {
            guard let tensor = layout[name], tensor.count == count,
                  tensor.offset >= 0, tensor.offset <= weights.count-count else {
                throw GraniteError.invalidBundle("invalid Nemotron decoder tensor \(name)")
            }
        }
    }

    mutating func reset() {
        h0 = .init(repeating: 0, count: 640); h1 = h0; c0 = h0; c1 = h0; prediction = h0
        previous = blank; initial = true; framesProcessed = 0
        tokenIDs.removeAll(keepingCapacity: true); tokenFrames.removeAll(keepingCapacity: true)
    }

    var text: String {
        tokenIDs.map { vocabulary[$0] }.joined().replacingOccurrences(of: "▁", with: " ")
            .trimmingCharacters(in: .whitespaces)
    }

    mutating func decode(_ encoded: [Float], frames: Int = 14) throws {
        guard encoded.count == 640*frames, encoded.allSatisfy(\.isFinite) else {
            throw GraniteError.nonfiniteOutput
        }
        var joint = [Float](repeating: 0, count: 640), tanhCell = joint
        var gates0 = [Float](repeating: 0, count: 2560), gates1 = gates0
        var logits = [Float](repeating: 0, count: vocabulary.count)
        var batchJoint = [Float](repeating: 0, count: 640*jointBatchSize)
        var batchLogits = [Float](repeating: 0, count: vocabulary.count*jointBatchSize)
        var decisions = [Int](repeating: 0, count: jointBatchSize)
        var decisionStart = 0, decisionEnd = 0
        let tensorLayout = layout, vocabularyCount = vocabulary.count
        try weights.withUnsafeBufferPointer { weights in
            func tensor(_ name: String) -> UnsafePointer<Float> { weights.baseAddress!+tensorLayout[name]!.offset }
            func multiply(_ name: String, _ input: [Float], _ output: inout [Float], add: Bool = false) {
                stt_sgemv(false, Int32(output.count), 640, 1, tensor(name), 640, input, 1, add ? 1 : 0, &output, 1)
            }
            func lstm(_ gates: inout [Float], _ hidden: inout [Float], _ cell: inout [Float]) {
                gates.withUnsafeMutableBufferPointer { buffer in
                    let p = buffer.baseAddress!
                    var n: Int32 = 640
                    vvtanhf(p+1280, p+1280, &n)
                    for range in [0..<1280, 1920..<2560] {
                        var count = Int32(range.count), minus: Float = -1, one: Float = 1
                        let start = p+range.lowerBound
                        vDSP_vsmul(start, 1, &minus, start, 1, vDSP_Length(count))
                        vvexpf(start, start, &count)
                        vDSP_vsadd(start, 1, &one, start, 1, vDSP_Length(count))
                        vDSP_svdiv(&one, start, 1, start, 1, vDSP_Length(count))
                    }
                    for i in 0..<640 { cell[i] = p[640+i]*cell[i]+p[i]*p[1280+i] }
                    vvtanhf(&tanhCell, cell, &n)
                    for i in 0..<640 { hidden[i] = p[1920+i]*tanhCell[i] }
                }
            }
            for frame in 0..<frames {
                try Task.checkCancellation()
                for _ in 0..<maximumSymbols {
                    if initial || previous != blank {
                        decisionEnd = frame
                        multiply("hh0", h0, &gates0)
                        vDSP_vadd(gates0, 1, tensor("embedding_gates")+previous*2560, 1, &gates0, 1, 2560)
                        lstm(&gates0, &h0, &c0)
                        multiply("ih1", h0, &gates1)
                        multiply("hh1", h1, &gates1, add: true)
                        vDSP_vadd(gates1, 1, tensor("bias1"), 1, &gates1, 1, 2560)
                        lstm(&gates1, &h1, &c1)
                        multiply("project", h1, &prediction)
                        vDSP_vadd(prediction, 1, tensor("project_bias"), 1, &prediction, 1, 640)
                        initial = false
                    }
                    if frame >= decisionEnd {
                        let count = min(jointBatchSize,frames-frame)
                        if count == 1 {
                            for i in 0..<640 { joint[i] = max(0, encoded[i*frames+frame]+prediction[i]) }
                            multiply("head", joint, &logits)
                            vDSP_vadd(logits, 1, tensor("head_bias"), 1, &logits, 1, vDSP_Length(vocabularyCount))
                            var best: Float = 0, index: vDSP_Length = 0
                            vDSP_maxvi(logits,1,&best,&index,vDSP_Length(vocabularyCount))
                            decisions[0] = Int(index)
                        } else {
                            for t in 0..<count { for i in 0..<640 {
                                batchJoint[t*640+i] = max(0, encoded[i*frames+frame+t]+prediction[i])
                            } }
                            // Keep each frame's vocabulary contiguous for bias
                            // and argmax, rather than striding through all frames.
                            stt_sgemm(false,true,Int32(count),Int32(vocabularyCount),640,1,
                                batchJoint,640,tensor("head"),640,0,&batchLogits,Int32(vocabularyCount))
                            let bias = tensor("head_bias")
                            batchLogits.withUnsafeMutableBufferPointer { buffer in
                                for t in 0..<count {
                                    let column = buffer.baseAddress!+t*vocabularyCount
                                    vDSP_vadd(column,1,bias,1,column,1,vDSP_Length(vocabularyCount))
                                    var best: Float = 0, index: vDSP_Length = 0
                                    vDSP_maxvi(column,1,&best,&index,vDSP_Length(vocabularyCount))
                                    decisions[t] = Int(index)
                                }
                            }
                        }
                        decisionStart = frame; decisionEnd = frame+count
                    }
                    previous = decisions[frame-decisionStart]
                    if previous == blank { break }
                    tokenIDs.append(previous); tokenFrames.append(framesProcessed+frame)
                }
            }
        }
        framesProcessed += frames
    }
}
