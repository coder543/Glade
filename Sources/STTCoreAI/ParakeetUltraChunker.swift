#if canImport(CoreAI)
import Accelerate
import CoreAI
import Foundation
import STTAccelerate

/// Ultra's own speech head chooses the last usable pause, preserving every
/// input sample. Frontend normalization uses bounded 120-second source blocks.
public actor ParakeetUltraChunker: STTModelChunking {
    private struct Tensor: Decodable { let offset, count: Int; let shape: [Int] }
    private let bundle: ParakeetModelBundle
    private let features: ParakeetFeatures
    private let weights: [Float]
    private let layout: [String:Tensor]
    private let maximum: Int
    private var function: InferenceFunction?
    private var incoming: [Float] = [], carry: [Float] = []
    private var regions: [(start:Int,end:Int)] = []
    private var consumed: Int64 = 0
    private var busy = false

    public init(bundle: ParakeetModelBundle, maximumSeconds: Double = 30) throws {
        guard bundle.nativeVAD != nil, maximumSeconds.isFinite, maximumSeconds >= 1 else {
            throw GraniteError.invalidBundle("Ultra chunking requires its speech head and at least one second")
        }
        self.bundle = bundle
        maximum = Int(min(maximumSeconds,30,bundle.maximumAudioSeconds)*16000)
        features = try ParakeetFeatures(directory:bundle.directory)
        weights = try ParakeetFeatures.floats(bundle.directory.appendingPathComponent("vad.f32"))
        layout = try JSONDecoder().decode([String:Tensor].self,from:Data(contentsOf:bundle.directory.appendingPathComponent("vad.json")))
        let shapes = ["proj.weight":[128,1024,1],"proj.bias":[128],"ctx.weight":[128,128,5],
            "ctx.bias":[128],"out.weight":[1,128,1],"out.bias":[1]]
        for (name,shape) in shapes {
            guard let t = layout[name], t.shape == shape, t.count == shape.reduce(1,*),
                  t.offset >= 0, t.offset <= weights.count-t.count else {
                throw GraniteError.invalidBundle("invalid Ultra VAD tensor \(name)")
            }
        }
    }

    public func append(_ samples: [Float], final: Bool = false) async throws -> [GraniteAudioChunk] {
        guard !busy, samples.allSatisfy(\.isFinite) else { throw GraniteError.invalidBundle("invalid Ultra audio or concurrent chunk planning") }
        busy = true; defer { busy = false }
        incoming += samples
        if final && consumed == 0 && carry.isEmpty && incoming.count <= maximum {
            guard !incoming.isEmpty else { return [] }
            let result = GraniteAudioChunk(samples:incoming,startSample:0)
            consumed += Int64(incoming.count); incoming.removeAll(); return [result]
        }
        var chunks: [GraniteAudioChunk] = []
        let blockSize = 120*16000
        while incoming.count >= blockSize || (final && !incoming.isEmpty) {
            let count = min(blockSize,incoming.count), block = Array(incoming.prefix(count))
            incoming.removeFirst(count)
            let blockRegions = try await speechRegions(block)
            let offset = carry.count
            regions += blockRegions.map { ($0.start+offset,$0.end+offset) }
            carry += block
            while carry.count > maximum {
                chunks.append(take(nextCut()))
            }
        }
        if final && !carry.isEmpty { chunks.append(take(carry.count)) }
        return chunks
    }

    private func take(_ count: Int) -> GraniteAudioChunk {
        let chunk = GraniteAudioChunk(samples:Array(carry.prefix(count)),startSample:consumed)
        carry.removeFirst(count); consumed += Int64(count)
        regions = regions.filter { $0.end > count }.map { (max(0,$0.start-count),$0.end-count) }
        return chunk
    }

    private func nextCut() -> Int {
        var pauses: [(start:Int,end:Int)] = [], previous = 0
        for region in regions {
            if region.start-previous >= 3200 { pauses.append((previous,region.start)) }
            previous = max(previous,region.end)
        }
        if carry.count-previous >= 3200 { pauses.append((previous,carry.count)) }
        let inside = pauses.filter { $0.start >= 16000 && $0.end <= maximum }
        let candidates = inside.isEmpty ? pauses.filter { (16000...maximum).contains(($0.start+$0.end)/2) } : inside
        guard let chosen = candidates.last else { return maximum }
        return (chosen.start+chosen.end)/2
    }

    /// Source block probabilities are exposed for explicit numerical checks.
    public func probabilities(_ pcm: [Float]) async throws -> [Float] {
        guard !busy else { throw GraniteError.invalidBundle("Ultra chunker is busy") }
        busy = true; defer { busy = false }
        return try await head(pcm)
    }

    public func prepare() async throws {
        guard !busy else { throw GraniteError.invalidBundle("Ultra chunker is busy") }
        busy = true; defer { busy = false }
        try await load()
    }

    private func load() async throws {
        if function != nil { return }
        let capacity = bundle.frameBuckets[0]
        let loaded = try await CoreAIModelAsset.loadFunctions(asset:CoreAIModelAsset.required(in:bundle.directory,named:"subsampling"),
            options:SpecializationOptions(preferredComputeUnitKind:.neuralEngine),names:["frames_\(capacity)"],onRetry:{ _ in })
        function = loaded["frames_\(capacity)"]
    }

    private func speechRegions(_ pcm: [Float]) async throws -> [(start:Int,end:Int)] {
        if pcm.count < 320 { return [(0,pcm.count)] }
        let probabilities = try await head(pcm)
        var raw: [(start:Int,end:Int)] = [], first: Int?
        for i in 0...probabilities.count {
            let speech = i < probabilities.count && probabilities[i] >= 0.5
            if speech && first == nil { first = i*1280 }
            if !speech, let start = first { raw.append((start,min(i*1280,pcm.count))); first = nil }
        }
        var joined: [(start:Int,end:Int)] = []
        for region in raw {
            if let previous = joined.last, region.start-previous.end < 1600 {
                joined[joined.count-1] = (previous.start,region.end)
            } else { joined.append(region) }
        }
        return joined.filter { $0.end-$0.start >= 1600 }
    }

    private func head(_ pcm: [Float]) async throws -> [Float] {
        guard pcm.count >= 320, pcm.count <= 120*16000, pcm.allSatisfy(\.isFinite) else {
            throw GraniteError.invalidBundle("Ultra VAD requires 20 ms to 120 s")
        }
        try await load()
        let mel = try features.extract(pcm), physical = mel.count/128, valid = pcm.count/160
        let frames = (valid+7)/8, capacity = bundle.frameBuckets[0], core = capacity-8
        guard core > 0 else { throw GraniteError.invalidBundle("Ultra subsampling tile is too small") }
        var hidden = [Float](repeating:0,count:frames*1024)
        for first in stride(from:0,to:frames,by:core) {
            try Task.checkCancellation()
            let startFrame = max(0,first-4), startMel = startFrame*8, count = min(core,frames-first)
            var input = GraniteTileTensor(128,capacity*8)
            for t in 0..<min(capacity*8,physical-startMel) { for channel in 0..<128 {
                input.values[channel*capacity*8+t] = Float16(mel[(startMel+t)*128+channel])
            } }
            var arguments = ["mel":input.array(shape:[1,1,128,capacity*8])]
            for (i,divisor) in [2,4,8].enumerated() {
                var mask = GraniteTileTensor(1,capacity*8/divisor)
                for t in 0..<min(mask.count,(valid-startMel+divisor-1)/divisor) { mask.values[t] = 1 }
                arguments["mask\(i+1)"] = mask.array(shape:[1,1,mask.count,1])
            }
            var result = try await function!.run(inputs:arguments)
            guard let array = result.remove("hidden")?.ndArray else { throw GraniteError.missingOutput("Ultra VAD subsampling") }
            let tile = GraniteTileTensor(array), offset = first-startFrame
            for t in 0..<count { for channel in 0..<1024 {
                hidden[(first+t)*1024+channel] = Float(tile.values[channel*capacity+offset+t])*Float(bundle.subsamplingOutputScale)
            } }
        }
        var projected = [Float](repeating:0,count:frames*128), output = projected
        var contextual = [Float](repeating:0,count:frames*640), logits = [Float](repeating:0,count:frames)
        func activate(_ values: inout [Float], bias: UnsafePointer<Float>) {
            for i in values.indices { values[i] += bias[i%128] }
            var exponent = values.map { -$0 }, count = Int32(values.count)
            exponent.withUnsafeMutableBufferPointer { buffer in
                vvexpf(buffer.baseAddress!,buffer.baseAddress!,&count)
            }
            for i in values.indices { values[i] /= 1+exponent[i] }
        }
        weights.withUnsafeBufferPointer { source in
            let base = source.baseAddress!
            func tensor(_ name: String) -> UnsafePointer<Float> { base+layout[name]!.offset }
            stt_sgemm(false,true,Int32(frames),128,1024,1,hidden,1024,tensor("proj.weight"),1024,0,&projected,128)
            activate(&projected,bias:tensor("proj.bias"))
            for t in 0..<frames { for channel in 0..<128 { for offset in 0..<5 {
                let frame = t+offset-2
                if (0..<frames).contains(frame) { contextual[(t*128+channel)*5+offset] = projected[frame*128+channel] }
            } } }
            stt_sgemm(false,true,Int32(frames),128,640,1,contextual,640,tensor("ctx.weight"),640,0,&output,128)
            activate(&output,bias:tensor("ctx.bias"))
            stt_sgemm(false,true,Int32(frames),1,128,1,output,128,tensor("out.weight"),128,0,&logits,1)
            for i in logits.indices { logits[i] = 1/(1+expf(-(logits[i]+tensor("out.bias")[0]))) }
        }
        guard logits.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        return logits
    }
}
#endif
