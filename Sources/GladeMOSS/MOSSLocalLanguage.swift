import Foundation
import Glade
import MLX
import MLXNN

/// Local Transformer v1.5: one global Qwen3 step per frame, then twelve
/// conditional codebook predictions through a fresh one-layer local history.
final class MOSSLocalLanguage {
    struct Configuration: Decodable, Sendable {
        struct Global: Decodable, Sendable {
            let hidden_size, intermediate_size, num_hidden_layers, num_attention_heads: Int
            let num_key_value_heads, head_dim, max_position_embeddings, vocab_size: Int
            let rms_norm_eps, rope_theta: Float
        }
        struct Local: Decodable, Sendable {
            let n_embd, n_head, n_inner, n_layer: Int
            let layer_norm_epsilon, rope_base: Float
        }
        let model_type: String
        let qwen3_config: Global
        let gpt2_config: Local
        let n_vq, audio_vocab_size, audio_pad_token_id, audio_assistant_slot_token_id, audio_end_token_id: Int
        let sampling_rate, local_transformer_layers: Int
        func validate() throws {
            let g = qwen3_config, l = gpt2_config
            guard model_type == "moss_tts_local", g.hidden_size == 2560, g.num_hidden_layers == 36,
                  g.num_attention_heads == 32, g.num_key_value_heads == 8, g.head_dim == 128,
                  g.intermediate_size == 9728, g.vocab_size == 151936, g.max_position_embeddings == 32768,
                  l.n_embd == 2560, l.n_head == 32, l.n_inner == 9728, l.n_layer == 1,
                  n_vq == 12, audio_vocab_size == 1024, audio_pad_token_id == 1024,
                  audio_assistant_slot_token_id == 151656, audio_end_token_id == 151670,
                  sampling_rate == 48000, local_transformer_layers == 1,
                  g.rms_norm_eps > 0, g.rope_theta > 0, l.layer_norm_epsilon > 0, l.rope_base > 0 else {
                throw MOSSError.invalidBundle("Unsupported Local Transformer architecture")
            }
        }
    }
    typealias Cache = MOSSLanguage.Cache
    typealias Linear = MOSSLanguage.Linear
    let configuration: Configuration
    let embedding: Linear
    private let layers: [MOSSLanguage.Layer]
    private let finalNorm: MLXArray
    private let local: [String: MLXArray]
    private let books: [MLXArray]
    private let control: MLXArray

    init(directory: URL) throws {
        configuration = try JSONDecoder().decode(Configuration.self, from: Data(contentsOf: directory.appending(path: "config.json")))
        try configuration.validate()
        let mapped = try MOSSMappedWeights(directory: directory, modelFamily: "moss_tts_local_v1_5")
        func dense(_ name: String, _ shape: [Int]) throws -> MLXArray { try mapped.array(name, shape: shape, dtype: .float16) }
        func matrix(_ name: String, _ input: Int, _ output: Int) throws -> Linear {
            guard mapped.manifest.linears[name] == 4 else { throw MOSSError.invalidBundle("Invalid Local quantization") }
            return try Linear(weight: mapped.array(name+".weight", shape: [output,input/8], dtype: .uint32),
                scales: dense(name+".scales", [output,input/64]), biases: dense(name+".biases", [output,input/64]), bits: 4, group: 64)
        }
        embedding = try matrix("embedding",2560,151936)
        finalNorm = try dense("finalNorm",[2560])
        layers = try (0..<36).map { i in
            let p = "layer.\(i)."
            return try MOSSLanguage.Layer(qkv: matrix(p+"qkv",2560,6144), out: matrix(p+"out",4096,2560),
                gateUp: matrix(p+"gateUp",2560,19456), down: matrix(p+"down",9728,2560),
                norm1: dense(p+"norm1",[2560]), norm2: dense(p+"norm2",[2560]),
                qNorm: dense(p+"qNorm",[128]), kNorm: dense(p+"kNorm",[128]))
        }
        var tensors: [String: MLXArray] = [:]
        for (name, shape) in [
            ("ln_f.weight",[2560]),("ln_f.bias",[2560]),
            ("h.0.ln_1.weight",[2560]),("h.0.ln_1.bias",[2560]),
            ("h.0.ln_2.weight",[2560]),("h.0.ln_2.bias",[2560]),
            ("h.0.attn.c_attn.weight",[7680,2560]),("h.0.attn.c_attn.bias",[7680]),
            ("h.0.attn.c_proj.weight",[2560,2560]),("h.0.attn.c_proj.bias",[2560]),
            ("h.0.mlp.fc_in.weight",[9728,2560]),("h.0.mlp.fc_in.bias",[9728]),
            ("h.0.mlp.fc_out.weight",[2560,9728]),("h.0.mlp.fc_out.bias",[2560])] {
            tensors[name] = try dense("local_transformer."+name,shape)
        }
        local = tensors
        books = try (0..<12).map { try dense("audio_embeddings.\($0).weight",[1024,2560]) }
        control = try dense("local_text_lm_head.weight",[2,2560])
    }
    func emptyCache(batch: Int = 1) -> Cache {
        Cache(layers: (0..<36).map { _ in MOSSLanguage.LayerCache() }, padding: Array(repeating: 0, count: batch))
    }
    private func project(_ layer:Linear,_ input:MLXArray) -> MLXArray {
        // Each leading position is an independent linear row. Flatten lanes
        // together so GEMM can reuse one weight read across the active batch.
        layer(input.reshaped(-1,input.dim(-1))).reshaped(Array(input.shape.dropLast())+[layer.weight.dim(0)])
    }
    func hidden(_ rows: MLXArray, cache: inout Cache) -> MLXArray {
        let batch = rows.dim(0), count = rows.dim(1), g = configuration.qwen3_config
        var x = embedding.embedding(rows[0...,0...,0].reshaped(-1)).reshaped(batch,count,2560)
        for i in 0..<12 {
            let ids = rows[0...,0...,i+1], valid = ids .< 1024
            let selected = books[i].take(which(valid,ids,0).reshaped(-1),axis:0).reshaped(batch,count,2560)
            x = x + selected * valid.expandedDimensions(axis: -1)
        }
        x = x / 8
        let end = cache.length+count
        let queries = MLXArray(cache.length..<end).reshaped(1,1,count,1)
        let keys = MLXArray(0..<end).reshaped(1,1,1,end)
        let padding = MLXArray(cache.padding.map(Int32.init)).reshaped(batch,1,1,1)
        let mask: MLXArray? = count == 1 && cache.padding.allSatisfy({$0 == 0}) ? nil : (keys .<= queries) .&& (keys .>= padding)
        for (i,layer) in layers.enumerated() {
            let projected = project(layer.qkv,rmsNorm(x,weight:layer.norm1,eps:g.rms_norm_eps/64))
            var q = rmsNorm(projected[0...,0...,0..<4096].reshaped(batch,count,32,128),weight:layer.qNorm,eps:g.rms_norm_eps).transposed(0,2,1,3)
            var k = rmsNorm(projected[0...,0...,4096..<5120].reshaped(batch,count,8,128),weight:layer.kNorm,eps:g.rms_norm_eps).transposed(0,2,1,3)
            let v = projected[0...,0...,5120..<6144].reshaped(batch,count,8,128).transposed(0,2,1,3)
            q = MLXFast.RoPE(q,dimensions:128,traditional:false,base:g.rope_theta,scale:1,offset:cache.offset)
            k = MLXFast.RoPE(k,dimensions:128,traditional:false,base:g.rope_theta,scale:1,offset:cache.offset)
            cache.layers[i].append(keys:k,values:v,at:cache.length)
            let attended = MLXFast.scaledDotProductAttention(queries:q,keys:cache.layers[i].keys![0...,0...,0..<end,0...],
                values:cache.layers[i].values![0...,0...,0..<end,0...],scale:1/sqrt(128),mask:mask)
            x = x + project(layer.out,attended.transposed(0,2,1,3).reshaped(batch,count,4096))
            let gu = project(layer.gateUp,rmsNorm(x,weight:layer.norm2,eps:g.rms_norm_eps/64))
            x = x + project(layer.down,silu(gu[0...,0...,0..<9728])*(gu[0...,0...,9728..<19456]/256))
        }
        cache.length = end
        return rmsNorm(x,weight:finalNorm,eps:g.rms_norm_eps/64)
    }
    func prefill(_ rows: [Int32]) throws -> (MLXArray, Cache) {
        guard !rows.isEmpty, rows.count.isMultiple(of:13) else { throw MOSSError.invalidBundle("Invalid Local prompt") }
        var cache = emptyCache(), last: MLXArray?
        for start in stride(from:0,to:rows.count/13,by:128) {
            try Task.checkCancellation()
            let count = min(128,rows.count/13-start)
            let h = hidden(MLXArray(Array(rows[start*13..<(start+count)*13]),[1,count,13]),cache:&cache)
            last = h[0...,(count-1)..<count,0...]
            eval(last!,cache.layers.compactMap(\.keys),cache.layers.compactMap(\.values))
        }
        return (last!,cache)
    }
    func merge(_ caches: inout [Cache]) -> Cache {
        if caches.count == 1 { return caches.removeFirst() }
        let length = caches.map(\.length).max()!, batch = caches.count
        var result = emptyCache(batch:batch); result.length = length
        result.padding = caches.map { length-$0.length }
        for i in 0..<36 {
            let k = MLXArray.zeros([batch,8,(length+255)/256*256,128],dtype:.float16)
            let v = MLXArray.zeros(k.shape,dtype:.float16)
            for lane in caches.indices {
                let first = length-caches[lane].length
                k[lane..<(lane+1),0...,first..<length,0...] = caches[lane].layers[i].keys![0...,0...,0..<caches[lane].length,0...]
                v[lane..<(lane+1),0...,first..<length,0...] = caches[lane].layers[i].values![0...,0...,0..<caches[lane].length,0...]
                caches[lane].layers[i] = MOSSLanguage.LayerCache()
            }
            eval(k,v); result.layers[i] = MOSSLanguage.LayerCache(keys:k,values:v)
        }
        caches.removeAll(); return result
    }
    func compact(_ cache: inout Cache, keep: [Int]) {
        let ids = MLXArray(keep.map(Int32.init)), padding = keep.map { cache.padding[$0] }
        let removed = padding.min()!
        for i in cache.layers.indices {
            cache.layers[i].keys = cache.layers[i].keys!.take(ids,axis:0)[0...,0...,removed...,0...]
            cache.layers[i].values = cache.layers[i].values!.take(ids,axis:0)[0...,0...,removed...,0...]
        }
        cache.length -= removed; cache.padding = padding.map { $0-removed }
    }
    func localHidden(_ input:MLXArray, history:inout MOSSLanguage.LayerCache, position:inout Int) -> MLXArray {
        let batch = input.dim(0), l = configuration.gpt2_config
            var x = input.reshaped(batch,1,2560)
            func norm(_ prefix:String, _ input:MLXArray) -> MLXArray {
                layerNorm(input,weight:local[prefix+".weight"]!,bias:local[prefix+".bias"]!,eps:l.layer_norm_epsilon)
            }
            func linear(_ prefix:String, _ input:MLXArray) -> MLXArray {
                let weight = local[prefix+".weight"]!
                return (matmul(input.reshaped(-1,input.dim(-1)),weight.T)+local[prefix+".bias"]!)
                    .reshaped(Array(input.shape.dropLast())+[weight.dim(0)])
            }
            let projected = linear("h.0.attn.c_attn",norm("h.0.ln_1",x))
            var q = projected[0...,0...,0..<2560].reshaped(batch,1,32,80).transposed(0,2,1,3)
            var k = projected[0...,0...,2560..<5120].reshaped(batch,1,32,80).transposed(0,2,1,3)
            let v = projected[0...,0...,5120..<7680].reshaped(batch,1,32,80).transposed(0,2,1,3)
            q = MLXFast.RoPE(q,dimensions:80,traditional:true,base:l.rope_base,scale:1,offset:position)
            k = MLXFast.RoPE(k,dimensions:80,traditional:true,base:l.rope_base,scale:1,offset:position)
            if history.keys == nil {
                // The local history resets every frame and never exceeds twelve
                // positions. Do not reserve the global cache's 256-position slab.
                history.keys = MLXArray.zeros([batch,32,16,80],dtype:k.dtype)
                history.values = MLXArray.zeros([batch,32,16,80],dtype:v.dtype)
            }
            history.append(keys:k,values:v,at:position); position += 1
            let attended = MLXFast.scaledDotProductAttention(queries:q,keys:history.keys![0...,0...,0..<position,0...],
                values:history.values![0...,0...,0..<position,0...],scale:1/sqrt(80),mask:nil)
            x = x+linear("h.0.attn.c_proj",attended.transposed(0,2,1,3).reshaped(batch,1,2560))
            x = x+linear("h.0.mlp.fc_out",silu(linear("h.0.mlp.fc_in",norm("h.0.ln_2",x))))
            let result = norm("ln_f",x)[0...,0,0...]
            return result
    }
    func frame(_ global: MLXArray, random: [MLXRandom.RandomState]) throws -> (codes: [[Int32]], ended: [Bool]) {
        let batch = global.dim(0)
        guard random.count == batch else { throw TTSError.invalidRequest("Invalid Local sampling lanes") }
        var history = MOSSLanguage.LayerCache(), position = 0
        var h = localHidden(global,history:&history,position:&position), codes = Array(repeating:[Int32](),count:batch)
        let controlLogits = matmul(h,control.T).asType(.float32)
        guard all(isFinite(controlLogits)).item(Bool.self) else { throw MOSSError.numericalFailure }
        let ended = Self.sample(controlLogits,topK:2,topP:1,random:random).asArray(Int32.self).map { $0 == 1 }
        if ended.allSatisfy({$0}) { return (codes,ended) }
        let active = ended.indices.filter { !ended[$0] }
        if active.count != batch {
            let ids = MLXArray(active.map(Int32.init))
            h = h.take(ids,axis:0)
            history.keys = history.keys!.take(ids,axis:0); history.values = history.values!.take(ids,axis:0)
        }
        var selected:[MLXArray] = [], finite:[MLXArray] = []
        for i in 0..<12 {
            let logits = matmul(h,books[i].T).asType(.float32)/1.7
            finite.append(all(isFinite(logits)))
            let ids = Self.sample(logits,topK:25,topP:0.8,random:active.map { random[$0] })
            selected.append(ids)
            if i < 11 { h = localHidden(books[i].take(ids,axis:0),history:&history,position:&position) }
        }
        guard all(stacked(finite)).item(Bool.self) else { throw MOSSError.numericalFailure }
        let values = stacked(selected,axis:1).asArray(Int32.self)
        for (index,lane) in active.enumerated() { codes[lane] = Array(values[index*12..<index*12+12]) }
        return (codes,ended)
    }
    private static func sample(_ logits:MLXArray,topK:Int,topP:Float,random:[MLXRandom.RandomState]) -> MLXArray {
        let (sorted,retained) = MOSSLocalSampling.filtered(logits,topK:topK,topP:topP)
        let positions = stacked(random.enumerated().map { row,state in MLXRandom.categorical(retained[row],key:state) }).reshaped(-1,1)
        return takeAlong(sorted,positions,axis:-1).reshaped(-1)
    }
}

enum MOSSLocalSampling {
    static func filtered(_ logits:MLXArray,topK:Int,topP:Float) -> (indices:MLXArray,logits:MLXArray) {
        let sorted = argSort(-logits,axis:-1)
        var retained = takeAlong(logits,sorted,axis:-1)
        // Upstream retains every tie at the kth threshold, not exactly k IDs.
        let kth = retained[0...,min(topK,logits.dim(-1))-1].expandedDimensions(axis:-1)
        retained = which(retained .>= kth,retained,-Float.infinity)
        if topP < 1 {
            let probabilities = softmax(retained,axis:-1)
            let cumulative = probabilities.cumsum(axis:-1)
            let previous = concatenated([MLXArray.zeros([logits.dim(0),1]),cumulative[0...,0..<(logits.dim(-1)-1)]],axis:-1)
            retained = which(previous .<= topP,retained,-Float.infinity)
        }
        return (sorted,retained)
    }
}
